//! `calibrate_with_tags`: temporal median → LSD lines → vanishing points (focal, up, deck-axis
//! directions) → AprilTag detection → hold-out choice → chained PnP → joint bundle adjustment →
//! checkpoints → quality gate.
use crate::geom::{Cam, V2};
use crate::lens::{self, LensOpts, LensResult, LensSource};
use crate::tags::{self, CamInfo, CamStats, Checkpoint, GateCfg, Mount, Obs, TagMeta, TagPose};
use crate::vp::{self, Seg, VpCamera};
use std::collections::BTreeMap;

/// One camera's frames (gray, row-major) — several snapshots, so moving people drop out of the median.
pub struct Frames {
    pub w: usize,
    pub h: usize,
    pub frames: Vec<Vec<u8>>,
}

pub struct CameraResult {
    pub cam: Cam,
    pub stats: CamStats,
    pub vp: VpCamera,
    pub lines: Vec<Seg>,
    /// median of the undistorted frames (what every estimate ran on)
    pub median: Vec<u8>,
    /// median of the raw frames (what live frames look like: the tamper reference)
    pub median_raw: Vec<u8>,
    pub lens: LensResult,
    pub review_reasons: Vec<String>,
    pub checkpoints: Vec<Checkpoint>,
}

impl CameraResult {
    pub fn needs_review(&self) -> bool {
        !self.review_reasons.is_empty()
    }
}

/// A camera left out of the calibration, with the operator-facing reason.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Unlinked {
    pub camera: String,
    pub reason: String,
}

fn ids(v: impl IntoIterator<Item = u32>) -> String {
    format!("[{}]", v.into_iter().map(|t| t.to_string()).collect::<Vec<_>>().join(", "))
}

/// Why each camera outside `linked` has no pose: nothing detected, everything held out, or no chain to the reference tag.
pub fn classify_unlinked(
    obs: &Obs,
    obs_fit: &Obs,
    n_frames: &BTreeMap<String, usize>,
    linked: &BTreeMap<String, Cam>,
    r#ref: u32,
) -> Vec<Unlinked> {
    obs.iter()
        .filter(|(c, _)| !linked.contains_key(*c))
        .map(|(c, o)| {
            let reason = if o.is_empty() {
                let n = n_frames.get(c).copied().unwrap_or(0);
                format!("no tags detected in {n} frame(s)")
            } else if obs_fit.get(c).is_none_or(|f| f.is_empty()) {
                format!("all its tags {} were held out as checkpoints", ids(o.keys().copied()))
            } else {
                format!("tags {} detected but none link to the reference tag {}", ids(o.keys().copied()), r#ref)
            };
            Unlinked { camera: c.clone(), reason }
        })
        .collect()
}

/// The `init_from_tags` "no flat tag" error with what each camera saw, so the operator can tell a
/// camera that sees nothing from a deck with only upright tags.
pub fn no_flat_tag_error(obs: &Obs, meta: &BTreeMap<u32, TagMeta>, n_frames: &BTreeMap<String, usize>) -> String {
    let mut s = String::from("no flat tag seen by any camera: lay at least one tag on the deck");
    let mut seen = std::collections::BTreeSet::new();
    for (c, o) in obs {
        let flat: Vec<u32> = o.keys().copied().filter(|t| meta[t].mount == Mount::Flat).collect();
        let up: Vec<u32> = o.keys().copied().filter(|t| meta[t].mount != Mount::Flat).collect();
        seen.extend(o.keys().copied());
        s += &format!(
            "\n  {c}: {} frame(s) scanned; flat tags {}, upright tags {}",
            n_frames.get(c).copied().unwrap_or(0),
            ids(flat),
            ids(up)
        );
    }
    let missed: Vec<u32> = meta.iter().filter(|(t, m)| m.mount == Mount::Flat && !seen.contains(t)).map(|(t, _)| *t).collect();
    s += &format!("\n  flat tags in the GA that no camera saw: {}", ids(missed));
    if seen.is_empty() {
        s += "\n  no AprilTag (tag36h11) detected in any snapshot: check tags are in view and ≥ 30 px across";
    }
    s
}

pub struct SiteResult {
    pub cameras: BTreeMap<String, CameraResult>,
    pub tags: BTreeMap<u32, TagPose>,
    pub reference_tag: u32,
    pub holdout: Vec<u32>,
    pub obs: Obs,
    /// cameras that share no tag chain with the reference tag (not calibrated)
    pub unlinked: Vec<Unlinked>,
    /// common deck-axis yaw ψ (rad) in the reference-tag frame
    pub deck_yaw: f64,
    pub checkpoints: Vec<Checkpoint>,
}

/// The lens of one camera and its straightened median: the lens file's entry (this camera, else
/// "default"), else the plumb-line estimate unless disabled, else none.
pub fn resolve_lens(cid: &str, med_raw: &[u8], w: usize, h: usize, o: &LensOpts) -> (LensResult, Vec<u8>) {
    let size = (w as u32, h as u32);
    if let Some(l) = o.entry(cid) {
        // the file's k are per focal length: iterate f from the vanishing points of the straightened image
        let mut f = w as f64;
        let mut med = med_raw.to_vec();
        for _ in 0..3 {
            let (kd1, kd2) = lens::cv_to_kd(l.k1, l.k2, f, w, h);
            med = lens::undistort_gray(med_raw, w, h, kd1, kd2);
            let lines = vp::lsd_lines(&med, w, h);
            let vps = vp::find_vanishing_points(&lines, 4, 3000, 1.5, 0.05, 0);
            let fv = vp::camera_from_vps(&vps, &lines, size, None).f;
            if fv.is_finite() && fv > 0.3 * w as f64 && fv < 4.0 * w as f64 {
                f = fv;
            }
        }
        let (kd1, kd2) = lens::cv_to_kd(l.k1, l.k2, f, w, h);
        let r = LensResult { k1: l.k1, k2: l.k2, source: LensSource::File, kd1, kd2, plumb: None };
        return (r, med);
    }
    if o.estimate {
        let fit = lens::estimate_plumb(med_raw, w, h);
        let med = lens::undistort_gray(med_raw, w, h, fit.kd1, 0.0);
        let source = if fit.accepted() { LensSource::PlumbLine } else { LensSource::None };
        return (LensResult { k1: 0.0, k2: 0.0, source, kd1: fit.kd1, kd2: 0.0, plumb: Some(fit) }, med);
    }
    (LensResult::none(), med_raw.to_vec())
}

pub fn calibrate_with_tags(
    frames: &BTreeMap<String, Frames>,
    meta: &BTreeMap<u32, TagMeta>,
    holdout_frac: f64,
    gate: &GateCfg,
    lens_opts: &LensOpts,
) -> Result<SiteResult, String> {
    let mut obs: Obs = BTreeMap::new();
    let mut info = BTreeMap::new();
    /// per camera: VP camera, LSD lines, undistorted median, raw median, lens
    type PerCam = (VpCamera, Vec<Seg>, Vec<u8>, Vec<u8>, LensResult);
    let mut per: BTreeMap<String, PerCam> = BTreeMap::new();
    for (cid, f) in frames {
        let refs: Vec<&[u8]> = f.frames.iter().map(|v| v.as_slice()).collect();
        if refs.is_empty() {
            return Err(format!("{cid}: no frames"));
        }
        let med_raw = vp::temporal_median(&refs);
        let (lens, med) = resolve_lens(cid, &med_raw, f.w, f.h, lens_opts);
        let lines = vp::lsd_lines(&med, f.w, f.h);
        let size = (f.w as u32, f.h as u32);
        let vps = vp::find_vanishing_points(&lines, 4, 3000, 1.5, 0.05, 0);
        let vc = vp::camera_from_vps(&vps, &lines, size, None);
        let mut det = tags::detect_tags(&med, f.w, f.h, meta);
        if lens.used() {
            // resampling blurs small tags: those the straightened median loses are taken from the raw median
            // and their corners moved through the lens
            for (id, q) in tags::detect_tags(&med_raw, f.w, f.h, meta) {
                if det.contains_key(&id) {
                    continue;
                }
                let m: Option<Vec<V2>> = q
                    .iter()
                    .map(|p| lens::undistort_pixel(p[0], p[1], f.w, f.h, lens.kd1, lens.kd2).map(|(x, y)| V2::new(x, y)))
                    .collect();
                if let Some(m) = m {
                    det.insert(id, [m[0], m[1], m[2], m[3]]);
                }
            }
        }
        obs.insert(cid.clone(), det);
        info.insert(cid.clone(), CamInfo::from_vp(&vc, size));
        per.insert(cid.clone(), (vc, lines, med, med_raw, lens));
    }
    let holdout = tags::choose_holdout(&obs, meta, holdout_frac, 7);
    let obs_fit: Obs = obs
        .iter()
        .map(|(c, o)| (c.clone(), o.iter().filter(|(t, _)| !holdout.contains(t)).map(|(t, v)| (*t, *v)).collect()))
        .collect();
    let n_frames: BTreeMap<String, usize> = frames.iter().map(|(c, f)| (c.clone(), f.frames.len())).collect();
    let (cams0, tags0, r#ref) = tags::init_from_tags(&obs_fit, meta, &info).map_err(|e| {
        if e.starts_with("no flat tag seen") {
            no_flat_tag_error(&obs, meta, &n_frames)
        } else {
            e
        }
    })?;
    let unlinked = classify_unlinked(&obs, &obs_fit, &n_frames, &cams0, r#ref);
    let (cams, tag_poses, stats, deck_yaw) = tags::bundle_adjust(&obs_fit, meta, &info, &cams0, &tags0, r#ref, &holdout);
    let rows = tags::checkpoint_report(&obs, meta, &cams, &holdout);
    let flags = tags::tag_quality_gate(&stats, &cams, &rows, gate);
    let mut cameras = BTreeMap::new();
    for (cid, cam) in cams {
        let (vc, lines, med, median_raw, lens) = per.remove(&cid).unwrap();
        let lens = lens.at_focal(cam.f, frames[&cid].w, frames[&cid].h);
        cameras.insert(
            cid.clone(),
            CameraResult {
                stats: stats.get(&cid).cloned().unwrap_or(CamStats { rms_px: f64::NAN, n_tags: 0 }),
                review_reasons: flags.get(&cid).cloned().unwrap_or_default(),
                checkpoints: rows.iter().filter(|r| r.camera == cid).cloned().collect(),
                cam,
                vp: vc,
                lines,
                median: med,
                median_raw,
                lens,
            },
        );
    }
    Ok(SiteResult { cameras, tags: tag_poses, reference_tag: r#ref, holdout, obs, unlinked, deck_yaw, checkpoints: rows })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{r_from_ypr, V2, V3};

    fn quad() -> [V2; 4] {
        [V2::new(0.0, 0.0), V2::new(1.0, 0.0), V2::new(1.0, 1.0), V2::new(0.0, 1.0)]
    }
    fn obs_of(v: &[(&str, &[u32])]) -> Obs {
        v.iter().map(|(c, t)| (c.to_string(), t.iter().map(|t| (*t, quad())).collect())).collect()
    }
    fn meta() -> BTreeMap<u32, TagMeta> {
        [(1, Mount::Flat), (2, Mount::Flat), (3, Mount::Upright), (4, Mount::Flat)]
            .into_iter()
            .map(|(t, mount)| (t, TagMeta { size: 0.6, mount }))
            .collect()
    }

    #[test]
    fn unlinked_reasons() {
        let obs = obs_of(&[("A", &[1, 2]), ("B", &[]), ("C", &[2]), ("D", &[3])]);
        let mut fit = obs.clone();
        fit.get_mut("C").unwrap().clear(); // its only tag was held out
        let n: BTreeMap<String, usize> = ["A", "B", "C", "D"].iter().map(|c| (c.to_string(), 9)).collect();
        let linked = BTreeMap::from([(
            "A".to_string(),
            Cam { f: 1000.0, r: r_from_ypr(0.0, 0.5, 0.0), c: V3::new(0.0, 0.0, 5.0), size: (1280, 720) },
        )]);
        let u = classify_unlinked(&obs, &fit, &n, &linked, 1);
        let r: Vec<(&str, &str)> = u.iter().map(|x| (x.camera.as_str(), x.reason.as_str())).collect();
        assert_eq!(
            r,
            [
                ("B", "no tags detected in 9 frame(s)"),
                ("C", "all its tags [2] were held out as checkpoints"),
                ("D", "tags [3] detected but none link to the reference tag 1"),
            ]
        );
    }

    #[test]
    fn no_flat_tag_message() {
        let n: BTreeMap<String, usize> = [("A".to_string(), 5), ("B".to_string(), 7)].into();
        let e = no_flat_tag_error(&obs_of(&[("A", &[3]), ("B", &[])]), &meta(), &n);
        assert!(e.starts_with("no flat tag seen by any camera"), "{e}");
        assert!(e.contains("A: 5 frame(s) scanned; flat tags [], upright tags [3]"), "{e}");
        assert!(e.contains("B: 7 frame(s) scanned; flat tags [], upright tags []"), "{e}");
        assert!(e.contains("no camera saw: [1, 2, 4]"), "{e}");
        assert!(!e.contains("tag36h11"), "{e}");
        let e = no_flat_tag_error(&obs_of(&[("A", &[])]), &meta(), &n);
        assert!(e.contains("no AprilTag (tag36h11) detected in any snapshot: check tags are in view and ≥ 30 px across"), "{e}");
    }
}
