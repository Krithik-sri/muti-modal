//! `calibrate_with_tags`: temporal median → LSD lines → vanishing points (focal, up, deck-axis
//! directions) → AprilTag detection → hold-out choice → chained PnP → joint bundle adjustment →
//! checkpoints → quality gate.
use crate::geom::Cam;
use crate::tags::{self, CamInfo, CamStats, Checkpoint, GateCfg, Obs, TagMeta, TagPose};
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
    pub median: Vec<u8>,
    pub review_reasons: Vec<String>,
    pub checkpoints: Vec<Checkpoint>,
}

impl CameraResult {
    pub fn needs_review(&self) -> bool {
        !self.review_reasons.is_empty()
    }
}

pub struct SiteResult {
    pub cameras: BTreeMap<String, CameraResult>,
    pub tags: BTreeMap<u32, TagPose>,
    pub reference_tag: u32,
    pub holdout: Vec<u32>,
    pub obs: Obs,
    /// cameras that share no tag chain with the reference tag (not calibrated)
    pub unlinked: Vec<String>,
    /// common deck-axis yaw ψ (rad) in the reference-tag frame
    pub deck_yaw: f64,
    pub checkpoints: Vec<Checkpoint>,
}

pub fn calibrate_with_tags(
    frames: &BTreeMap<String, Frames>,
    meta: &BTreeMap<u32, TagMeta>,
    holdout_frac: f64,
    gate: &GateCfg,
) -> Result<SiteResult, String> {
    let mut obs: Obs = BTreeMap::new();
    let mut info = BTreeMap::new();
    let mut per: BTreeMap<String, (VpCamera, Vec<Seg>, Vec<u8>)> = BTreeMap::new();
    for (cid, f) in frames {
        let refs: Vec<&[u8]> = f.frames.iter().map(|v| v.as_slice()).collect();
        if refs.is_empty() {
            return Err(format!("{cid}: no frames"));
        }
        let med = vp::temporal_median(&refs);
        let lines = vp::lsd_lines(&med, f.w, f.h);
        let size = (f.w as u32, f.h as u32);
        let vps = vp::find_vanishing_points(&lines, 4, 3000, 1.5, 0.05, 0);
        let vc = vp::camera_from_vps(&vps, &lines, size, None);
        obs.insert(cid.clone(), tags::detect_tags(&med, f.w, f.h, meta));
        info.insert(cid.clone(), CamInfo::from_vp(&vc, size));
        per.insert(cid.clone(), (vc, lines, med));
    }
    let holdout = tags::choose_holdout(&obs, meta, holdout_frac, 7);
    let obs_fit: Obs = obs
        .iter()
        .map(|(c, o)| (c.clone(), o.iter().filter(|(t, _)| !holdout.contains(t)).map(|(t, v)| (*t, *v)).collect()))
        .collect();
    let (cams0, tags0, r#ref) = tags::init_from_tags(&obs_fit, meta, &info)?;
    let unlinked: Vec<String> = obs.keys().filter(|c| !cams0.contains_key(*c)).cloned().collect();
    let (cams, tag_poses, stats, deck_yaw) = tags::bundle_adjust(&obs_fit, meta, &info, &cams0, &tags0, r#ref, &holdout);
    let rows = tags::checkpoint_report(&obs, meta, &cams, &holdout);
    let flags = tags::tag_quality_gate(&stats, &cams, &rows, gate);
    let mut cameras = BTreeMap::new();
    for (cid, cam) in cams {
        let (vc, lines, med) = per.remove(&cid).unwrap();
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
            },
        );
    }
    Ok(SiteResult { cameras, tags: tag_poses, reference_tag: r#ref, holdout, obs, unlinked, deck_yaw, checkpoints: rows })
}
