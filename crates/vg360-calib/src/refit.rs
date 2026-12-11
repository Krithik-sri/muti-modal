//! Re-fit one moved camera against the permanent AprilTags. The tags stay on the deck, so their poses in
//! the published plan frame (`report.tags` of `twin_cameras.json`) are held fixed and only the camera's
//! pose (and, softly, its focal length) is re-solved from the tags it sees now. No vanishing points, no
//! other camera, no GA refinement: the plan frame, scale and every other record stay exactly as they were.
use crate::calibrate::Frames;
use crate::coverage::{coverage_raster, coverage_summary, round};
use crate::ga::Model;
use crate::geom::{k_matrix, rot_from_rotvec, rotvec_from_rot, Cam, M3, V2, V3};
use crate::lens::{self, LensResult, LensSource};
use crate::lm;
use crate::site::{camera_record, deck_box, tag_meta};
use crate::tags::{
    corner_weight, detect_tags, pnp_tag, quad_area, tag_corners_world, tag_world_axes, Checkpoint, GateCfg, Mount, TagMeta,
    TagPose,
};
use crate::vp;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

/// Appended to the record's `method`.
pub const METHOD_SUFFIX: &str = " | re-fit against the permanent tags";

pub struct RefitOpts {
    pub gate: GateCfg,
    /// σ of the prior on ln(f / f_old)
    pub focal_sigma: f64,
    /// keep the focal length at the record's value (6 parameters)
    pub fix_focal: bool,
    pub min_person_px: f64,
    pub coverage_cell_m: f64,
}

impl Default for RefitOpts {
    fn default() -> Self {
        RefitOpts { gate: GateCfg::default(), focal_sigma: 0.02, fix_focal: false, min_person_px: 48.0, coverage_cell_m: 0.10 }
    }
}

#[derive(Clone, Debug)]
pub struct PoseFit {
    pub cam: Cam,
    /// unweighted corner RMS over the tags used
    pub rms_px: f64,
    pub n_tags: usize,
    pub per_tag_px: BTreeMap<u32, f64>,
}

type Obs1 = BTreeMap<u32, [V2; 4]>;

fn tag_rms_of(cam: &Cam, obs: &Obs1, tags: &BTreeMap<u32, TagPose>, meta: &BTreeMap<u32, TagMeta>) -> (f64, BTreeMap<u32, f64>) {
    let (mut sum, mut n) = (0.0, 0usize);
    let mut per = BTreeMap::new();
    for (t, q) in obs {
        let (Some(p), Some(m)) = (tags.get(t), meta.get(t)) else { continue };
        let e: f64 = tag_corners_world(m, p).iter().zip(q).map(|(w, c)| (cam.project(w).0 - c).norm_squared()).sum();
        per.insert(*t, (e / 4.0).sqrt());
        sum += e;
        n += 4;
    }
    (if n == 0 { f64::NAN } else { (sum / n as f64).sqrt() }, per)
}

/// Solve the camera pose (rotation vector, centre, ln f) against fixed tag poses, soft-L1 on the weighted
/// corner residuals, from `start` (focal prior centred on `f0`).
fn solve_from(
    obs: &Obs1,
    tags: &BTreeMap<u32, TagPose>,
    meta: &BTreeMap<u32, TagMeta>,
    start: &Cam,
    f0: f64,
    o: &RefitOpts,
) -> Cam {
    let used: Vec<u32> = obs.keys().copied().filter(|t| tags.contains_key(t) && meta.contains_key(t)).collect();
    let world: BTreeMap<u32, [V3; 4]> = used.iter().map(|t| (*t, tag_corners_world(&meta[t], &tags[t]))).collect();
    let weights: BTreeMap<u32, f64> = used.iter().map(|t| (*t, corner_weight(&obs[t]))).collect();
    let size = start.size;
    let free_f = !o.fix_focal;
    let unpack = |x: &[f64]| Cam {
        r: rot_from_rotvec(&V3::new(x[0], x[1], x[2])),
        c: V3::new(x[3], x[4], x[5]),
        f: if free_f { x[6].exp() } else { f0 },
        size,
    };
    let resid = |x: &[f64]| -> Vec<f64> {
        let cam = unpack(x);
        let mut r = Vec::with_capacity(8 * used.len() + 1);
        for t in &used {
            let w = weights[t];
            for (p, q) in world[t].iter().zip(&obs[t]) {
                let uv = cam.project(p).0;
                r.push(w * (uv[0] - q[0]));
                r.push(w * (uv[1] - q[1]));
            }
        }
        if free_f {
            r.push((cam.f / f0).ln() / o.focal_sigma);
        }
        r
    };
    let mut x0 = Vec::from(rotvec_from_rot(&start.r).as_slice());
    x0.extend_from_slice(start.c.as_slice());
    if free_f {
        x0.push(start.f.ln());
    }
    let res = lm::minimize(&resid, &x0, 8 * used.len(), &lm::Opts { max_iter: 100, ..Default::default() });
    unpack(&res.x)
}

/// Re-solve one camera against the known tag poses (only tags in both `obs` and `tags`). Warm start from
/// `cam0`; if that does not land (RMS > 20 px), also start from a single-tag PnP on the largest known tag
/// and keep the better.
pub fn fit_pose(
    obs: &Obs1,
    tags: &BTreeMap<u32, TagPose>,
    meta: &BTreeMap<u32, TagMeta>,
    cam0: &Cam,
    o: &RefitOpts,
) -> Option<PoseFit> {
    let common: Obs1 = obs.iter().filter(|(t, _)| tags.contains_key(t) && meta.contains_key(t)).map(|(t, q)| (*t, *q)).collect();
    if common.is_empty() {
        return None;
    }
    let f0 = cam0.f;
    let eval = |cam: Cam| {
        let (rms, per) = tag_rms_of(&cam, &common, tags, meta);
        (cam, rms, per)
    };
    let mut best = eval(solve_from(&common, tags, meta, cam0, f0, o));
    if best.1.is_nan() || best.1 > 20.0 {
        let t = *common.keys().max_by(|a, b| quad_area(&common[a]).total_cmp(&quad_area(&common[b])))?;
        let up_c = cam0.r.column(2).into_owned();
        let k = k_matrix(f0, cam0.size.0 as f64, cam0.size.1 as f64);
        if let Some((rct, tct)) = pnp_tag(&common[&t], meta[&t].size, &k, Some(&up_c), meta[&t].mount) {
            let rwt = tag_world_axes(meta[&t].mount, tags[&t].yaw);
            let r = rct * rwt.transpose();
            let c = tags[&t].c - r.transpose() * tct;
            let alt = eval(solve_from(&common, tags, meta, &Cam { f: f0, r, c, size: cam0.size }, f0, o));
            if alt.1.is_finite() && !(best.1.is_finite() && best.1 <= alt.1) {
                best = alt;
            }
        }
    }
    let (cam, rms_px, per_tag_px) = best;
    if !rms_px.is_finite() || !cam.f.is_finite() || cam.r.iter().any(|v| !v.is_finite()) || cam.c.iter().any(|v| !v.is_finite()) {
        return None;
    }
    Some(PoseFit { cam, rms_px, n_tags: common.len(), per_tag_px })
}

/// Distance (xy, m) between where `old` and `new` put the deck point seen at the same pixel, p90 over a
/// pixel grid of old's image (points beyond `range_max` of the camera ignored). 0.0 when nothing samples.
pub fn deck_shift_p90(old: &Cam, new: &Cam, range_max: f64) -> f64 {
    let (nx, ny) = (24usize, 14usize);
    let mut d = vec![];
    for j in 0..ny {
        for i in 0..nx {
            let u = V2::new((i as f64 + 0.5) / nx as f64 * old.size.0 as f64, (j as f64 + 0.5) / ny as f64 * old.size.1 as f64);
            let (Some(po), Some(pn)) = (old.ground(&u), new.ground(&u)) else { continue };
            if (po.xy() - old.c.xy()).norm() > range_max {
                continue;
            }
            d.push((po.xy() - pn.xy()).norm());
        }
    }
    if d.is_empty() {
        0.0
    } else {
        crate::geom::percentile(&mut d, 90.0)
    }
}

/// How far a re-fit moved the camera.
#[derive(Clone, Debug, Serialize)]
pub struct Delta {
    pub position_m: f64,
    pub rotation_deg: f64,
    pub focal_pct: f64,
    pub deck_shift_p90_m: f64,
}

impl Delta {
    pub fn between(old: &Cam, new: &Cam, range_max: f64) -> Delta {
        let tr = (new.r * old.r.transpose()).trace();
        Delta {
            position_m: (new.c - old.c).norm(),
            rotation_deg: ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees(),
            focal_pct: 100.0 * (new.f / old.f - 1.0),
            deck_shift_p90_m: deck_shift_p90(old, new, range_max),
        }
    }
    fn json(&self) -> Value {
        json!({"position_m": round(self.position_m, 3), "rotation_deg": round(self.rotation_deg, 3),
               "focal_pct": round(self.focal_pct, 3), "deck_shift_p90_m": round(self.deck_shift_p90_m, 3)})
    }
}

/// `report.tags` (`[{id, c: [x, y, z], yaw_deg, ..}]`, plan frame) → tag poses.
pub fn tags_from_report(report_tags: &Value) -> Result<BTreeMap<u32, TagPose>, String> {
    let list = report_tags.as_array().ok_or("report.tags: expected a list of {id, c, yaw_deg}")?;
    list.iter()
        .map(|t| {
            let id = t["id"].as_u64().ok_or("report.tags: id")? as u32;
            let c = |i: usize| t["c"][i].as_f64().filter(|v| v.is_finite()).ok_or(format!("report.tags {id}: c[{i}]"));
            let yaw = t["yaw_deg"].as_f64().filter(|v| v.is_finite()).ok_or(format!("report.tags {id}: yaw_deg"))?;
            Ok((id, TagPose { c: V3::new(c(0)?, c(1)?, c(2)?), yaw: yaw.to_radians() }))
        })
        .collect()
}

/// The record's camera (`f_px`, `R_world_to_camera`, `position_m`, `image_size`).
pub fn cam_from_record(record: &Value) -> Result<Cam, String> {
    let c = &record["calibration"];
    let num =
        |v: &Value, what: &str| v.as_f64().filter(|x| x.is_finite()).ok_or(format!("{what}: expected a finite number, got {v}"));
    let f = num(&c["intrinsics"]["f_px"], "intrinsics.f_px")?;
    if f <= 0.0 {
        return Err(format!("intrinsics.f_px: {f} must be more than 0"));
    }
    let rows = c["extrinsics"]["R_world_to_camera"]
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or("extrinsics.R_world_to_camera: expected 3 rows")?;
    let mut r = M3::zeros();
    for (i, row) in rows.iter().enumerate() {
        let row =
            row.as_array().filter(|a| a.len() == 3).ok_or(format!("extrinsics.R_world_to_camera row {i}: expected 3 numbers"))?;
        for (j, x) in row.iter().enumerate() {
            r[(i, j)] = num(x, &format!("extrinsics.R_world_to_camera[{i}][{j}]"))?;
        }
    }
    let dev = (r.transpose() * r - M3::identity()).abs().max();
    if dev >= 1e-3 || (r.determinant() - 1.0).abs() >= 1e-3 {
        return Err("extrinsics.R_world_to_camera is not a rotation".into());
    }
    let p = &c["extrinsics"]["position_m"];
    let pos = |i: usize| num(&p[i], &format!("extrinsics.position_m[{i}]"));
    let side = |i: usize| {
        c["image_size"][i]
            .as_u64()
            .filter(|&s| s > 0 && s <= u32::MAX as u64)
            .map(|s| s as u32)
            .ok_or(format!("image_size[{i}]: expected a positive integer"))
    };
    Ok(Cam { f, r, c: V3::new(pos(0)?, pos(1)?, pos(2)?), size: (side(0)?, side(1)?) })
}

/// The record's lens: "none"/absent → none; `{model: "radial", k1, k2, source}` → the lens with the
/// half-diagonal coefficients at the record's focal.
pub fn lens_from_record(record: &Value) -> Result<LensResult, String> {
    let d = &record["calibration"]["intrinsics"]["distortion"];
    match d {
        Value::Null => Ok(LensResult::none()),
        Value::String(s) if s == "none" => Ok(LensResult::none()),
        Value::Object(_) => {
            if d["model"].as_str() != Some("radial") {
                return Err(format!("intrinsics.distortion.model: {} (only \"radial\")", d["model"]));
            }
            let num =
                |k: &str| d[k].as_f64().filter(|v| v.is_finite()).ok_or(format!("intrinsics.distortion.{k}: expected a number"));
            let (k1, k2) = (num("k1")?, num("k2")?);
            let cam = cam_from_record(record)?;
            let source = if d["source"].as_str() == Some("plumb-line") { LensSource::PlumbLine } else { LensSource::File };
            let (kd1, kd2) = lens::cv_to_kd(k1, k2, cam.f, cam.size.0 as usize, cam.size.1 as usize);
            Ok(LensResult { k1, k2, source, kd1, kd2, plumb: None })
        }
        other => Err(format!("intrinsics.distortion: {other}")),
    }
}

/// How far the known tags sit from where the calibration says they should be in a live frame.
#[derive(Clone, Debug, Serialize)]
pub struct Drift {
    pub n_tags: usize,
    pub median_px: f64,
    pub max_px: f64,
}

/// Detect the known tags in `gray` and compare their corners with the calibration's projection of the
/// tags. `None` when fewer than 2 known tags are seen.
pub fn tag_drift(
    cam: &Cam,
    lens: &LensResult,
    tags: &BTreeMap<u32, TagPose>,
    meta: &BTreeMap<u32, TagMeta>,
    gray: &[u8],
    w: usize,
    h: usize,
) -> Option<Drift> {
    let und;
    let g: &[u8] = if lens.used() {
        und = lens::undistort_gray(gray, w, h, lens.kd1, lens.kd2);
        &und
    } else {
        gray
    };
    let det = detect_tags(g, w, h, meta);
    let mut e = vec![];
    let mut n = 0;
    for (t, q) in &det {
        let Some(p) = tags.get(t) else { continue };
        n += 1;
        for (wc, c) in tag_corners_world(&meta[t], p).iter().zip(q) {
            e.push((cam.project(wc).0 - c).norm());
        }
    }
    if n < 2 {
        return None;
    }
    let max_px = e.iter().cloned().fold(0.0, f64::max);
    Some(Drift { n_tags: n, median_px: crate::geom::percentile(&mut e, 50.0), max_px })
}

pub struct RefitCam {
    pub cam: Cam,
    pub fit: PoseFit,
    pub checkpoints: Vec<Checkpoint>,
    pub reasons: Vec<String>,
    pub delta: Delta,
    /// undistorted median (overlay background)
    pub median: Vec<u8>,
    /// raw median: the tamper-monitor reference
    pub median_raw: Vec<u8>,
    pub lens: LensResult,
    pub lines: Vec<[f64; 4]>,
    /// vanishing points of the new lines (the record's guard reference)
    pub vps: Vec<V3>,
    pub tags_seen: Vec<u32>,
    pub tags_used: Vec<u32>,
    /// "reference": old camera moved by the motion measured between the reference and the new frames;
    /// "tags": the absolute tag fit
    pub motion_from: &'static str,
}

struct Solved {
    fit: PoseFit,
    checkpoints: Vec<Checkpoint>,
    reasons: Vec<String>,
    used: Vec<u32>,
}

/// The solver half of [`refit_camera`]: detections in, pose + leave-one-out checkpoints + review reasons out.
fn solve_known(
    cid: &str,
    detected: &Obs1,
    tags: &BTreeMap<u32, TagPose>,
    meta: &BTreeMap<u32, TagMeta>,
    cam0: &Cam,
    o: &RefitOpts,
) -> Result<Solved, String> {
    let known: Obs1 =
        detected.iter().filter(|(t, _)| tags.contains_key(t) && meta.contains_key(t)).map(|(t, q)| (*t, *q)).collect();
    if known.len() < 2 {
        return Err(format!(
            "re-fit: only {} known tag(s) visible {:?} ({} detected)",
            known.len(),
            known.keys().collect::<Vec<_>>(),
            detected.len()
        ));
    }
    let fit = fit_pose(&known, tags, meta, cam0, o).ok_or("re-fit: the pose did not converge")?;
    let mut checkpoints = vec![];
    if known.len() >= 3 {
        for (&t, cor) in &known {
            if meta[&t].mount != Mount::Flat {
                continue;
            }
            let rest: Obs1 = known.iter().filter(|(k, _)| **k != t).map(|(k, q)| (*k, *q)).collect();
            let Some(loo) = fit_pose(&rest, tags, meta, &fit.cam, o) else { continue };
            let p: Option<Vec<V3>> = cor.iter().map(|q| loo.cam.ground(q)).collect();
            let Some(p) = p else { continue };
            let edges: f64 = (0..4).map(|i| (p[i] - p[(i + 1) % 4]).norm()).sum::<f64>() / 4.0;
            let centre = p.iter().sum::<V3>() / 4.0;
            checkpoints.push(Checkpoint {
                tag: t,
                camera: cid.to_string(),
                edge_err_pct: 100.0 * (edges / meta[&t].size - 1.0),
                cross_camera_m: Some((centre.xy() - tags[&t].c.xy()).norm()),
            });
        }
    }
    let mut reasons = vec![];
    if fit.n_tags < 2 {
        reasons.push(format!("only {} tag(s) in the fit", fit.n_tags));
    }
    if fit.rms_px.is_nan() || fit.rms_px > o.gate.rms_px {
        reasons.push(format!("tag corner RMS {:.2} px", fit.rms_px));
    }
    for r in &checkpoints {
        if r.edge_err_pct.abs() > o.gate.edge_pct {
            reasons.push(format!("checkpoint tag {} edge {:+.1} %", r.tag, r.edge_err_pct));
        }
        let m = r.cross_camera_m.unwrap_or(0.0);
        if m > o.gate.cross_m {
            reasons.push(format!("checkpoint tag {} off by {:.0} cm", r.tag, m * 100.0));
        }
    }
    Ok(Solved { used: known.keys().copied().collect(), fit, checkpoints, reasons })
}

/// Undistort a raw median with the record's lens and detect the known tags (those the straightened
/// median loses come from the raw median, moved through the lens).
fn detect_known(raw: &[u8], lens0: &LensResult, w: usize, h: usize, meta: &BTreeMap<u32, TagMeta>) -> (Vec<u8>, Obs1) {
    let median = if lens0.used() { lens::undistort_gray(raw, w, h, lens0.kd1, lens0.kd2) } else { raw.to_vec() };
    let mut det = detect_tags(&median, w, h, meta);
    if lens0.used() {
        for (id, q) in detect_tags(raw, w, h, meta) {
            if det.contains_key(&id) {
                continue;
            }
            let m: Option<Vec<V2>> = q
                .iter()
                .map(|p| lens::undistort_pixel(p[0], p[1], w, h, lens0.kd1, lens0.kd2).map(|(x, y)| V2::new(x, y)))
                .collect();
            if let Some(m) = m {
                det.insert(id, [m[0], m[1], m[2], m[3]]);
            }
        }
    }
    (median, det)
}

/// The published camera: the old record camera moved by the motion between the tag fits of the reference
/// (`fit_ref`) and the new frames (`fit_new`), camera side: R = R_old R_refᵀ R_new, C = C_new + (C_old − C_ref),
/// f = f_old f_new / f_ref. Without a reference fit, the absolute tag fit.
fn combine_motion(old: &Cam, fit_ref: Option<&Cam>, fit_new: &Cam) -> (Cam, &'static str) {
    match fit_ref {
        Some(r) => (
            Cam {
                f: old.f * fit_new.f / r.f,
                r: old.r * r.r.transpose() * fit_new.r,
                c: fit_new.c + (old.c - r.c),
                size: old.size,
            },
            "reference",
        ),
        None => (fit_new.clone(), "tags"),
    }
}

/// Re-fit the camera of `record` from fresh frames, tags held fixed at `tags`.
pub fn refit_camera(
    record: &Value,
    tags: &BTreeMap<u32, TagPose>,
    meta: &BTreeMap<u32, TagMeta>,
    frames: &Frames,
    reference: Option<&[u8]>,
    o: &RefitOpts,
) -> Result<RefitCam, String> {
    let cid = record["id"].as_str().unwrap_or("");
    let old = cam_from_record(record)?;
    if (frames.w as u32, frames.h as u32) != old.size {
        return Err(format!(
            "re-fit: the frames are {}x{} but the calibration is for {}x{}",
            frames.w, frames.h, old.size.0, old.size.1
        ));
    }
    let lens0 = lens_from_record(record)?;
    let (w, h) = (frames.w, frames.h);
    let refs: Vec<&[u8]> = frames.frames.iter().map(|v| v.as_slice()).collect();
    if refs.is_empty() {
        return Err(format!("{cid}: no frames"));
    }
    let median_raw = vp::temporal_median(&refs);
    let (median, det) = detect_known(&median_raw, &lens0, w, h, meta);
    // the old calibration's reference median, measured the same way: the camera's published pose may carry a
    // correction the tags alone do not give (GA refinement), so only the motion between the two is applied
    let fit_ref = reference.filter(|r| r.len() == w * h).and_then(|r| {
        let (_, det_ref) = detect_known(r, &lens0, w, h, meta);
        let known: Obs1 = det_ref.into_iter().filter(|(t, _)| tags.contains_key(t) && meta.contains_key(t)).collect();
        if known.len() < 2 {
            return None;
        }
        fit_pose(&known, tags, meta, &old, o)
    });
    let cam0 = fit_ref.as_ref().map(|f| f.cam.clone()).unwrap_or_else(|| old.clone());
    let mut s = solve_known(cid, &det, tags, meta, &cam0, o)?;
    let (cam, motion_from) = combine_motion(&old, fit_ref.as_ref().map(|f| &f.cam), &s.fit.cam);
    if motion_from == "tags" && record["calibration"]["quality"]["ga_refined"].as_bool() == Some(true) {
        s.reasons.push("re-fit: reference image has too few known tags; pose from the tags alone".to_string());
    }
    let range = record["coverage"]["max_detection_range_m"].as_f64().unwrap_or(60.0);
    let delta = Delta::between(&old, &cam, range);
    let lines = vp::lsd_lines(&median, w, h);
    let vps = vp::find_vanishing_points(&lines, 4, 3000, 1.5, 0.05, 0);
    let vc = vp::camera_from_vps(&vps, &lines, old.size, None);
    let lens = lens0.at_focal(cam.f, w, h);
    Ok(RefitCam {
        cam,
        checkpoints: s.checkpoints,
        reasons: s.reasons,
        delta,
        median,
        median_raw,
        lens,
        lines,
        vps: vc.vps,
        tags_seen: det.keys().copied().collect(),
        tags_used: s.used,
        fit: s.fit,
        motion_from,
    })
}

pub struct RefitSite {
    /// the full new `twin_cameras.json`
    pub twin: Value,
    pub report: Value,
    pub camera_id: String,
    pub cam: RefitCam,
    pub model: Model,
}

fn sha256_hex(b: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

/// Re-fit `camera_id` of the calibration `twin` (`twin_cameras.json`) from `frames`. Only that camera's
/// record changes (the server re-proposes any camera whose record changed); the deck coverage is recomputed.
pub fn refit_site(
    twin: &Value,
    ga: &Value,
    camera_id: &str,
    frames: &Frames,
    reference: Option<&[u8]>,
    o: &RefitOpts,
) -> Result<RefitSite, String> {
    let old_rec = &twin["cameras"][camera_id];
    if old_rec.is_null() {
        return Err(format!("re-fit: camera {camera_id} has no calibration to re-fit"));
    }
    let tags = tags_from_report(&twin["report"]["tags"])?;
    let meta = tag_meta(ga)?;
    let rc = refit_camera(old_rec, &tags, &meta, frames, reference, o)?;
    let mut cams: BTreeMap<String, Cam> = BTreeMap::new();
    for (id, rec) in twin["cameras"].as_object().into_iter().flatten() {
        if id != camera_id {
            cams.insert(id.clone(), cam_from_record(rec).map_err(|e| format!("calibration {id}: {e}"))?);
        }
    }
    cams.insert(camera_id.to_string(), rc.cam.clone());
    let model = match twin["report"]["ga"]["scale_m_per_du"].as_f64() {
        Some(scale) => Model::from_ga(ga, scale)?,
        None => Model::from_ga(
            &json!({"schema": "vg360.ga-deck/v1", "site": ga["site"], "deck": ga["deck"],
                    "outline": deck_box(&cams)?, "lines": [], "footprints": [], "camera_mounts": []}),
            1.0,
        )?,
    };
    let cov = coverage_raster(&model, &cams, o.coverage_cell_m, o.min_person_px);
    let sum = coverage_summary(&cov);
    let mut site = sum.json.clone();
    site["object_type"] = json!("DeckCoverage");
    site["site"] = json!(model.site);
    site["deck"] = json!(model.deck);
    site["cameras"] = json!(cams.keys().collect::<Vec<_>>());
    for k in ["zones", "plan_frame"] {
        if !twin["site"][k].is_null() {
            site[k] = twin["site"][k].clone();
        }
    }
    let oq = &old_rec["calibration"]["quality"];
    let mut q = json!({"tags_in_fit": rc.fit.n_tags, "tag_corner_rms_px": round(rc.fit.rms_px, 3), "ga_refined": false,
                       "rms_px": Value::Null, "match_ratio": Value::Null});
    for k in ["vp_focal_px", "vp_pitch_deg", "vp_roll_deg", "has_vertical_vp", "scale_source", "ga_scale_m_per_du"] {
        q[k] = oq[k].clone();
    }
    q["checkpoints"] = serde_json::to_value(&rc.checkpoints).unwrap();
    q["review_reasons"] = json!(rc.reasons);
    let old_method = old_rec["calibration"]["method"].as_str().unwrap_or("");
    let method =
        if old_method.ends_with(METHOD_SUFFIX) { old_method.to_string() } else { format!("{old_method}{METHOD_SUFFIX}") };
    let mut record = camera_record(
        camera_id,
        &model,
        &rc.cam,
        &rc.lens,
        if rc.reasons.is_empty() { "PROPOSED" } else { "NEEDS_REVIEW" },
        &method,
        q,
        sum.per_camera.get(camera_id).cloned().unwrap_or(Value::Null),
        &rc.lines,
        &rc.vps,
    );
    record["calibration"]["refit"] = json!({
        "from_record_sha256": sha256_hex(serde_json::to_string(old_rec).unwrap_or_default().as_bytes()),
        "motion_from": rc.motion_from, "tags_seen": rc.tags_seen, "tags_used": rc.tags_used, "delta": rc.delta.json(),
    });
    let mut report = twin["report"].clone();
    if !report.is_object() {
        report = json!({});
    }
    report["lens"][camera_id] = rc.lens.report_json();
    report["refit"] = json!({"camera": camera_id, "delta": rc.delta.json(), "rms_px": round(rc.fit.rms_px, 3),
                             "tags_used": rc.tags_used, "checkpoints": serde_json::to_value(&rc.checkpoints).unwrap()});
    let mut new_twin = twin.clone();
    new_twin["site"] = site;
    new_twin["cameras"][camera_id] = record;
    new_twin["report"] = report.clone();
    Ok(RefitSite { twin: new_twin, report, camera_id: camera_id.to_string(), cam: rc, model })
}

/// Write `twin_cameras.json`, `report.json`, `reference_<id>.png`, `overlay_<id>.png`, `deck_coverage.svg`;
/// returns the summary lines.
pub fn write_refit_outputs(r: &RefitSite, out: &Path) -> Result<Vec<String>, String> {
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    std::fs::write(out.join("twin_cameras.json"), serde_json::to_string_pretty(&r.twin).unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(out.join("report.json"), serde_json::to_string_pretty(&r.report).unwrap()).map_err(|e| e.to_string())?;
    let id = &r.camera_id;
    let c = &r.cam;
    image::GrayImage::from_raw(c.cam.size.0, c.cam.size.1, c.median_raw.clone())
        .ok_or("median size")?
        .save(out.join(format!("reference_{id}.png")))
        .map_err(|e| e.to_string())?;
    crate::overlay::camera_overlay(&c.median, &c.cam, &c.lines, &r.model)
        .save(out.join(format!("overlay_{id}.png")))
        .map_err(|e| e.to_string())?;
    let title = format!("{} {}", r.model.site, r.model.deck);
    std::fs::write(out.join("deck_coverage.svg"), crate::overlay::plan_svg(&r.model, &r.twin, &title))
        .map_err(|e| e.to_string())?;
    let d = &c.delta;
    Ok(vec![format!(
        "[{id}] re-fit: moved {:.1} cm, {:.2}°, focal {:+.1} %, deck p90 {:.1} cm · {} tags, RMS {:.2} px{}",
        d.position_m * 100.0,
        d.rotation_deg,
        d.focal_pct,
        d.deck_shift_p90_m * 100.0,
        c.fit.n_tags,
        c.fit.rms_px,
        if c.reasons.is_empty() { String::new() } else { format!(" · review: {}", c.reasons.join("; ")) }
    )])
}

/// `refit --dir CURRENT --camera ID --frames DIR --ga ga.json --out OUT [--fix-focal]`
pub fn cli(args: &[String]) -> Result<(), String> {
    let usage = "refit --dir CURRENT --camera ID --frames DIR --ga ga.json --out OUT [--fix-focal]";
    let arg = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let read = |p: &Path| -> Result<Value, String> {
        let s = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
        serde_json::from_str(&s).map_err(|e| format!("{}: {e}", p.display()))
    };
    let dir = arg("--dir").ok_or(usage)?;
    let twin = read(&Path::new(&dir).join("twin_cameras.json"))?;
    let ga = read(Path::new(&arg("--ga").ok_or(usage)?))?;
    let camera = arg("--camera").ok_or(usage)?;
    let fdir = arg("--frames").ok_or(usage)?;
    let frames = crate::site::load_camera_folder(Path::new(&fdir))?.ok_or(format!("{fdir}: no snapshots"))?;
    let out = std::path::PathBuf::from(arg("--out").ok_or(usage)?);
    let o = RefitOpts { fix_focal: args.iter().any(|a| a == "--fix-focal"), ..Default::default() };
    let ref_path = Path::new(&dir).join(format!("reference_{camera}.png"));
    let reference = match image::open(&ref_path) {
        Ok(img) => Some(img.to_luma8().into_raw()),
        Err(e) => {
            eprintln!("warning: {}: {e}; pose from the tags alone", ref_path.display());
            None
        }
    };
    let r = refit_site(&twin, &ga, &camera, &frames, reference.as_deref(), &o)?;
    for l in write_refit_outputs(&r, &out)? {
        println!("{l}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{r_from_ypr, Rng};

    fn meta6() -> BTreeMap<u32, TagMeta> {
        (1..=7).map(|t| (t, TagMeta { size: 0.6, mount: if t == 7 { Mount::Upright } else { Mount::Flat } })).collect()
    }
    fn tags7() -> BTreeMap<u32, TagPose> {
        let p = [(-4.0, -2.0), (4.0, -1.0), (-2.0, 3.0), (5.0, 5.0), (0.0, 1.0), (-5.0, 8.0)];
        let mut t: BTreeMap<u32, TagPose> = p
            .iter()
            .enumerate()
            .map(|(i, (x, y))| (i as u32 + 1, TagPose { c: V3::new(*x, *y, 0.0), yaw: 0.3 * i as f64 }))
            .collect();
        t.insert(7, TagPose { c: V3::new(1.0, 6.0, 1.0), yaw: -std::f64::consts::FRAC_PI_2 });
        t
    }
    fn cam_a() -> Cam {
        Cam { f: 1000.0, r: r_from_ypr(std::f64::consts::FRAC_PI_2, 0.61, 0.0), c: V3::new(0.0, -17.0, 12.0), size: (1280, 720) }
    }
    fn moved(c: &Cam, shift: V3, deg: f64, fpct: f64) -> Cam {
        let axis = V3::new(0.3, 1.0, 0.2).normalize();
        Cam { f: c.f * (1.0 + fpct / 100.0), r: rot_from_rotvec(&(axis * deg.to_radians())) * c.r, c: c.c + shift, size: c.size }
    }
    fn observe(cam: &Cam, noise: f64, seed: u64) -> Obs1 {
        let (tags, meta) = (tags7(), meta6());
        let mut rng = Rng::new(seed);
        tags.iter()
            .map(|(t, p)| {
                let q = tag_corners_world(&meta[t], p).map(|w| {
                    let uv = cam.project(&w).0;
                    assert!(uv[0] > 0.0 && uv[0] < 1280.0 && uv[1] > 0.0 && uv[1] < 720.0, "tag {t} out of frame {uv:?}");
                    uv + V2::new((rng.uniform() * 2.0 - 1.0) * noise, (rng.uniform() * 2.0 - 1.0) * noise)
                });
                (*t, q)
            })
            .collect()
    }
    fn rot_deg(a: &Cam, b: &Cam) -> f64 {
        Delta::between(a, b, 100.0).rotation_deg
    }

    const MOVES: [(f64, f64, f64, f64, f64); 5] = [
        // (dx, dy, dz) m, rotation deg, focal %
        (0.02, 0.0, 0.0, 0.2, 0.0),
        (0.2, -0.2, 0.1, 2.0, 0.0),
        (0.7, 0.5, -0.5, 5.0, 0.0),
        (0.05, 0.05, 0.0, 0.5, 3.0),
        (0.05, 0.05, 0.0, 0.5, -3.0),
    ];

    /// Exact observations: the moved pose is recovered to the millimetre (spec: < 1 cm, < 0.05 deg).
    /// With noise the camera centre along the optical axis trades off against focal / rotation (about 2 cm
    /// at 20 m for 0.3 px noise on 28 corners; up to 8 cm with the focal free), so the noisy bounds are
    /// the geometry's, not the solver's.
    #[test]
    fn recovers_moved_poses() {
        let (tags, meta) = (tags7(), meta6());
        let a = cam_a();
        for (noise, max_dp, max_dr) in [(0.0, 0.01, 0.05), (0.3, 0.10, 0.1)] {
            for (i, &(dx, dy, dz, deg, fp)) in MOVES.iter().enumerate() {
                let truth = moved(&a, V3::new(dx, dy, dz), deg, fp);
                let obs = observe(&truth, noise, 11 + i as u64);
                // the focal prior (sigma 2 %) would pull a +-3 % focal change: widen it for those cases
                let o = RefitOpts { focal_sigma: if fp != 0.0 { 0.5 } else { 0.02 }, ..Default::default() };
                let fit = fit_pose(&obs, &tags, &meta, &a, &o).expect("fit");
                let (dp, dr) = ((fit.cam.c - truth.c).norm(), rot_deg(&fit.cam, &truth));
                assert!(dp < max_dp && dr < max_dr, "noise {noise} case {i}: position {dp:.4} m, rotation {dr:.4} deg");
                assert!(
                    (fit.cam.f / truth.f - 1.0).abs() < if noise == 0.0 { 1e-3 } else { 0.01 },
                    "f {} vs {}",
                    fit.cam.f,
                    truth.f
                );
                assert_eq!(fit.n_tags, 7);
                assert!(fit.rms_px < if noise == 0.0 { 0.01 } else { 0.5 }, "{}", fit.rms_px);
            }
        }
    }

    #[test]
    fn a_fixed_focal_keeps_f_and_pins_the_pose() {
        let (tags, meta) = (tags7(), meta6());
        let a = cam_a();
        for (i, &(dx, dy, dz, deg, _)) in MOVES.iter().take(3).enumerate() {
            let truth = moved(&a, V3::new(dx, dy, dz), deg, 0.0);
            let obs = observe(&truth, 0.3, 21 + i as u64);
            let o = RefitOpts { fix_focal: true, ..Default::default() };
            let fit = fit_pose(&obs, &tags, &meta, &a, &o).expect("fit");
            let (dp, dr) = ((fit.cam.c - truth.c).norm(), rot_deg(&fit.cam, &truth));
            assert!(dp < 0.03 && dr < 0.1 && fit.cam.f == a.f, "case {i}: position {dp:.4} m, rotation {dr:.4} deg");
        }
    }

    #[test]
    fn relative_motion_keeps_the_published_bias() {
        let (tags, meta) = (tags7(), meta6());
        let o = RefitOpts { focal_sigma: 0.5, ..Default::default() };
        let true_ref = cam_a();
        // the published camera sits off the tag optimum by 3 cm and 0.15 degrees (GA refinement)
        let old = Cam {
            r: rot_from_rotvec(&V3::new(0.0, 0.0, 0.15f64.to_radians())) * true_ref.r,
            c: true_ref.c + V3::new(0.03, 0.0, 0.0),
            ..true_ref.clone()
        };
        let fit = |c: &Cam| fit_pose(&observe(c, 0.0, 1), &tags, &meta, &old, &o).unwrap().cam;
        let fr = fit(&true_ref);
        // unmoved
        let (p, how) = combine_motion(&old, Some(&fr), &fit(&true_ref));
        let d = Delta::between(&old, &p, 60.0);
        assert!(how == "reference" && d.position_m < 0.002 && d.rotation_deg < 0.005 && d.focal_pct.abs() < 0.01, "{d:?}");
        // moved
        let true_new = moved(&true_ref, V3::new(0.3, -0.2, 0.1), 2.0, 0.0);
        let (p, _) = combine_motion(&old, Some(&fr), &fit(&true_new));
        let truth = Delta::between(&true_ref, &true_new, 60.0);
        let d = Delta::between(&old, &p, 60.0);
        assert!(
            (d.position_m - truth.position_m).abs() < 0.01 && (d.rotation_deg - truth.rotation_deg).abs() < 0.02,
            "{d:?} vs {truth:?}"
        );
        // the bias survives: the published pose is not the tag optimum
        assert!((p.c - true_new.c).norm() > 0.02);
    }

    #[test]
    fn without_a_reference_fit_the_tag_fit_is_published() {
        let old = cam_a();
        let new = moved(&old, V3::new(0.1, 0.0, 0.0), 1.0, 0.0);
        let (p, how) = combine_motion(&old, None, &new);
        assert!(how == "tags" && (p.c - new.c).norm() == 0.0 && (p.r - new.r).abs().max() == 0.0 && p.f == new.f);
    }

    #[test]
    fn delta_matches_the_construction() {
        let a = cam_a();
        let d0 = Delta::between(&a, &a, 60.0);
        assert!(d0.position_m == 0.0 && d0.rotation_deg < 1e-6 && d0.focal_pct == 0.0 && d0.deck_shift_p90_m == 0.0);
        let b = moved(&a, V3::new(0.3, 0.4, 0.0), 2.0, 2.0);
        let d = Delta::between(&a, &b, 60.0);
        assert!((d.position_m - 0.5).abs() < 1e-9);
        assert!((d.rotation_deg - 2.0).abs() < 1e-6, "{}", d.rotation_deg);
        assert!((d.focal_pct - 2.0).abs() < 1e-9);
        let small = deck_shift_p90(&a, &moved(&a, V3::zeros(), 0.2, 0.0), 60.0);
        let big = deck_shift_p90(&a, &moved(&a, V3::zeros(), 2.0, 0.0), 60.0);
        assert!(small > 0.0 && big > 3.0 * small && d.deck_shift_p90_m > 0.1, "{small} {big} {}", d.deck_shift_p90_m);
    }

    #[test]
    fn a_wrong_warm_start_falls_back_to_pnp() {
        let (tags, meta) = (tags7(), meta6());
        let a = cam_a();
        let truth = moved(&a, V3::new(0.1, 0.0, 0.0), 1.0, 0.0);
        let obs = observe(&truth, 0.3, 5);
        // the record's camera is yawed 30 degrees from where the camera now is
        let bad = Cam { r: r_from_ypr(std::f64::consts::FRAC_PI_2 + std::f64::consts::FRAC_PI_6, 0.61, 0.0), ..a.clone() };
        let fit = fit_pose(&obs, &tags, &meta, &bad, &RefitOpts::default()).expect("fit");
        assert!((fit.cam.c - truth.c).norm() < 0.05 && rot_deg(&fit.cam, &truth) < 0.2, "{:?}", fit.cam);
    }

    #[test]
    fn one_known_tag_is_an_error() {
        let (tags, meta) = (tags7(), meta6());
        let a = cam_a();
        let mut obs = observe(&a, 0.0, 1);
        obs.retain(|t, _| *t == 2);
        let e = solve_known("CAM", &obs, &tags, &meta, &a, &RefitOpts::default()).err().unwrap();
        assert!(e.contains("only 1 known tag"), "{e}");
    }

    #[test]
    fn checkpoints_flag_a_bad_tag_and_pass_clean_data() {
        let (tags, meta) = (tags7(), meta6());
        let a = cam_a();
        let truth = moved(&a, V3::new(0.1, 0.0, 0.0), 1.0, 0.0);
        let obs = observe(&truth, 0.1, 3);
        let ok = solve_known("CAM", &obs, &tags, &meta, &a, &RefitOpts::default()).unwrap();
        assert!(ok.reasons.is_empty(), "{:?} {:?}", ok.reasons, ok.checkpoints);
        assert_eq!(ok.checkpoints.len(), 6);
        let mut bad = obs.clone();
        for q in bad.get_mut(&3).unwrap().iter_mut() {
            *q += V2::new(15.0, 0.0);
        }
        let s = solve_known("CAM", &bad, &tags, &meta, &a, &RefitOpts::default()).unwrap();
        assert!(s.reasons.iter().any(|r| r.contains("tag")), "{:?}", s.reasons);
    }

    #[test]
    fn record_helpers_round_trip() {
        let a = Cam { f: 1234.5, ..cam_a() };
        let model = Model::from_ga(
            &json!({"schema": "vg360.ga-deck/v1", "site": "S", "deck": "D", "outline": [[0, 0], [10, 0], [10, 10], [0, 10]],
                    "lines": [], "footprints": [], "camera_mounts": []}),
            1.0,
        )
        .unwrap();
        let (k1, k2, w, h) = (-0.12, 0.03, 1280usize, 720usize);
        let (kd1, kd2) = lens::cv_to_kd(k1, k2, a.f, w, h);
        let lens0 = LensResult { k1, k2, source: LensSource::File, kd1, kd2, plumb: None };
        let rec = camera_record("CAM-01", &model, &a, &lens0, "PROPOSED", "m", json!({}), Value::Null, &[], &[]);
        let b = cam_from_record(&rec).unwrap();
        assert!((b.f - a.f).abs() < 0.01 && (b.c - a.c).norm() < 1e-3 && (b.r - a.r).abs().max() < 1e-5 && b.size == a.size);
        let l = lens_from_record(&rec).unwrap();
        assert!(l.used() && (l.k1 - k1).abs() < 1e-6 && (l.k2 - k2).abs() < 1e-6 && (l.kd1 - kd1).abs() < 1e-3, "{l:?}");
        let rec = camera_record("CAM-01", &model, &a, &LensResult::none(), "PROPOSED", "m", json!({}), Value::Null, &[], &[]);
        assert!(!lens_from_record(&rec).unwrap().used());
        let report = json!([{"id": 3, "c": [1.5, -2.0, 0.0], "yaw_deg": 90.0, "normal": [0, 0, 1]}]);
        let t = tags_from_report(&report).unwrap();
        assert!((t[&3].c - V3::new(1.5, -2.0, 0.0)).norm() < 1e-12 && (t[&3].yaw - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        assert!(tags_from_report(&json!([{"id": 1}])).is_err());
    }
}
