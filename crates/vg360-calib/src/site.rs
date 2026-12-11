//! A whole site: tag calibration → GA alignment (drawing → tag frame similarity) → cameras in the GA
//! metric frame → per-camera GA refinement (kept only when the camera still agrees with its tags) →
//! coverage → twin camera records (`vg360.twin-cameras/v1`, the notebook's `twin_cameras.json`) and the
//! overlays an HSE engineer checks before confirming each calibration.
use crate::calibrate::{calibrate_with_tags, Frames, SiteResult};
use crate::coverage::{coverage_raster, coverage_summary, round};
use crate::ga::{align_ga_to_tags, refine_on_ga, transform_cam, Model};
use crate::geom::{ground_homography, ypr_from_r, Cam, V2, V3};
use crate::tags::{
    checkpoint_report, tag_corners_world, tag_quality_gate, tag_world_axes, CamStats, Checkpoint, GateCfg, Mount, TagMeta,
    TagPose,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub struct Options {
    pub holdout_frac: f64,
    pub gate: GateCfg,
    pub min_person_px: f64,
    pub coverage_cell_m: f64,
    /// refine each camera on the GA lines after the alignment
    pub ga_refine: bool,
    /// lens file entries and the plumb-line switch
    pub lens: crate::lens::LensOpts,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            holdout_frac: 0.25,
            gate: GateCfg::default(),
            min_person_px: 48.0,
            coverage_cell_m: 0.10,
            ga_refine: true,
            lens: Default::default(),
        }
    }
}

pub struct CameraOut {
    pub cam: Cam,
    pub record: Value,
    /// undistorted median (overlay background)
    pub median: Vec<u8>,
    /// raw median: the tamper-monitor reference
    pub median_raw: Vec<u8>,
    pub lens: crate::lens::LensResult,
    pub lines: Vec<[f64; 4]>,
}

pub struct SiteOut {
    pub model: Model,
    pub cameras: BTreeMap<String, CameraOut>,
    pub site: Value,
    pub report: Value,
    pub unlinked: Vec<crate::calibrate::Unlinked>,
}

/// `zones` of a GA drawing (drawing units) → metres in the calibrated plan frame. Each zone:
/// `{id, name?, rules: ["red" | "height" | "lift" | …] (twin rule ids) or noun: "restricted-area",
/// cameras?: [GA camera ids], polygon: [[x, y], …] | center: [x, y] + r}`.
pub fn ga_zones_m(ga: &Value, m_per_du: f64) -> Result<Vec<Value>, String> {
    let mut out = vec![];
    for (i, z) in ga["zones"].as_array().into_iter().flatten().enumerate() {
        let id = z["id"].as_str().map(str::to_string).unwrap_or_else(|| format!("GA-Z{:02}", i + 1));
        let poly: Vec<[f64; 2]> = if let Some(p) = z["polygon"].as_array() {
            p.iter()
                .map(|q| Some([q[0].as_f64()? * m_per_du, q[1].as_f64()? * m_per_du]))
                .collect::<Option<_>>()
                .ok_or(format!("GA zone {id}: bad polygon"))?
        } else if let (Some(cx), Some(cy), Some(r)) = (z["center"][0].as_f64(), z["center"][1].as_f64(), z["r"].as_f64()) {
            (0..24)
                .map(|k| {
                    let a = k as f64 * std::f64::consts::TAU / 24.0;
                    [(cx + r * a.cos()) * m_per_du, (cy + r * a.sin()) * m_per_du]
                })
                .collect()
        } else {
            return Err(format!("GA zone {id}: needs polygon or center + r"));
        };
        if poly.len() < 3 {
            return Err(format!("GA zone {id}: fewer than 3 corners"));
        }
        let mut rules: Vec<Value> = z["rules"].as_array().cloned().unwrap_or_default();
        if rules.is_empty() && z["rules"].is_string() {
            rules.push(z["rules"].clone());
        }
        out.push(json!({"id": id, "name": z["name"].as_str().unwrap_or(""), "rules": rules, "noun": z["noun"],
                        "cameras": z["cameras"].as_array().cloned().unwrap_or_default(),
                        "polygon_m": poly.iter().map(|p| [round(p[0], 3), round(p[1], 3)]).collect::<Vec<_>>()}));
    }
    Ok(out)
}

pub fn tag_meta(ga: &Value) -> Result<BTreeMap<u32, TagMeta>, String> {
    let tags = ga["apriltags"]
        .as_array()
        .ok_or("GA JSON: the AprilTag calibration needs an \"apriltags\" list: [{id, size_m, mount: flat|upright}]")?;
    tags.iter()
        .map(|t| {
            let id = t["id"].as_u64().ok_or("apriltags: id")? as u32;
            let size = t["size_m"].as_f64().ok_or("apriltags: size_m")?;
            let mount = match t["mount"].as_str().unwrap_or("flat") {
                "flat" => Mount::Flat,
                "upright" => Mount::Upright,
                m => return Err(format!("apriltags {id}: mount {m:?} (flat | upright)")),
            };
            Ok((id, TagMeta { size, mount }))
        })
        .collect()
}

fn tag_rms(cam: &Cam, tags: &BTreeMap<u32, TagPose>, meta: &BTreeMap<u32, TagMeta>, obs: &BTreeMap<u32, [V2; 4]>) -> f64 {
    let mut e = vec![];
    for (t, cor) in obs {
        if let Some(p) = tags.get(t) {
            for (q, c) in tag_corners_world(&meta[t], p).iter().zip(cor) {
                e.push((cam.project(q).0 - c).norm_squared());
            }
        }
    }
    if e.is_empty() {
        f64::NAN
    } else {
        (e.iter().sum::<f64>() / e.len() as f64).sqrt()
    }
}

fn m3json(m: &crate::geom::M3, d: i32) -> Value {
    json!((0..3).map(|i| (0..3).map(|j| round(m[(i, j)], d)).collect::<Vec<_>>()).collect::<Vec<_>>())
}

/// One `Camera` twin record (`calibrate_site` and the re-fit share it).
#[allow(clippy::too_many_arguments)]
pub(crate) fn camera_record(
    cid: &str,
    model: &Model,
    cam: &Cam,
    lens: &crate::lens::LensResult,
    state: &str,
    method: &str,
    quality: Value,
    coverage: Value,
    lines: &[[f64; 4]],
    vps: &[V3],
) -> Value {
    let k = cam.k();
    let (yaw, pitch, roll) = ypr_from_r(&cam.r);
    let h = ground_homography(&k, &cam.r, &cam.c);
    let hi = h.try_inverse().unwrap_or(h);
    let mut sl = lines.to_vec();
    sl.sort_by(|a, b| crate::vp::seg_len(b).total_cmp(&crate::vp::seg_len(a)));
    sl.truncate(400);
    json!({
        "object_type": "Camera", "id": cid, "site": model.site, "deck": model.deck,
        "ptz_preset": model.mounts.get(cid).and_then(|m| m.preset.clone()),
        "calibration": {
            "state": state,
            "method": method,
            "image_size": [cam.size.0, cam.size.1],
            "intrinsics": {"f_px": round(cam.f, 2), "cx": k[(0, 2)], "cy": k[(1, 2)], "distortion": lens.distortion_json()},
            "extrinsics": {"position_m": [round(cam.c[0], 3), round(cam.c[1], 3), round(cam.c[2], 3)],
                           "yaw_deg": round(yaw.to_degrees(), 3), "pitch_down_deg": round(pitch.to_degrees(), 3),
                           "roll_deg": round(roll.to_degrees(), 3), "R_world_to_camera": m3json(&cam.r, 6)},
            "homography_plan_to_image": m3json(&(h / h[(2, 2)]), 9),
            "homography_image_to_plan": m3json(&(hi / hi[(2, 2)]), 9),
            "quality": quality,
        },
        "coverage": coverage,
        "guard_reference": {"lines": sl.iter().map(|s| s.map(|v| round(v, 1))).collect::<Vec<_>>(),
                            "vps": vps.iter().map(|v| [round(v[0], 6), round(v[1], 6), round(v[2], 6)]).collect::<Vec<_>>()},
    })
}

/// Run the whole site.
pub fn calibrate_site(ga: &Value, frames: &BTreeMap<String, Frames>, o: &Options) -> Result<SiteOut, String> {
    let meta = tag_meta(ga)?;
    let res: SiteResult = calibrate_with_tags(frames, &meta, o.holdout_frac, &o.gate, &o.lens)?;
    let model_du = Model::from_ga(ga, 1.0)?;
    let (use_ga, ga_skipped) = ga_usable(&model_du, &res);
    let ga_skipped = ga_skipped.map(|w| match res.unlinked.as_slice() {
        [] => w,
        u => format!("{w} (unlinked: {})", u.iter().map(|x| x.camera.as_str()).collect::<Vec<_>>().join(", ")),
    });
    if let Some(why) = &ga_skipped {
        eprintln!("warning: {why}");
    }
    let mut cams: BTreeMap<String, Cam> = res.cameras.iter().map(|(c, r)| (c.clone(), r.cam.clone())).collect();
    let mut tags = res.tags.clone();
    let mut report = json!({"reference_tag": res.reference_tag, "holdout_tags": res.holdout, "unlinked_cameras": res.unlinked,
                            "ga_skipped": ga_skipped, "lens": {}});
    let model = if use_ga {
        let lines: BTreeMap<String, Vec<[f64; 4]>> = res.cameras.iter().map(|(c, r)| (c.clone(), r.lines.clone())).collect();
        let al = align_ga_to_tags(&cams, &lines, &model_du)?;
        for c in cams.values_mut() {
            *c = transform_cam(c, &al.r2, &al.t);
        }
        let th = al.r2[(1, 0)].atan2(al.r2[(0, 0)]);
        for (_, p) in tags.iter_mut() {
            let xy = al.r2 * p.c.xy() + al.t;
            *p = TagPose { c: V3::new(xy[0], xy[1], p.c[2]), yaw: p.yaw + th };
        }
        report["ga"] = json!({"scale_m_per_du": al.scale, "alignment_median_px": round(al.median_px, 3), "alignment_match": round(al.match_frac, 3)});
        Model::from_ga(ga, al.scale)?
    } else {
        // no GA drawing: plan frame = reference tag frame turned to the deck axes (ψ)
        let (c, s) = ((-res.deck_yaw).cos(), (-res.deck_yaw).sin());
        let r2 = nalgebra::Matrix2::new(c, -s, s, c);
        for cm in cams.values_mut() {
            *cm = transform_cam(cm, &r2, &V2::zeros());
        }
        for (_, p) in tags.iter_mut() {
            let xy = r2 * p.c.xy();
            *p = TagPose { c: V3::new(xy[0], xy[1], p.c[2]), yaw: p.yaw - res.deck_yaw };
        }
        report["ga"] = Value::Null;
        Model::from_ga(
            &json!({"schema": "vg360.ga-deck/v1", "site": ga["site"], "deck": ga["deck"],
                                "outline": deck_box(&cams)?, "lines": [], "footprints": [], "camera_mounts": []}),
            1.0,
        )?
    };
    let fit = model.for_fit();
    let mut quality = BTreeMap::new();
    for (cid, cam) in cams.iter_mut() {
        let r = &res.cameras[cid];
        let mut q = json!({"tags_in_fit": r.stats.n_tags, "tag_corner_rms_px": round(r.stats.rms_px, 3), "ga_refined": false,
                           "rms_px": Value::Null, "match_ratio": Value::Null});
        if use_ga && o.ga_refine && !fit.lines.is_empty() {
            let before = tag_rms(cam, &tags, &meta, &res.obs[cid]);
            let rf = refine_on_ga(cam, &r.lines, &fit);
            let after = tag_rms(&rf.cam, &tags, &meta, &res.obs[cid]);
            q["rms_px"] = json!(round(rf.rms_px, 3));
            q["match_ratio"] = json!(round(rf.match_ratio, 3));
            if after <= (1.5 * before).max(before + 0.5) {
                *cam = rf.cam;
                q["ga_refined"] = json!(true);
            }
        }
        quality.insert(cid.clone(), q);
    }
    // checkpoints + quality gate on the cameras as they will be published (the GA refinement may have
    // replaced some); frame independent, so the plan transform above does not change them (notebook
    // `calibrate_site_tags`: rows / flags from `frame_cal`)
    let (rows, flags) = regate(&res, &meta, &cams, &o.gate);
    report["checkpoints"] = serde_json::to_value(&rows).unwrap();
    let cov = coverage_raster(&model, &cams, o.coverage_cell_m, o.min_person_px);
    let sum = coverage_summary(&cov);
    let mut out = BTreeMap::new();
    for (cid, cam) in &cams {
        let r = &res.cameras[cid];
        let lens = r.lens.at_focal(cam.f, cam.size.0 as usize, cam.size.1 as usize);
        let mut q = quality[cid].clone();
        q["vp_focal_px"] = json!(round(r.vp.f, 1));
        q["vp_pitch_deg"] = json!(round(r.vp.pitch_deg, 2));
        q["vp_roll_deg"] = json!(round(r.vp.roll_deg, 2));
        report["lens"][cid] = lens.report_json();
        q["has_vertical_vp"] = json!(r.vp.vertical);
        q["scale_source"] = json!(if use_ga { "apriltags + GA drawing" } else { "apriltags (no GA)" });
        q["ga_scale_m_per_du"] = json!(model.scale_m_per_du);
        let checkpoints: Vec<&Checkpoint> = rows.iter().filter(|x| &x.camera == cid).collect();
        let mut reasons = flags.get(cid).cloned().unwrap_or_default();
        if let Some(why) = &ga_skipped {
            reasons.push(why.clone());
        }
        q["checkpoints"] = serde_json::to_value(&checkpoints).unwrap();
        q["review_reasons"] = json!(reasons);
        let record = camera_record(
            cid,
            &model,
            cam,
            &lens,
            if reasons.is_empty() { "PROPOSED" } else { "NEEDS_REVIEW" },
            "LSD lines -> vanishing points -> AprilTag bundle adjustment (+ GA line alignment) [vg360-calib]",
            q,
            sum.per_camera.get(cid).cloned().unwrap_or(Value::Null),
            &r.lines,
            &r.vp.vps,
        );
        out.insert(
            cid.clone(),
            CameraOut {
                cam: cam.clone(),
                record,
                median: r.median.clone(),
                median_raw: r.median_raw.clone(),
                lens,
                lines: r.lines.clone(),
            },
        );
    }
    let mut site = sum.json.clone();
    site["object_type"] = json!("DeckCoverage");
    site["site"] = json!(model.site);
    site["deck"] = json!(model.deck);
    site["cameras"] = json!(out.keys().collect::<Vec<_>>());
    // zones drawn on the GA drawing: in the calibration's own plan frame by construction (no second
    // plan to keep aligned)
    if use_ga {
        site["zones"] = json!(ga_zones_m(ga, model.scale_m_per_du)?);
        site["plan_frame"] = json!({"from": "GA drawing", "m_per_du": model.scale_m_per_du});
    }
    report["tags"] = json!(tags
        .iter()
        .map(|(id, p)| {
            let n = tag_world_axes(meta[id].mount, p.yaw).column(2).into_owned();
            json!({"id": id, "c": [round(p.c[0], 3), round(p.c[1], 3), round(p.c[2], 3)], "yaw_deg": round(p.yaw.to_degrees(), 2),
                   "normal": [round(n[0], 3), round(n[1], 3), round(n[2], 3)]})
        })
        .collect::<Vec<_>>());
    Ok(SiteOut { model, cameras: out, site, report, unlinked: res.unlinked })
}

/// Whether the GA drawing can be aligned: it needs an outline and ≥ 2 *calibrated* cameras with mast
/// marks (`align_ga_to_tags`' initial similarity). A GA without mast marks is the documented tags-only
/// mode; a GA whose mast marks are on fewer than 2 calibrated cameras falls back to it too, with the
/// reason returned (logged and added to every camera's review reasons) instead of failing the site.
pub fn ga_usable(model_du: &Model, res: &SiteResult) -> (bool, Option<String>) {
    if model_du.outline.is_empty() || model_du.mounts.len() < 2 {
        return (false, None);
    }
    let marked: Vec<&String> = res.cameras.keys().filter(|c| model_du.mounts.contains_key(*c)).collect();
    if marked.len() >= 2 {
        return (true, None);
    }
    (
        false,
        Some(format!(
            "GA drawing not used: only {} calibrated camera(s) {:?} carry a GA mast mark (≥ 2 needed); plan frame from the tags alone",
            marked.len(),
            marked
        )),
    )
}

/// Checkpoints and quality gate re-run on the final cameras; the per-camera fit statistics (tag-corner
/// RMS, tags in the fit) stay those of the bundle adjustment, as in the notebook.
fn regate(
    res: &SiteResult,
    meta: &BTreeMap<u32, TagMeta>,
    cams: &BTreeMap<String, Cam>,
    gate: &GateCfg,
) -> (Vec<Checkpoint>, BTreeMap<String, Vec<String>>) {
    let rows = checkpoint_report(&res.obs, meta, cams, &res.holdout);
    let stats: BTreeMap<String, CamStats> = res.cameras.iter().map(|(c, r)| (c.clone(), r.stats.clone())).collect();
    let flags = tag_quality_gate(&stats, cams, &rows, gate);
    (rows, flags)
}

/// Without a GA drawing: the deck is taken as the box around the cameras' ground footprints.
pub(crate) fn deck_box(cams: &BTreeMap<String, Cam>) -> Result<Value, String> {
    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for c in cams.values() {
        for (u, v) in [(0.5, 0.95), (0.05, 0.95), (0.95, 0.95), (0.5, 0.6), (0.1, 0.6), (0.9, 0.6)] {
            if let Some(p) = c.ground(&V2::new(u * c.size.0 as f64, v * c.size.1 as f64)) {
                x0 = x0.min(p[0]);
                y0 = y0.min(p[1]);
                x1 = x1.max(p[0]);
                y1 = y1.max(p[1]);
            }
        }
    }
    if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()) {
        return Err("no GA drawing and no calibrated camera sees the deck: cannot bound the deck".into());
    }
    Ok(json!([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
}

/// The `twin_cameras.json` document.
pub fn twin_cameras(o: &SiteOut) -> Value {
    json!({"schema": "vg360.twin-cameras/v1", "site": o.site,
           "cameras": o.cameras.iter().map(|(c, x)| (c.clone(), x.record.clone())).collect::<serde_json::Map<String, Value>>(),
           "report": o.report})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibrate::CameraResult;
    use crate::geom::r_from_ypr;
    use crate::vp::VpCamera;

    /// Two cameras over a deck with flat tags 1, 2 (fitted) and 3 (held out), observations exact.
    fn site() -> (SiteResult, BTreeMap<u32, TagMeta>) {
        let meta: BTreeMap<u32, TagMeta> = (1..=3).map(|t| (t, TagMeta { size: 0.6, mount: Mount::Flat })).collect();
        let tags: BTreeMap<u32, TagPose> = [(1, (0.0, 0.0)), (2, (4.0, 1.0)), (3, (2.0, 3.0))]
            .into_iter()
            .map(|(t, (x, y))| (t, TagPose { c: V3::new(x, y, 0.0), yaw: 0.2 * t as f64 }))
            .collect();
        let cams = [
            ("A", Cam { f: 1000.0, r: r_from_ypr(0.6, 0.6, 0.0), c: V3::new(-6.0, -5.0, 8.0), size: (1280, 720) }),
            ("B", Cam { f: 1000.0, r: r_from_ypr(2.4, 0.6, 0.0), c: V3::new(9.0, -4.0, 8.0), size: (1280, 720) }),
        ];
        let mut obs = BTreeMap::new();
        let mut cameras = BTreeMap::new();
        for (c, cam) in &cams {
            let o: BTreeMap<u32, [V2; 4]> =
                tags.iter().map(|(t, p)| (*t, tag_corners_world(&meta[t], p).map(|q| cam.project(&q).0))).collect();
            assert!(o.values().flatten().all(|q| q[0] > 0.0 && q[0] < 1280.0 && q[1] > 0.0 && q[1] < 720.0));
            obs.insert(c.to_string(), o);
            let vp = VpCamera {
                k: cam.k(),
                f: cam.f,
                f_spread: f64::NAN,
                up: cam.r.column(2).into_owned(),
                hdirs: vec![],
                vertical: true,
                roll_deg: 0.0,
                pitch_deg: 0.0,
                vps: vec![],
            };
            let r = CameraResult {
                cam: cam.clone(),
                stats: CamStats { rms_px: 0.2, n_tags: 2 },
                vp,
                lines: vec![],
                median: vec![],
                median_raw: vec![],
                lens: crate::lens::LensResult::none(),
                review_reasons: vec![],
                checkpoints: vec![],
            };
            cameras.insert(c.to_string(), r);
        }
        let res = SiteResult {
            cameras,
            tags,
            reference_tag: 1,
            holdout: vec![3],
            obs,
            unlinked: vec![],
            deck_yaw: 0.0,
            checkpoints: vec![],
        };
        (res, meta)
    }

    #[test]
    fn the_gate_is_rerun_on_refined_cameras() {
        let (res, meta) = site();
        let mut cams: BTreeMap<String, Cam> = res.cameras.iter().map(|(c, r)| (c.clone(), r.cam.clone())).collect();
        let (rows, flags) = regate(&res, &meta, &cams, &GateCfg::default());
        assert_eq!(rows.len(), 2);
        assert!(flags.values().all(|f| f.is_empty()), "{flags:?}");
        // a GA refinement that moved camera B by 30 cm: the held-out tag no longer agrees
        cams.get_mut("B").unwrap().c += V3::new(0.3, 0.0, 0.0);
        let (rows, flags) = regate(&res, &meta, &cams, &GateCfg::default());
        assert!(rows.iter().all(|r| r.cross_camera_m.unwrap() > 0.2), "{rows:?}");
        assert!(flags["B"].iter().any(|w| w.contains("cameras disagree")), "{flags:?}");
    }

    #[test]
    fn a_ga_with_too_few_marked_cameras_falls_back_to_tags_only() {
        let (res, _) = site();
        let ga = |mounts: Value| {
            json!({"schema": "vg360.ga-deck/v1", "outline": [[0, 0], [10, 0], [10, 10], [0, 10]],
                   "lines": [], "footprints": [], "camera_mounts": mounts})
        };
        let mount = |id: &str| json!({"camera_id": id, "mast_du": [1, 2], "image_size": [1280, 720]});
        // GA marks A and an uncalibrated camera Z: only one calibrated camera is marked
        let m = Model::from_ga(&ga(json!([mount("A"), mount("Z")])), 1.0).unwrap();
        let (use_ga, why) = ga_usable(&m, &res);
        assert!(!use_ga);
        assert!(why.unwrap().contains("only 1 calibrated camera"));
        let m = Model::from_ga(&ga(json!([mount("A"), mount("B")])), 1.0).unwrap();
        assert_eq!(ga_usable(&m, &res), (true, None));
        // no mast marks at all: the documented tags-only mode, no warning
        let m = Model::from_ga(&ga(json!([])), 1.0).unwrap();
        assert_eq!(ga_usable(&m, &res), (false, None));
    }
}

/// Snapshot folders: `DIR/<camera_id>/*.{png,jpg,jpeg,bmp}`, one folder per camera, all of one size.
pub fn load_frames(dir: &std::path::Path) -> Result<BTreeMap<String, Frames>, String> {
    let mut out = BTreeMap::new();
    let mut cams: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    cams.sort();
    for c in cams {
        let Some(frames) = load_camera_folder(&c)? else { continue };
        let name = c.file_name().unwrap().to_string_lossy().to_string();
        out.insert(name, frames);
    }
    if out.is_empty() {
        return Err(format!("{}: no camera folders with snapshots", dir.display()));
    }
    Ok(out)
}

/// One camera's snapshot folder (`*.{png,jpg,jpeg,bmp}`, one size); `None` when it holds no images.
pub fn load_camera_folder(c: &std::path::Path) -> Result<Option<Frames>, String> {
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(c)
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "bmp"))
        })
        .collect();
    files.sort();
    if files.is_empty() {
        return Ok(None);
    }
    let mut frames = vec![];
    let (mut w, mut h) = (0, 0);
    for f in &files {
        let g = image::open(f).map_err(|e| format!("{}: {e}", f.display()))?.to_luma8();
        if frames.is_empty() {
            (w, h) = (g.width() as usize, g.height() as usize);
        } else if (g.width() as usize, g.height() as usize) != (w, h) {
            return Err(format!("{}: size differs from the camera's other snapshots", f.display()));
        }
        frames.push(g.into_raw());
    }
    Ok(Some(Frames { w, h, frames }))
}

/// Write a calibration's outputs to `out`: `twin_cameras.json`, `report.json`, `reference_<cam>.png`
/// (the RAW median the tamper monitor compares live frames with), `overlay_<cam>.png` and
/// `deck_coverage.svg`. Returns one summary line per camera and for the deck.
pub fn write_outputs(s: &SiteOut, out: &std::path::Path) -> Result<Vec<String>, String> {
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let twin = twin_cameras(s);
    std::fs::write(out.join("twin_cameras.json"), serde_json::to_string_pretty(&twin).unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(out.join("report.json"), serde_json::to_string_pretty(&s.report).unwrap()).map_err(|e| e.to_string())?;
    let mut lines = vec![];
    for (cid, c) in &s.cameras {
        image::GrayImage::from_raw(c.cam.size.0, c.cam.size.1, c.median_raw.clone())
            .ok_or("median size")?
            .save(out.join(format!("reference_{cid}.png")))
            .map_err(|e| e.to_string())?;
        crate::overlay::camera_overlay(&c.median, &c.cam, &c.lines, &s.model)
            .save(out.join(format!("overlay_{cid}.png")))
            .map_err(|e| e.to_string())?;
        let q = &c.record["calibration"];
        lines.push(format!(
            "[{cid}] {} · f {:.1} px · {} tags, corner RMS {} px · GA line match {} · coverage {} m²{}{}",
            q["state"].as_str().unwrap_or(""),
            c.cam.f,
            q["quality"]["tags_in_fit"],
            q["quality"]["tag_corner_rms_px"],
            q["quality"]["match_ratio"],
            c.record["coverage"]["coverage_m2"],
            c.lens.status(),
            q["quality"]["review_reasons"]
                .as_array()
                .filter(|a| !a.is_empty())
                .map(|a| format!(" · review: {}", a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join("; ")))
                .unwrap_or_default()
        ));
    }
    for u in &s.unlinked {
        lines.push(format!("[{}] NOT calibrated (unlinked): {}", u.camera, u.reason));
    }
    let title = format!("{} {}", s.model.site, s.model.deck);
    std::fs::write(out.join("deck_coverage.svg"), crate::overlay::plan_svg(&s.model, &twin, &title))
        .map_err(|e| e.to_string())?;
    lines.push(format!(
        "deck: walkable {} m², covered {:.1} %, {} blind spot(s)",
        s.site["walkable_m2"],
        s.site["covered_fraction"].as_f64().unwrap_or(0.0) * 100.0,
        s.site["blind_spots"].as_array().map(|a| a.len()).unwrap_or(0)
    ));
    if let Some(w) = s.report["ga_skipped"].as_str() {
        lines.push(format!("warning: {w}"));
    }
    Ok(lines)
}

/// `calibrate --ga ga_deck.json --frames DIR --out OUT [--no-ga-refine] [--min-person-px 48] [--lens lens.json]
/// [--no-lens-estimate]` (vg360-calib and vg360-server share it).
pub fn cli(args: &[String]) -> Result<(), String> {
    let usage = "calibrate --ga ga_deck.json --frames DIR --out OUT [--no-ga-refine] [--min-person-px 48] [--lens lens.json] [--no-lens-estimate]";
    let arg = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let ga_p = arg("--ga").ok_or(usage)?;
    let ga: Value = serde_json::from_str(&std::fs::read_to_string(&ga_p).map_err(|e| format!("{ga_p}: {e}"))?)
        .map_err(|e| format!("{ga_p}: {e}"))?;
    let frames_dir = arg("--frames").ok_or(usage)?;
    let frames = load_frames(std::path::Path::new(&frames_dir))?;
    let mounts: Vec<&str> =
        ga["camera_mounts"].as_array().map(|a| a.iter().filter_map(|m| m["camera_id"].as_str()).collect()).unwrap_or_default();
    for m in mounts.iter().filter(|m| !frames.contains_key(**m)) {
        eprintln!("warning: GA mount {m} has no frames folder in {frames_dir}");
    }
    for c in frames.keys().filter(|c| !mounts.is_empty() && !mounts.contains(&c.as_str())) {
        eprintln!("warning: frames folder {c} has no camera_mounts entry in the GA (its mast mark is not used)");
    }
    let out = std::path::PathBuf::from(arg("--out").ok_or(usage)?);
    let mut o = Options::default();
    o.ga_refine = !args.iter().any(|a| a == "--no-ga-refine");
    if let Some(p) = arg("--min-person-px") {
        o.min_person_px = p.parse().map_err(|_| "--min-person-px: a number")?;
    }
    o.lens.estimate = !args.iter().any(|a| a == "--no-lens-estimate");
    if let Some(p) = arg("--lens") {
        o.lens.file = crate::lens::LensOpts::parse_file(&std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}"))?)
            .map_err(|e| format!("{p}: {e}"))?;
    }
    let t0 = std::time::Instant::now();
    let s = calibrate_site(&ga, &frames, &o)?;
    for l in write_outputs(&s, &out)? {
        eprintln!("{l}");
    }
    eprintln!("{:.1} s -> {}", t0.elapsed().as_secs_f64(), out.display());
    Ok(())
}
