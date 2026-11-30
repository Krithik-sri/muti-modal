//! A whole site: tag calibration → GA alignment (drawing → tag frame similarity) → cameras in the GA
//! metric frame → per-camera GA refinement (kept only when the camera still agrees with its tags) →
//! coverage → twin camera records (`vg360.twin-cameras/v1`, the notebook's `twin_cameras.json`) and the
//! overlays an HSE engineer checks before confirming each calibration.
use crate::calibrate::{calibrate_with_tags, Frames, SiteResult};
use crate::coverage::{coverage_raster, coverage_summary, round};
use crate::ga::{align_ga_to_tags, refine_on_ga, transform_cam, Model};
use crate::geom::{ground_homography, ypr_from_r, Cam, V2, V3};
use crate::tags::{tag_corners_world, tag_world_axes, GateCfg, Mount, TagMeta, TagPose};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub struct Options {
    pub holdout_frac: f64,
    pub gate: GateCfg,
    pub min_person_px: f64,
    pub coverage_cell_m: f64,
    /// refine each camera on the GA lines after the alignment
    pub ga_refine: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { holdout_frac: 0.25, gate: GateCfg::default(), min_person_px: 48.0, coverage_cell_m: 0.10, ga_refine: true }
    }
}

pub struct CameraOut {
    pub cam: Cam,
    pub record: Value,
    pub median: Vec<u8>,
    pub lines: Vec<[f64; 4]>,
}

pub struct SiteOut {
    pub model: Model,
    pub cameras: BTreeMap<String, CameraOut>,
    pub site: Value,
    pub report: Value,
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

/// Run the whole site.
pub fn calibrate_site(ga: &Value, frames: &BTreeMap<String, Frames>, o: &Options) -> Result<SiteOut, String> {
    let meta = tag_meta(ga)?;
    let res: SiteResult = calibrate_with_tags(frames, &meta, o.holdout_frac, &o.gate)?;
    let model_du = Model::from_ga(ga, 1.0)?;
    let use_ga = !model_du.outline.is_empty() && model_du.mounts.len() >= 2;
    let mut cams: BTreeMap<String, Cam> = res.cameras.iter().map(|(c, r)| (c.clone(), r.cam.clone())).collect();
    let mut tags = res.tags.clone();
    let mut report = json!({"reference_tag": res.reference_tag, "holdout_tags": res.holdout, "unlinked_cameras": res.unlinked,
                            "checkpoints": res.checkpoints});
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
                                "outline": deck_box(&cams), "lines": [], "footprints": [], "camera_mounts": []}),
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
    let cov = coverage_raster(&model, &cams, o.coverage_cell_m, o.min_person_px);
    let sum = coverage_summary(&cov);
    let mut out = BTreeMap::new();
    for (cid, cam) in &cams {
        let r = &res.cameras[cid];
        let k = cam.k();
        let (yaw, pitch, roll) = ypr_from_r(&cam.r);
        let h = ground_homography(&k, &cam.r, &cam.c);
        let hi = h.try_inverse().unwrap_or(h);
        let mut q = quality[cid].clone();
        q["vp_focal_px"] = json!(round(r.vp.f, 1));
        q["vp_pitch_deg"] = json!(round(r.vp.pitch_deg, 2));
        q["vp_roll_deg"] = json!(round(r.vp.roll_deg, 2));
        q["has_vertical_vp"] = json!(r.vp.vertical);
        q["scale_source"] = json!(if use_ga { "apriltags + GA drawing" } else { "apriltags (no GA)" });
        q["ga_scale_m_per_du"] = json!(model.scale_m_per_du);
        q["checkpoints"] = serde_json::to_value(&r.checkpoints).unwrap();
        q["review_reasons"] = json!(r.review_reasons);
        let mut sl = r.lines.clone();
        sl.sort_by(|a, b| crate::vp::seg_len(b).total_cmp(&crate::vp::seg_len(a)));
        sl.truncate(400);
        let record = json!({
            "object_type": "Camera", "id": cid, "site": model.site, "deck": model.deck,
            "ptz_preset": model.mounts.get(cid).and_then(|m| m.preset.clone()),
            "calibration": {
                "state": if r.needs_review() { "NEEDS_REVIEW" } else { "PROPOSED" },
                "method": "LSD lines -> vanishing points -> AprilTag bundle adjustment (+ GA line alignment) [vg360-calib]",
                "image_size": [cam.size.0, cam.size.1],
                "intrinsics": {"f_px": round(cam.f, 2), "cx": k[(0, 2)], "cy": k[(1, 2)], "distortion": "none"},
                "extrinsics": {"position_m": [round(cam.c[0], 3), round(cam.c[1], 3), round(cam.c[2], 3)],
                               "yaw_deg": round(yaw.to_degrees(), 3), "pitch_down_deg": round(pitch.to_degrees(), 3),
                               "roll_deg": round(roll.to_degrees(), 3), "R_world_to_camera": m3json(&cam.r, 6)},
                "homography_plan_to_image": m3json(&(h / h[(2, 2)]), 9),
                "homography_image_to_plan": m3json(&(hi / hi[(2, 2)]), 9),
                "quality": q,
            },
            "coverage": sum.per_camera.get(cid).cloned().unwrap_or(Value::Null),
            "guard_reference": {"lines": sl.iter().map(|s| s.map(|v| round(v, 1))).collect::<Vec<_>>(),
                                "vps": r.vp.vps.iter().map(|v| [round(v[0], 6), round(v[1], 6), round(v[2], 6)]).collect::<Vec<_>>()},
        });
        out.insert(cid.clone(), CameraOut { cam: cam.clone(), record, median: r.median.clone(), lines: r.lines.clone() });
    }
    let mut site = sum.json.clone();
    site["object_type"] = json!("DeckCoverage");
    site["site"] = json!(model.site);
    site["deck"] = json!(model.deck);
    site["cameras"] = json!(out.keys().collect::<Vec<_>>());
    report["tags"] = json!(tags
        .iter()
        .map(|(id, p)| {
            let n = tag_world_axes(meta[id].mount, p.yaw).column(2).into_owned();
            json!({"id": id, "c": [round(p.c[0], 3), round(p.c[1], 3), round(p.c[2], 3)], "yaw_deg": round(p.yaw.to_degrees(), 2),
                   "normal": [round(n[0], 3), round(n[1], 3), round(n[2], 3)]})
        })
        .collect::<Vec<_>>());
    Ok(SiteOut { model, cameras: out, site, report })
}

/// Without a GA drawing: the deck is taken as the box around the cameras' ground footprints.
fn deck_box(cams: &BTreeMap<String, Cam>) -> Value {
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
    json!([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
}

/// The `twin_cameras.json` document.
pub fn twin_cameras(o: &SiteOut) -> Value {
    json!({"schema": "vg360.twin-cameras/v1", "site": o.site,
           "cameras": o.cameras.iter().map(|(c, x)| (c.clone(), x.record.clone())).collect::<serde_json::Map<String, Value>>(),
           "report": o.report})
}
