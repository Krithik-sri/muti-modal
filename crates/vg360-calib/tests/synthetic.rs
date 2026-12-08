//! End-to-end check on the calibration notebook's own synthetic deck (`tools/calib_synthetic.py`):
//! every camera is calibrated from its frames and the AprilTags alone, and its deck error against the
//! true camera must be below the notebook's success threshold (`success_p90_m` = 0.25 m).
//!
//!     python tools/calib_synthetic.py /tmp/calib_syn --ba
//!     python tools/calib_synthetic.py /tmp/calib_syn_dist --k1 -0.25   # barrel-distorted deck (lens test)
//!     VG360_CALIB_DATA=/tmp/calib_syn VG360_CALIB_DATA_DIST=/tmp/calib_syn_dist cargo test --release -p vg360-calib --test synthetic -- --ignored --nocapture
use serde_json::Value;
use std::collections::BTreeMap;
use vg360_calib::calibrate::{calibrate_with_tags, Frames};
use vg360_calib::geom::{percentile, Cam, M3, V2, V3};
use vg360_calib::tags::{GateCfg, Mount, TagMeta};

fn load_gray(p: &std::path::Path) -> (usize, usize, Vec<u8>) {
    let g = image::open(p).unwrap().to_luma8();
    (g.width() as usize, g.height() as usize, g.into_raw())
}

pub fn tag_meta(ga: &Value) -> BTreeMap<u32, TagMeta> {
    ga["apriltags"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            let m = if t["mount"] == "upright" { Mount::Upright } else { Mount::Flat };
            (t["id"].as_u64().unwrap() as u32, TagMeta { size: t["size_m"].as_f64().unwrap(), mount: m })
        })
        .collect()
}

fn m3(v: &Value) -> M3 {
    M3::from_fn(|i, j| v[i][j].as_f64().unwrap())
}

#[test]
#[ignore = "needs VG360_CALIB_DATA (python tools/calib_synthetic.py DIR --ba)"]
fn calibrates_the_notebook_synthetic_deck_from_apriltags() {
    let dir = std::env::var("VG360_CALIB_DATA")
        .expect("VG360_CALIB_DATA is not set (generate with: python tools/calib_synthetic.py DIR --ba)");
    let dir = std::path::PathBuf::from(dir);
    let ga: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("ga_deck.json")).unwrap()).unwrap();
    let truth: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("truth.json")).unwrap()).unwrap();
    let meta = tag_meta(&ga);
    let mut frames = BTreeMap::new();
    for cid in truth["cameras"].as_object().unwrap().keys() {
        let mut paths: Vec<_> = std::fs::read_dir(dir.join(cid)).unwrap().map(|e| e.unwrap().path()).collect();
        paths.sort();
        let imgs: Vec<_> = paths.iter().map(|p| load_gray(p)).collect();
        let (w, h) = (imgs[0].0, imgs[0].1);
        frames.insert(cid.clone(), Frames { w, h, frames: imgs.into_iter().map(|x| x.2).collect() });
    }
    let t0 = std::time::Instant::now();
    let res = calibrate_with_tags(&frames, &meta, 0.25, &GateCfg::default(), &Default::default()).expect("calibration");
    eprintln!(
        "calibrated {} cameras in {:.1} s; reference tag {}, held out {:?}",
        res.cameras.len(),
        t0.elapsed().as_secs_f64(),
        res.reference_tag,
        res.holdout
    );
    // truth world -> reference-tag frame
    let rt = truth["tags"].as_array().unwrap().iter().find(|t| t["id"].as_u64() == Some(res.reference_tag as u64)).unwrap();
    let (c0, yaw0) = (
        V3::new(rt["c"][0].as_f64().unwrap(), rt["c"][1].as_f64().unwrap(), rt["c"][2].as_f64().unwrap()),
        rt["yaw"].as_f64().unwrap(),
    );
    let rz = M3::new(yaw0.cos(), yaw0.sin(), 0.0, -yaw0.sin(), yaw0.cos(), 0.0, 0.0, 0.0, 1.0); // rotation by −yaw
    let to_frame = |p: &V3| rz * (p - c0);
    for (cid, r) in &res.cameras {
        let tc = &truth["cameras"][cid];
        let t = Cam {
            f: tc["f"].as_f64().unwrap(),
            r: m3(&tc["R"]),
            c: V3::new(tc["C"][0].as_f64().unwrap(), tc["C"][1].as_f64().unwrap(), tc["C"][2].as_f64().unwrap()),
            size: r.cam.size,
        };
        let mut e = vec![];
        for gx in 1..72 {
            for gy in 1..48 {
                let g = V3::new(gx as f64 * 0.5, gy as f64 * 0.5, 0.0);
                let (uv, z) = t.project(&g);
                let (w, h) = (t.size.0 as f64, t.size.1 as f64);
                if !(z > 0.0 && uv[0] >= 0.0 && uv[0] < w && uv[1] >= 0.0 && uv[1] < h && (g - t.c).norm() <= t.f * 1.7 / 48.0) {
                    continue;
                }
                if let Some(pb) = r.cam.ground(&V2::new(uv[0], uv[1])) {
                    e.push((pb.xy() - to_frame(&g).xy()).norm());
                }
            }
        }
        let (p50, p90) = (percentile(&mut e.clone(), 50.0), percentile(&mut e, 90.0));
        eprintln!(
            "[{cid}] {} tags (RMS {:.2} px), VP focal {:.0} px, f {:.1} (true {:.1}, {:+.2} %), deck error p50 {:.1} cm p90 {:.1} cm{}",
            r.stats.n_tags, r.stats.rms_px, r.vp.f, r.cam.f, t.f, 100.0 * (r.cam.f / t.f - 1.0), p50 * 100.0, p90 * 100.0,
            if r.needs_review() { format!(" NEEDS REVIEW: {}", r.review_reasons.join("; ")) } else { String::new() }
        );
        for c in &r.checkpoints {
            eprintln!(
                "    checkpoint tag {} edge {:+.2} %{}",
                c.tag,
                c.edge_err_pct,
                c.cross_camera_m.map(|m| format!(", cameras agree within {:.1} cm", m * 100.0)).unwrap_or_default()
            );
        }
        assert!(p90 < 0.25, "{cid}: deck error p90 {p90:.3} m");
    }
    assert!(res.unlinked.is_empty(), "unlinked {:?}", res.unlinked);
}

/// The notebook's own tag observations and VP priors (`notebook_ba.json`, written by
/// `tools/calib_synthetic.py --ba`) through the Rust initialisation + bundle adjustment: the cameras
/// must agree with the notebook's scipy solution.
#[test]
#[ignore = "needs VG360_CALIB_DATA (python tools/calib_synthetic.py DIR --ba)"]
fn bundle_adjustment_matches_the_notebook_on_its_observations() {
    let dir = std::env::var("VG360_CALIB_DATA")
        .expect("VG360_CALIB_DATA is not set (generate with: python tools/calib_synthetic.py DIR --ba)");
    let p = std::path::PathBuf::from(dir).join("notebook_ba.json");
    let t = std::fs::read_to_string(&p)
        .unwrap_or_else(|e| panic!("{} missing ({e}); regenerate the data with the --ba flag", p.display()));
    let nb: Value = serde_json::from_str(&t).unwrap();
    let ga: Value = serde_json::from_str(&std::fs::read_to_string(p.with_file_name("ga_deck.json")).unwrap()).unwrap();
    let meta = tag_meta(&ga);
    use vg360_calib::tags::{bundle_adjust, init_from_tags, CamInfo, Obs};
    use vg360_calib::vp::HDir;
    let v3 = |v: &Value| V3::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap());
    let obs: Obs = nb["obs"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(c, o)| {
            (
                c.clone(),
                o.as_object()
                    .unwrap()
                    .iter()
                    .map(|(t, q)| {
                        (
                            t.parse().unwrap(),
                            std::array::from_fn(|i| V2::new(q[i][0].as_f64().unwrap(), q[i][1].as_f64().unwrap())),
                        )
                    })
                    .collect(),
            )
        })
        .collect();
    let info: BTreeMap<String, CamInfo> = nb["info"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(c, i)| {
            (
                c.clone(),
                CamInfo {
                    size: (1280, 720),
                    f_vp: i["f_vp"].as_f64().unwrap(),
                    up_c: (!i["up_c"].is_null()).then(|| v3(&i["up_c"])),
                    hdirs: i["hdirs"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|h| HDir { vp: v3(&h["vp"]), dir: v3(&h["dir"]), support: h["support"].as_f64().unwrap() })
                        .collect(),
                },
            )
        })
        .collect();
    let (cams0, tags0, r#ref) = init_from_tags(&obs, &meta, &info).unwrap();
    assert_eq!(r#ref as u64, nb["ref"].as_u64().unwrap());
    for (c, cam) in &cams0 {
        let n = &nb["cams0"][c];
        eprintln!("[{c}] init C {:?} vs notebook {:?}", cam.c.as_slice(), v3(&n["C"]).as_slice());
    }
    let holdout: Vec<u32> = nb["holdout"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let (cams, _, stats, _) = bundle_adjust(&obs, &meta, &info, &cams0, &tags0, r#ref, &holdout);
    for (c, cam) in &cams {
        let n = &nb["result"][c];
        let dc = (cam.c - v3(&n["C"])).norm();
        eprintln!(
            "[{c}] BA f {:.1} vs {:.1}, C {:?} vs {:?} (|dC| {:.3} m), RMS {:.3} px",
            cam.f,
            n["f"].as_f64().unwrap(),
            cam.c.as_slice(),
            v3(&n["C"]).as_slice(),
            dc,
            stats[c].rms_px
        );
        assert!(dc < 0.05, "{c}: camera centre differs from the notebook's by {dc:.3} m");
    }
}

/// Barrel-distorted deck (`tools/calib_synthetic.py DIR --k1 -0.25`): the plumb-line lens estimate has to
/// straighten the frames so that every camera chains to the reference tag and f and k1 come out right.
#[test]
#[ignore = "needs VG360_CALIB_DATA_DIST (python tools/calib_synthetic.py DIR --k1 -0.25)"]
fn calibrates_a_barrel_distorted_deck_and_recovers_the_lens() {
    let dir = std::env::var("VG360_CALIB_DATA_DIST")
        .expect("VG360_CALIB_DATA_DIST is not set (generate with: python tools/calib_synthetic.py DIR --k1 -0.25)");
    let dir = std::path::PathBuf::from(dir);
    let ga: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("ga_deck.json")).unwrap()).unwrap();
    let truth: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("truth.json")).unwrap()).unwrap();
    let k1_true = truth["k1"].as_f64().expect("truth.json has no k1: data was not made with --k1");
    let mut frames = BTreeMap::new();
    for cid in truth["cameras"].as_object().unwrap().keys() {
        let mut paths: Vec<_> = std::fs::read_dir(dir.join(cid)).unwrap().map(|e| e.unwrap().path()).collect();
        paths.sort();
        let imgs: Vec<_> = paths.iter().map(|p| load_gray(p)).collect();
        let (w, h) = (imgs[0].0, imgs[0].1);
        frames.insert(cid.clone(), Frames { w, h, frames: imgs.into_iter().map(|x| x.2).collect() });
    }
    let out = vg360_calib::site::calibrate_site(&ga, &frames, &vg360_calib::site::Options::default()).expect("calibration");
    assert!(out.unlinked.is_empty(), "unlinked {:?}", out.unlinked);
    assert_eq!(out.cameras.len(), frames.len(), "every camera calibrated");
    for (cid, c) in &out.cameras {
        let f_true = truth["cameras"][cid]["f"].as_f64().unwrap();
        let f_err = 100.0 * (c.cam.f / f_true - 1.0);
        let state = c.record["calibration"]["state"].as_str().unwrap();
        eprintln!(
            "[{cid}] {state}, f {:.1} (true {f_true:.1}, {f_err:+.2} %), k1 {:+.3} (true {k1_true:+.3}, {})",
            c.cam.f,
            c.lens.k1,
            c.lens.source.as_str()
        );
        assert_ne!(state, "UNLINKED");
        assert!(f_err.abs() < 1.5, "{cid}: f error {f_err:+.2} %");
        assert!((c.lens.k1 - k1_true).abs() < 0.05, "{cid}: k1 {:+.3} vs true {k1_true:+.3}", c.lens.k1);
    }
}
