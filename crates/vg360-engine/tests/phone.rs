//! The phone path (YOLOMIT hands -> PPC) against PPC's own Python pipeline (`tools/phone_reference.py`).
//!
//!   python tools/phone_reference.py --models MODELS --out REF IMAGE...
//!   VG360_PHONE_DIR=REF VG360_PHONE_MODELS=MODELS cargo test -p vg360-engine --test phone -- --nocapture
//!
//! Skips when VG360_PHONE_DIR is unset (like the e2e test without VG360_BUNDLE). The resize here uses float
//! weights and OpenCV's fixed-point ones, so inputs differ by up to 1/255: boxes must agree within 1 px,
//! possession probabilities within 0.02, and every hand must go to the same person.
use std::path::PathBuf;
use vg360_core::imageops::Rgb;
use vg360_core::phone::PhoneCfg;
use vg360_engine::phone::PhonePipeline;

fn iou(a: &[i64], b: &[i64]) -> f64 {
    let (ix1, iy1, ix2, iy2) = (a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3]));
    if ix2 <= ix1 || iy2 <= iy1 {
        return 0.0;
    }
    let i = ((ix2 - ix1) * (iy2 - iy1)) as f64;
    i / (((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])) as f64 - i)
}

#[test]
fn phone_path_matches_ppc_reference() {
    let Ok(dir) = std::env::var("VG360_PHONE_DIR") else {
        eprintln!("VG360_PHONE_DIR not set: skipping the phone reference test");
        return;
    };
    let dir = PathBuf::from(dir);
    let models = PathBuf::from(std::env::var("VG360_PHONE_MODELS").unwrap_or_else(|_| dir.display().to_string()));
    let cfg: PhoneCfg = serde_json::from_value(serde_json::json!({
        "hand_model": "yolomit_t_wholebody28_1x3x480x640.onnx", "ppc_model": "ppc_s_48x48.onnx", "scored": "scored.json"
    }))
    .unwrap();
    let mut pp = PhonePipeline::load(cfg, &models, Some(2)).expect("load the two models (OpenVINO on LD_LIBRARY_PATH?)");
    let mut cases = 0;
    let mut hands_seen = 0;
    for e in std::fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_none_or(|x| x != "json") {
            continue;
        }
        let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        let (w, h) = (r["width"].as_u64().unwrap() as usize, r["height"].as_u64().unwrap() as usize);
        let rgb = Rgb { w, h, data: std::fs::read(p.with_extension("rgb")).unwrap() };
        assert_eq!(rgb.data.len(), w * h * 3);
        let persons: Vec<(String, [i64; 4])> = r["persons"]
            .as_array()
            .unwrap()
            .iter()
            .map(|q| {
                let b: Vec<i64> = q["box"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
                (q["id"].as_str().unwrap().to_string(), [b[0], b[1], b[2], b[3]])
            })
            .collect();
        let run = pp.run(&rgb, &persons).unwrap();
        let want = r["hands"].as_array().unwrap();
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        assert_eq!(run.hands.len(), want.len(), "{name}: hand count");
        for wh in want {
            let wb: Vec<i64> = wh["box"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
            let got = run.hands.iter().max_by(|a, b| iou(&a.b, &wb).total_cmp(&iou(&b.b, &wb))).unwrap();
            assert!(got.b.iter().zip(&wb).all(|(a, b)| (a - b).abs() <= 1), "{name}: box {:?} vs {wb:?}", got.b);
            match (got.p, wh["p"].as_f64()) {
                (Some(a), Some(b)) => assert!((a as f64 - b).abs() <= 0.02, "{name}: p {a} vs {b}"),
                (a, b) => assert_eq!(a.is_some(), b.is_some(), "{name}: crop presence"),
            }
            assert_eq!(got.person.as_deref(), wh["person"].as_str(), "{name}: owner of {wb:?}");
            eprintln!("{name}: hand {:?} p={:?} (ref {:?} p={}) -> {:?}", got.b, got.p, wb, wh["p"], got.person);
            hands_seen += 1;
        }
        let want_ans = r["answers"].as_object().unwrap();
        assert_eq!(run.answers.len(), want_ans.len(), "{name}: answers");
        for a in &run.answers {
            let wp = want_ans[&a.track].as_f64().unwrap();
            assert!((a.scores["phone_in_hand"] - wp).abs() <= 0.02, "{name}: {} {} vs {wp}", a.track, a.scores["phone_in_hand"]);
            assert!((a.scores["phone_in_hand"] + a.scores["no_phone"] - 1.0).abs() < 1e-9);
        }
        cases += 1;
    }
    assert!(cases > 0 && hands_seen > 0, "no reference cases with hands in {}", dir.display());
}
