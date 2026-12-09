//! The GA vectoriser on the calibration notebook's own scanned GA sheet (`render_ga_drawing`: 1.2° skew,
//! blur, noise, JPEG), and the whole chain sheet → GA JSON → calibration against the synthetic truth.
//!
//!     python tools/calib_synthetic.py DIR --drawing
//!     VG360_CALIB_DATA=DIR cargo test --release -p vg360-calib --test drawing -- --nocapture
use serde_json::Value;
use std::collections::BTreeMap;
use vg360_calib::calibrate::Frames;
use vg360_calib::vectorise::{ga_json, point_in_polygon, vectorise, Options, SheetInputs, P2};

fn pts(v: &Value) -> Vec<P2> {
    v.as_array().unwrap().iter().map(|p| [p[0].as_f64().unwrap(), p[1].as_f64().unwrap()]).collect()
}

/// Intersection over union of two polygons, rasterised at 0.25 px.
fn iou(a: &[P2], b: &[P2]) -> f64 {
    let all: Vec<&P2> = a.iter().chain(b).collect();
    let (x0, x1) = (all.iter().map(|p| p[0]).fold(f64::MAX, f64::min), all.iter().map(|p| p[0]).fold(f64::MIN, f64::max));
    let (y0, y1) = (all.iter().map(|p| p[1]).fold(f64::MAX, f64::min), all.iter().map(|p| p[1]).fold(f64::MIN, f64::max));
    let (mut i, mut u) = (0usize, 0usize);
    let mut y = y0;
    while y <= y1 {
        let mut x = x0;
        while x <= x1 {
            let (ia, ib) = (point_in_polygon([x, y], a), point_in_polygon([x, y], b));
            i += (ia && ib) as usize;
            u += (ia || ib) as usize;
            x += 0.25;
        }
        y += 0.25;
    }
    i as f64 / u.max(1) as f64
}

#[test]
fn vectorises_the_notebook_ga_sheet_and_calibrates_from_it() {
    let Ok(dir) = std::env::var("VG360_CALIB_DATA") else {
        eprintln!("VG360_CALIB_DATA not set: skipping (python tools/calib_synthetic.py DIR --drawing)");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let Ok(t) = std::fs::read_to_string(dir.join("ga_drawing_truth.json")) else {
        eprintln!("no ga_drawing_truth.json: skipping (run calib_synthetic.py with --drawing)");
        return;
    };
    let truth: Value = serde_json::from_str(&t).unwrap();
    let img = image::open(dir.join("ga_drawing.png")).unwrap().to_luma8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let plan = vectorise(img.as_raw(), w, h, &Options::default()).expect("vectorise");
    let to_sheet = |p: &[P2]| p.iter().map(|q| plan.frame.plan_to_sheet(*q)).collect::<Vec<_>>();
    eprintln!(
        "deskew {:.2}° (sheet skew 1.2°), stroke {:.1} px, outline {} corners, {} equipment regions",
        plan.frame.deskew_deg,
        plan.stroke_px,
        plan.outline.len(),
        plan.equipment.len()
    );
    assert!((plan.frame.deskew_deg - 1.2).abs() < 0.15, "deskew {}", plan.frame.deskew_deg);
    let o_iou = iou(&to_sheet(&plan.outline), &pts(&truth["outline_px"]));
    eprintln!("deck outline IoU {o_iou:.4}");
    assert!(o_iou > 0.985, "outline IoU {o_iou}");
    // every equipment box of the truth is found (the pipe rack crosses the HPU: the HPU's best piece
    // must still cover most of it)
    let mut ious = vec![];
    for b in truth["boxes_px"].as_array().unwrap() {
        let t = pts(&b["px"]);
        let best = plan.equipment.iter().map(|(p, _)| iou(&to_sheet(p), &t)).fold(0.0, f64::max);
        eprintln!("  {:<22} IoU {best:.3}", b["name"].as_str().unwrap());
        ious.push(best);
    }
    let good = ious.iter().filter(|v| **v > 0.85).count();
    assert!(good >= ious.len() - 1 && ious.iter().all(|v| *v > 0.6), "{ious:?}");

    // sheet → GA JSON (masts clicked with ~0.6 m error) → calibration from the synthetic frames
    let inp = SheetInputs::from_json(&serde_json::json!({
        "site": truth["site"], "deck": truth["deck"], "apriltags": truth["apriltags"],
        "camera_mounts": truth["mount_px"].as_object().unwrap().iter()
            .map(|(k, v)| serde_json::json!({"camera_id": k, "mast_px": v, "image_size": truth["image_sizes"][k]})).collect::<Vec<_>>(),
    }))
    .unwrap();
    let ga = ga_json(&plan, &inp);
    let mut frames = BTreeMap::new();
    for cid in truth["mount_px"].as_object().unwrap().keys() {
        let mut ps: Vec<_> = std::fs::read_dir(dir.join(cid)).unwrap().map(|e| e.unwrap().path()).collect();
        ps.sort();
        let imgs: Vec<_> = ps.iter().map(|p| image::open(p).unwrap().to_luma8()).collect();
        frames.insert(
            cid.clone(),
            Frames {
                w: imgs[0].width() as usize,
                h: imgs[0].height() as usize,
                frames: imgs.into_iter().map(|i| i.into_raw()).collect(),
            },
        );
    }
    let s = vg360_calib::site::calibrate_site(&ga, &frames, &vg360_calib::site::Options::default()).expect("calibrate");
    // plan metres → drawing units → sheet pixels → world (inverse of the truth's world → sheet affine)
    let a = &truth["px_from_world"];
    let m = |i: usize, j: usize| a[i][j].as_f64().unwrap();
    let det = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
    let to_world = |q: P2| {
        let (x, y) = (q[0] - m(0, 2), q[1] - m(1, 2));
        [(m(1, 1) * x - m(0, 1) * y) / det, (-m(1, 0) * x + m(0, 0) * y) / det]
    };
    let cams: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("truth.json")).unwrap()).unwrap();
    let scale = s.model.scale_m_per_du;
    // the sheet is 20 px per metre (render_ga_drawing ppm): the recovered scale must match
    let px_per_m = (m(0, 0).powi(2) + m(1, 0).powi(2)).sqrt();
    eprintln!("GA scale {:.5} m/du (truth {:.5}, {:+.2} %)", scale, 1.0 / px_per_m, 100.0 * (scale * px_per_m - 1.0));
    assert!((scale * px_per_m - 1.0).abs() < 0.02, "scale {scale}");
    for (cid, c) in &s.cameras {
        let p = [c.cam.c[0] / scale, c.cam.c[1] / scale];
        let wpos = to_world(plan.frame.plan_to_sheet(p));
        let tc = &cams["cameras"][cid]["C"];
        let e = (wpos[0] - tc[0].as_f64().unwrap()).hypot(wpos[1] - tc[1].as_f64().unwrap());
        eprintln!(
            "[{cid}] camera position from the vectorised GA: {:.2} m off the truth (height {:.2} m vs {:.2} m)",
            e,
            c.cam.c[2],
            tc[2].as_f64().unwrap()
        );
        assert!(e < 0.5, "{cid}: {e} m");
    }
}
