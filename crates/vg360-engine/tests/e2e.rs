//! End-to-end parity with the training notebook's `MergedPipeline` on its exported golden frames.
//!
//!     VG360_BUNDLE=/path/to/bundle cargo test -p vg360-engine -- --nocapture
//!
//! Without `VG360_BUNDLE` the test is skipped (it needs the trained IR files and OpenVINO's library).
//! Boxes, PPE / tile states, uncertain facts and every routing set must match; a frame may differ only
//! where a score sits within float noise of a threshold (OpenVINO thread scheduling), so the test
//! requires at least 97% identical frames and prints every difference.
use serde_json::Value;
use std::collections::BTreeSet;
use vg360_core::imageops::Rgb;

fn set(v: &Value) -> BTreeSet<String> {
    v.as_array().map(|a| a.iter().map(|x| x.to_string()).collect()).unwrap_or_default()
}

#[test]
fn golden_frames_match_the_notebook() {
    let Ok(dir) = std::env::var("VG360_BUNDLE") else {
        eprintln!("VG360_BUNDLE not set: skipping the end-to-end parity test");
        return;
    };
    let (mut fp, _cam) = vg360_engine::load(&dir, None).expect("load bundle");
    let g: Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/golden/e2e.json")).unwrap()).unwrap();
    let frames = g["frames"].as_array().unwrap();
    let mut same = 0;
    for (k, f) in frames.iter().enumerate() {
        let img = image::open(format!("{dir}/golden/{}", f["png"].as_str().unwrap())).unwrap().to_rgb8();
        let rgb = Rgb { w: img.width() as usize, h: img.height() as usize, data: img.into_raw() };
        let r = fp.run(&rgb, &format!("G{k}"), 0.0, Some(false)).unwrap();
        let got = serde_json::to_value(&r).unwrap();
        let mut diffs = Vec::new();
        let objs = |v: &Value| -> Vec<(String, String, String)> {
            v.as_array().unwrap().iter().map(|o| (o["id"].to_string(), o["cls"].to_string(), o["box"].to_string())).collect()
        };
        if objs(&got["objects"]) != objs(&f["objects"]) {
            diffs.push(format!("objects {:?} vs {:?}", objs(&got["objects"]), objs(&f["objects"])));
        }
        for (id, p) in f["ppe"].as_object().unwrap() {
            for key in ["hardhat", "vest", "goggles", "helmet_fused"] {
                if got["ppe"][id][key] != p[key] {
                    diffs.push(format!("ppe {id}.{key}: {} vs {}", got["ppe"][id][key], p[key]));
                }
            }
        }
        let tiles = |v: &Value| {
            v.as_object()
                .map(|o| o.iter().map(|(k, t)| format!("{k}:{}:{}", t["cls"], t["state"])).collect::<BTreeSet<_>>())
                .unwrap_or_default()
        };
        if tiles(&got["tiles"]) != tiles(&f["tiles"]) {
            diffs.push(format!("tiles {:?} vs {:?}", tiles(&got["tiles"]), tiles(&f["tiles"])));
        }
        let unc = |v: &Value| {
            v.as_array()
                .unwrap()
                .iter()
                .map(|u| format!("{}{}{}{}", u.get("f").or(u.get("fact")).unwrap(), u["kind"], u["point"], u["policy"]))
                .collect::<Vec<_>>()
        };
        if unc(&got["uncertain_facts"]) != unc(&f["uncertain"]) {
            diffs.push(format!("uncertain {:?} vs {:?}", unc(&got["uncertain_facts"]), unc(&f["uncertain"])));
        }
        for key in ["raised", "certain", "point", "deferred", "held", "fail_safe"] {
            if set(&got["decision"][key]) != set(&f["decision"][key]) {
                diffs.push(format!("{key}: {:?} vs {:?}", set(&got["decision"][key]), set(&f["decision"][key])));
            }
        }
        if diffs.is_empty() {
            same += 1;
        } else {
            eprintln!("frame {k}: {}", diffs.join(" | "));
        }
    }
    eprintln!("{same}/{} golden frames identical", frames.len());
    assert!(same * 100 >= frames.len() * 97, "only {same}/{} frames identical", frames.len());
}

/// The camera pipeline end to end on a 768x448 stream built from the golden frames (a 6x3 mosaic that
/// slides one pixel column per frame): it must run, look at regions between full passes, keep track ids,
/// and feed the per-camera runtime.
#[test]
fn camera_pipeline_runs_on_a_stream() {
    let Ok(dir) = std::env::var("VG360_BUNDLE") else {
        eprintln!("VG360_BUNDLE not set: skipping the camera stream test");
        return;
    };
    let (mut fp, mut cam) = vg360_engine::load(&dir, None).expect("load bundle");
    let tiles: Vec<image::RgbImage> = (0..18)
        .map(|k| {
            let p = format!("{dir}/golden/frame_{:03}.png", k % 12);
            image::open(p).unwrap().to_rgb8()
        })
        .collect();
    let (w, h) = (768usize, 448usize);
    let mut ids_seen = std::collections::BTreeSet::new();
    let mut full = 0;
    for f in 0..12usize {
        let mut data = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let xs = (x + w - f) % w;
                let (tx, ty) = (xs / 128, (y / 128).min(2));
                let t = &tiles[(ty * 6 + tx) % 18];
                let p = t.get_pixel((xs % 128) as u32, (y % 128).min(127) as u32);
                data[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&p.0);
            }
        }
        let rgb = Rgb { w, h, data };
        let r = cam.step(&mut fp.sh, "STREAM-1", &rgb, f as f64 / 5.0).expect("camera step");
        full += r.full_pass as usize;
        for t in &r.tracks {
            ids_seen.insert(t.id.clone());
        }
        eprintln!(
            "frame {f}: {} tracks, crops {}, full {}, tiles {}, total {:.1} ms",
            r.tracks.len(),
            r.crops,
            r.full_pass,
            r.tiles_classified,
            r.timing["total_ms"]
        );
    }
    assert_eq!(full, 2, "a whole-frame pass on frames 0 and 10");
    assert!(!ids_seen.is_empty(), "no tracks on the stream");
}
