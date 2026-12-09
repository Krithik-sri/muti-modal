//! Tag detection against the synthetic truth: which tags are found, and their corner errors.
//!     cargo run --release -p vg360-calib --example tagdbg -- DIR   (DIR from tools/calib_synthetic.py)
use serde_json::Value;
use std::collections::BTreeMap;
use vg360_calib::geom::{Cam, M3, V3};
use vg360_calib::tags::{detect_tags, tag_corners_world, Mount, TagMeta, TagPose};

fn main() {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).expect("DIR"));
    let ga: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("ga_deck.json")).unwrap()).unwrap();
    let truth: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("truth.json")).unwrap()).unwrap();
    let meta: BTreeMap<u32, TagMeta> = ga["apriltags"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            (
                t["id"].as_u64().unwrap() as u32,
                TagMeta {
                    size: t["size_m"].as_f64().unwrap(),
                    mount: if t["mount"] == "upright" { Mount::Upright } else { Mount::Flat },
                },
            )
        })
        .collect();
    let mut errs: Vec<f64> = vec![];
    for (cid, tc) in truth["cameras"].as_object().unwrap() {
        let fr: Vec<Vec<u8>> =
            (0..9).map(|i| image::open(dir.join(cid).join(format!("frame_{i:02}.png"))).unwrap().to_luma8().into_raw()).collect();
        let refs: Vec<&[u8]> = fr.iter().map(|v| v.as_slice()).collect();
        let med = vg360_calib::vp::temporal_median(&refs);
        let (w, h) = (1280usize, 720usize);
        let cam = Cam {
            f: tc["f"].as_f64().unwrap(),
            r: M3::from_fn(|i, j| tc["R"][i][j].as_f64().unwrap()),
            c: V3::new(tc["C"][0].as_f64().unwrap(), tc["C"][1].as_f64().unwrap(), tc["C"][2].as_f64().unwrap()),
            size: (w as u32, h as u32),
        };
        let det = detect_tags(&med, w, h, &meta);
        println!("{cid}: detected {:?}", det.keys().collect::<Vec<_>>());
        for t in truth["tags"].as_array().unwrap() {
            let id = t["id"].as_u64().unwrap() as u32;
            let p = TagPose {
                c: V3::new(t["c"][0].as_f64().unwrap(), t["c"][1].as_f64().unwrap(), t["c"][2].as_f64().unwrap()),
                yaw: t["yaw"].as_f64().unwrap(),
            };
            let pts = tag_corners_world(&meta[&id], &p).map(|q| cam.project(&q));
            if pts.iter().all(|(uv, z)| *z > 0.0 && uv[0] > 0.0 && uv[0] < w as f64 && uv[1] > 0.0 && uv[1] < h as f64) {
                let side = (pts[0].0 - pts[1].0).norm();
                match det.get(&id) {
                    Some(d) => {
                        if side >= 10.0 {
                            errs.extend((0..4).map(|i| (d[i] - pts[i].0).norm()));
                        }
                        println!(
                            "  tag {id} side {side:.0}px corner offsets {:?}",
                            (0..4)
                                .map(|i| format!("({:+.2},{:+.2})", d[i][0] - pts[i].0[0], d[i][1] - pts[i].0[1]))
                                .collect::<Vec<_>>()
                        )
                    }
                    None => println!("  tag {id} side {side:.0}px MISSED"),
                }
            }
        }
    }
    errs.sort_by(|a, b| a.total_cmp(b));
    if !errs.is_empty() {
        println!(
            "corner error (tags >= 10 px): n {} median {:.3} p90 {:.3} mean {:.3}",
            errs.len(),
            errs[errs.len() / 2],
            errs[errs.len() * 9 / 10],
            errs.iter().sum::<f64>() / errs.len() as f64
        );
    }
}
