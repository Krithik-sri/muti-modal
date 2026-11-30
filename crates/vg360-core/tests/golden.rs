//! Parity with the training notebook: every vector in `tests/golden` was produced by the notebook's own
//! functions (`python tools/golden.py`), and the Rust port must reproduce it exactly.
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use vg360_core::adapter::{Geometry, Obj};
use vg360_core::decode::{Det, Head};
use vg360_core::filter::soft_symbolic_filter;
use vg360_core::fusion::{build_merged_frame, DeckZone, Merged, Policy, Ppe};
use vg360_core::geometry::*;
use vg360_core::imageops::*;
use vg360_core::motion::*;
use vg360_core::routing::route;
use vg360_core::states::*;

fn load(name: &str) -> Value {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden").join(name);
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).unwrap()
}
fn ibox(v: &Value) -> IBox {
    let a = v.as_array().unwrap();
    [a[0].as_i64().unwrap(), a[1].as_i64().unwrap(), a[2].as_i64().unwrap(), a[3].as_i64().unwrap()]
}
fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}
fn tri(s: &str) -> Tri {
    match s {
        "no" => Tri::No,
        "yes" => Tri::Yes,
        _ => Tri::Unknown,
    }
}
fn geometry() -> Geometry {
    Geometry { px_per_metre: 10.0, near_m: 4.0, jitter_px: 2, calib_eps_m: 0.25, deck: None, zone_near: Default::default() }
}
fn merged() -> Merged {
    let cfg =
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/config.json")).unwrap();
    let policy: BTreeMap<String, Policy> = [
        ("HELMET_RA", Policy::Hold),
        ("VEST_RA", Policy::Hold),
        ("GOGGLES_RA", Policy::Hold),
        ("EDGE", Policy::Raise),
        ("LIFT", Policy::Raise),
        ("FALL", Policy::Raise),
        ("NEAR_FORKLIFT", Policy::Raise),
        ("FIRE_DECK", Policy::Raise),
        ("SMOKE_DECK", Policy::Raise),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    Merged::new(
        &cfg,
        policy,
        vec![
            DeckZone { id: "Deck-All".into(), zone: "exclusion-zone".into() },
            DeckZone { id: "Deck".into(), zone: "walkway".into() },
        ],
        true,
        8,
    )
    .unwrap()
}

#[test]
fn geometry_and_certificates() {
    let g = load("geometry.json");
    let zones: Vec<Zone> = g["zones"]
        .as_array()
        .unwrap()
        .iter()
        .map(|z| {
            let poly: Vec<(i64, i64)> =
                z["poly"].as_array().unwrap().iter().map(|p| (p[0].as_i64().unwrap(), p[1].as_i64().unwrap())).collect();
            Zone::new(z["id"].as_str().unwrap(), z["noun"].as_str().unwrap(), &poly).unwrap()
        })
        .collect();
    let pair = |v: &Value| (v[0].as_bool().unwrap(), v[1].as_i64().unwrap());
    for c in g["cases"].as_array().unwrap() {
        let (a, b, h) = (ibox(&c["a"]), ibox(&c["b"]), ibox(&c["h"]));
        for (k, z) in zones.iter().enumerate() {
            assert_eq!(inside_zone(&a, z), c["inside"][k].as_bool().unwrap(), "inside {a:?} {}", z.id);
            assert_eq!(cert_in(&a, z), pair(&c["cert_in"][k]), "cert_in {a:?} {}", z.id);
        }
        assert_eq!(head_of(&h, &a), c["head_of"].as_bool().unwrap());
        assert_eq!(cert_wear(&h, &a), pair(&c["cert_wear"]));
        assert_eq!(near_px(&a, &b, 4.0, 10.0), c["near"].as_bool().unwrap());
        assert_eq!(cert_near(&a, &b, 4.0, 10.0, 0.25), pair(&c["cert_near"]), "near {a:?} {b:?}");
    }
}

fn dets_of(v: &Value) -> Vec<(IBox, usize, f32, Option<String>, bool)> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|d| {
            (
                ibox(&d["box"]),
                d["cls"].as_u64().unwrap() as usize,
                d["score"].as_f64().unwrap() as f32,
                d["boosted"].as_str().map(str::to_string),
                d["orphan"].as_bool().unwrap(),
            )
        })
        .collect()
}
fn pack(v: &[Det]) -> Vec<(IBox, usize, f32, Option<String>, bool)> {
    v.iter().map(|d| (d.b, d.cls, d.score, d.boosted.map(str::to_string), d.orphan)).collect()
}

#[test]
fn decode_nms_and_soft_filter() {
    let head0 = Head::new(128, 3, &[8, 16, 32], 1.0, 0.5);
    let (mut n, mut score_err) = (0usize, 0f32);
    for c in load("decode.json").as_array().unwrap() {
        let raw: Vec<f32> = c["raw"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let mut head = head0.clone();
        head.t = c["T"].as_f64().unwrap() as f32;
        let dets = head.detections(&raw, c["min_score"].as_f64().unwrap() as f32);
        let want = dets_of(&c["dets"]);
        assert_eq!(dets.len(), want.len());
        for (d, w) in pack(&dets).iter().zip(&want) {
            assert_eq!((d.0, d.1), (w.0, w.1));
            score_err = score_err.max((d.2 - w.2).abs());
            n += 1;
        }
        let t = c["taus"].as_array().unwrap();
        let taus = [t[0].as_f64().unwrap(), t[1].as_f64().unwrap(), t[2].as_f64().unwrap()];
        let f = soft_symbolic_filter(&dets, &taus, 0.5, 0.5);
        for (got, key) in [(&f.persons, "persons"), (&f.hardhats, "hardhats"), (&f.forklifts, "forklifts"), (&f.rest, "rest")] {
            let w = dets_of(&c[key]);
            let g = pack(got);
            assert_eq!(
                g.iter().map(|x| (x.0, x.1, x.3.clone(), x.4)).collect::<Vec<_>>(),
                w.iter().map(|x| (x.0, x.1, x.3.clone(), x.4)).collect::<Vec<_>>(),
                "{key}"
            );
        }
    }
    assert!(n > 500, "too few boxes to be a test: {n}");
    assert!(score_err < 1e-6, "score error {score_err}");
}

#[test]
fn calibrated_states() {
    let s = load("states.json");
    let cal: HeadCal = serde_json::from_value(s["cal"].clone()).unwrap();
    let calf: HeadCal = serde_json::from_value(s["cal_fire"].clone()).unwrap();
    for c in s["cases"].as_array().unwrap() {
        let f = |k: &str| c[k].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect::<Vec<_>>();
        let p = softmax_t(&f("z"), cal.t);
        for (a, b) in p.iter().zip(f("p")) {
            assert!((a - b).abs() < 1e-6);
        }
        assert_eq!(ppe_state(&f("p"), &cal).as_str(), c["ppe"].as_str().unwrap());
        let t = tile_state(&f("pt"), &calf, s["unc_ratio"].as_f64().unwrap());
        assert_eq!(t.cls, c["tile"]["cls"].as_str().unwrap());
        assert_eq!(serde_json::to_value(t.state).unwrap(), c["tile"]["state"]);
    }
}

fn set_of(v: &Value) -> BTreeSet<Vec<String>> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect())
        .collect()
}

#[test]
fn fusion_and_three_valued_routing() {
    let m = merged();
    let zones = vec![Zone::new("Deck-East", "restricted-area", &[(64, 48), (127, 48), (127, 127), (64, 127)]).unwrap()];
    let g = geometry();
    let cases = load("fusion.json");
    for (k, c) in cases.as_array().unwrap().iter().enumerate() {
        let objs: Vec<Obj> = c["objs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| Obj { id: o[0].as_str().unwrap().into(), cls: o[1].as_u64().unwrap() as usize, b: ibox(&o[2]) })
            .collect();
        let ppe: Vec<(String, Ppe)> = objs
            .iter()
            .filter(|o| o.cls == 0)
            .map(|o| {
                let p = &c["ppe"][&o.id];
                (
                    o.id.clone(),
                    Ppe {
                        hardhat: tri(p["hardhat"].as_str().unwrap()),
                        vest: tri(p["vest"].as_str().unwrap()),
                        goggles: p["goggles"].as_str().map(tri),
                    },
                )
            })
            .collect();
        let tiles: Vec<((usize, usize), Tile)> = c["tiles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                let state = serde_json::from_value(t[3].clone()).unwrap();
                (
                    (t[0].as_u64().unwrap() as usize, t[1].as_u64().unwrap() as usize),
                    Tile { cls: t[2].as_str().unwrap().into(), state, p: t[4].as_f64().unwrap() as f32 },
                )
            })
            .collect();
        let rescued: HashSet<String> = c["rescued"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect();
        let fz = build_merged_frame(&objs, &ppe, &tiles, &zones, &g, &m, "CAM-G", 0.0, &rescued, &Default::default());
        let facts: Vec<Vec<String>> = fz.frame.facts.iter().map(|f| vec![f.0.clone(), f.1.clone(), f.2.clone()]).collect();
        let want_facts: Vec<Vec<String>> = set_of(&c["facts"]).into_iter().collect();
        let mut fs = facts.clone();
        fs.sort();
        assert_eq!(fs, want_facts, "case {k}: facts");
        let objects: Vec<Value> = fz.frame.objects.iter().map(|o| serde_json::to_value(o).unwrap()).collect();
        assert_eq!(Value::Array(objects), c["objects"], "case {k}: objects");
        let unc: Vec<Value> = fz
            .unc
            .iter()
            .map(|u| serde_json::json!({"f": [u.f.0, u.f.1, u.f.2], "point": u.point, "kind": u.kind, "policy": u.policy}))
            .collect();
        assert_eq!(Value::Array(unc), c["unc"], "case {k}: uncertain facts");
        let d = route(&fz.frame, &fz.unc, &m.rules, m.route_cap);
        for (name, got) in [
            ("raised", &d.raised),
            ("certain", &d.certain),
            ("point", &d.point),
            ("deferred", &d.deferred),
            ("held", &d.held),
            ("fail_safe", &d.fail_safe),
        ] {
            let g: BTreeSet<Vec<String>> = got.iter().map(|(a, b)| vec![a.clone(), b.clone()]).collect();
            assert_eq!(g, set_of(&c["decision"][name]), "case {k}: {name}");
        }
        let rf: Vec<Vec<String>> = d.runtime_frame.facts.iter().map(|f| vec![f.0.clone(), f.1.clone(), f.2.clone()]).collect();
        assert_eq!(rf, set_of(&c["runtime_facts"]).into_iter().collect::<Vec<_>>(), "case {k}: runtime facts");
    }
}

#[test]
fn pillow_bilinear_crops_and_windows() {
    for c in load("imageops.json").as_array().unwrap() {
        let (w, h) = (c["w"].as_u64().unwrap() as usize, c["h"].as_u64().unwrap() as usize);
        let src = Rgb { w, h, data: unhex(c["src"].as_str().unwrap()) };
        match c["op"].as_str().unwrap() {
            "resize" => {
                let o = resize_bilinear(&src, c["nw"].as_u64().unwrap() as usize, c["nh"].as_u64().unwrap() as usize);
                assert_eq!(o.data, unhex(c["out"].as_str().unwrap()), "resize {w}x{h}");
            }
            "crop_rgb" => assert_eq!(crop_rgb(&src, &ibox(&c["box"]), (96, 48)).data, unhex(c["out"].as_str().unwrap())),
            "tiles_of" => {
                let idx: Vec<usize> = c["idx"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                for (t, o) in frame_windows(&src, 32, 16, (48, 48), Some(&idx)).iter().zip(c["out"].as_array().unwrap()) {
                    assert_eq!(t.data, unhex(o.as_str().unwrap()));
                }
            }
            "canvas_tiles" => {
                let idx: Vec<usize> = c["idx"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                for (t, o) in canvas_tiles(&src, 32, (48, 48), &idx).iter().zip(c["out"].as_array().unwrap()) {
                    assert_eq!(t.data, unhex(o.as_str().unwrap()));
                }
            }
            op => panic!("unknown op {op}"),
        }
    }
}

#[test]
fn tile_delta_motion() {
    for c in load("motion.json").as_array().unwrap() {
        let (w, h) = (c["w"].as_u64().unwrap() as usize, c["h"].as_u64().unwrap() as usize);
        let g = |k: &str| unhex(c[k].as_str().unwrap()).into_iter().map(|v| (v as f64 / 255.0) as f32).collect::<Vec<f32>>();
        let (p, q) = (g("prev"), g("cur"));
        let grid = motion_grid(&p, &q, w, h, 32, 0.02);
        let want: Vec<bool> = c["grid"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
        assert_eq!(grid, want);
        let boxes: Vec<Vec<f64>> =
            grid_boxes(&grid, h / 32, w / 32, 32).iter().map(|b| b.iter().map(|v| *v as f64).collect()).collect();
        let wb: Vec<Vec<f64>> = c["boxes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect())
            .collect();
        assert_eq!(boxes, wb);
        let crop = |v: &[f32]| (0..128).flat_map(|y| v[y * w..y * w + 128].to_vec()).collect::<Vec<f32>>();
        let mv = win_moved(&crop(&p), &crop(&q), 128, 32, 16, 0.03);
        let wm: Vec<bool> = c["win_moved"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
        assert_eq!(mv, wm);
    }
}
