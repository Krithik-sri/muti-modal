//! The deck rules that the notebook cannot score (no deck, no falls in its synthetic frames): EDGE (near a
//! height-zone), LIFT (under a suspended load) and FALL (a fallen person on the walkway), and GOGGLES_RA,
//! through fusion and routing with the exported rule set (`tests/golden/config.json`).
use std::collections::{BTreeMap, HashSet};
use vg360_core::adapter::{Geometry, Obj};
use vg360_core::fusion::{build_merged_frame, DeckZone, Extras, Merged, Policy, Ppe, LOAD_ID};
use vg360_core::geometry::Zone;
use vg360_core::routing::route;
use vg360_core::states::Tri;

fn merged() -> Merged {
    let cfg = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden/config.json")).unwrap();
    let policy: BTreeMap<String, Policy> =
        [("EDGE", Policy::Raise), ("LIFT", Policy::Raise), ("FALL", Policy::Raise), ("GOGGLES_RA", Policy::Hold)]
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
fn edge_lift_fall_and_goggles() {
    let m = merged();
    assert_eq!(m.zone_near.get("height-zone"), Some(&1.0), "EDGE's 1 m comes from the rule");
    let mut g =
        Geometry { px_per_metre: 10.0, near_m: 4.0, jitter_px: 2, calib_eps_m: 0.25, deck: None, zone_near: m.zone_near.clone() };
    let zones = vec![
        Zone::new("Edge-1", "height-zone", &[(100, 0), (120, 0), (120, 200), (100, 200)]).unwrap(),
        Zone::new("Drop-1", "drop-zone", &[(0, 150), (60, 150), (60, 200), (0, 200)]).unwrap(),
        Zone::new("RA", "restricted-area", &[(0, 0), (99, 0), (99, 140), (0, 140)]).unwrap(),
    ];
    let objs = vec![
        Obj { id: "p1".into(), cls: 0, b: [80, 40, 92, 80] }, // foot x = 86: 14 px = 1.4 m from the edge zone at 10 px/m
        Obj { id: "p2".into(), cls: 0, b: [86, 40, 98, 80] }, // foot x = 92: 0.8 m from the edge zone
        Obj { id: "p3".into(), cls: 0, b: [20, 150, 32, 190] }, // in the drop zone
        Obj { id: "p4".into(), cls: 0, b: [30, 60, 42, 100] }, // fallen, in the restricted area without goggles
    ];
    let tri = |h, v, gg| Ppe { hardhat: h, vest: v, goggles: Some(gg) };
    let ppe = vec![
        ("p1".to_string(), tri(Tri::Yes, Tri::Yes, Tri::Yes)),
        ("p2".to_string(), tri(Tri::Yes, Tri::Yes, Tri::Yes)),
        ("p3".to_string(), tri(Tri::Yes, Tri::Yes, Tri::Yes)),
        ("p4".to_string(), tri(Tri::Yes, Tri::Yes, Tri::No)),
    ];
    let extras = Extras { signals: vec!["suspended-load".into()], fallen: ["p4".to_string()].into_iter().collect() };
    let fz = build_merged_frame(&objs, &ppe, &[], &zones, &g, &m, "CAM", 0.0, &HashSet::new(), &extras);
    let has = |r: &str, a: &str, b: &str| fz.frame.facts.iter().any(|f| f.0 == r && f.1 == a && f.2 == b);
    assert!(has("near", "p2", "Edge-1") && !has("near", "p1", "Edge-1"), "{:?}", fz.frame.facts);
    assert!(has("under", "p3", LOAD_ID) && !has("under", "p1", LOAD_ID));
    assert!(has("in", "p4", "Deck") && fz.frame.objects.iter().any(|o| o.id == "p4" && o.class.as_deref() == Some("fall_pose")));
    let d = route(&fz.frame, &fz.unc, &m.rules, m.route_cap);
    let raised: Vec<(&str, &str)> = d.raised.iter().map(|(r, s)| (r.as_str(), s.as_str())).collect();
    for want in [("EDGE", "p2"), ("LIFT", "p3"), ("FALL", "p4"), ("GOGGLES_RA", "p4")] {
        assert!(raised.contains(&want), "{want:?} not in {raised:?}");
    }
    assert!(!raised.contains(&("EDGE", "p1")) && !raised.contains(&("GOGGLES_RA", "p1")));
    // without the crane signal there is no load and nobody is under it
    let fz2 = build_merged_frame(&objs, &ppe, &[], &zones, &g, &m, "CAM", 0.0, &HashSet::new(), &Extras::default());
    assert!(!fz2.frame.facts.iter().any(|f| f.0 == "under"));
    // near-zone certificates: p2's decision survives jitter below its 2 px margin only if certified
    g.zone_near.clear();
    let fz3 = build_merged_frame(&objs, &ppe, &[], &zones, &g, &m, "CAM", 0.0, &HashSet::new(), &extras);
    assert!(!fz3.frame.facts.iter().any(|f| f.0 == "near" && f.2 == "Edge-1"), "no rule distance, no near-zone facts");
}
