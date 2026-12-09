//! PHONE_RA through the scored-choice bridge with the exported rule set (`tests/golden/config.json`) and the
//! notebook's `scored.json` (`tests/fixtures/scored_phone.json`, the same values as 12i writes): PPC answers
//! every 5th frame at 5 fps, a 1.5 s hold across the gaps, the rule's 3 s.
use vg360_core::iogp_runtime::fast::{Engine, Kind};
use vg360_core::iogp_runtime::scored::{Bridge, ScoredConfig, Scores};
use vg360_core::iogp_runtime::AlertEvent;

const CONFIG: &str = include_str!("../../../tests/golden/config.json");
const SCORED: &str = include_str!("fixtures/scored_phone.json");

fn setup() -> (Engine, Bridge) {
    let mut set = vg360_core::iogp_runtime::load_config(CONFIG).unwrap();
    let br = Bridge::bind(&ScoredConfig::from_json(SCORED).unwrap(), &mut set.rules).unwrap();
    (Engine::new(set.rules, set.grace_seconds, set.cooldown_seconds), br)
}

fn ans(p: f64) -> Vec<Scores> {
    vec![Scores {
        track: "p1".into(),
        question: "phone".into(),
        scores: [("phone_in_hand".to_string(), p), ("no_phone".to_string(), 1.0 - p)].into(),
        model: Some("ppc_s_48x48".into()),
    }]
}

/// 5 fps for `secs`; worker p1 in the restricted area Deck-East; `answer(k)` gives PPC's answer on frame k.
fn run(secs: f64, answer: impl Fn(u64) -> Option<f64>) -> Vec<(f64, AlertEvent)> {
    let (mut eng, mut br) = setup();
    let mut out = vec![];
    for k in 0..(secs * 5.0) as u64 {
        let t = k as f64 / 5.0;
        eng.begin(t, Some("CAM-1"));
        eng.object("p1", Kind::Class, "person", None);
        eng.object("Deck-East", Kind::Zone, "restricted-area", None);
        eng.fact("in", "p1", "Deck-East");
        let a = answer(k).map(ans).unwrap_or_default();
        assert!(br.apply(&mut eng, t, &["p1"], &a).is_empty());
        out.extend(eng.end_events().into_iter().filter(|e| e.rule == "PHONE_RA").map(|e| (t, e)));
    }
    out
}

#[test]
fn phone_in_hand_for_3_s_raises() {
    // hand detector on frames 1, 6, 11, ... (k % 5 == 1, as the camera pipeline): first fact at t = 0.2
    let ev = run(8.0, |k| (k % 5 == 1).then_some(0.9));
    let raised: Vec<f64> = ev.iter().filter(|(_, e)| e.kind == "raised").map(|(t, _)| *t).collect();
    assert_eq!(raised.len(), 1, "{ev:?}");
    assert!((raised[0] - 3.2).abs() < 1e-9, "raised at {}", raised[0]);
    let e = &ev[0].1;
    assert_eq!((e.subject.as_str(), e.lsr, e.severity.as_deref()), ("p1", 8, Some("medium")));
    assert!(e.proof.iter().any(|l| l.contains("holding a phone")), "{:?}", e.proof);
}

#[test]
fn no_hands_or_low_scores_never_raise() {
    assert!(run(8.0, |_| None).is_empty(), "no visible hand: abstention, suppressed");
    assert!(run(8.0, |k| (k % 5 == 1).then_some(0.3)).is_empty(), "below tau 0.5");
}

#[test]
fn a_brief_phone_is_held_then_dropped() {
    // one confident answer at t = 0.2 and nothing after: held 1.5 s, then suppressed — never 3 s
    assert!(run(8.0, |k| (k == 1).then_some(0.95)).is_empty());
    // a fact is believed for the runtime's grace (0.7 s) after its last frame, so hold + grace bridges
    // 1.5 + 0.7 = 2.2 s: answers 2 s apart (one missed run at 1 s cadence) stay continuous and raise ...
    let ev = run(10.0, |k| (k % 10 == 1).then_some(0.95));
    assert!(ev.iter().any(|(_, e)| e.kind == "raised"), "2 s gaps are bridged");
    // ... answers 3 s apart are not: each burst lasts 0.2 .. 2.3 s, under the rule's 3 s
    assert!(run(12.0, |k| (k % 15 == 1).then_some(0.95)).is_empty());
}

#[test]
fn per_rule_threshold_from_tuning() {
    let (_, mut br) = setup();
    assert_eq!(br.tau("PHONE_RA", "phone").unwrap(), 5000);
    br.set_tau("PHONE_RA", "phone", 9500).unwrap();
    let t = br.thresholds_json(&[]);
    let (_, mut br2) = setup();
    br2.load_thresholds(&t).unwrap();
    assert_eq!(br2.tau("PHONE_RA", "phone").unwrap(), 9500);
}
