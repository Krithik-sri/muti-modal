//! `vg360-server tune-scored`: the threshold of a scored-choice rule (PHONE_RA: PPC's phone-possession answers)
//! tuned for MCC on a site's labelled review set, with the MCC that the gate sees measured on held-out groups.
//!
//!     vg360-server tune-scored --bundle DIR --labels review.jsonl [--rule PHONE_RA] [--question phone]
//!                              [--holdout 0.3] [--seed 1] [--write] [--validation FILE]
//!
//! `review.jsonl`, one labelled answer per line (what the camera pipeline's `scored` / `phone` output gives
//! per person, plus a reviewer's label):
//!
//!     {"group": "CAM-03/2026-12-08/clip-012", "rule": "PHONE_RA", "scores": {"phone_in_hand": 0.83, "no_phone": 0.17}, "alert": true}
//!
//! `alert` is the truth for the rule's alert side (for PHONE_RA: the person holds a phone). `rule` may be left
//! out when `--rule` is given. The split is by `group`, never by line: consecutive frames of one clip are
//! nearly the same picture, so splitting them would score the threshold on its own training data. The
//! threshold comes from the training groups only (iogp-runtime's `Bridge::tune`, the runtime's own decision
//! rule); the MCC and confusion matrix reported, and written to `--validation`, come from the held-out groups.
//!
//! `--write` saves `scored_thresholds.json` in the bundle and points `bundle.json` `phone.thresholds` at it.
//! `--validation FILE` records the held-out MCC for the rule in the gate's validation.json (arming still
//! needs four-eyes approval in iogp-editor under the default gate).
use crate::gate::tier;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use vg360_engine::vg360_core::iogp_runtime::scored::{
    judge, mcc, AbstainPolicy, Bridge, Decision, LabelledScores, Question, ScoredConfig, Side,
};
use vg360_engine::vg360_core::iogp_runtime::{self, CondKind, NounKind};

#[derive(Clone, Debug)]
pub struct Sample {
    pub group: String,
    pub rule: Option<String>,
    pub scores: BTreeMap<String, f64>,
    pub alert: bool,
}

pub fn parse_labels(text: &str) -> Result<Vec<Sample>, String> {
    let mut out = vec![];
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let v: Value = serde_json::from_str(line).map_err(|e| format!("labels line {}: {e}", i + 1))?;
        let group = v["group"].as_str().ok_or(format!("labels line {}: no \"group\"", i + 1))?.to_string();
        let alert = v["alert"].as_bool().ok_or(format!("labels line {}: no boolean \"alert\"", i + 1))?;
        let scores: BTreeMap<String, f64> =
            serde_json::from_value(v["scores"].clone()).map_err(|e| format!("labels line {}: scores: {e}", i + 1))?;
        out.push(Sample { group, rule: v["rule"].as_str().map(str::to_string), scores, alert });
    }
    Ok(out)
}

/// FNV-1a of (seed, group) with MurmurHash3's 64-bit finaliser (FNV alone leaves the high bits of short,
/// similar names like `clip-012` / `clip-013` nearly equal): which groups are held out does not depend on
/// file order.
fn held_out(group: &str, seed: u64, holdout: f64) -> bool {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in seed.to_le_bytes().iter().chain(group.as_bytes()) {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    ((h >> 11) as f64 / (1u64 << 53) as f64) < holdout
}

/// The bound condition's alert side, found as `Bridge::bind` finds it.
fn alert_side(config: &str, rule: &str, q: &Question) -> Result<Side, String> {
    let set = iogp_runtime::load_config(config).map_err(|e| e.to_string())?;
    let r = set.rules.iter().find(|r| r.id == rule).ok_or(format!("config.json has no rule {rule}"))?;
    r.conditions
        .iter()
        .find(|c| {
            !matches!(c.kind, CondKind::Signal { .. })
                && c.kind.relation() == q.relation
                && r.entities
                    .iter()
                    .any(|e| e.var == c.object && matches!(&e.kind, NounKind::Class { detector, .. } if *detector == q.class))
        })
        .map(|c| if c.negated { Side::Absent } else { Side::Present })
        .ok_or(format!("rule {rule} has no condition '{} a {}'", q.relation, q.class))
}

/// The runtime's prediction for one answer at threshold `tau`: the bridge's normalisation to basis points
/// and `judge`, abstentions resolved by the question's fallback (no hold offline). None: answer rejected.
pub fn predict(q: &Question, side: Side, tau: u16, scores: &BTreeMap<String, f64>) -> Option<bool> {
    let choices: Vec<&String> = [&q.present, &q.absent].into_iter().chain(q.abstain.iter()).collect();
    let mut sum = 0.0;
    for (k, v) in scores {
        if !v.is_finite() || *v < 0.0 || !choices.contains(&k) {
            return None;
        }
        sum += v;
    }
    if sum.is_nan() || sum <= 0.0 {
        return None;
    }
    let bp = |c: &String| ((scores.get(c).copied().unwrap_or(0.0) / sum) * 10_000.0).round().clamp(0.0, 10_000.0) as u16;
    let (p, n) = (bp(&q.present), bp(&q.absent));
    let u = q.abstain.iter().map(|c| bp(c) as u32).sum::<u32>().min(10_000) as u16;
    let (a, s) = match side {
        Side::Present => (p, n),
        Side::Absent => (n, p),
    };
    Some(match judge(a, s, u, q.min_confidence_bp, tau) {
        Decision::Alert => true,
        Decision::Safe => false,
        Decision::Abstain => q.on_abstain == AbstainPolicy::Alert,
    })
}

/// [tp, fp, fn, tn] and the number of rejected answers.
pub fn confusion(q: &Question, side: Side, tau: u16, samples: &[&Sample]) -> ([u64; 4], u64) {
    let (mut cm, mut rejected) = ([0u64; 4], 0);
    for s in samples {
        match (predict(q, side, tau, &s.scores), s.alert) {
            (None, _) => rejected += 1,
            (Some(true), true) => cm[0] += 1,
            (Some(true), false) => cm[1] += 1,
            (Some(false), true) => cm[2] += 1,
            (Some(false), false) => cm[3] += 1,
        }
    }
    (cm, rejected)
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

pub fn tune_cmd(args: &[String]) -> Result<(), String> {
    let dir = PathBuf::from(arg(args, "--bundle").ok_or("--bundle DIR is required")?);
    let labels = arg(args, "--labels").ok_or("--labels FILE is required (one labelled answer per line)")?;
    let holdout: f64 = arg(args, "--holdout").map_or(Ok(0.3), |s| s.parse()).map_err(|_| "--holdout: a number in (0, 1)")?;
    if !(holdout > 0.0 && holdout < 1.0) {
        return Err("--holdout must be in (0, 1)".into());
    }
    let seed: u64 = arg(args, "--seed").map_or(Ok(1), |s| s.parse()).map_err(|_| "--seed: an integer")?;
    let report = tune(
        &dir,
        &std::fs::read_to_string(&labels).map_err(|e| format!("{labels}: {e}"))?,
        arg(args, "--rule").as_deref(),
        arg(args, "--question").as_deref(),
        holdout,
        seed,
        args.iter().any(|a| a == "--write"),
        arg(args, "--validation").map(PathBuf::from).as_deref(),
    )?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap_or_default());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn tune(
    dir: &Path,
    labels: &str,
    rule: Option<&str>,
    question: Option<&str>,
    holdout: f64,
    seed: u64,
    write: bool,
    validation: Option<&Path>,
) -> Result<Value, String> {
    let read = |rel: &str| std::fs::read_to_string(dir.join(rel)).map_err(|e| format!("{}: {e}", dir.join(rel).display()));
    let bundle: Value = serde_json::from_str(&read("bundle.json")?).map_err(|e| format!("bundle.json: {e}"))?;
    let config = read(bundle["config"].as_str().unwrap_or("config.json"))?;
    let scored_rel = bundle["phone"]["scored"].as_str().unwrap_or("scored.json").to_string();
    let sc = ScoredConfig::from_json(&read(&scored_rel)?).map_err(|e| e.to_string())?;
    let rule = match rule {
        Some(r) => r.to_string(),
        None => match sc.bindings.as_slice() {
            [b] => b.rule.clone(),
            _ => return Err(format!("{scored_rel} binds several rules: choose one with --rule")),
        },
    };
    let qid = match question {
        Some(q) => q.to_string(),
        None => {
            let qs: Vec<&str> = sc.bindings.iter().filter(|b| b.rule == rule).map(|b| b.question.as_str()).collect();
            match qs.as_slice() {
                [q] => q.to_string(),
                [] => return Err(format!("{scored_rel} binds no question to {rule}")),
                _ => return Err(format!("{rule} takes several questions: choose one with --question")),
            }
        }
    };
    let q = sc.questions.iter().find(|x| x.id == qid).ok_or(format!("{scored_rel}: no question {qid}"))?.clone();
    let side = alert_side(&config, &rule, &q)?;
    let all = parse_labels(labels)?;
    let mine: Vec<&Sample> = all.iter().filter(|s| s.rule.as_deref().is_none_or(|r| r == rule)).collect();
    let (test, train): (Vec<&Sample>, Vec<&Sample>) = mine.iter().copied().partition(|s| held_out(&s.group, seed, holdout));
    let groups = |v: &[&Sample]| v.iter().map(|s| s.group.as_str()).collect::<std::collections::BTreeSet<_>>().len();
    if train.is_empty() || test.is_empty() {
        return Err(format!(
            "{} labelled answers for {rule} in {} groups: the split left {} training and {} held-out answers; label more clips (groups)",
            mine.len(),
            groups(&mine),
            train.len(),
            test.len()
        ));
    }
    let mut set = iogp_runtime::load_config(&config).map_err(|e| e.to_string())?;
    let mut bridge = Bridge::bind(&sc, &mut set.rules).map_err(|e| e.to_string())?;
    if let Some(t) = bundle["phone"]["thresholds"].as_str() {
        bridge.load_thresholds(&read(t)?).map_err(|e| e.to_string())?;
    }
    let tuned = bridge
        .tune(&rule, &qid, &train.iter().map(|s| LabelledScores { scores: s.scores.clone(), alert: s.alert }).collect::<Vec<_>>())
        .map_err(|e| e.to_string())?;
    // the offline prediction must be the bridge's own: same counts at the tuned threshold
    let (cm_train, _) = confusion(&q, side, tuned.tau_bp, &train);
    if cm_train != [tuned.tp, tuned.fp, tuned.fn_, tuned.tn] {
        return Err(format!(
            "internal: offline counts {cm_train:?} differ from the bridge's {:?}",
            [tuned.tp, tuned.fp, tuned.fn_, tuned.tn]
        ));
    }
    let (cm, rejected) = confusion(&q, side, tuned.tau_bp, &test);
    let m = mcc(cm[0], cm[1], cm[2], cm[3]);
    let severity = iogp_runtime::load_config(&config)
        .ok()
        .and_then(|s| s.rules.into_iter().find(|r| r.id == rule))
        .and_then(|r| r.alert.severity);
    let (tr, floor) = tier(severity.as_deref());
    let mut report = json!({
        "rule": rule, "question": qid, "severity": severity, "tier": tr, "floor": floor,
        "tau_bp": tuned.tau_bp, "tuned": tuned.tuned, "note": tuned.note,
        "train": {"answers": train.len(), "groups": groups(&train), "mcc": tuned.mcc, "cm": cm_train},
        "held_out": {"answers": test.len(), "groups": groups(&test), "mcc": m, "cm": cm, "rejected": rejected},
        "would_validate": m >= floor, "holdout": holdout, "seed": seed,
    });
    if write && tuned.tuned {
        bridge.apply_tuned(std::slice::from_ref(&tuned)).map_err(|e| e.to_string())?;
        std::fs::write(dir.join("scored_thresholds.json"), bridge.thresholds_json(std::slice::from_ref(&tuned)))
            .map_err(|e| format!("scored_thresholds.json: {e}"))?;
        let mut b = bundle.clone();
        if b["phone"].is_object() {
            b["phone"]["thresholds"] = json!("scored_thresholds.json");
            std::fs::write(dir.join("bundle.json"), serde_json::to_string_pretty(&b).unwrap_or_default())
                .map_err(|e| format!("bundle.json: {e}"))?;
        }
        report["written"] = json!(dir.join("scored_thresholds.json").display().to_string());
    }
    if let Some(vp) = validation {
        let mut v: Value = match std::fs::read_to_string(vp) {
            Ok(t) => serde_json::from_str(&t).map_err(|e| format!("{}: {e}", vp.display()))?,
            Err(_) => json!({"config": "config.json", "rules": {}}),
        };
        if !v["rules"].is_object() {
            v["rules"] = json!({});
        }
        v["rules"][&rule] = json!({
            "id": rule, "severity": severity, "tier": tr, "floor": floor, "mcc": m, "cm": cm,
            "validated_on": format!("tune-scored: held-out {:.0}% of {} labelled groups (seed {seed}), tau {} bp tuned on the rest",
                                    holdout * 100.0, groups(&mine), tuned.tau_bp),
        });
        std::fs::write(vp, serde_json::to_string_pretty(&v).unwrap_or_default()).map_err(|e| format!("{}: {e}", vp.display()))?;
        report["validation"] = json!(vp.display().to_string());
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = include_str!("../../../tests/golden/config.json");
    const SCORED: &str = include_str!("../../vg360-core/tests/fixtures/scored_phone.json");

    /// 60 clips of 20 frames: possession clips score high, others low, with overlap; deterministic.
    fn labels() -> String {
        let mut x: u64 = 7;
        let mut rnd = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut s = String::new();
        for c in 0..60 {
            let phone = c % 3 == 0;
            for _ in 0..20 {
                let p = if phone { 0.35 + 0.65 * rnd() } else { 0.6 * rnd() };
                s += &json!({"group": format!("CAM-1/clip-{c:03}"), "rule": "PHONE_RA",
                             "scores": {"phone_in_hand": p, "no_phone": 1.0 - p}, "alert": phone})
                .to_string();
                s.push('\n');
            }
        }
        s
    }

    fn bundle_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("vg360-tune-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), CONFIG).unwrap();
        std::fs::write(d.join("scored.json"), SCORED).unwrap();
        std::fs::write(d.join("bundle.json"), json!({"config": "config.json", "phone": {"scored": "scored.json"}}).to_string())
            .unwrap();
        d
    }

    #[test]
    fn split_is_by_group_and_deterministic() {
        let a: Vec<bool> = (0..200).map(|i| held_out(&format!("g{i}"), 1, 0.3)).collect();
        let b: Vec<bool> = (0..200).map(|i| held_out(&format!("g{i}"), 1, 0.3)).collect();
        assert_eq!(a, b);
        let share = a.iter().filter(|x| **x).count() as f64 / 200.0;
        assert!((0.2..0.4).contains(&share), "held-out share {share}");
        assert_ne!(a, (0..200).map(|i| held_out(&format!("g{i}"), 2, 0.3)).collect::<Vec<_>>());
    }

    #[test]
    fn tunes_on_train_groups_scores_held_out_and_writes() {
        let d = bundle_dir("write");
        let vp = d.join("validation.json");
        let r = tune(&d, &labels(), None, None, 0.3, 1, true, Some(&vp)).unwrap();
        assert_eq!(r["rule"], "PHONE_RA");
        assert_eq!(r["tier"], "P3");
        let (tr, te) = (r["train"]["groups"].as_u64().unwrap(), r["held_out"]["groups"].as_u64().unwrap());
        assert_eq!(tr + te, 60);
        let cm: Vec<u64> = r["held_out"]["cm"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
        assert_eq!(cm.iter().sum::<u64>(), r["held_out"]["answers"].as_u64().unwrap());
        let m = r["held_out"]["mcc"].as_f64().unwrap();
        assert!(m > 0.5, "separable-ish data: held-out MCC {m}");
        // thresholds written and wired into bundle.json; the bridge loads them
        let b: Value = serde_json::from_str(&std::fs::read_to_string(d.join("bundle.json")).unwrap()).unwrap();
        assert_eq!(b["phone"]["thresholds"], "scored_thresholds.json");
        let mut set = iogp_runtime::load_config(CONFIG).unwrap();
        let mut br = Bridge::bind(&ScoredConfig::from_json(SCORED).unwrap(), &mut set.rules).unwrap();
        br.load_thresholds(&std::fs::read_to_string(d.join("scored_thresholds.json")).unwrap()).unwrap();
        assert_eq!(br.tau("PHONE_RA", "phone").unwrap() as u64, r["tau_bp"].as_u64().unwrap());
        // validation.json carries the held-out MCC, and the gate reads it
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&vp).unwrap()).unwrap();
        assert_eq!(v["rules"]["PHONE_RA"]["mcc"].as_f64().unwrap(), m);
        let g = crate::gate::Gate::new(CONFIG, Some(&v.to_string()), crate::gate::GateMode::Mcc, &[]).unwrap();
        assert_eq!(g.row("PHONE_RA").unwrap().validated, m >= 0.60);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn refuses_a_split_with_no_held_out_groups() {
        let d = bundle_dir("one-group");
        let one = labels().lines().take(20).collect::<Vec<_>>().join("\n");
        let e = tune(&d, &one, None, None, 0.3, 1, false, None).err().unwrap();
        assert!(e.contains("label more clips"), "{e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn offline_prediction_is_the_runtimes() {
        let sc = ScoredConfig::from_json(SCORED).unwrap();
        let q = &sc.questions[0];
        assert_eq!(alert_side(CONFIG, "PHONE_RA", q).unwrap(), Side::Present);
        let s = |p: f64| [("phone_in_hand".to_string(), p), ("no_phone".to_string(), 1.0 - p)].into();
        assert_eq!(predict(q, Side::Present, 5000, &s(0.5)), Some(true)); // tau <= a
        assert_eq!(predict(q, Side::Present, 5000, &s(0.4999)), Some(false));
        assert_eq!(predict(q, Side::Present, 5000, &[("helmet".to_string(), 1.0)].into()), None);
        assert_eq!(predict(q, Side::Present, 5000, &s(f64::NAN)), None);
    }
}
