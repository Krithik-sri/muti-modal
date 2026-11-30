//! Approval + MCC gate (test_clifford's `vg360-rules` / `vg360-pipeline`): a rule raises an alarm only when
//! it is **armed** — approved in iogp-editor with four-eyes sign-off AND validated with an MCC at or above
//! the floor of its severity (critical → P1 0.85, high → P2 0.75, otherwise P3 0.60). Every other rule runs
//! in **shadow**: evaluated, timed by iogp-runtime, recorded as evidence with `armed: false`, never sounded.
//!
//! * Approval comes from iogp-editor's export: each rule's `version` carries `author`, `approved_by`,
//!   `approved_at` and `text_sha256`. It counts only if there is an approver who is not the author, and the
//!   approved text's SHA-256 is the rule's text now (an edit after approval voids it).
//! * Validation comes from `validation.json` (the notebook's held-out test, or a site's own scoring on
//!   labelled footage): per rule MCC and confusion matrix `[tp, fp, fn, tn]`.
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum GateMode {
    /// approved in iogp-editor AND MCC >= floor (default)
    ApprovalAndMcc,
    /// MCC >= floor only (sites without iogp-editor sign-off yet)
    Mcc,
    /// every rule armed (lab use only)
    Off,
}

impl GateMode {
    pub fn parse(s: &str) -> Result<GateMode, String> {
        match s {
            "approval+mcc" => Ok(GateMode::ApprovalAndMcc),
            "mcc" => Ok(GateMode::Mcc),
            "off" => Ok(GateMode::Off),
            o => Err(format!("[rules] gate = {o:?}: use \"approval+mcc\", \"mcc\" or \"off\"")),
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            GateMode::ApprovalAndMcc => "approval + MCC",
            GateMode::Mcc => "MCC only",
            GateMode::Off => "off (every rule armed)",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct RuleRow {
    pub id: String,
    pub severity: Option<String>,
    pub tier: &'static str,
    pub floor: f64,
    pub mcc: Option<f64>,
    /// [tp, fp, fn, tn]
    pub cm: Option<[u64; 4]>,
    pub version: Option<u64>,
    pub author: Option<String>,
    pub approved_by: Option<String>,
    pub approved_at: Option<String>,
    /// the approved text is the rule's text now
    pub text_ok: Option<bool>,
    pub approved: bool,
    pub validated: bool,
    pub armed: bool,
    pub reason: String,
    /// depends on camera geometry (a zone, or a distance / under relation): suppressed while a calibrated
    /// camera's calibration is unconfirmed or INVALID (Lean `mayEmitZoneAlert`)
    pub geometric: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Gate {
    pub mode: GateMode,
    pub rows: Vec<RuleRow>,
    pub validated_on: Option<String>,
    pub config_sha256: String,
}

pub fn tier(severity: Option<&str>) -> (&'static str, f64) {
    match severity {
        Some("critical") => ("P1", 0.85),
        Some("high") => ("P2", 0.75),
        _ => ("P3", 0.60),
    }
}

fn sha256_hex(b: &[u8]) -> String {
    Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

impl Gate {
    /// `config`: iogp-editor's config.json; `validation`: validation.json (None: nothing validated);
    /// `shadow`: rules forced to shadow by the site.
    pub fn new(config: &str, validation: Option<&str>, mode: GateMode, shadow: &[String]) -> Result<Gate, String> {
        let v: Value = serde_json::from_str(config).map_err(|e| format!("config.json: {e}"))?;
        let val: Value = match validation {
            Some(t) => serde_json::from_str(t).map_err(|e| format!("validation.json: {e}"))?,
            None => Value::Null,
        };
        let forced: BTreeSet<&str> = shadow.iter().map(String::as_str).collect();
        let mut rows = Vec::new();
        for r in v["rules"].as_array().ok_or("config.json: no rules")? {
            let id = r["id"].as_str().unwrap_or("").to_string();
            let severity = r["alert"]["severity"].as_str().map(str::to_string);
            let (tier, floor) = tier(severity.as_deref());
            let ver = &r["version"];
            let s = |k: &str| ver[k].as_str().filter(|x| !x.is_empty()).map(str::to_string);
            let (author, approved_by) = (s("author"), s("approved_by"));
            let text_ok = s("text_sha256").map(|h| h == sha256_hex(r["text"].as_str().unwrap_or("").as_bytes()));
            let four_eyes = approved_by.is_some() && approved_by != author;
            let approved = four_eyes && text_ok != Some(false);
            let rv = &val["rules"][&id];
            let mcc = rv["mcc"].as_f64();
            let cm = rv["cm"].as_array().filter(|a| a.len() == 4).map(|a| [0, 1, 2, 3].map(|i| a[i].as_u64().unwrap_or(0)));
            let validated = mcc.is_some_and(|m| m >= floor);
            let mut why = Vec::new();
            if forced.contains(id.as_str()) {
                why.push("shadow by site setting ([alerts] shadow)".to_string());
            }
            if mode == GateMode::ApprovalAndMcc && !approved {
                why.push(match (&approved_by, text_ok) {
                    (None, _) => "not approved in iogp-editor (draft)".to_string(),
                    (Some(_), Some(false)) => "rule text changed after approval".to_string(),
                    (Some(a), _) if Some(a) == author.as_ref() => "approved by its own author (four-eyes)".to_string(),
                    _ => "not approved".to_string(),
                });
            }
            if mode != GateMode::Off && !validated {
                why.push(match mcc {
                    None => "not validated (no MCC)".to_string(),
                    Some(m) => format!("MCC {m:.3} below the {tier} floor {floor:.2}"),
                });
            }
            let armed = why.is_empty();
            let geometric = r["entities"].as_array().into_iter().flatten().any(|e| e["kind"] == "zone")
                || r["conditions"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|c| c["type"] == "spatial" && matches!(c["relation"].as_str(), Some("near" | "under" | "in")));
            rows.push(RuleRow {
                id,
                severity,
                tier,
                floor,
                mcc,
                cm,
                version: ver["v"].as_u64(),
                author,
                approved_by,
                approved_at: s("approved_at"),
                text_ok,
                approved,
                validated,
                armed,
                reason: if armed { "armed".into() } else { why.join("; ") },
                geometric,
            });
        }
        Ok(Gate {
            mode,
            rows,
            validated_on: val["validated_on"].as_str().map(str::to_string),
            config_sha256: sha256_hex(config.as_bytes()),
        })
    }

    pub fn armed(&self, rule: &str) -> bool {
        self.rows.iter().any(|r| r.id == rule && r.armed)
    }

    pub fn geometric(&self, rule: &str) -> bool {
        self.rows.iter().any(|r| r.id == rule && r.geometric)
    }

    pub fn row(&self, rule: &str) -> Option<&RuleRow> {
        self.rows.iter().find(|r| r.id == rule)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cfg(versions: &[Value]) -> String {
        let texts = ["A rule.", "B rule.", "C rule.", "D rule."];
        json!({"rules": versions.iter().enumerate().map(|(i, v)| json!({
            "id": format!("R{i}"), "text": texts[i], "alert": {"severity": if i == 3 { "medium" } else { "critical" }}, "version": v
        })).collect::<Vec<_>>()})
        .to_string()
    }

    #[test]
    fn four_eyes_text_hash_and_floors() {
        let h = |t: &str| sha256_hex(t.as_bytes());
        let c = cfg(&[
            json!({"v": 3, "author": "ana", "approved_by": "bo", "approved_at": "2026-11-01", "text_sha256": h("A rule.")}),
            json!({"v": 1, "author": "ana", "approved_by": "ana", "text_sha256": h("B rule.")}),
            json!({"v": 2, "author": "ana", "approved_by": "bo", "text_sha256": h("an older text")}),
            json!({"v": 1, "author": "ana", "approved_by": "bo"}),
        ]);
        let v = json!({"rules": {"R0": {"mcc": 0.9}, "R1": {"mcc": 0.95}, "R2": {"mcc": 0.99}, "R3": {"mcc": 0.61}}}).to_string();
        let g = Gate::new(&c, Some(&v), GateMode::ApprovalAndMcc, &[]).unwrap();
        assert!(g.armed("R0"), "{:?}", g.row("R0"));
        assert!(!g.armed("R1") && g.row("R1").unwrap().reason.contains("four-eyes"));
        assert!(!g.armed("R2") && g.row("R2").unwrap().reason.contains("changed after approval"));
        assert!(g.armed("R3"), "medium severity: P3 floor 0.60");
        let g = Gate::new(&c, Some(&json!({"rules": {"R0": {"mcc": 0.84}}}).to_string()), GateMode::ApprovalAndMcc, &[]).unwrap();
        assert!(!g.armed("R0") && g.row("R0").unwrap().reason.contains("below the P1 floor"));
        let g = Gate::new(&c, None, GateMode::Mcc, &[]).unwrap();
        assert!(g.rows.iter().all(|r| !r.armed && r.reason.contains("not validated")));
        let g = Gate::new(&c, None, GateMode::Off, &["R1".into()]).unwrap();
        assert!(g.armed("R0") && !g.armed("R1"));
    }
}
