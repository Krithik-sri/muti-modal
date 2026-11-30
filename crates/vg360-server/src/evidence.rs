//! Evidence for every alert: a JPEG snapshot of the frame it was raised on, kept under
//! `<state>/evidence/<incident>.jpg`, its SHA-256 in the alert, and — when vesdb is configured — a
//! tamper-evident incident in vesdb (test_clifford's `vg360-evidence`: `hazard-detected` + `alert-raised`
//! in one never-repeated write, signed receipts, offline bundles), plus the deployment's provenance
//! (rule set, models) and camera-guard / calibration changes. vesdb is written from its own thread so a
//! slow or unreachable vesdb never stalls the cameras; with a spool file, writes made while it is down are
//! replayed later, exactly once.
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::Mutex;
use vg360_evidence::{sha256_hex, Outcome, Vesdb};

enum Job {
    Incident { id: String, hazard: Value, alert: Value },
    Camera { camera: String, ty: String, data: Value },
    Provenance { config_sha256: String, rules: Vec<String>, models: Vec<(String, String, Value)> },
}

pub struct Evidence {
    pub dir: PathBuf,
    pub vesdb: Option<String>,
    tx: Option<Mutex<mpsc::Sender<Job>>>,
    pub log: Mutex<Vec<Value>>,
}

impl Evidence {
    /// `vesdb`: from `[evidence]` in site.toml or the environment (`VG360_VESDB_URL`, `VG360_VESDB_WRITE_TOKEN`,
    /// `VG360_VESDB_AUDIT_TOKEN`, `VG360_RIG`, `VG360_VESDB_SPOOL`). Tokens never come from the repository.
    pub fn new(dir: PathBuf, vesdb: Option<Vesdb>) -> Evidence {
        let _ = std::fs::create_dir_all(&dir);
        let base = vesdb.as_ref().map(|v| format!("{} (rig {})", v.base, v.rig));
        let tx = vesdb.map(|v| {
            let (tx, rx) = mpsc::channel::<Job>();
            std::thread::Builder::new()
                .name("vg360 vesdb".into())
                .spawn(move || {
                    let _ = v.flush_spool();
                    for j in rx {
                        let r = match j {
                            Job::Incident { id, hazard, alert } => v.incident(&id, hazard, alert).map(|o| (id, o)),
                            Job::Camera { camera, ty, data } => v.camera_event(&camera, &ty, data).map(|o| (camera, o)),
                            Job::Provenance { config_sha256, rules, models } => {
                                let r = v.ruleset_deployed(&config_sha256, &rules, None);
                                for (name, sha, extra) in models {
                                    let _ = v.model_deployed(&name, &sha, extra);
                                }
                                r.map(|o| ("provenance".to_string(), o))
                            }
                        };
                        match r {
                            Ok((what, Outcome::Spooled)) => eprintln!("vesdb unreachable: {what} spooled"),
                            Ok(_) => {}
                            Err(e) => eprintln!("vesdb: {e}"),
                        }
                        let _ = v.flush_spool();
                    }
                })
                .ok();
            Mutex::new(tx)
        });
        Evidence { dir, vesdb: base, tx, log: Mutex::new(Vec::new()) }
    }

    fn send(&self, j: Job) {
        if let Some(tx) = &self.tx {
            let _ = tx.lock().unwrap().send(j);
        }
    }

    pub fn snapshot_path(&self, incident: &str) -> Option<PathBuf> {
        let ok = !incident.is_empty() && incident.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
        ok.then(|| self.dir.join(format!("{incident}.jpg")))
    }

    /// Record one raised alert. Returns (incident id, snapshot SHA-256).
    pub fn incident(&self, camera: &str, event: &Value, hazard_extra: Value, jpeg: &[u8], armed: bool) -> (String, String) {
        let subject = event["subject"].as_str().unwrap_or("scene");
        let t = event["t"].as_f64().unwrap_or(0.0);
        let id: String =
            format!("{camera}-{}-{subject}-{}", event["rule"].as_str().unwrap_or("rule"), (t * 1000.0).round() as i64)
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || "-_.".contains(c) { c } else { '_' })
                .collect();
        let sha = sha256_hex(jpeg);
        if let Some(p) = self.snapshot_path(&id) {
            let _ = std::fs::write(p, jpeg);
        }
        let mut hazard = json!({"camera": camera, "rule": event["rule"], "subject": subject, "t": t, "frame_sha256": sha});
        if let (Some(h), Some(x)) = (hazard.as_object_mut(), hazard_extra.as_object()) {
            h.extend(x.clone());
        }
        let alert = json!({"rule": event["rule"], "alert": event["alert"], "lsr": event["lsr"], "severity": event["severity"],
                           "proof": event["proof"], "armed": armed});
        {
            let mut l = self.log.lock().unwrap();
            l.push(json!({"incident": id, "hazard": hazard, "alert": alert}));
            let n = l.len();
            if n > 500 {
                l.drain(..n - 500);
            }
        }
        self.send(Job::Incident { id: id.clone(), hazard, alert });
        (id, sha)
    }

    pub fn camera_event(&self, camera: &str, ty: &str, data: Value) {
        self.send(Job::Camera { camera: camera.into(), ty: ty.into(), data });
    }

    pub fn provenance(&self, config_json: &str, rules: Vec<String>, models: Vec<(String, String, Value)>) {
        self.send(Job::Provenance { config_sha256: sha256_hex(config_json.as_bytes()), rules, models });
    }
}

/// SHA-256 of a model's IR (xml + bin).
pub fn model_sha(xml: &std::path::Path) -> String {
    let mut b = std::fs::read(xml).unwrap_or_default();
    b.extend(std::fs::read(xml.with_extension("bin")).unwrap_or_default());
    sha256_hex(&b)
}
