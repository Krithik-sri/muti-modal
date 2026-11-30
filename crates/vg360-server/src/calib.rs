//! Camera calibrations from `vg360-calib` (the Rust port of the rig-calibration notebook) on a running
//! site: the calibrated camera models ground deck positions, each calibration goes through the Lean-proved
//! lifecycle (PROPOSED → an engineer CONFIRMS in the console; a moved camera → INVALID until a new
//! calibration is proposed and confirmed), and a tamper monitor (5-class tamper + metric deck shift +
//! debounce) watches every calibrated camera. While a camera's calibration is not confirmed, or INVALID,
//! its geometric alerts (rules with a zone or a distance) are recorded but not sounded.
//!
//! ```toml
//! [calibration]
//! dir = "calib"        # vg360-calib's output: twin_cameras.json, reference_<cam>.png, overlay_<cam>.png, deck_coverage.svg
//! tamper_model = "calib/tamper_model.json"   # the notebook's SAM-trained classifier (default: its rule baseline)
//! every_s = 1.0        # tamper check interval per camera
//! tol_m = 0.10         # deck shift that invalidates a calibration
//!
//! [[camera]]
//! name = "RIG7-CAM03"
//! calibration = "CAM-01"   # this camera's id in twin_cameras.json
//! ```
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use vg360_calib::geom::{Cam, M3, V3};
use vg360_calib::guard::{may_emit_zone_alert, CalState, Ev, Gray, Lifecycle, TamperModel, TamperMonitor};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Persisted {
    pub lifecycle: Option<Lifecycle>,
    pub proposed_by: Option<String>,
    pub proposed_at: Option<String>,
    pub confirmed_by: Option<String>,
    pub confirmed_at: Option<String>,
    /// SHA-256 of the record that was proposed / confirmed
    pub record_sha256: Option<String>,
}

pub struct CalCamera {
    /// id in twin_cameras.json
    pub id: String,
    pub record: Value,
    pub cam: Cam,
    pub p: Persisted,
    pub last: Option<Value>,
    monitor: Option<TamperMonitor>,
    next_check: f64,
}

pub struct Calibrations {
    pub dir: PathBuf,
    pub state_file: PathBuf,
    pub site: Value,
    pub cameras: Mutex<BTreeMap<String, CalCamera>>,
    pub every_s: f64,
    pub model_label: String,
}

fn sha256_hex(b: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

pub fn now_iso() -> String {
    // seconds since the epoch, UTC, without a date library
    let s = crate::now() as i64;
    let (d, r) = (s.div_euclid(86400), s.rem_euclid(86400));
    let (y, m, dd) = civil_from_days(d);
    format!("{y:04}-{m:02}-{dd:02}T{:02}:{:02}:{:02}Z", r / 3600, r % 3600 / 60, r % 60)
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + if m <= 2 { 1 } else { 0 }, m, d)
}

/// The calibrated camera of a `vg360.twin-cameras/v1` record.
pub fn cam_from_record(r: &Value) -> Result<Cam, String> {
    let c = &r["calibration"];
    let f = c["intrinsics"]["f_px"].as_f64().ok_or("intrinsics.f_px")?;
    let rr = &c["extrinsics"]["R_world_to_camera"];
    let p = &c["extrinsics"]["position_m"];
    let n = |v: &Value| v.as_f64().ok_or("number");
    Ok(Cam {
        f,
        r: M3::from_fn(|i, j| rr[i][j].as_f64().unwrap_or(f64::NAN)),
        c: V3::new(n(&p[0])?, n(&p[1])?, n(&p[2])?),
        size: (c["image_size"][0].as_u64().ok_or("image_size")? as u32, c["image_size"][1].as_u64().ok_or("image_size")? as u32),
    })
}

impl Calibrations {
    /// `links`: (site camera name, calibration id).
    pub fn load(
        dir: &Path,
        model: Option<&Path>,
        links: &[(String, String)],
        state_dir: &Path,
        every_s: f64,
        tol_m: f64,
    ) -> Result<Calibrations, String> {
        let p = dir.join("twin_cameras.json");
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?)
            .map_err(|e| format!("{}: {e}", p.display()))?;
        if v["schema"] != "vg360.twin-cameras/v1" {
            return Err(format!("{}: expected schema vg360.twin-cameras/v1", p.display()));
        }
        let tm: Option<TamperModel> = match model {
            Some(m) => Some(
                serde_json::from_str(&std::fs::read_to_string(m).map_err(|e| format!("{}: {e}", m.display()))?)
                    .map_err(|e| format!("{}: {e}", m.display()))?,
            ),
            None => None,
        };
        let model_label = match &tm {
            Some(m) => format!(
                "SAM-trained 5-class classifier from the notebook (its synthetic test: 5-class MCC {}, debounced tamper MCC {}, {} false-alarm episodes)",
                m.report["mcc_5class"], m.report["mcc_tamper_debounced"], m.report["false_alarm_episodes"]
            ),
            None => "rule baseline (no tamper_model.json)".into(),
        };
        let state_file = state_dir.join("calibration.json");
        let saved: BTreeMap<String, Persisted> =
            std::fs::read_to_string(&state_file).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        // deck bounds for the metric shift test
        let mut bounds = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for c in v["cameras"].as_object().into_iter().flatten().map(|(_, c)| c) {
            for poly in c["coverage"]["fov_polygon_plan_m"]["coordinates"].as_array().into_iter().flatten() {
                for q in poly.as_array().into_iter().flatten().flat_map(|r| r.as_array().into_iter().flatten()) {
                    if let (Some(x), Some(y)) = (q[0].as_f64(), q[1].as_f64()) {
                        bounds = [bounds[0].min(x), bounds[1].min(y), bounds[2].max(x), bounds[3].max(y)];
                    }
                }
            }
        }
        if !bounds[0].is_finite() {
            bounds = [-30.0, -30.0, 30.0, 30.0];
        }
        let mut cams = BTreeMap::new();
        for (name, id) in links {
            let rec = v["cameras"][id].clone();
            if rec.is_null() {
                return Err(format!("camera {name:?}: calibration {id:?} is not in {}", p.display()));
            }
            let cam = cam_from_record(&rec).map_err(|e| format!("calibration {id}: {e}"))?;
            let rec_sha = sha256_hex(serde_json::to_string(&rec).unwrap().as_bytes());
            let mut ps = saved.get(name).cloned().unwrap_or_default();
            if ps.record_sha256.as_deref() != Some(&rec_sha) {
                // a new calibration file: propose it (unless it needs review); its confirmation is pending
                let needs_review = rec["calibration"]["state"] == "NEEDS_REVIEW";
                let lc = ps.lifecycle.unwrap_or(Lifecycle { state: CalState::Invalid, pending: false });
                ps = Persisted {
                    lifecycle: Some(if needs_review { lc } else { lc.step(Ev::Propose) }),
                    proposed_by: (!needs_review).then(|| "vg360-calib".into()),
                    proposed_at: (!needs_review).then(now_iso),
                    confirmed_by: None,
                    confirmed_at: None,
                    record_sha256: Some(rec_sha),
                };
            }
            let reference = dir.join(format!("reference_{id}.png"));
            let monitor = match image::open(&reference) {
                Ok(img) => {
                    let g = img.to_luma8();
                    let range = rec["coverage"]["max_detection_range_m"].as_f64().unwrap_or(60.0);
                    Some(TamperMonitor::new(
                        tm.clone(),
                        cam.clone(),
                        &Gray { w: g.width() as usize, h: g.height() as usize, d: g.into_raw() },
                        bounds,
                        range,
                        tol_m,
                    ))
                }
                Err(_) => None,
            };
            cams.insert(
                name.clone(),
                CalCamera { id: id.clone(), record: rec, cam, p: ps, last: None, monitor, next_check: 0.0 },
            );
        }
        let c = Calibrations {
            dir: dir.to_path_buf(),
            state_file,
            site: v["site"].clone(),
            cameras: Mutex::new(cams),
            every_s,
            model_label,
        };
        c.save();
        Ok(c)
    }

    pub fn save(&self) {
        let m: BTreeMap<String, Persisted> = self.cameras.lock().unwrap().iter().map(|(k, c)| (k.clone(), c.p.clone())).collect();
        if let Some(d) = self.state_file.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(&self.state_file, serde_json::to_string_pretty(&m).unwrap());
    }

    /// The runtime camera model and its image size, for deck grounding.
    pub fn runtime_camera(&self, name: &str) -> Option<(vg360_geom::camera::Camera, (u32, u32))> {
        self.cameras.lock().unwrap().get(name).map(|c| (c.cam.to_runtime(), c.cam.size))
    }

    /// Whether geometric alerts of this camera may sound: calibration confirmed and not INVALID (Lean
    /// `mayEmitZoneAlert`). None: the camera is not under calibration management.
    pub fn zone_ok(&self, name: &str) -> Option<(bool, String)> {
        let g = self.cameras.lock().unwrap();
        let c = g.get(name)?;
        let lc = c.p.lifecycle.unwrap_or(Lifecycle { state: CalState::Invalid, pending: false });
        Some(if c.p.confirmed_by.is_none() {
            (false, "calibration not confirmed by an engineer".into())
        } else if !may_emit_zone_alert(lc.state) {
            (false, "calibration INVALID (camera moved): recalibrate and confirm".into())
        } else {
            (true, String::new())
        })
    }

    /// One frame of a calibrated camera: every `every_s`, a tamper check; returns the check and, when
    /// the lifecycle changed (state, or a pending proposal voided), (from, to).
    pub fn observe(
        &self,
        name: &str,
        rgb: &vg360_engine::vg360_core::imageops::Rgb,
        t: f64,
    ) -> Option<(Value, Option<(Lifecycle, Lifecycle)>)> {
        let mut g = self.cameras.lock().unwrap();
        let c = g.get_mut(name)?;
        if t < c.next_check || c.monitor.is_none() {
            return None;
        }
        c.next_check = t + self.every_s;
        let gray: Vec<u8> = rgb
            .data
            .chunks_exact(3)
            .map(|p| ((p[0] as u32 * 299 + p[1] as u32 * 587 + p[2] as u32 * 114 + 500) / 1000) as u8)
            .collect();
        let mut full = Gray { w: rgb.w, h: rgb.h, d: gray };
        if (rgb.w as u32, rgb.h as u32) != c.cam.size {
            // frames at another resolution than the calibration: compare at the calibration's
            let g2 = image::imageops::resize(
                &image::GrayImage::from_raw(rgb.w as u32, rgb.h as u32, full.d.clone()).unwrap(),
                c.cam.size.0,
                c.cam.size.1,
                image::imageops::FilterType::Triangle,
            );
            full = Gray { w: c.cam.size.0 as usize, h: c.cam.size.1 as usize, d: g2.into_raw() };
        }
        let chk = c.monitor.as_mut().unwrap().step(&full);
        let before = c.p.lifecycle.unwrap_or(Lifecycle { state: CalState::Invalid, pending: false });
        let after = before.step(Ev::Observe(chk.observation));
        c.p.lifecycle = Some(after);
        let v = json!({"t": t, "check": chk, "state": after.state.label(), "pending": after.pending});
        c.last = Some(v.clone());
        let changed = (after != before).then_some((before, after));
        if after.state == CalState::Invalid && before.state != CalState::Invalid {
            c.p.confirmed_by = None;
            c.p.confirmed_at = None;
        }
        drop(g);
        if changed.is_some() {
            self.save();
        }
        Some((v, changed))
    }

    /// An engineer proposes the current calibration again (after re-running vg360-calib, or after the
    /// camera was put back and the overlay checked).
    pub fn propose(&self, name: &str, who: &str) -> Result<Value, String> {
        let mut g = self.cameras.lock().unwrap();
        let c = g.get_mut(name).ok_or(format!("no calibrated camera {name:?}"))?;
        if c.record["calibration"]["state"] == "NEEDS_REVIEW" {
            return Err(format!(
                "{name}: the calibration needs review ({}); re-run vg360-calib",
                c.record["calibration"]["quality"]["review_reasons"]
            ));
        }
        let lc = c.p.lifecycle.unwrap_or(Lifecycle { state: CalState::Invalid, pending: false }).step(Ev::Propose);
        c.p.lifecycle = Some(lc);
        c.p.proposed_by = Some(who.into());
        c.p.proposed_at = Some(now_iso());
        let v = json!({"camera": name, "calibration": c.id, "proposed_by": who, "record_sha256": c.p.record_sha256});
        drop(g);
        self.save();
        Ok(v)
    }

    /// An engineer confirms a pending proposal (Lean `confirm`): state OK, geometric alerts may sound.
    /// The confirmer must not be the person who proposed it (four eyes).
    pub fn confirm(&self, name: &str, who: &str) -> Result<Value, String> {
        let mut g = self.cameras.lock().unwrap();
        let c = g.get_mut(name).ok_or(format!("no calibrated camera {name:?}"))?;
        let lc = c.p.lifecycle.unwrap_or(Lifecycle { state: CalState::Invalid, pending: false });
        if !lc.pending {
            return Err(format!("{name}: no pending calibration proposal to confirm"));
        }
        if c.p.proposed_by.as_deref() == Some(who) {
            return Err(format!("{name}: proposed by {who}; another engineer must confirm (four eyes)"));
        }
        c.p.lifecycle = Some(lc.step(Ev::Confirm));
        c.p.confirmed_by = Some(who.into());
        c.p.confirmed_at = Some(now_iso());
        let overlay = std::fs::read(self.dir.join(format!("overlay_{}.png", c.id))).ok().map(|b| sha256_hex(&b));
        let v = json!({"camera": name, "calibration": c.id, "engineer": who, "record_sha256": c.p.record_sha256, "overlay_sha256": overlay});
        drop(g);
        self.save();
        Ok(v)
    }

    pub fn file(&self, name: &str) -> Option<PathBuf> {
        // only vg360-calib's own artefacts
        let ok = name == "deck_coverage.svg"
            || ((name.starts_with("overlay_") || name.starts_with("reference_"))
                && name.ends_with(".png")
                && !name.contains(['/', '\\'])
                && !name.contains(".."));
        ok.then(|| self.dir.join(name)).filter(|p| p.exists())
    }
}
