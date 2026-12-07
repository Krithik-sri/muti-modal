//! Camera calibrations from `vg360-calib` (the Rust port of the rig-calibration notebook) on a running
//! site: the calibrated camera models ground deck positions, each calibration goes through the Lean-proved
//! lifecycle (PROPOSED → an engineer CONFIRMS in the console; a moved camera → INVALID until a new
//! calibration is proposed and confirmed), and a tamper monitor (5-class tamper + metric deck shift +
//! debounce) watches every calibrated camera. While a camera's calibration is not confirmed, or INVALID,
//! or the camera is not watched (no reference image), its geometric alerts (rules with a zone or a
//! distance) are recorded but not sounded.
//!
//! * A record vg360-calib marked NEEDS_REVIEW is never pending and cannot be proposed or confirmed.
//! * *Propose again* re-reads the camera's record, reference image and overlay from `dir`, so a re-run of
//!   vg360-calib is picked up without a restart; the SHA-256 of the record, overlay and reference are
//!   kept with the proposal, and a confirmation is refused if any of those files changed since.
//! * The tamper monitor's clock is the server's (`crate::now()`), never a client's.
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
use std::sync::{Mutex, MutexGuard};
use vg360_calib::geom::{Cam, M3, V3};
use vg360_calib::guard::{may_emit_zone_alert, CalState, Ev, Gray, Lifecycle, TamperModel, TamperMonitor};
use vg360_engine::lens::RadialLens;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Persisted {
    pub lifecycle: Option<Lifecycle>,
    pub proposed_by: Option<String>,
    pub proposed_at: Option<String>,
    pub confirmed_by: Option<String>,
    pub confirmed_at: Option<String>,
    /// SHA-256 of the record that was proposed / confirmed
    pub record_sha256: Option<String>,
    /// SHA-256 of `overlay_<id>.png` when the calibration was proposed
    #[serde(default)]
    pub overlay_sha256: Option<String>,
    /// SHA-256 of `reference_<id>.png` when the calibration was proposed
    #[serde(default)]
    pub reference_sha256: Option<String>,
}

pub struct CalCamera {
    /// id in twin_cameras.json
    pub id: String,
    pub record: Value,
    pub cam: Cam,
    /// radial lens of the record (raw pixels are undistorted before grounding); None: pinhole
    pub lens: Option<RadialLens>,
    pub p: Persisted,
    pub last: Option<Value>,
    /// why the tamper monitor does not watch this camera (None: watched)
    pub unmonitored: Option<String>,
    monitor: Option<TamperMonitor>,
    /// the monitor is out of the lock for a check
    busy: bool,
    /// bumped whenever the camera is re-loaded from disk: a check started before is dropped
    generation: u64,
    next_check: f64,
}

pub struct Calibrations {
    pub dir: PathBuf,
    pub state_file: PathBuf,
    /// `site` of twin_cameras.json (deck coverage)
    pub site: Mutex<Value>,
    /// `report` of twin_cameras.json (reference tag, held-out tags, `ga_skipped`)
    pub report: Mutex<Value>,
    pub cameras: Mutex<BTreeMap<String, CalCamera>>,
    pub every_s: f64,
    pub model_label: String,
    model: Option<TamperModel>,
    tol_m: f64,
    /// serialises snapshot + write of the state file
    save_lock: Mutex<()>,
}

/// Poison-tolerant lock: a panic elsewhere must not take every calibrated camera down with it.
pub fn lk<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn sha256_hex(b: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

fn file_sha(p: &Path) -> Option<String> {
    std::fs::read(p).ok().map(|b| sha256_hex(&b))
}

fn record_sha(rec: &Value) -> String {
    sha256_hex(serde_json::to_string(rec).unwrap_or_default().as_bytes())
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

/// The calibrated camera of a `vg360.twin-cameras/v1` record. Strict: a missing or non-finite number, or
/// a `R_world_to_camera` that is not a 3 × 3 proper rotation (|RᵀR − I| < 1e-3, det ≈ +1), is an error.
///
/// `intrinsics.distortion` is `"none"` (or absent: old records) or `{"model":"radial","k1":..,"k2":..}`
/// (OpenCV convention about the image centre, `source` informative); any other model is an error, because
/// the deck points of raw pixels would be wrong.
pub fn cam_from_record(r: &Value) -> Result<(Cam, Option<RadialLens>), String> {
    let c = &r["calibration"];
    let num = |v: &Value, what: &str| -> Result<f64, String> {
        v.as_f64().filter(|x| x.is_finite()).ok_or(format!("{what}: expected a finite number, got {v}"))
    };
    let f = num(&c["intrinsics"]["f_px"], "intrinsics.f_px")?;
    if f <= 0.0 {
        return Err(format!("intrinsics.f_px: {f} must be more than 0"));
    }
    let rr = &c["extrinsics"]["R_world_to_camera"];
    let rows = rr.as_array().filter(|a| a.len() == 3).ok_or("extrinsics.R_world_to_camera: expected 3 rows")?;
    let mut m = [[0.0; 3]; 3];
    for (i, row) in rows.iter().enumerate() {
        let row =
            row.as_array().filter(|a| a.len() == 3).ok_or(format!("extrinsics.R_world_to_camera row {i}: expected 3 numbers"))?;
        for (j, x) in row.iter().enumerate() {
            m[i][j] = num(x, &format!("extrinsics.R_world_to_camera[{i}][{j}]"))?;
        }
    }
    let rm = M3::from_fn(|i, j| m[i][j]);
    let dev = (rm.transpose() * rm - M3::identity()).abs().max();
    let det = rm.determinant();
    if dev >= 1e-3 || (det - 1.0).abs() >= 1e-3 {
        return Err(format!(
            "extrinsics.R_world_to_camera is not a rotation (|RᵀR − I| = {dev:.2e}, det = {det:.4}): re-run vg360-calib"
        ));
    }
    let p = &c["extrinsics"]["position_m"];
    let pos = |i: usize| num(&p[i], &format!("extrinsics.position_m[{i}]"));
    let side = |i: usize| -> Result<u32, String> {
        c["image_size"][i]
            .as_u64()
            .filter(|&s| s > 0 && s <= u32::MAX as u64)
            .map(|s| s as u32)
            .ok_or(format!("image_size[{i}]: expected a positive integer"))
    };
    let size = (side(0)?, side(1)?);
    let lens = match &c["intrinsics"]["distortion"] {
        Value::Null => None,
        Value::String(s) if s == "none" => None,
        d @ Value::Object(_) => {
            if d["model"] != "radial" {
                return Err(format!("intrinsics.distortion.model: {} is not supported (only \"radial\")", d["model"]));
            }
            let k1 = num(&d["k1"], "intrinsics.distortion.k1")?;
            let k2 = num(&d["k2"], "intrinsics.distortion.k2")?;
            // centre = the image centre: where the calibrator puts the principal point
            let cx = c["intrinsics"]["cx"].as_f64().filter(|x| x.is_finite()).unwrap_or(size.0 as f64 / 2.0);
            let cy = c["intrinsics"]["cy"].as_f64().filter(|x| x.is_finite()).unwrap_or(size.1 as f64 / 2.0);
            Some(RadialLens { k1, k2, cx, cy, f })
        }
        other => return Err(format!("intrinsics.distortion: expected \"none\" or a radial lens object, got {other}")),
    };
    Ok((Cam { f, r: rm, c: V3::new(pos(0)?, pos(1)?, pos(2)?), size }, lens))
}

/// vg360-calib's `twin_cameras.json` in `dir`.
fn read_twin(dir: &Path) -> Result<Value, String> {
    let p = dir.join("twin_cameras.json");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?)
        .map_err(|e| format!("{}: {e}", p.display()))?;
    if v["schema"] != "vg360.twin-cameras/v1" {
        return Err(format!("{}: expected schema vg360.twin-cameras/v1", p.display()));
    }
    Ok(v)
}

/// Deck bounds for the metric shift test: the cameras' FOV polygons.
fn deck_bounds(v: &Value) -> [f64; 4] {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for c in v["cameras"].as_object().into_iter().flatten().map(|(_, c)| c) {
        for poly in c["coverage"]["fov_polygon_plan_m"]["coordinates"].as_array().into_iter().flatten() {
            for q in poly.as_array().into_iter().flatten().flat_map(|r| r.as_array().into_iter().flatten()) {
                if let (Some(x), Some(y)) = (q[0].as_f64(), q[1].as_f64()) {
                    b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
                }
            }
        }
    }
    if b[0].is_finite() {
        b
    } else {
        [-30.0, -30.0, 30.0, 30.0]
    }
}

fn needs_review(rec: &Value) -> bool {
    rec["calibration"]["state"] == "NEEDS_REVIEW"
}

fn lifecycle(p: &Persisted) -> Lifecycle {
    p.lifecycle.unwrap_or(Lifecycle { state: CalState::Invalid, pending: false })
}

/// One camera as read from disk: its record, model, reference + monitor, and the files' hashes.
struct Loaded {
    record: Value,
    cam: Cam,
    lens: Option<RadialLens>,
    monitor: Option<TamperMonitor>,
    unmonitored: Option<String>,
    record_sha: String,
    overlay_sha: Option<String>,
    reference_sha: Option<String>,
}

fn load_camera(
    dir: &Path,
    v: &Value,
    name: &str,
    id: &str,
    model: &Option<TamperModel>,
    bounds: [f64; 4],
    tol_m: f64,
) -> Result<Loaded, String> {
    let rec = v["cameras"][id].clone();
    if rec.is_null() {
        return Err(format!("camera {name:?}: calibration {id:?} is not in {}", dir.join("twin_cameras.json").display()));
    }
    let (cam, lens) = cam_from_record(&rec).map_err(|e| format!("calibration {id}: {e}"))?;
    let reference = dir.join(format!("reference_{id}.png"));
    // hash exactly the bytes the monitor's reference is decoded from
    let (monitor, unmonitored, reference_sha) = match std::fs::read(&reference) {
        Ok(bytes) => {
            let sha = sha256_hex(&bytes);
            match image::load_from_memory(&bytes) {
                Ok(img) => {
                    let g = img.to_luma8();
                    let range = rec["coverage"]["max_detection_range_m"].as_f64().unwrap_or(60.0);
                    let m = TamperMonitor::new(
                        model.clone(),
                        cam.clone(),
                        &Gray { w: g.width() as usize, h: g.height() as usize, d: g.into_raw() },
                        bounds,
                        range,
                        tol_m,
                    );
                    (Some(m), None, Some(sha))
                }
                Err(e) => (None, Some(format!("{}: {e}", reference.display())), Some(sha)),
            }
        }
        Err(e) => (None, Some(format!("{}: {e}", reference.display())), None),
    };
    if let Some(why) = &unmonitored {
        eprintln!(
            "warning: camera {name} (calibration {id}) is NOT watched by the tamper monitor: {why}; its geometric alerts stay muted and its calibration cannot be confirmed"
        );
    }
    Ok(Loaded {
        record_sha: record_sha(&rec),
        overlay_sha: file_sha(&dir.join(format!("overlay_{id}.png"))),
        record: rec,
        cam,
        lens,
        monitor,
        unmonitored,
        reference_sha,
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
        let v = read_twin(dir)?;
        let tm: Option<TamperModel> = match model {
            Some(m) => Some(
                TamperModel::from_json(&std::fs::read_to_string(m).map_err(|e| format!("{}: {e}", m.display()))?)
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
        let saved: BTreeMap<String, Persisted> = match std::fs::read_to_string(&state_file) {
            Ok(t) => serde_json::from_str(&t).map_err(|e| format!("{}: {e}", state_file.display()))?,
            Err(_) => BTreeMap::new(),
        };
        let bounds = deck_bounds(&v);
        let mut cams = BTreeMap::new();
        for (name, id) in links {
            let l = load_camera(dir, &v, name, id, &tm, bounds, tol_m)?;
            let review = needs_review(&l.record);
            let mut ps = saved.get(name).cloned().unwrap_or_default();
            if ps.record_sha256.as_deref() != Some(&l.record_sha) {
                // a new calibration file: proposed by vg360-calib (unless it needs review); not confirmed
                let lc = lifecycle(&ps);
                ps = Persisted {
                    lifecycle: Some(if review { lc } else { lc.step(Ev::Propose) }),
                    proposed_by: (!review).then(|| "vg360-calib".into()),
                    proposed_at: (!review).then(now_iso),
                    confirmed_by: None,
                    confirmed_at: None,
                    record_sha256: Some(l.record_sha.clone()),
                    overlay_sha256: l.overlay_sha.clone(),
                    reference_sha256: l.reference_sha.clone(),
                };
            } else if lifecycle(&ps).pending && ps.overlay_sha256.is_none() && ps.reference_sha256.is_none() {
                // a proposal saved before the files were hashed: bind it to the files as they are now
                ps.overlay_sha256 = l.overlay_sha.clone();
                ps.reference_sha256 = l.reference_sha.clone();
            }
            if review {
                // a record that needs review is never pending nor confirmed, whatever an earlier run left behind
                let lc = lifecycle(&ps);
                ps.lifecycle = Some(Lifecycle { pending: false, ..lc });
                ps.confirmed_by = None;
                ps.confirmed_at = None;
            }
            cams.insert(
                name.clone(),
                CalCamera {
                    id: id.clone(),
                    record: l.record,
                    cam: l.cam,
                    lens: l.lens,
                    p: ps,
                    last: None,
                    unmonitored: l.unmonitored,
                    monitor: l.monitor,
                    busy: false,
                    generation: 0,
                    next_check: 0.0,
                },
            );
        }
        let c = Calibrations {
            dir: dir.to_path_buf(),
            state_file,
            site: Mutex::new(v["site"].clone()),
            report: Mutex::new(v["report"].clone()),
            cameras: Mutex::new(cams),
            every_s,
            model_label,
            model: tm,
            tol_m,
            save_lock: Mutex::new(()),
        };
        c.save();
        Ok(c)
    }

    /// The calibrated cameras (poison-tolerant).
    pub fn cams(&self) -> MutexGuard<'_, BTreeMap<String, CalCamera>> {
        lk(&self.cameras)
    }

    /// Write the lifecycle of every camera to the state file. Snapshot and write happen under one lock,
    /// through a temporary file renamed over the old one, so an older snapshot never replaces a newer one
    /// and a crash never leaves half a file.
    pub fn save(&self) {
        let _w = lk(&self.save_lock);
        let m: BTreeMap<String, Persisted> = self.cams().iter().map(|(k, c)| (k.clone(), c.p.clone())).collect();
        if let Some(d) = self.state_file.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let text = match serde_json::to_string_pretty(&m) {
            Ok(t) => t,
            Err(e) => return eprintln!("calibration state: {e}"),
        };
        let tmp = self.state_file.with_extension("json.tmp");
        if let Err(e) = std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, &self.state_file)) {
            eprintln!("calibration state {}: {e}", self.state_file.display());
        }
    }

    /// The runtime camera model and its image size, for deck grounding.
    pub fn runtime_camera(&self, name: &str) -> Option<(vg360_geom::camera::Camera, (u32, u32))> {
        self.cams().get(name).map(|c| (c.cam.to_runtime(), c.cam.size))
    }

    /// The lens of the camera's calibration, if it has one (see [`RadialLens`]).
    pub fn runtime_lens(&self, name: &str) -> Option<RadialLens> {
        self.cams().get(name).and_then(|c| c.lens)
    }

    /// Whether geometric alerts of this camera may sound: calibration confirmed, not INVALID (Lean
    /// `mayEmitZoneAlert`), and watched by the tamper monitor. None: not under calibration management.
    pub fn zone_ok(&self, name: &str) -> Option<(bool, String)> {
        let g = self.cams();
        let c = g.get(name)?;
        let lc = lifecycle(&c.p);
        Some(if c.p.confirmed_by.is_none() {
            (false, "calibration not confirmed by an engineer".into())
        } else if !may_emit_zone_alert(lc.state) {
            (false, "calibration INVALID (camera moved or view lost): recalibrate and confirm".into())
        } else if let Some(why) = &c.unmonitored {
            (false, format!("camera not watched by the tamper monitor ({why})"))
        } else {
            (true, String::new())
        })
    }

    /// One frame of a calibrated camera: every `every_s` of **server** time, a tamper check; returns the
    /// check and, when the lifecycle changed (state, or a pending proposal voided), (from, to). The
    /// feature matching runs outside the cameras lock.
    pub fn observe(
        &self,
        name: &str,
        rgb: &vg360_engine::vg360_core::imageops::Rgb,
    ) -> Option<(Value, Option<(Lifecycle, Lifecycle)>)> {
        self.observe_at(name, rgb, crate::now())
    }

    fn observe_at(
        &self,
        name: &str,
        rgb: &vg360_engine::vg360_core::imageops::Rgb,
        now: f64,
    ) -> Option<(Value, Option<(Lifecycle, Lifecycle)>)> {
        let (mut monitor, size, generation) = {
            let mut g = self.cams();
            let c = g.get_mut(name)?;
            if now < c.next_check || c.busy {
                return None;
            }
            let m = c.monitor.take()?;
            c.busy = true;
            c.next_check = now + self.every_s;
            (m, c.cam.size, c.generation)
        };
        let chk = to_gray(rgb, size).map(|full| monitor.step(&full));
        let mut g = self.cams();
        let c = g.get_mut(name)?;
        if c.generation != generation {
            // re-loaded from disk meanwhile: this check was against the old reference
            return None;
        }
        c.monitor = Some(monitor);
        c.busy = false;
        let chk = chk?;
        let before = lifecycle(&c.p);
        let after = before.step(Ev::Observe(chk.observation));
        c.p.lifecycle = Some(after);
        let v = json!({"t": now, "check": chk, "state": after.state.label(), "pending": after.pending});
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

    /// An engineer proposes the camera's calibration (after re-running vg360-calib, or after the camera
    /// was put back and the overlay checked). The record, reference and overlay are re-read from disk
    /// first, and their hashes kept with the proposal. Returns the evidence and whether the calibration
    /// on disk differs from the one the server had (a re-run): its model and reference were replaced.
    pub fn propose(&self, name: &str, who: &str) -> Result<(Value, bool), String> {
        let id = self.cams().get(name).map(|c| c.id.clone()).ok_or(format!("no calibrated camera {name:?}"))?;
        let v = read_twin(&self.dir)?;
        let l = load_camera(&self.dir, &v, name, &id, &self.model, deck_bounds(&v), self.tol_m)?;
        if needs_review(&l.record) {
            return Err(format!(
                "{name}: the calibration in {} needs review ({}); re-run vg360-calib",
                self.dir.join("twin_cameras.json").display(),
                l.record["calibration"]["quality"]["review_reasons"]
            ));
        }
        let mut g = self.cams();
        let c = g.get_mut(name).ok_or(format!("no calibrated camera {name:?}"))?;
        let changed = c.p.record_sha256.as_deref() != Some(&l.record_sha) || c.p.reference_sha256 != l.reference_sha;
        c.record = l.record;
        c.cam = l.cam;
        c.lens = l.lens;
        c.monitor = l.monitor;
        c.unmonitored = l.unmonitored.clone();
        c.busy = false;
        c.generation += 1;
        c.next_check = 0.0;
        c.last = None;
        let lc = lifecycle(&c.p).step(Ev::Propose);
        c.p.lifecycle = Some(lc);
        c.p.proposed_by = Some(who.into());
        c.p.proposed_at = Some(now_iso());
        if changed {
            // a different calibration: nobody has confirmed this one
            c.p.confirmed_by = None;
            c.p.confirmed_at = None;
        }
        c.p.record_sha256 = Some(l.record_sha);
        c.p.overlay_sha256 = l.overlay_sha;
        c.p.reference_sha256 = l.reference_sha;
        let out = json!({"camera": name, "calibration": c.id, "proposed_by": who, "record_sha256": c.p.record_sha256,
                         "overlay_sha256": c.p.overlay_sha256, "reference_sha256": c.p.reference_sha256,
                         "reloaded_from_disk": true, "calibration_changed": changed, "unmonitored": l.unmonitored});
        drop(g);
        *lk(&self.site) = v["site"].clone();
        *lk(&self.report) = v["report"].clone();
        self.save();
        Ok((out, changed))
    }

    /// An engineer confirms a pending proposal (Lean `confirm`): state OK, geometric alerts may sound.
    /// Refused for a record that needs review, a camera the tamper monitor does not watch, a confirmer
    /// who proposed it (four eyes), and when the record, overlay or reference on disk are no longer the
    /// ones proposed.
    pub fn confirm(&self, name: &str, who: &str) -> Result<Value, String> {
        let id = self.cams().get(name).map(|c| c.id.clone()).ok_or(format!("no calibrated camera {name:?}"))?;
        // the files as they are now (read outside the lock)
        let disk_record = read_twin(&self.dir).ok().map(|v| record_sha(&v["cameras"][&id]));
        let disk_overlay = file_sha(&self.dir.join(format!("overlay_{id}.png")));
        let disk_reference = file_sha(&self.dir.join(format!("reference_{id}.png")));
        let mut g = self.cams();
        let c = g.get_mut(name).ok_or(format!("no calibrated camera {name:?}"))?;
        if needs_review(&c.record) {
            return Err(format!("{name}: calibration {id} needs review; re-run vg360-calib, then propose it"));
        }
        if let Some(why) = &c.unmonitored {
            return Err(format!(
                "{name}: the tamper monitor does not watch this camera ({why}); every calibrated camera must be watched: re-run vg360-calib (it writes reference_{id}.png) and propose again"
            ));
        }
        let lc = lifecycle(&c.p);
        if !lc.pending {
            return Err(format!("{name}: no pending calibration proposal to confirm"));
        }
        let Some(proposer) = c.p.proposed_by.as_deref() else {
            return Err(format!("{name}: the pending proposal has no proposer recorded; propose it again"));
        };
        if proposer == who {
            return Err(format!("{name}: proposed by {who}; another engineer must confirm (four eyes)"));
        }
        let in_memory = record_sha(&c.record);
        if c.p.record_sha256.as_deref() != Some(&in_memory) || disk_record.as_deref() != Some(&in_memory) {
            return Err(format!("{name}: twin_cameras.json changed since the proposal; propose again"));
        }
        if disk_overlay.is_none() {
            return Err(format!("{name}: overlay_{id}.png is missing: nothing to check the calibration against"));
        }
        if c.p.overlay_sha256 != disk_overlay {
            return Err(format!("{name}: overlay_{id}.png changed since the proposal; propose again"));
        }
        if c.p.reference_sha256 != disk_reference {
            return Err(format!("{name}: reference_{id}.png changed since the proposal; propose again"));
        }
        c.p.lifecycle = Some(lc.step(Ev::Confirm));
        c.p.confirmed_by = Some(who.into());
        c.p.confirmed_at = Some(now_iso());
        let v = json!({"camera": name, "calibration": c.id, "engineer": who, "proposed_by": c.p.proposed_by,
                       "record_sha256": c.p.record_sha256, "overlay_sha256": c.p.overlay_sha256, "reference_sha256": c.p.reference_sha256});
        drop(g);
        self.save();
        Ok(v)
    }

    /// Per camera, for `GET /api/calibration`.
    pub fn summary(&self) -> Value {
        let cams: serde_json::Map<String, Value> = self
            .cams()
            .iter()
            .map(|(n, c)| {
                let lc = lifecycle(&c.p);
                (
                    n.clone(),
                    json!({"calibration": c.id, "record_state": c.record["calibration"]["state"], "state": lc.state.label(),
                           "pending": lc.pending, "monitored": c.unmonitored.is_none(), "unmonitored_reason": c.unmonitored,
                           "persisted": c.p, "last_check": c.last}),
                )
            })
            .collect();
        json!({"dir": self.dir.display().to_string(), "tamper_model": self.model_label, "every_s": self.every_s, "tol_m": self.tol_m,
               "ga_skipped": lk(&self.report)["ga_skipped"], "cameras": cams})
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

/// A colour frame as gray at the calibration's resolution (None: the frame's buffer does not match its size).
fn to_gray(rgb: &vg360_engine::vg360_core::imageops::Rgb, size: (u32, u32)) -> Option<Gray> {
    if rgb.w == 0 || rgb.h == 0 || rgb.data.len() != rgb.w * rgb.h * 3 {
        return None;
    }
    let gray: Vec<u8> = rgb
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| ((p[0] as u32 * 299 + p[1] as u32 * 587 + p[2] as u32 * 114 + 500) / 1000) as u8)
        .collect();
    if (rgb.w as u32, rgb.h as u32) == size {
        return Some(Gray { w: rgb.w, h: rgb.h, d: gray });
    }
    // frames at another resolution than the calibration: compare at the calibration's
    let g2 = image::imageops::resize(
        &image::GrayImage::from_raw(rgb.w as u32, rgb.h as u32, gray)?,
        size.0,
        size.1,
        image::imageops::FilterType::Triangle,
    );
    Some(Gray { w: size.0 as usize, h: size.1 as usize, d: g2.into_raw() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vg360_engine::vg360_core::imageops::Rgb;

    const W: u32 = 320;
    const H: u32 = 180;

    /// A textured scene (so the tamper features find matches).
    fn scene(shift: i64) -> image::GrayImage {
        image::GrayImage::from_fn(W, H, |x, y| {
            let x = x as i64 + shift;
            let v = ((x / 16 + y as i64 / 16) % 2) * 120 + ((x * 7 + y as i64 * 13) % 50);
            image::Luma([v.clamp(0, 255) as u8])
        })
    }

    fn record(id: &str, x: f64, state: &str) -> Value {
        json!({"id": id, "calibration": {"state": state, "image_size": [W, H],
               "intrinsics": {"f_px": 300.0}, "extrinsics": {"position_m": [x, 0.0, 10.0],
               "R_world_to_camera": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]},
               "quality": {"review_reasons": if state == "NEEDS_REVIEW" { json!(["test"]) } else { json!([]) }}},
               "coverage": {"max_detection_range_m": 40.0}})
    }

    fn write_twin(dir: &Path, rec: Value, ga_skipped: Option<&str>) {
        let v = json!({"schema": "vg360.twin-cameras/v1", "site": {"site": "test"}, "cameras": {"CAM-01": rec},
                       "report": {"ga_skipped": ga_skipped}});
        std::fs::write(dir.join("twin_cameras.json"), serde_json::to_string_pretty(&v).unwrap()).unwrap();
    }

    /// A calibration dir with one camera CAM-01 linked to site camera "S1".
    fn setup(tag: &str, rec: Value) -> (PathBuf, PathBuf) {
        let root = std::env::temp_dir().join(format!("vg360-calib-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (dir, state) = (root.join("calib"), root.join("state"));
        std::fs::create_dir_all(&dir).unwrap();
        write_twin(&dir, rec, None);
        scene(0).save(dir.join("reference_CAM-01.png")).unwrap();
        scene(0).save(dir.join("overlay_CAM-01.png")).unwrap();
        (dir, state)
    }

    fn links() -> Vec<(String, String)> {
        vec![("S1".into(), "CAM-01".into())]
    }

    fn load(dir: &Path, state: &Path) -> Calibrations {
        Calibrations::load(dir, None, &links(), state, 1.0, 0.10).unwrap()
    }

    fn rgb(img: &image::GrayImage) -> Rgb {
        let data = img.pixels().flat_map(|p| [p.0[0]; 3]).collect();
        Rgb { w: img.width() as usize, h: img.height() as usize, data }
    }

    #[test]
    fn needs_review_with_a_stale_pending_proposal_cannot_be_confirmed() {
        let (dir, state) = setup("review", record("CAM-01", 0.0, "NEEDS_REVIEW"));
        // an earlier run proposed another record of this camera
        let stale = Persisted {
            lifecycle: Some(Lifecycle { state: CalState::Ok, pending: true }),
            record_sha256: Some("old".into()),
            ..Default::default()
        };
        std::fs::create_dir_all(&state).unwrap();
        std::fs::write(state.join("calibration.json"), serde_json::to_string(&BTreeMap::from([("S1", stale)])).unwrap()).unwrap();
        let c = load(&dir, &state);
        assert!(!lifecycle(&c.cams()["S1"].p).pending, "NEEDS_REVIEW clears pending");
        let e = c.confirm("S1", "bob").unwrap_err();
        assert!(e.contains("needs review"), "{e}");
        // even with the same record (unchanged SHA) and pending left in the state file
        drop(c);
        let mut saved: BTreeMap<String, Persisted> =
            serde_json::from_str(&std::fs::read_to_string(state.join("calibration.json")).unwrap()).unwrap();
        saved.get_mut("S1").unwrap().lifecycle = Some(Lifecycle { state: CalState::Ok, pending: true });
        std::fs::write(state.join("calibration.json"), serde_json::to_string(&saved).unwrap()).unwrap();
        let c = load(&dir, &state);
        assert!(!lifecycle(&c.cams()["S1"].p).pending);
        assert!(c.confirm("S1", "bob").is_err());
        assert!(c.propose("S1", "alice").is_err(), "a record that needs review cannot be proposed");
    }

    #[test]
    fn confirm_needs_a_second_engineer_and_the_proposed_files() {
        let (dir, state) = setup("confirm", record("CAM-01", 0.0, "PROPOSED"));
        let c = load(&dir, &state);
        c.propose("S1", "alice").unwrap();
        assert!(c.confirm("S1", "alice").unwrap_err().contains("four eyes"));
        // the overlay changed after the proposal: the engineer did not check this one
        scene(3).save(dir.join("overlay_CAM-01.png")).unwrap();
        assert!(c.confirm("S1", "bob").unwrap_err().contains("overlay"));
        c.propose("S1", "alice").unwrap();
        let v = c.confirm("S1", "bob").unwrap();
        assert_eq!(v["overlay_sha256"], json!(file_sha(&dir.join("overlay_CAM-01.png"))));
        assert_eq!(c.zone_ok("S1"), Some((true, String::new())));
    }

    #[test]
    fn propose_picks_up_a_changed_twin_cameras_json() {
        let (dir, state) = setup("repropose", record("CAM-01", 0.0, "PROPOSED"));
        let c = load(&dir, &state);
        c.propose("S1", "alice").unwrap();
        c.confirm("S1", "bob").unwrap();
        // vg360-calib re-run: the camera is somewhere else now
        write_twin(&dir, record("CAM-01", 2.5, "PROPOSED"), Some("GA drawing not used: test"));
        scene(5).save(dir.join("reference_CAM-01.png")).unwrap();
        scene(5).save(dir.join("overlay_CAM-01.png")).unwrap();
        // the old proposal cannot be confirmed against the new files
        let (v, changed) = c.propose("S1", "alice").unwrap();
        assert!(changed);
        assert_eq!(c.cams()["S1"].cam.c[0], 2.5, "the new camera model is loaded");
        assert_eq!(c.runtime_camera("S1").unwrap().0.x0, 2.5);
        assert!(!c.zone_ok("S1").unwrap().0, "a new calibration is not confirmed yet");
        let new_rec = record_sha(&read_twin(&dir).unwrap()["cameras"]["CAM-01"]);
        assert_eq!(v["record_sha256"], json!(new_rec));
        assert_eq!(c.summary()["ga_skipped"], "GA drawing not used: test");
        let ok = c.confirm("S1", "bob").unwrap();
        assert_eq!(ok["record_sha256"], json!(new_rec));
        assert_eq!(ok["overlay_sha256"], json!(file_sha(&dir.join("overlay_CAM-01.png"))));
        assert_eq!(ok["reference_sha256"], json!(file_sha(&dir.join("reference_CAM-01.png"))));
        // and a change on disk after this proposal is caught at confirm
        c.propose("S1", "alice").unwrap();
        write_twin(&dir, record("CAM-01", 3.0, "PROPOSED"), None);
        assert!(c.confirm("S1", "bob").unwrap_err().contains("changed since the proposal"));
    }

    #[test]
    fn a_missing_reference_leaves_the_camera_unmonitored_and_unconfirmable() {
        let (dir, state) = setup("noref", record("CAM-01", 0.0, "PROPOSED"));
        std::fs::remove_file(dir.join("reference_CAM-01.png")).unwrap();
        let c = load(&dir, &state);
        assert!(c.cams()["S1"].unmonitored.is_some());
        assert_eq!(c.summary()["cameras"]["S1"]["monitored"], false);
        let e = c.confirm("S1", "bob").unwrap_err();
        assert!(e.contains("does not watch"), "{e}");
        assert!(!c.zone_ok("S1").unwrap().0);
    }

    fn with_distortion(d: Value) -> Value {
        let mut r = record("CAM-01", 0.0, "PROPOSED");
        r["calibration"]["intrinsics"]["cx"] = json!(W as f64 / 2.0);
        r["calibration"]["intrinsics"]["cy"] = json!(H as f64 / 2.0);
        if !d.is_null() {
            r["calibration"]["intrinsics"]["distortion"] = d;
        }
        r
    }

    #[test]
    fn distortion_none_or_missing_is_a_pinhole() {
        for d in [json!(null), json!("none")] {
            let (_, lens) = cam_from_record(&with_distortion(d)).unwrap();
            assert!(lens.is_none());
        }
        // a pinhole site grounds with no lens at all
        let (dir, state) = setup("nolens", with_distortion(json!("none")));
        let c = load(&dir, &state);
        assert!(c.runtime_lens("S1").is_none());
    }

    #[test]
    fn unknown_distortion_model_is_an_error() {
        for d in [json!({"model": "fisheye", "k1": 0.1, "k2": 0.0}), json!({"k1": 0.1}), json!("radial"), json!(3)] {
            let e = cam_from_record(&with_distortion(d.clone())).unwrap_err();
            assert!(e.contains("distortion"), "{d}: {e}");
        }
        let e = cam_from_record(&with_distortion(json!({"model": "radial", "k1": "x", "k2": 0.0}))).unwrap_err();
        assert!(e.contains("k1"), "{e}");
        let (dir, state) = setup("badlens", with_distortion(json!({"model": "tangential"})));
        let e = Calibrations::load(&dir, None, &links(), &state, 1.0, 0.1).err().unwrap();
        assert!(e.contains("calibration CAM-01") && e.contains("tangential"), "{e}");
    }

    #[test]
    fn raw_pixels_near_the_edge_ground_through_the_lens() {
        let mut rec = with_distortion(json!({"model": "radial", "k1": -0.25, "k2": 0.0, "source": "file"}));
        // looking 60 degrees down (straight down has no yaw)
        rec["calibration"]["extrinsics"]["R_world_to_camera"] =
            json!([[1.0, 0.0, 0.0], [0.0, -0.866_025_403_784_438_6, -0.5], [0.0, 0.5, -0.866_025_403_784_438_6]]);
        let (cam, lens) = cam_from_record(&rec).unwrap();
        let lens = lens.expect("radial lens");
        assert_eq!((lens.k1, lens.cx, lens.f), (-0.25, W as f64 / 2.0, 300.0));
        let rt = cam.to_runtime();
        assert!(rt.ground(W as f64 / 2.0, H as f64 / 2.0).is_some());
        // a deck point whose pinhole image is near the right edge, seen raw through the lens
        let (up, vp) = (0.95 * W as f64, 0.6 * H as f64);
        let target = rt.ground(up, vp).unwrap();
        let (ru, rv) = lens.distort(up, vp);
        assert!(ru > W as f64 * 0.9 && ru < W as f64, "raw pixel {ru},{rv} should be near the edge");
        let d = |g: [f64; 2]| ((g[0] - target[0]).powi(2) + (g[1] - target[1]).powi(2)).sqrt();
        let (uu, uv) = lens.undistort(ru, rv).unwrap();
        let g = rt.ground(uu, uv).unwrap();
        assert!(d(g) < 0.01, "undistorted: {g:?} vs {target:?}");
        let naive = rt.ground(ru, rv).unwrap();
        assert!(d(naive) > 0.2, "skipping the lens is off by {} m", d(naive));
        // the engine's integer deck map, as the pipeline feeds it (box undistorted, identity guard)
        let m = vg360_engine::camera::deck_map(&rt, 1.0, 1.0, &vg360_engine::guard::I3).unwrap();
        let b = lens.undistort_ibox(
            &[ru as i64 - 10, rv as i64 - 60, ru.round() as i64 + 10, rv.round() as i64],
            &vg360_engine::guard::I3,
            1.0,
            1.0,
        );
        let (x, y) = m.foot(&b).unwrap();
        let g = [x as f64 / 1000.0, y as f64 / 1000.0];
        assert!(d(g) < 0.08, "integer map: {g:?} vs {target:?}"); // 1 px of box rounding is ~3 cm here
        let raw = m.foot(&[ru as i64 - 10, rv as i64 - 60, ru.round() as i64 + 10, rv.round() as i64]).unwrap();
        assert!(((raw.0 as f64 / 1000.0 - target[0]).abs()) > 0.2, "raw box lookup is wrong: {raw:?}");
    }

    #[test]
    fn bad_rotations_are_rejected() {
        let mut r = record("CAM-01", 0.0, "PROPOSED");
        assert!(cam_from_record(&r).is_ok());
        let cases = [
            json!(null),
            json!([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            json!([[1.0, 0.0, 0.0], [0.0, 1.0], [0.0, 0.0, 1.0]]),
            json!([[1.0, 0.0, 0.0], [0.0, "x", 0.0], [0.0, 0.0, 1.0]]),
            json!([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            json!([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]), // a reflection, det -1
            json!([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        ];
        for bad in cases {
            r["calibration"]["extrinsics"]["R_world_to_camera"] = bad.clone();
            let e = cam_from_record(&r).unwrap_err();
            assert!(e.contains("R_world_to_camera"), "{bad}: {e}");
        }
        // and load() refuses the record with the reason
        let (dir, state) = setup("badr", r);
        let e = Calibrations::load(&dir, None, &links(), &state, 1.0, 0.1).err().unwrap();
        assert!(e.contains("calibration CAM-01") && e.contains("R_world_to_camera"), "{e}");
    }

    #[test]
    fn the_tamper_clock_is_the_servers() {
        let (dir, state) = setup("clock", record("CAM-01", 0.0, "PROPOSED"));
        let c = load(&dir, &state);
        let f = rgb(&scene(0));
        let before = crate::now();
        let (v, _) = c.observe("S1", &f).expect("first frame is checked");
        let t = v["t"].as_f64().unwrap();
        assert!(t >= before && t <= crate::now() + 1.0, "check stamped with server time, got {t}");
        assert!(c.cams()["S1"].next_check <= crate::now() + 1.0 + 1.0, "next check one interval of server time away");
        // a far-future clock from somewhere cannot push the next check out: server time decides
        assert!(c.observe("S1", &f).is_none(), "within every_s");
        assert!(c.observe_at("S1", &f, crate::now() + 2.0).is_some(), "checks resume after every_s of server time");
        // a frame whose buffer does not match its size is skipped, the monitor kept
        let bad = Rgb { w: 10, h: 10, data: vec![0; 5] };
        assert!(c.observe_at("S1", &bad, crate::now() + 10.0).is_none());
        assert!(c.cams()["S1"].monitor.is_some() && !c.cams()["S1"].busy);
    }

    #[test]
    fn concurrent_saves_never_regress() {
        let (dir, state) = setup("save", record("CAM-01", 0.0, "PROPOSED"));
        let c = std::sync::Arc::new(load(&dir, &state));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let c = c.clone();
                std::thread::spawn(move || {
                    for _ in 0..50 {
                        {
                            let mut g = c.cams();
                            let p = &mut g.get_mut("S1").unwrap().p;
                            let n: u64 = p.proposed_at.as_deref().and_then(|s| s.parse().ok()).unwrap_or(0);
                            p.proposed_at = Some((n + 1).to_string());
                        }
                        c.save();
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let saved: BTreeMap<String, Persisted> =
            serde_json::from_str(&std::fs::read_to_string(state.join("calibration.json")).unwrap()).unwrap();
        assert_eq!(saved["S1"].proposed_at.as_deref(), Some("400"), "the last save holds the newest state");
        assert!(!state.join("calibration.json.tmp").exists());
    }
}
