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
//! * **Calibrate now** (with `ga`): the server takes snapshots from each linked camera's own stream,
//!   calibrates all cameras together in a background thread with `vg360-calib`, moves the previous
//!   results and the snapshots to `dir/history/<time>/`, writes the new results and adopts them: each
//!   camera whose record, reference or overlay changed is PROPOSED by the engineer who started the run
//!   (another engineer must confirm). A camera the run could not calibrate (no tag linked it) is dropped
//!   from calibration management (its geometric alerts stay muted). The run and its snapshots are kept on
//!   disk and resume after a restart. Without `ga`, a missing `twin_cameras.json` or record is an error
//!   (vg360-calib's output is expected); with `ga`, such cameras are just "not calibrated yet".
//!
//! ```toml
//! [calibration]
//! dir = "calib"        # vg360-calib's output: twin_cameras.json, reference_<cam>.png, overlay_<cam>.png, deck_coverage.svg
//! tamper_model = "calib/tamper_model.json"   # the notebook's SAM-trained classifier (default: its rule baseline)
//! every_s = 1.0        # tamper check interval per camera
//! tol_m = 0.10         # deck shift that invalidates a calibration
//! ga = "ga_deck.json"  # the GA drawing: enables Calibrate now (snapshots from the live cameras, calibrated here)
//! snapshots = 9        # frames per camera for Calibrate now
//! snapshot_every_s = 2.0
//!
//! [[camera]]
//! name = "RIG7-CAM03"
//! calibration = "CAM-01"   # this camera's id in twin_cameras.json
//! ```
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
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
    /// last lens-health status reported (OK | WARN | DEGRADED), for change events
    pub lens_status: String,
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
    /// in-app calibration runs
    pub runs: RunSettings,
    /// (site camera name, calibration id) of every camera under calibration management
    links: Vec<(String, String)>,
    /// linked cameras without a calibration: name -> (calibration id, why)
    pub uncalibrated: Mutex<BTreeMap<String, (String, String)>>,
    /// the latest calibration run (shown on the Calibration page; kept in `dir/run.json`)
    pub run: Mutex<Option<Run>>,
    /// per site camera, its newest finished run's outcome (refreshed when a run finishes; health reads it every frame)
    last_runs: Mutex<BTreeMap<String, LastRun>>,
    capture: Mutex<Option<Capture>>,
    next_epoch: AtomicU64,
    /// held by the one capture thread that is running (a thread of a cancelled run ends before the next starts)
    pub capture_thread: Mutex<()>,
    /// the last Rig Twin ↔ calibration plan-frame check (shown on the Calibration page)
    pub twin_align: Mutex<Value>,
    /// when this process loaded the calibrations (unix s)
    started_up: f64,
    /// re-fit trigger state per camera
    triggers: Mutex<BTreeMap<String, TriggerState>>,
}

/// How a Rig Twin's plan relates to the calibration's (GA) plan frame, from the cameras that are both
/// in the twin (`twin_camera`) and calibrated: a rigid 2-D fit of the twin's mast positions to the
/// calibrated camera positions. `xf` maps twin plan metres into the GA frame.
#[derive(Clone, Debug, Serialize)]
pub struct TwinAlign {
    pub cameras: Vec<String>,
    pub rotation_deg: f64,
    pub shift_m: [f64; 2],
    /// residual of the mast positions after the fit (max), and before it (identity)
    pub residual_m: f64,
    pub residual_identity_m: f64,
    pub ok: bool,
    pub note: String,
    #[serde(skip)]
    pub xf: [f64; 3],
}

impl TwinAlign {
    pub fn apply(&self, p: [f64; 2]) -> [f64; 2] {
        let (c, s) = (self.xf[0].cos(), self.xf[0].sin());
        [c * p[0] - s * p[1] + self.xf[1], s * p[0] + c * p[1] + self.xf[2]]
    }
}

/// Rigid 2-D fit (rotation + translation, no scale: both plans are in metres) of `a` onto `b`.
pub fn rigid_2d(a: &[[f64; 2]], b: &[[f64; 2]]) -> [f64; 3] {
    let n = a.len() as f64;
    let ca = a.iter().fold([0.0, 0.0], |s, p| [s[0] + p[0] / n, s[1] + p[1] / n]);
    let cb = b.iter().fold([0.0, 0.0], |s, p| [s[0] + p[0] / n, s[1] + p[1] / n]);
    let (mut sc, mut ss) = (0.0, 0.0);
    for (p, q) in a.iter().zip(b) {
        let (u, v) = ([p[0] - ca[0], p[1] - ca[1]], [q[0] - cb[0], q[1] - cb[1]]);
        sc += u[0] * v[0] + u[1] * v[1];
        ss += u[0] * v[1] - u[1] * v[0];
    }
    let th = if a.len() >= 2 { ss.atan2(sc) } else { 0.0 };
    let (c, s) = (th.cos(), th.sin());
    [th, cb[0] - (c * ca[0] - s * ca[1]), cb[1] - (s * ca[0] + c * ca[1])]
}

/// `[calibration]` settings of in-app runs.
#[derive(Clone, Debug, Default)]
pub struct RunSettings {
    /// the GA drawing; None: no in-app runs (vg360-calib's output only)
    pub ga: Option<PathBuf>,
    /// a raster GA sheet's mast marks, AprilTags and zones
    pub ga_mounts: Option<PathBuf>,
    pub snapshots: usize,
    pub snapshot_every_s: f64,
    pub twin_tol_m: f64,
    /// scheduled runs every this many hours; None or 0: off
    pub auto_every_h: Option<f64>,
    /// no scheduled run in the first this many seconds after the server started
    pub auto_quiet_s: f64,
    /// start a re-fit of a camera when the tamper monitor, the guard or a drift check says it moved
    pub auto_refit: bool,
    /// at least this many seconds between two triggered re-fits of a camera
    pub refit_cooldown_s: f64,
    /// the guard compensating continuously this long triggers a re-fit
    pub refit_after_compensated_s: f64,
    /// a drift check of the permanent tags every this many hours; 0: off
    pub drift_check_every_h: f64,
    /// a drift check whose median tag-corner offset exceeds this many pixels triggers a re-fit
    pub drift_px: f64,
}

impl RunSettings {
    /// The schedule in hours, when it is on.
    pub fn auto_h(&self) -> Option<f64> {
        self.auto_every_h.filter(|h| *h > 0.0)
    }
}

/// Whether a scheduled run should start now: never while one is active or in the quiet period after
/// startup; at once when there has been no run; else when `every_h` hours passed since the last start.
pub fn run_due(last_start: Option<f64>, now: f64, started_up: f64, every_h: f64, quiet_s: f64, active: bool) -> bool {
    if active || now < started_up + quiet_s {
        return false;
    }
    match last_start {
        None => true,
        Some(t) => now >= t + every_h * 3600.0,
    }
}

/// Whether a triggered re-fit may start now: automatic re-fits on, the camera calibrated, no run in
/// progress, and the cooldown since the last triggered re-fit of this camera over.
pub fn refit_due(auto: bool, calibrated: bool, run_active: bool, last_trigger: Option<f64>, now: f64, cooldown_s: f64) -> bool {
    auto && calibrated && !run_active && last_trigger.is_none_or(|t| now >= t + cooldown_s)
}

/// Whether a drift check of the permanent tags is due: never in the quiet period after startup, the first
/// one right after it, then every `every_h` hours (0: off).
pub fn drift_due(last_check: Option<f64>, now: f64, started_up: f64, every_h: f64, quiet_s: f64) -> bool {
    every_h > 0.0 && now >= started_up + quiet_s && last_check.is_none_or(|t| now >= t + every_h * 3600.0)
}

/// Track how long the guard has been compensating: `since` is when the current stretch began. Returns the
/// stretch's length in seconds (None when the guard is not compensating).
pub fn compensated_for(since: &mut Option<f64>, compensating: bool, now: f64) -> Option<f64> {
    if !compensating {
        *since = None;
        return None;
    }
    Some(now - *since.get_or_insert(now))
}

/// "moved 4.1 cm, 0.62°, focal +0.1 %, deck p90 5.0 cm" from a re-fit outcome's `refit` data.
pub fn refit_summary(refit: &Value) -> String {
    let d = &refit["delta"];
    let f = |k: &str| d[k].as_f64().unwrap_or(f64::NAN);
    format!(
        "moved {:.1} cm, {:.2}°, focal {:+.1} %, deck p90 {:.1} cm",
        f("position_m") * 100.0,
        f("rotation_deg"),
        f("focal_pct"),
        f("deck_shift_p90_m") * 100.0
    )
}

/// What `Calibrations::trigger_refit` did.
#[derive(Debug)]
pub enum Trigger {
    /// a re-fit run started (the run's JSON)
    Started(Value),
    /// nothing to do, or nothing new to report (cooldown, run active, auto off, already refused for this reason)
    Skipped,
    /// the re-fit could not start, for a reason not reported before
    Refused(String),
}

/// Per camera bookkeeping of the re-fit triggers.
#[derive(Debug, Default)]
struct TriggerState {
    last_refit: Option<f64>,
    compensated_since: Option<f64>,
    last_drift: Option<f64>,
    last_refusal: Option<String>,
}

/// A calibration run started from the console.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Run {
    pub started_by: String,
    pub started_at: String,
    /// capturing | calibrating | done | failed | cancelled
    pub phase: String,
    /// snapshots taken per site camera
    pub captured: BTreeMap<String, usize>,
    pub message: String,
    pub finished_at: Option<String>,
    /// `YYYYMMDDTHHMMSSZ` at start (`-2`, `-3`… when two runs start in the same second); the run's
    /// results live in `dir/runs/<id>/`
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub kind: RunKind,
    /// where each camera's snapshots came from (filled by a later task)
    #[serde(default)]
    pub sources: BTreeMap<String, String>,
    /// per site camera, once the run has produced (or failed to produce) results
    #[serde(default)]
    pub outcomes: BTreeMap<String, Outcome>,
    #[serde(default)]
    pub manifest_sha256: Option<String>,
    #[serde(default)]
    pub promoted_by: Option<String>,
    #[serde(default)]
    pub promoted_at: Option<String>,
    /// cameras that failed in this run and kept their current calibration when it was promoted
    #[serde(default)]
    pub kept: Vec<String>,
    /// the site cameras the run covers (a re-fit: one); empty: every linked camera
    #[serde(default)]
    pub cameras: Vec<String>,
    /// what started it (a re-fit: "manual", "drift", ...)
    #[serde(default)]
    pub trigger: Option<String>,
    /// a re-fit: sha256 of `twin_cameras.json` when it started (promotion is refused once that changed)
    #[serde(default)]
    pub base_twin_sha256: Option<String>,
    /// started by a trigger: staged only, never promoted by itself
    #[serde(default)]
    pub auto: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RunKind {
    #[default]
    Manual,
    Scheduled,
    /// one camera re-fitted against the permanent tags
    Refit,
}

/// Whether a finished run is promoted by the calibration itself (proposed by its starter): manual runs
/// and re-fits an engineer asked for; scheduled runs and triggered re-fits wait for `promote`.
fn auto_promotes(r: &Run) -> bool {
    match r.kind {
        RunKind::Manual => true,
        RunKind::Scheduled => false,
        RunKind::Refit => !r.auto,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeResult {
    Ok,
    NeedsReview,
    Failed,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Outcome {
    pub result: OutcomeResult,
    #[serde(default)]
    pub reasons: Vec<String>,
    #[serde(default)]
    pub record_sha256: Option<String>,
    /// a re-fit: {delta, rms_px, tags_used, motion_from}
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refit: Option<Value>,
}

/// A camera's outcome in the newest finished run that has one.
#[derive(Clone, Debug)]
struct LastRun {
    id: String,
    finished_at: Option<String>,
    result: OutcomeResult,
    reasons: Vec<String>,
    /// the run was a re-fit
    refit: bool,
}

/// The result files of a calibration (in `dir`, and at the root of a run's folder).
fn is_result_file(n: &str) -> bool {
    n == "twin_cameras.json"
        || n == "report.json"
        || n == "deck_coverage.svg"
        || ((n.starts_with("overlay_") || n.starts_with("reference_")) && n.ends_with(".png"))
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468
}

/// Seconds since the epoch of a `now_iso()` string.
fn parse_iso(s: &str) -> Option<f64> {
    let n = |a: usize, b: usize| s.get(a..b)?.parse::<i64>().ok();
    let (y, mo, d, h, mi, se) = (n(0, 4)?, n(5, 7)?, n(8, 10)?, n(11, 13)?, n(14, 16)?, n(17, 19)?);
    Some((days_from_civil(y, mo, d) * 86400 + h * 3600 + mi * 60 + se) as f64)
}

fn files_under(root: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.is_file() {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn rel_slash(root: &Path, p: &Path) -> String {
    p.strip_prefix(root)
        .unwrap_or(p)
        .components()
        .map(|c| c.as_os_str().to_string_lossy().to_string())
        .collect::<Vec<_>>()
        .join("/")
}

/// How many finished runs are kept (promoted runs and runs of the last 24 h are never deleted).
const KEEP_RUNS: usize = 20;

struct Capture {
    /// site camera name -> gray snapshots
    frames: BTreeMap<String, Vec<Vec<u8>>>,
    size: BTreeMap<String, (usize, usize)>,
    next: BTreeMap<String, f64>,
    /// identifies this capture: a capture thread of an earlier run (or a cancelled one) never writes into it
    epoch: u64,
    /// server time the capture started (the per-camera deadlines count from here)
    started: f64,
    /// cameras whose frames came from the active capture thread (the passive path ignores them)
    active_done: BTreeSet<String>,
    /// cameras that cannot deliver: name -> reason (excluded from the run)
    failed: BTreeMap<String, String>,
}

impl Capture {
    fn new(epoch: u64, started: f64) -> Capture {
        Capture {
            frames: BTreeMap::new(),
            size: BTreeMap::new(),
            next: BTreeMap::new(),
            epoch,
            started,
            active_done: BTreeSet::new(),
            failed: BTreeMap::new(),
        }
    }
}

/// What the capture thread of a run has to do: the cameras that have not delivered yet.
#[derive(Clone, Debug)]
pub struct CapturePlan {
    pub epoch: u64,
    pub snapshots: usize,
    pub every_s: f64,
    /// (site camera name, calibration id)
    pub cameras: Vec<(String, String)>,
}

/// The end of a capture: every linked camera has delivered or failed.
pub enum Taken {
    /// frames by calibration id, for [`Calibrations::calibrate`]
    Frames(BTreeMap<String, vg360_calib::calibrate::Frames>),
    /// no camera delivered: the run is already finished as failed (message)
    AllFailed(String),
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
        runs: RunSettings,
    ) -> Result<Calibrations, String> {
        let in_app = runs.ga.is_some();
        let v = match read_twin(dir) {
            Ok(v) => v,
            // nothing calibrated yet: Calibrate now will write it
            Err(_) if in_app && !dir.join("twin_cameras.json").exists() => {
                json!({"schema": "vg360.twin-cameras/v1", "cameras": {}, "site": null, "report": null})
            }
            Err(e) => return Err(e),
        };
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
        let mut uncalibrated = BTreeMap::new();
        for (name, id) in links {
            if in_app && v["cameras"][id].is_null() {
                uncalibrated.insert(name.clone(), (id.clone(), "not calibrated yet: press Calibrate now".to_string()));
                continue;
            }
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
                    lens_status: "OK".into(),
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
            runs,
            links: links.to_vec(),
            uncalibrated: Mutex::new(uncalibrated),
            run: Mutex::new(None),
            last_runs: Mutex::new(BTreeMap::new()),
            capture: Mutex::new(None),
            next_epoch: AtomicU64::new(1),
            capture_thread: Mutex::new(()),
            twin_align: Mutex::new(Value::Null),
            started_up: crate::now(),
            triggers: Mutex::new(BTreeMap::new()),
        };
        c.save();
        c.resume_run();
        c.refresh_last_runs();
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
        if let Some((_, why)) = lk(&self.uncalibrated).get(name) {
            return Some((false, format!("camera not calibrated ({why})")));
        }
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

    /// The calibration side of the camera's health verdict. None: not under calibration management.
    pub fn health_view(&self, name: &str) -> Option<crate::health::CalView> {
        let g = self.cams();
        let c = g.get(name)?;
        let lc = lifecycle(&c.p);
        let check = c.last.as_ref().map(|l| &l["check"]);
        Some(crate::health::CalView {
            state: lc.state,
            pending: lc.pending,
            confirmed: c.p.confirmed_by.is_some(),
            needs_review: needs_review(&c.record),
            unmonitored: c.unmonitored.clone(),
            alarm: check.and_then(|k| k["alarm"].as_bool()).unwrap_or(false),
            alarm_class: check.and_then(|k| k["alarm_class"].as_str()).map(str::to_string),
        })
    }

    /// The calibration runs as they matter to one camera (None: not a linked camera): the run in progress,
    /// and the newest finished run's failure unless a later ok run or an engineer's confirmation cleared it.
    pub fn run_view(&self, name: &str) -> Option<crate::health::RunView> {
        if !self.links.iter().any(|(n, _)| n == name) {
            return None;
        }
        let active_refit = lk(&self.run).as_ref().is_some_and(|r| {
            r.kind == RunKind::Refit
                && (r.phase == "capturing" || r.phase == "calibrating")
                && r.cameras.iter().any(|c| c == name)
        });
        let active =
            lk(&self.run).as_ref().filter(|r| r.cameras.is_empty() || r.cameras.iter().any(|c| c == name)).and_then(|r| match r
                .phase
                .as_str()
            {
                "capturing" => Some(format!("capturing {}/{}", r.captured.get(name).copied().unwrap_or(0), self.runs.snapshots)),
                "calibrating" => Some("calibrating".to_string()),
                _ => None,
            });
        let last = lk(&self.last_runs).get(name).cloned().filter(|l| l.result != OutcomeResult::Ok);
        let last_failed = last.and_then(|l| {
            // an engineer's confirmation after the run finished clears it
            let confirmed_at = self.cams().get(name).and_then(|c| c.p.confirmed_at.clone());
            let after = |a: &str, b: &Option<String>| match (parse_iso(a), b.as_deref().and_then(parse_iso)) {
                (Some(x), Some(y)) => x > y,
                _ => false,
            };
            if confirmed_at.as_deref().is_some_and(|c| after(c, &l.finished_at)) {
                return None;
            }
            let kind = crate::health::classify(l.result == OutcomeResult::Failed, &l.reasons);
            Some((kind, l.id, l.reasons, l.refit))
        });
        let failed_refit = last_failed.as_ref().is_some_and(|l| l.3);
        let last_failed = last_failed.map(|(k, id, why, _)| (k, id, why));
        let staged_refit = self.staged_refit(name).map(|(id, r)| (id, refit_summary(&r)));
        Some(crate::health::RunView { active, last_failed, failed_refit, staged_refit, active_refit })
    }

    /// The site camera names under calibration management.
    pub fn linked_names(&self) -> Vec<String> {
        self.links.iter().map(|(n, _)| n.clone()).collect()
    }

    /// Rebuild the per-camera last-outcome cache from the finished runs (the current one and `runs/`).
    fn refresh_last_runs(&self) {
        let mut all = self.runs();
        if let Some(r) = lk(&self.run).clone() {
            if !r.id.is_empty() && !all.iter().any(|a| a.id == r.id) {
                all.push(r);
            }
        }
        all.sort_by(|a, b| b.id.cmp(&a.id));
        let mut m = BTreeMap::new();
        for r in all.iter().filter(|r| r.phase == "done" || r.phase == "failed") {
            for (cam, o) in &r.outcomes {
                m.entry(cam.clone()).or_insert_with(|| LastRun {
                    id: r.id.clone(),
                    finished_at: r.finished_at.clone().or_else(|| Some(r.started_at.clone())),
                    result: o.result,
                    reasons: o.reasons.clone(),
                    refit: r.kind == RunKind::Refit,
                });
            }
        }
        *lk(&self.last_runs) = m;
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
        let mut v = json!({"t": now, "check": chk, "state": after.state.label(), "pending": after.pending});
        if let Some(l) = chk.lens.as_ref().filter(|l| l.status != "LEARNING" && l.status != c.lens_status) {
            v["lens_changed"] = json!({"from": c.lens_status, "to": l.status, "sharpness": l.sharpness, "contrast": l.contrast});
            c.lens_status = l.status.clone();
        }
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
        c.lens_status = "OK".into();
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
        let unc: BTreeMap<String, Value> =
            lk(&self.uncalibrated).iter().map(|(n, (id, why))| (n.clone(), json!({"calibration": id, "reason": why}))).collect();
        json!({"dir": self.dir.display().to_string(), "tamper_model": self.model_label, "every_s": self.every_s, "tol_m": self.tol_m,
               "ga_skipped": lk(&self.report)["ga_skipped"], "cameras": cams, "uncalibrated": unc,
               "ga": self.runs.ga.as_ref().map(|p| p.display().to_string()), "run": *lk(&self.run)})
    }

    pub fn file(&self, name: &str) -> Option<PathBuf> {
        // only vg360-calib's own artefacts
        let ok = name == "deck_coverage.svg"
            || name == "ga_check.png"
            || ((name.starts_with("overlay_") || name.starts_with("reference_"))
                && name.ends_with(".png")
                && !name.contains(['/', '\\'])
                && !name.contains(".."));
        ok.then(|| self.dir.join(name)).filter(|p| p.exists())
    }
}

impl Calibrations {
    // ------------------------------------------------------------------ zones and the plan frame

    /// Check (and fit) the Rig Twin's plan against the calibration's GA frame. None: no camera is both
    /// in the twin and calibrated, so there is nothing to compare.
    pub fn align_twin(&self, twin: &Value, links: &[(String, String)]) -> Option<TwinAlign> {
        let (mut names, mut a, mut b) = (vec![], vec![], vec![]);
        {
            let g = self.cams();
            for (name, tid) in links {
                let Some(cam) = g.get(name).map(|c| &c.cam) else { continue };
                let Some(tc) = twin["cameras"].as_array().into_iter().flatten().find(|c| c["id"].as_str() == Some(tid)) else {
                    continue;
                };
                let (Some(x), Some(y)) = (tc["x"].as_f64(), tc["y"].as_f64()) else { continue };
                names.push(name.clone());
                a.push([x, y]);
                b.push([cam.c[0], cam.c[1]]);
            }
        }
        if names.is_empty() {
            return None;
        }
        let dist = |p: [f64; 2], q: [f64; 2]| (p[0] - q[0]).hypot(p[1] - q[1]);
        let ident = a.iter().zip(&b).map(|(p, q)| dist(*p, *q)).fold(0.0, f64::max);
        // one camera fixes no rotation: then only the identity is checked
        let xf = if names.len() >= 2 { rigid_2d(&a, &b) } else { [0.0, 0.0, 0.0] };
        let mut al = TwinAlign {
            cameras: names.clone(),
            rotation_deg: (xf[0].to_degrees() * 100.0).round() / 100.0,
            shift_m: [(xf[1] * 1000.0).round() / 1000.0, (xf[2] * 1000.0).round() / 1000.0],
            residual_m: 0.0,
            residual_identity_m: (ident * 1000.0).round() / 1000.0,
            ok: false,
            note: String::new(),
            xf,
        };
        al.residual_m = (a.iter().zip(&b).map(|(p, q)| dist(al.apply(*p), *q)).fold(0.0, f64::max) * 1000.0).round() / 1000.0;
        al.ok = al.residual_m <= self.runs.twin_tol_m;
        al.note = match (al.ok, names.len()) {
            (true, 1) => format!(
                "one calibrated twin camera: the twin's plan is used as it is (mast {} m from the calibration)",
                al.residual_m
            ),
            (true, 2) => format!(
                "twin zones moved into the GA frame (rotation {}°, shift {:?} m; 2 masts, residual {} m: a third calibrated twin camera would make the check stronger)",
                al.rotation_deg, al.shift_m, al.residual_m
            ),
            (true, _) => format!(
                "twin zones moved into the GA frame (rotation {}°, shift {:?} m; {} masts agree within {} m)",
                al.rotation_deg,
                al.shift_m,
                names.len(),
                al.residual_m
            ),
            (false, _) => format!(
                "the Rig Twin's plan does not match the calibration (masts off by up to {} m after the best fit, tolerance {} m): its zones are NOT used on {}; put the zones on the GA drawing (\"zones\"), or fix the twin's camera positions",
                al.residual_m,
                self.runs.twin_tol_m,
                names.join(", ")
            ),
        };
        Some(al)
    }

    /// Deck zones drawn on the GA drawing for a site camera, in the calibrated plan frame (None: the
    /// camera is not calibrated or the GA has no zones). `cameras` on a zone limits it to those GA ids.
    pub fn ga_zones(
        &self,
        name: &str,
        nouns: &BTreeMap<String, String>,
    ) -> Option<Result<Vec<vg360_engine::vg360_core::geometry::Zone>, String>> {
        let id = self.cams().get(name)?.id.clone();
        let site = lk(&self.site);
        let zones = site["zones"].as_array().filter(|z| !z.is_empty())?;
        let mut out = vec![];
        for z in zones {
            let cams: Vec<&str> = z["cameras"].as_array().into_iter().flatten().filter_map(|c| c.as_str()).collect();
            if !cams.is_empty() && !cams.contains(&id.as_str()) {
                continue;
            }
            let zid = z["id"].as_str().unwrap_or("GA-zone");
            let poly: Vec<(i64, i64)> = z["polygon_m"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|p| {
                    (
                        (p[0].as_f64().unwrap_or(0.0) * 1000.0).round() as i64,
                        (p[1].as_f64().unwrap_or(0.0) * 1000.0).round() as i64,
                    )
                })
                .collect();
            let mut zn: Vec<String> =
                z["rules"].as_array().into_iter().flatten().filter_map(|r| nouns.get(r.as_str()?).cloned()).collect();
            if let Some(n) = z["noun"].as_str() {
                zn.push(n.to_string());
            }
            for (k, noun) in zn.iter().enumerate() {
                let zid2 = if k == 0 { zid.to_string() } else { format!("{zid}-{noun}") };
                match vg360_engine::vg360_core::deck::deck_zone(&zid2, noun, &poly) {
                    Ok(dz) => out.push(dz),
                    Err(e) => return Some(Err(format!("GA zone {zid}: {e}"))),
                }
            }
        }
        Some(Ok(out))
    }

    // ------------------------------------------------------------------ in-app calibration runs

    fn global_run_file(&self) -> PathBuf {
        self.dir.join("run.json")
    }

    /// Snapshots of the run in progress, one folder per site camera (kept across restarts).
    fn pending_dir(&self) -> PathBuf {
        self.dir.join("pending")
    }

    fn save_run(&self, r: &Run) {
        let _ = std::fs::create_dir_all(&self.dir);
        let tmp = self.global_run_file().with_extension("json.tmp");
        if std::fs::write(&tmp, serde_json::to_string_pretty(r).unwrap_or_default()).is_ok() {
            let _ = std::fs::rename(&tmp, self.global_run_file());
        }
    }

    /// Start a run (Calibrate now): snapshots are taken from the cameras' own streams from the next frames.
    pub fn start_run(&self, who: &str, kind: RunKind) -> Result<Value, String> {
        let msg = format!(
            "taking {} snapshots per camera, {} s apart: keep the cameras still and the AprilTags on the deck",
            self.runs.snapshots, self.runs.snapshot_every_s
        );
        self.begin(who, kind, vec![], None, None, false, msg)
    }

    /// Start a re-fit of one camera against the permanent tags (`manual`: an engineer asked, so the result is
    /// promoted at once; else a trigger started it and the result is only staged). The camera needs a
    /// current calibration (its record is the starting point).
    pub fn start_refit(&self, name: &str, who: &str, manual: bool, trigger: &str) -> Result<Value, String> {
        if self.runs.ga.is_none() {
            return Err("no GA drawing ([calibration] ga): calibrate offline with vg360-calib".into());
        }
        if !self.links.iter().any(|(n, _)| n == name) {
            return Err(format!("{name}: no calibration is linked to this camera"));
        }
        if !self.cams().contains_key(name) {
            return Err(format!("{name}: not calibrated: run Calibrate now first"));
        }
        let base = file_sha(&self.dir.join("twin_cameras.json"));
        let msg = format!(
            "re-fitting {name} against the permanent tags: taking {} snapshots, {} s apart",
            self.runs.snapshots, self.runs.snapshot_every_s
        );
        self.begin(who, RunKind::Refit, vec![name.to_string()], Some(trigger.to_string()), base, !manual, msg)
    }

    #[allow(clippy::too_many_arguments)]
    fn begin(
        &self,
        who: &str,
        kind: RunKind,
        cameras: Vec<String>,
        trigger: Option<String>,
        base_twin_sha256: Option<String>,
        auto: bool,
        message: String,
    ) -> Result<Value, String> {
        if self.runs.ga.is_none() {
            return Err("no GA drawing ([calibration] ga): calibrate offline with vg360-calib".into());
        }
        if self.links.is_empty() {
            return Err("no camera has `calibration = \"<id>\"` in site.toml".into());
        }
        let mut run = lk(&self.run);
        if run.as_ref().is_some_and(|r| r.phase == "capturing" || r.phase == "calibrating") {
            return Err("a calibration run is already in progress".into());
        }
        let mut r = Run {
            started_by: who.into(),
            started_at: now_iso(),
            phase: "capturing".into(),
            captured: BTreeMap::new(),
            message,
            finished_at: None,
            id: self.new_run_id(),
            kind,
            sources: BTreeMap::new(),
            outcomes: BTreeMap::new(),
            manifest_sha256: None,
            promoted_by: None,
            promoted_at: None,
            kept: vec![],
            cameras,
            trigger,
            base_twin_sha256,
            auto,
        };
        r.captured = self.run_cameras(&r).into_iter().map(|(n, _)| (n, 0)).collect();
        *lk(&self.capture) = Some(Capture::new(self.next_epoch.fetch_add(1, Ordering::SeqCst), crate::now()));
        let _ = std::fs::remove_dir_all(self.pending_dir());
        self.save_run(&r);
        let v = serde_json::to_value(&r).unwrap_or_default();
        *run = Some(r);
        Ok(v)
    }

    /// (site camera, calibration id) of the cameras a run covers: its `cameras`, or every linked one.
    fn run_cameras(&self, r: &Run) -> Vec<(String, String)> {
        self.links.iter().filter(|(n, _)| r.cameras.is_empty() || r.cameras.contains(n)).cloned().collect()
    }

    /// The cameras of the run in progress (every linked one when there is none).
    fn active_cameras(&self) -> Vec<(String, String)> {
        match lk(&self.run).as_ref() {
            Some(r) => self.run_cameras(r),
            None => self.links.clone(),
        }
    }

    /// Whether a run is capturing or calibrating.
    pub fn run_active(&self) -> bool {
        lk(&self.run).as_ref().is_some_and(|r| r.phase == "capturing" || r.phase == "calibrating")
    }

    /// The newest run's start (any kind), unix s.
    fn last_run_start(&self) -> Option<f64> {
        self.runs().first().and_then(|r| parse_iso(&r.started_at))
    }

    /// Whether the schedule says a run should start at `now`.
    pub fn auto_due(&self, now: f64) -> bool {
        match self.runs.auto_h() {
            Some(h) => run_due(self.last_run_start(), now, self.started_up, h, self.runs.auto_quiet_s, self.run_active()),
            None => false,
        }
    }

    /// A trigger asks for a re-fit of `name` (tamper alarm, guard compensating, drift): started when
    /// [`refit_due`] allows and no staged re-fit is waiting, as an automatic run (its result is staged).
    /// A refusal is reported once per reason, so a persistent condition does not repeat it every frame.
    pub fn trigger_refit(&self, name: &str, trigger: &str, now: f64) -> Trigger {
        let calibrated = self.links.iter().any(|(n, _)| n == name) && self.cams().contains_key(name);
        let last = lk(&self.triggers).get(name).and_then(|t| t.last_refit);
        if !refit_due(self.runs.auto_refit, calibrated, self.run_active(), last, now, self.runs.refit_cooldown_s)
            || self.staged_refit(name).is_some()
        {
            return Trigger::Skipped;
        }
        let r = self.start_refit(name, "auto-refit", false, trigger);
        let mut g = lk(&self.triggers);
        let t = g.entry(name.to_string()).or_default();
        match r {
            Ok(v) => {
                t.last_refit = Some(now);
                t.last_refusal = None;
                Trigger::Started(v)
            }
            Err(e) if t.last_refusal.as_deref() == Some(e.as_str()) => Trigger::Skipped,
            Err(e) => {
                t.last_refusal = Some(e.clone());
                Trigger::Refused(e)
            }
        }
    }

    /// The guard's mode for `name` on this frame: how long it has been compensating without a break (s).
    pub fn note_guard(&self, name: &str, compensating: bool, now: f64) -> Option<f64> {
        compensated_for(&mut lk(&self.triggers).entry(name.to_string()).or_default().compensated_since, compensating, now)
    }

    /// Whether a drift check of `name` is due now; when it is, the check counts as started.
    pub fn claim_drift_check(&self, name: &str, now: f64) -> bool {
        if !self.links.iter().any(|(n, _)| n == name) || !self.cams().contains_key(name) || self.run_active() {
            return false;
        }
        let mut g = lk(&self.triggers);
        let t = g.entry(name.to_string()).or_default();
        let due = drift_due(t.last_drift, now, self.started_up, self.runs.drift_check_every_h, self.runs.auto_quiet_s);
        if due {
            t.last_drift = Some(now);
        }
        due
    }

    /// How far the permanent tags in this frame are from where the calibration puts them. Ok(None): fewer
    /// than 2 known tags seen. Heavy (tag detection): call off the frame loop.
    pub fn drift_check(
        &self,
        name: &str,
        rgb: &vg360_engine::vg360_core::imageops::Rgb,
    ) -> Result<Option<vg360_calib::refit::Drift>, String> {
        let (cam, lens, size) = {
            let g = self.cams();
            let c = g.get(name).ok_or("not calibrated")?;
            (c.cam.clone(), vg360_calib::refit::lens_from_record(&c.record)?, c.cam.size)
        };
        let tags = vg360_calib::refit::tags_from_report(&lk(&self.report)["tags"])?;
        let meta = vg360_calib::site::tag_meta(&self.load_ga()?)?;
        let g = to_gray(rgb, size).ok_or("frame does not match its size")?;
        Ok(vg360_calib::refit::tag_drift(&cam, &lens, &tags, &meta, &g.d, g.w, g.h))
    }

    /// When the next scheduled run is due (unix s), for the console; None when the schedule is off.
    pub fn next_auto_run(&self, _now: f64) -> Option<f64> {
        let h = self.runs.auto_h()?;
        let quiet_end = self.started_up + self.runs.auto_quiet_s;
        let t = match self.last_run_start() {
            None => quiet_end,
            Some(t) => (t + h * 3600.0).max(quiet_end),
        };
        Some(t)
    }

    /// (site camera, calibration id) of every linked camera.
    pub fn link_ids(&self) -> &[(String, String)] {
        &self.links
    }

    pub fn cancel_run(&self) {
        *lk(&self.capture) = None;
        let mut run = lk(&self.run);
        if let Some(r) = run.as_mut().filter(|r| r.phase == "capturing") {
            r.phase = "cancelled".into();
            r.message = "cancelled".into();
            r.finished_at = Some(now_iso());
            self.save_run(r);
        }
        drop(run);
        let _ = std::fs::remove_dir_all(self.pending_dir());
    }

    /// One frame of a linked camera's own stream while a run is capturing: kept every `snapshot_every_s`
    /// of server time, and written to `dir/pending/<camera>/`.
    pub fn capture_frame(&self, name: &str, rgb: &vg360_engine::vg360_core::imageops::Rgb) {
        let cams = self.active_cameras();
        if !cams.iter().any(|(n, _)| n == name) {
            return;
        }
        let mut g = lk(&self.capture);
        let Some(c) = g.as_mut() else { return };
        if c.active_done.contains(name) || c.failed.contains_key(name) {
            return; // the capture thread delivered (or gave up on) this camera
        }
        let now = crate::now();
        if c.next.get(name).is_some_and(|&t| now < t) {
            return;
        }
        let fr = c.frames.entry(name.to_string()).or_default();
        if fr.len() >= self.runs.snapshots || rgb.data.len() != rgb.w * rgb.h * 3 {
            return;
        }
        if c.size.get(name).is_some_and(|&s| s != (rgb.w, rgb.h)) {
            return; // the stream changed size mid-run: keep the first size
        }
        c.size.insert(name.to_string(), (rgb.w, rgb.h));
        let gray: Vec<u8> = rgb
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| ((p[0] as u32 * 299 + p[1] as u32 * 587 + p[2] as u32 * 114 + 500) / 1000) as u8)
            .collect();
        let d = self.pending_dir().join(name);
        let _ = std::fs::create_dir_all(&d);
        if let Some(img) = image::GrayImage::from_raw(rgb.w as u32, rgb.h as u32, gray.clone()) {
            let _ = img.save(d.join(format!("frame_{:02}.png", fr.len())));
        }
        fr.push(gray);
        c.next.insert(name.to_string(), now + self.runs.snapshot_every_s);
        let n = fr.len();
        drop(g);
        if let Some(r) = lk(&self.run).as_mut() {
            r.captured.insert(name.to_string(), n);
            self.save_run(r);
        }
    }

    /// Seconds a camera has to deliver all its snapshots, from the start of the run.
    fn deadline_s(&self) -> f64 {
        self.runs.snapshots as f64 * self.runs.snapshot_every_s + 60.0
    }

    /// The cameras the capture thread of the run in progress still has to serve (None: no run capturing).
    pub fn capture_plan(&self) -> Option<CapturePlan> {
        let cams = self.active_cameras();
        let g = lk(&self.capture);
        let c = g.as_ref()?;
        let cameras = cams
            .iter()
            .filter(|(n, _)| {
                c.frames.get(n).map_or(0, |f| f.len()) < self.runs.snapshots
                    && !c.failed.contains_key(n)
                    && !c.active_done.contains(n)
            })
            .cloned()
            .collect();
        Some(CapturePlan { epoch: c.epoch, snapshots: self.runs.snapshots, every_s: self.runs.snapshot_every_s, cameras })
    }

    /// Whether the capture `epoch` is still the one in progress (a cancel or a new run ends it).
    pub fn capture_alive(&self, epoch: u64) -> bool {
        lk(&self.capture).as_ref().is_some_and(|c| c.epoch == epoch)
    }

    /// The capture thread delivers a camera's snapshots (gray, `size` each): stored like passively captured
    /// ones (also in `pending/<camera>/`), the camera is complete and `source` is recorded. Replaces any
    /// frames the passive path took meanwhile. Refused when the capture `epoch` is over, the camera failed
    /// already, or the frames are too few or do not fit `size`.
    pub fn put_captured(
        &self,
        epoch: u64,
        name: &str,
        size: (usize, usize),
        frames: Vec<Vec<u8>>,
        source: &str,
    ) -> Result<(), String> {
        let cams = self.active_cameras();
        let mut g = lk(&self.capture);
        let c = g.as_mut().filter(|c| c.epoch == epoch).ok_or("the capture is over")?;
        if !cams.iter().any(|(n, _)| n == name) || c.failed.contains_key(name) {
            return Err(format!("{name}: not capturing"));
        }
        if frames.len() < self.runs.snapshots || frames.iter().any(|f| f.len() != size.0 * size.1 || f.is_empty()) {
            return Err(format!(
                "{name}: {} frames of {}x{} given, {} needed",
                frames.len(),
                size.0,
                size.1,
                self.runs.snapshots
            ));
        }
        let frames: Vec<Vec<u8>> = frames.into_iter().take(self.runs.snapshots).collect();
        let d = self.pending_dir().join(name);
        let _ = std::fs::remove_dir_all(&d);
        let _ = std::fs::create_dir_all(&d);
        for (i, f) in frames.iter().enumerate() {
            if let Some(img) = image::GrayImage::from_raw(size.0 as u32, size.1 as u32, f.clone()) {
                let _ = img.save(d.join(format!("frame_{i:02}.png")));
            }
        }
        let n = frames.len();
        c.frames.insert(name.to_string(), frames);
        c.size.insert(name.to_string(), size);
        c.active_done.insert(name.to_string());
        drop(g);
        if let Some(r) = lk(&self.run).as_mut() {
            r.captured.insert(name.to_string(), n);
            r.sources.insert(name.to_string(), source.to_string());
            self.save_run(r);
        }
        Ok(())
    }

    /// Record where a camera's snapshots come from (the passive stream path: "stream (notes)").
    pub fn note_source(&self, epoch: u64, name: &str, source: &str) {
        if !self.capture_alive(epoch) {
            return;
        }
        if let Some(r) = lk(&self.run).as_mut() {
            r.sources.insert(name.to_string(), source.to_string());
            self.save_run(r);
        }
    }

    /// A camera that cannot deliver: excluded from the run, outcome failed with `reason`.
    pub fn fail_camera(&self, epoch: u64, name: &str, reason: &str) {
        {
            let mut g = lk(&self.capture);
            let Some(c) = g.as_mut().filter(|c| c.epoch == epoch) else { return };
            if c.failed.contains_key(name) || c.active_done.contains(name) {
                return;
            }
            c.failed.insert(name.to_string(), reason.to_string());
        }
        self.record_failed(&[(name.to_string(), reason.to_string())]);
    }

    /// Failed captures into the run's outcomes (they survive into the final run.json).
    fn record_failed(&self, items: &[(String, String)]) {
        if items.is_empty() {
            return;
        }
        if let Some(r) = lk(&self.run).as_mut() {
            for (n, why) in items {
                r.outcomes.insert(
                    n.clone(),
                    Outcome { result: OutcomeResult::Failed, reasons: vec![why.clone()], record_sha256: None, refit: None },
                );
            }
            self.save_run(r);
        }
    }

    /// When every linked camera has delivered its snapshots or failed: the frames of those that delivered
    /// by calibration id, and the run moves to `calibrating` (the caller calibrates them off the frame
    /// loop). Cameras without their snapshots past the deadline (`snapshots × snapshot_every_s + 60 s`
    /// from the start of the run) fail here, so a run never waits forever. If no camera delivered, the
    /// run is finished as failed (outcomes recorded, `runs/<id>/run.json` written).
    pub fn take_captured(&self) -> Option<Taken> {
        self.take_captured_at(crate::now())
    }

    fn take_captured_at(&self, now: f64) -> Option<Taken> {
        // (the run lock is never taken while the capture lock is held, as start_run takes them the other way)
        let sources = lk(&self.run).as_ref().map(|r| r.sources.clone()).unwrap_or_default();
        let cams = self.active_cameras();
        let deadline = self.deadline_s();
        let (newly, taken) = {
            let mut g = lk(&self.capture);
            let c = g.as_mut()?;
            let done = |c: &Capture, n: &String| c.frames.get(n).map_or(0, |f| f.len()) >= self.runs.snapshots;
            let mut newly = vec![];
            if now - c.started > deadline {
                for (n, _) in &cams {
                    if !done(c, n) && !c.failed.contains_key(n) {
                        let src = sources.get(n).cloned().unwrap_or_else(|| "stream".into());
                        let why = format!("capture: no frames within {deadline:.0} s ({src})");
                        c.failed.insert(n.clone(), why.clone());
                        newly.push((n.clone(), why));
                    }
                }
            }
            let ready = cams.iter().all(|(n, _)| done(c, n) || c.failed.contains_key(n));
            (newly, if ready { g.take() } else { None })
        };
        self.record_failed(&newly);
        let c = taken?;
        let mut out = BTreeMap::new();
        let mut excluded = vec![];
        for (name, id) in &cams {
            match (c.frames.get(name), c.size.get(name)) {
                (Some(f), Some(&(w, h))) if f.len() >= self.runs.snapshots && !c.failed.contains_key(name) => {
                    out.insert(id.clone(), vg360_calib::calibrate::Frames { w, h, frames: f.clone() });
                }
                _ => excluded.push(name.clone()),
            }
        }
        if out.is_empty() {
            let why: Vec<String> = c.failed.iter().map(|(n, w)| format!("{n}: {w}")).collect();
            let msg = format!("no camera delivered its snapshots ({})", why.join("; "));
            self.fail_run(&msg);
            return Some(Taken::AllFailed(msg));
        }
        if let Some(r) = lk(&self.run).as_mut() {
            r.phase = "calibrating".into();
            r.message = "calibrating: vanishing points, lens, AprilTag bundle adjustment, GA alignment, coverage".into();
            if !excluded.is_empty() {
                r.message += &format!(" (without {}: no snapshots)", excluded.join(", "));
            }
            self.save_run(r);
        }
        Some(Taken::Frames(out))
    }

    /// A run in which no camera delivered: staged in `runs/<id>/` (outcomes, manifest) and finished as failed.
    fn fail_run(&self, msg: &str) {
        let run = lk(&self.run).clone();
        if let Some(mut run) = run.filter(|r| !r.id.is_empty()) {
            let run_dir = self.runs_dir().join(&run.id);
            self.seal_run(&mut run, &run_dir);
            self.update_active(&run);
        }
        self.finish_run(&Err(msg.to_string()));
    }

    /// The GA drawing: a `vg360.ga-deck/v1` JSON (or, with the vectoriser, a raster sheet).
    pub fn load_ga(&self) -> Result<Value, String> {
        let ga_p = self.runs.ga.as_ref().ok_or("no GA drawing ([calibration] ga)")?;
        let ext = ga_p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if ["png", "jpg", "jpeg", "tif", "tiff", "bmp"].contains(&ext.as_str()) {
            // a raster sheet: vectorised here with the mast marks, tags and zones of ga_mounts
            let mp = self
                .runs
                .ga_mounts
                .as_ref()
                .ok_or("a raster GA drawing needs [calibration] ga_mounts (mast marks and AprilTags)")?;
            let inp = vg360_calib::vectorise::SheetInputs::from_json(
                &serde_json::from_str(&std::fs::read_to_string(mp).map_err(|e| format!("{}: {e}", mp.display()))?)
                    .map_err(|e| format!("{}: {e}", mp.display()))?,
            )?;
            let img = image::open(ga_p).map_err(|e| format!("{}: {e}", ga_p.display()))?.to_luma8();
            let (w, h) = (img.width() as usize, img.height() as usize);
            let plan = vg360_calib::vectorise::vectorise(img.as_raw(), w, h, &Default::default())?;
            let ga = vg360_calib::vectorise::ga_json(&plan, &inp);
            let _ = std::fs::create_dir_all(&self.dir);
            let _ =
                std::fs::write(self.dir.join("ga_deck_vectorised.json"), serde_json::to_string_pretty(&ga).unwrap_or_default());
            let _ =
                vg360_calib::vectorise::check_image(img.as_raw(), w, h, &plan, Some(&inp)).save(self.dir.join("ga_check.png"));
            return Ok(ga);
        }
        serde_json::from_str(&std::fs::read_to_string(ga_p).map_err(|e| format!("{}: {e}", ga_p.display()))?)
            .map_err(|e| format!("{}: {e}", ga_p.display()))
    }

    /// Calibrate a run's snapshots (by calibration id) into `dir/runs/<id>/` (snapshots, results, manifest);
    /// `dir` itself is untouched until the run is promoted. A manual run is promoted at once, proposed by
    /// its starter (see [`Self::promote`]).
    /// Returns the summary lines and the site cameras whose calibration changed or was dropped. On an
    /// error the current calibration is untouched.
    pub fn calibrate(
        &self,
        mut frames: BTreeMap<String, vg360_calib::calibrate::Frames>,
    ) -> Result<(Vec<String>, Vec<String>), String> {
        if lk(&self.run).as_ref().is_some_and(|r| r.kind == RunKind::Refit) {
            return self.refit(frames);
        }
        let ga = self.load_ga()?;
        let mut lines = rescale_to_ga(&ga, &mut frames)?;
        // keep the snapshots first, so a failed run can be repeated offline (vg360-calib calibrate --frames ...)
        let mut run = lk(&self.run).clone().unwrap_or_else(|| Run {
            started_by: "vg360-calib".into(),
            started_at: now_iso(),
            phase: "calibrating".into(),
            captured: BTreeMap::new(),
            message: String::new(),
            finished_at: None,
            id: self.new_run_id(),
            kind: RunKind::Manual,
            sources: BTreeMap::new(),
            outcomes: BTreeMap::new(),
            manifest_sha256: None,
            promoted_by: None,
            promoted_at: None,
            kept: vec![],
            cameras: vec![],
            trigger: None,
            base_twin_sha256: None,
            auto: false,
        });
        if run.id.is_empty() {
            run.id = self.new_run_id();
        }
        // cameras that failed to capture were recorded as failed already: those outcomes stay
        let capture_failures = run.outcomes.clone();
        let run_dir = self.runs_dir().join(&run.id);
        let hist = run_dir.clone();
        for (id, fr) in &frames {
            let d = hist.join("snapshots").join(id);
            std::fs::create_dir_all(&d).map_err(|e| format!("{}: {e}", d.display()))?;
            for (i, g) in fr.frames.iter().enumerate() {
                if let Some(img) = image::GrayImage::from_raw(fr.w as u32, fr.h as u32, g.clone()) {
                    let _ = img.save(d.join(format!("frame_{i:02}.png")));
                }
            }
        }
        let t0 = std::time::Instant::now();
        let name_of =
            |id: &str| self.links.iter().find(|(_, i)| i == id).map(|(n, _)| n.clone()).unwrap_or_else(|| id.to_string());
        let produced = vg360_calib::site::calibrate_site(&ga, &frames, &vg360_calib::site::Options::default())
            .and_then(|s| vg360_calib::site::write_outputs(&s, &run_dir));
        let result = match produced {
            Ok(l) => {
                lines.extend(l);
                run.outcomes = self.outcomes_from(&run_dir);
                Ok(())
            }
            Err(e) => {
                let why = format!(
                    "{e} (snapshots kept in {}; the current calibration is unchanged)",
                    run_dir.join("snapshots").display()
                );
                run.outcomes = frames
                    .keys()
                    .map(|id| {
                        (
                            name_of(id),
                            Outcome { result: OutcomeResult::Failed, reasons: vec![e.clone()], record_sha256: None, refit: None },
                        )
                    })
                    .collect();
                Err(why)
            }
        };
        run.outcomes.extend(capture_failures);
        self.seal_run(&mut run, &run_dir);
        self.update_active(&run);
        result?;
        lines.push(format!("{:.1} s; staged in {}", t0.elapsed().as_secs_f64(), run_dir.display()));
        // a manual run is proposed by its starter at once; a scheduled run waits for `promote`
        let changed = if auto_promotes(&run) { self.promote_inner(&run.id, &run.started_by, false)?.0 } else { vec![] };
        Ok((lines, changed))
    }

    /// The re-fit run's one camera: its frames (by calibration id) are fitted against the permanent tags
    /// into `dir/runs/<id>/` (a complete result set: the other cameras' files are copied from `dir`);
    /// `dir` itself is untouched until the run is promoted. Same return as [`Self::calibrate`].
    fn refit(&self, mut frames: BTreeMap<String, vg360_calib::calibrate::Frames>) -> Result<(Vec<String>, Vec<String>), String> {
        let mut run = lk(&self.run).clone().ok_or("no re-fit run")?;
        let run_dir = self.runs_dir().join(&run.id);
        let cams = self.run_cameras(&run);
        let (name, id) = cams.first().cloned().ok_or("re-fit: no camera")?;
        let outcome_failed = |why: &str| Outcome {
            result: OutcomeResult::Failed,
            reasons: vec![if why.starts_with("re-fit: ") { why.to_string() } else { format!("re-fit: {why}") }],
            record_sha256: None,
            refit: None,
        };
        let t0 = std::time::Instant::now();
        let mut lines = vec![];
        let produced = (|| -> Result<(Vec<String>, vg360_calib::refit::RefitSite), String> {
            let ga = self.load_ga()?;
            lines = rescale_to_ga(&ga, &mut frames)?;
            if frames.len() != 1 || !frames.contains_key(&id) {
                return Err(format!("re-fit: expected the snapshots of {name} ({id}) only"));
            }
            // keep the snapshots first, so a failed run can be repeated offline
            for (cid, fr) in &frames {
                let d = run_dir.join("snapshots").join(cid);
                std::fs::create_dir_all(&d).map_err(|e| format!("{}: {e}", d.display()))?;
                for (i, g) in fr.frames.iter().enumerate() {
                    if let Some(img) = image::GrayImage::from_raw(fr.w as u32, fr.h as u32, g.clone()) {
                        let _ = img.save(d.join(format!("frame_{i:02}.png")));
                    }
                }
            }
            let twin = read_twin(&self.dir)?;
            let size = twin["cameras"][&id]["calibration"]["image_size"].clone();
            let reference = image::open(self.dir.join(format!("reference_{id}.png")))
                .ok()
                .map(|i| i.to_luma8())
                .filter(|g| size[0].as_u64() == Some(g.width() as u64) && size[1].as_u64() == Some(g.height() as u64));
            let site = vg360_calib::refit::refit_site(
                &twin,
                &ga,
                &id,
                &frames[&id],
                reference.as_ref().map(|g| g.as_raw().as_slice()),
                &vg360_calib::refit::RefitOpts::default(),
            )?;
            let l = vg360_calib::refit::write_refit_outputs(&site, &run_dir)?;
            // a complete result set: whatever else the current calibration has and the run does not
            for f in std::fs::read_dir(&self.dir).map_err(|e| e.to_string())?.flatten() {
                let (p, n) = (f.path(), f.file_name().to_string_lossy().to_string());
                let extra = n == "ga_check.png" || n == "ga_deck_vectorised.json";
                if p.is_file() && (is_result_file(&n) || extra) && !run_dir.join(&n).exists() {
                    std::fs::copy(&p, run_dir.join(&n)).map_err(|e| format!("{n}: {e}"))?;
                }
            }
            Ok((l, site))
        })();
        let result = match produced {
            Ok((l, site)) => {
                lines.extend(l);
                let c = &site.cam;
                let refit = json!({"delta": serde_json::to_value(&c.delta).unwrap_or_default(), "rms_px": c.fit.rms_px,
                                   "tags_used": c.tags_used, "motion_from": c.motion_from});
                let o = if c.reasons.is_empty() {
                    Outcome {
                        result: OutcomeResult::Ok,
                        reasons: vec![],
                        // the record as written (and as `adopt` will read it back), not the in-memory value
                        record_sha256: read_twin(&run_dir)
                            .ok()
                            .map(|v| record_sha(&v["cameras"][&id]))
                            .or_else(|| Some(record_sha(&site.twin["cameras"][&id]))),
                        refit: Some(refit),
                    }
                } else {
                    Outcome {
                        result: OutcomeResult::NeedsReview,
                        reasons: c.reasons.clone(),
                        record_sha256: None,
                        refit: Some(refit),
                    }
                };
                run.outcomes.insert(name.clone(), o);
                Ok(())
            }
            Err(e) => {
                run.outcomes.insert(name.clone(), outcome_failed(&e));
                Err(format!(
                    "{e} (snapshots kept in {}; the current calibration is unchanged)",
                    run_dir.join("snapshots").display()
                ))
            }
        };
        self.seal_run(&mut run, &run_dir);
        self.update_active(&run);
        result?;
        lines.push(format!("{:.1} s; staged in {}", t0.elapsed().as_secs_f64(), run_dir.display()));
        let changed = if auto_promotes(&run) { self.promote_inner(&run.id, &run.started_by, false)?.0 } else { vec![] };
        Ok((lines, changed))
    }

    /// The newest finished re-fit of `name` that is ready to be promoted: done, ok, not promoted, newer than
    /// the camera's confirmation, and staged against the calibration that is current now. (run id, its outcome's
    /// `refit` data)
    pub fn staged_refit(&self, name: &str) -> Option<(String, Value)> {
        let cur = file_sha(&self.dir.join("twin_cameras.json"));
        let confirmed_at = self.cams().get(name).and_then(|c| c.p.confirmed_at.clone());
        let r = self.runs().into_iter().find(|r| {
            r.kind == RunKind::Refit && r.cameras.iter().any(|c| c == name) && (r.phase == "done" || r.phase == "failed")
        })?;
        let o = r.outcomes.get(name)?;
        let fresh = match (&confirmed_at, r.finished_at.as_deref().and_then(parse_iso)) {
            (Some(c), Some(f)) => parse_iso(c).is_none_or(|c| f >= c),
            _ => true,
        };
        (r.phase == "done"
            && o.result == OutcomeResult::Ok
            && r.promoted_by.is_none()
            && fresh
            && cur.is_some()
            && r.base_twin_sha256 == cur)
            .then(|| (r.id.clone(), o.refit.clone().unwrap_or(Value::Null)))
    }

    fn runs_dir(&self) -> PathBuf {
        self.dir.join("runs")
    }

    /// `YYYYMMDDTHHMMSSZ` of now, with `-2`, `-3`… when that id is taken.
    fn new_run_id(&self) -> String {
        let base: String = now_iso().chars().filter(|c| *c != '-' && *c != ':').collect();
        let mut id = base.clone();
        let mut n = 2;
        while self.runs_dir().join(&id).exists() {
            id = format!("{base}-{n}");
            n += 1;
        }
        id
    }

    /// Per site camera, from the `twin_cameras.json` a run produced in `run_dir`.
    fn outcomes_from(&self, run_dir: &Path) -> BTreeMap<String, Outcome> {
        let twin = read_twin(run_dir);
        // vg360-calib says why a camera was left out ("no tags detected in 9 frame(s)", ...)
        let report: Value = std::fs::read_to_string(run_dir.join("report.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or(Value::Null);
        let unlinked = |id: &str| {
            report["unlinked_cameras"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|u| u["camera"] == id)
                .and_then(|u| u["reason"].as_str())
                .map(|r| format!("not calibrated: {r}"))
        };
        self.links
            .iter()
            .map(|(name, id)| {
                let o = match &twin {
                    Err(e) => {
                        Outcome { result: OutcomeResult::Failed, reasons: vec![e.clone()], record_sha256: None, refit: None }
                    }
                    Ok(v) if v["cameras"][id].is_null() => Outcome {
                        result: OutcomeResult::Failed,
                        reasons: vec![unlinked(id).unwrap_or_else(|| "not in the calibration output".into())],
                        record_sha256: None,
                        refit: None,
                    },
                    Ok(v) => {
                        let rec = &v["cameras"][id];
                        if needs_review(rec) {
                            let reasons = rec["calibration"]["quality"]["review_reasons"]
                                .as_array()
                                .into_iter()
                                .flatten()
                                .filter_map(|r| r.as_str().map(String::from))
                                .collect();
                            Outcome { result: OutcomeResult::NeedsReview, reasons, record_sha256: None, refit: None }
                        } else {
                            Outcome {
                                result: OutcomeResult::Ok,
                                reasons: vec![],
                                record_sha256: Some(record_sha(rec)),
                                refit: None,
                            }
                        }
                    }
                };
                (name.clone(), o)
            })
            .collect()
    }

    /// Write `manifest.json` (sha256 of every file of the run but run.json and itself) and `run.json`.
    fn seal_run(&self, run: &mut Run, run_dir: &Path) {
        let _ = std::fs::create_dir_all(run_dir);
        let manifest: BTreeMap<String, String> = files_under(run_dir)
            .iter()
            .map(|p| (rel_slash(run_dir, p), p))
            .filter(|(r, _)| r != "run.json" && r != "manifest.json")
            .filter_map(|(r, p)| file_sha(p).map(|h| (r, h)))
            .collect();
        let bytes = serde_json::to_string_pretty(&manifest).unwrap_or_default();
        let _ = std::fs::write(run_dir.join("manifest.json"), bytes.as_bytes());
        run.manifest_sha256 = Some(sha256_hex(bytes.as_bytes()));
        self.save_run_dir(run, run_dir);
    }

    fn save_run_dir(&self, run: &Run, run_dir: &Path) {
        let _ = std::fs::create_dir_all(run_dir);
        let _ = std::fs::write(run_dir.join("run.json"), serde_json::to_string_pretty(run).unwrap_or_default());
    }

    /// Keep the active run (and the global run file) in step with `r`.
    fn update_active(&self, r: &Run) {
        let mut g = lk(&self.run);
        if g.as_ref().is_some_and(|a| a.id == r.id) {
            *g = Some(r.clone());
            self.save_run(r);
        }
    }

    /// Make the results of a staged run the current ones: they are checked against the run's manifest,
    /// the current results go to `history/<time>/`, and the cameras are adopted as PROPOSED by `who`
    /// (another engineer confirms). Returns the site cameras that changed.
    pub fn promote(&self, id: &str, who: &str) -> Result<Vec<String>, String> {
        Ok(self.promote_inner(id, who, true)?.0)
    }

    fn run_dir_of(&self, id: &str) -> Result<PathBuf, String> {
        if id.is_empty() || !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
            return Err(format!("no run {id}"));
        }
        let d = self.runs_dir().join(id);
        d.is_dir().then_some(d).ok_or_else(|| format!("no run {id}"))
    }

    fn promote_inner(&self, id: &str, who: &str, need_ok: bool) -> Result<(Vec<String>, Run), String> {
        let run_dir = self.run_dir_of(id)?;
        let mut run: Run = std::fs::read_to_string(run_dir.join("run.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .ok_or_else(|| format!("run {id} has no readable run.json"))?;
        let changed_err = |f: &str| format!("run {id} changed on disk: {f}");
        let mbytes = std::fs::read(run_dir.join("manifest.json")).map_err(|_| changed_err("manifest.json"))?;
        if run.manifest_sha256.as_deref() != Some(&sha256_hex(&mbytes)) {
            return Err(changed_err("manifest.json"));
        }
        let manifest: BTreeMap<String, String> = serde_json::from_slice(&mbytes).map_err(|_| changed_err("manifest.json"))?;
        for (f, h) in &manifest {
            if file_sha(&run_dir.join(f)).as_deref() != Some(h) {
                return Err(changed_err(f));
            }
        }
        if let Some(extra) = files_under(&run_dir)
            .iter()
            .map(|p| rel_slash(&run_dir, p))
            .find(|r| r != "run.json" && r != "manifest.json" && !manifest.contains_key(r))
        {
            return Err(changed_err(&extra));
        }
        if let (RunKind::Refit, Some(b)) = (run.kind, &run.base_twin_sha256) {
            if file_sha(&self.dir.join("twin_cameras.json")).as_ref() != Some(b) {
                return Err(format!("the calibration changed since re-fit {id} was staged: re-fit again"));
            }
        }
        let ok: Vec<&String> = run.outcomes.iter().filter(|(_, o)| o.result == OutcomeResult::Ok).map(|(n, _)| n).collect();
        if need_ok && ok.is_empty() {
            return Err(format!("run {id} has no camera that calibrated ok: nothing to promote"));
        }
        if !run_dir.join("twin_cameras.json").is_file() {
            return Err(format!("run {id} produced no twin_cameras.json"));
        }
        // a camera that failed in this run keeps its current calibration (record, overlay, reference)
        let current = read_twin(&self.dir).ok();
        let kept: Vec<(String, String)> = self
            .links
            .iter()
            .filter(|(n, id)| {
                run.outcomes.get(n).is_some_and(|o| o.result == OutcomeResult::Failed)
                    && current.as_ref().is_some_and(|v| !v["cameras"][id].is_null())
            })
            .cloned()
            .collect();
        let keeps =
            |name: &str| kept.iter().any(|(_, id)| name == format!("overlay_{id}.png") || name == format!("reference_{id}.png"));
        let mut hist = self.dir.join("history").join(now_iso().replace(':', "-"));
        let base = hist.clone();
        let mut n = 2;
        while hist.exists() {
            hist = PathBuf::from(format!("{}-{n}", base.display()));
            n += 1;
        }
        std::fs::create_dir_all(&hist).map_err(|e| format!("{}: {e}", hist.display()))?;
        for f in std::fs::read_dir(&self.dir).map_err(|e| e.to_string())?.flatten() {
            let (p, name) = (f.path(), f.file_name().to_string_lossy().to_string());
            if p.is_file() && is_result_file(&name) {
                if keeps(&name) {
                    let _ = std::fs::copy(&p, hist.join(&name));
                } else {
                    let _ = std::fs::rename(&p, hist.join(&name));
                }
            }
        }
        for f in std::fs::read_dir(&run_dir).map_err(|e| e.to_string())?.flatten() {
            let (p, name) = (f.path(), f.file_name().to_string_lossy().to_string());
            if !p.is_file() || !is_result_file(&name) || keeps(&name) {
                continue;
            }
            if name == "twin_cameras.json" && !kept.is_empty() {
                let mut v = read_twin(&run_dir)?;
                if !v["cameras"].is_object() {
                    v["cameras"] = json!({});
                }
                for (_, id) in &kept {
                    v["cameras"][id] = current.as_ref().map(|c| c["cameras"][id].clone()).unwrap_or(Value::Null);
                }
                std::fs::write(self.dir.join(&name), serde_json::to_string_pretty(&v).unwrap_or_default())
                    .map_err(|e| format!("{name}: {e}"))?;
            } else {
                std::fs::copy(&p, self.dir.join(&name)).map_err(|e| format!("{name}: {e}"))?;
            }
        }
        let kept_names: Vec<String> = kept.iter().map(|(n, _)| n.clone()).collect();
        if !kept_names.is_empty() {
            eprintln!("calibration run {id}: kept the current calibration of {} (failed in this run)", kept_names.join(", "));
        }
        run.kept = kept_names;
        let changed = self.adopt(who)?;
        let not_ok: Vec<String> = run
            .outcomes
            .iter()
            .filter(|(_, o)| o.result != OutcomeResult::Ok)
            .map(|(n, o)| format!("{n} ({:?})", o.result))
            .collect();
        if !not_ok.is_empty() {
            eprintln!("calibration run {id} promoted by {who}; cameras not ok: {}", not_ok.join(", "));
        }
        run.promoted_by = Some(who.to_string());
        run.promoted_at = Some(now_iso());
        self.save_run_dir(&run, &run_dir);
        self.update_active(&run);
        self.refresh_last_runs();
        Ok((changed, run))
    }

    /// Every run's `run.json`, newest first.
    pub fn runs(&self) -> Vec<Run> {
        let mut v: Vec<Run> = std::fs::read_dir(self.runs_dir())
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| std::fs::read_to_string(e.path().join("run.json")).ok())
            .filter_map(|t| serde_json::from_str::<Run>(&t).ok())
            .collect();
        v.sort_by(|a, b| b.id.cmp(&a.id));
        v
    }

    pub fn run(&self, id: &str) -> Option<(Run, Value)> {
        let d = self.run_dir_of(id).ok()?;
        let r: Run = serde_json::from_str(&std::fs::read_to_string(d.join("run.json")).ok()?).ok()?;
        let m = std::fs::read_to_string(d.join("manifest.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or(Value::Null);
        Some((r, m))
    }

    /// A file of a run: `name` is a top-level file, or `snapshots/<cam>/frame_NN.png`.
    pub fn run_file(&self, id: &str, name: &str) -> Option<PathBuf> {
        let plain =
            |s: &str| !s.is_empty() && !s.starts_with('.') && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
        let parts: Vec<&str> = name.split('/').collect();
        let ok = match parts.as_slice() {
            [f] => plain(f),
            ["snapshots", cam, f] => plain(cam) && plain(f) && f.starts_with("frame_") && f.ends_with(".png"),
            _ => false,
        };
        if !ok || name.contains("..") {
            return None;
        }
        let d = self.run_dir_of(id).ok()?;
        let p = d.join(name);
        p.is_file().then_some(p)
    }

    /// Delete runs beyond the newest [`KEEP_RUNS`], except promoted ones and those started in the last 24 h.
    fn retain_runs(&self) {
        self.retain_runs_at(crate::now());
    }

    fn retain_runs_at(&self, now: f64) {
        for r in self.runs().into_iter().skip(KEEP_RUNS) {
            let recent = parse_iso(&r.started_at).is_none_or(|t| now - t < 86400.0);
            if r.promoted_by.is_none() && !recent && !r.id.is_empty() {
                if let Ok(d) = self.run_dir_of(&r.id) {
                    let _ = std::fs::remove_dir_all(d);
                }
            }
        }
    }

    /// Adopt `twin_cameras.json` as it is now in `dir` after a run by `who`: a camera whose record,
    /// reference or overlay changed gets the new model and monitor and is PROPOSED by `who` (not
    /// confirmed; NEEDS_REVIEW records are never pending); a camera missing from the file is dropped
    /// from calibration management. Returns the site cameras that changed.
    pub fn adopt(&self, who: &str) -> Result<Vec<String>, String> {
        let v = read_twin(&self.dir)?;
        let bounds = deck_bounds(&v);
        let mut changed = vec![];
        for (name, id) in &self.links {
            if v["cameras"][id].is_null() {
                let removed = self.cams().remove(name).is_some();
                lk(&self.uncalibrated).insert(
                    name.clone(),
                    (
                        id.clone(),
                        "not in the latest calibration run (no tag linked it to the other cameras): calibrate again".into(),
                    ),
                );
                if removed {
                    changed.push(name.clone());
                }
                continue;
            }
            let l = load_camera(&self.dir, &v, name, id, &self.model, bounds, self.tol_m)?;
            let review = needs_review(&l.record);
            let fresh = |lc: Lifecycle| Persisted {
                lifecycle: Some(if review { Lifecycle { pending: false, ..lc } } else { lc.step(Ev::Propose) }),
                proposed_by: (!review).then(|| who.to_string()),
                proposed_at: (!review).then(now_iso),
                confirmed_by: None,
                confirmed_at: None,
                record_sha256: Some(l.record_sha.clone()),
                overlay_sha256: l.overlay_sha.clone(),
                reference_sha256: l.reference_sha.clone(),
            };
            let mut g = self.cams();
            match g.get_mut(name) {
                Some(c) => {
                    if c.p.record_sha256.as_deref() == Some(&l.record_sha)
                        && c.p.reference_sha256 == l.reference_sha
                        && c.p.overlay_sha256 == l.overlay_sha
                    {
                        continue;
                    }
                    c.p = fresh(lifecycle(&c.p));
                    c.record = l.record;
                    c.cam = l.cam;
                    c.lens = l.lens;
                    c.monitor = l.monitor;
                    c.unmonitored = l.unmonitored;
                    c.busy = false;
                    c.generation += 1;
                    c.next_check = 0.0;
                    c.last = None;
                    c.lens_status = "OK".into();
                }
                None => {
                    g.insert(
                        name.clone(),
                        CalCamera {
                            id: id.clone(),
                            p: fresh(Lifecycle { state: CalState::Invalid, pending: false }),
                            record: l.record,
                            cam: l.cam,
                            lens: l.lens,
                            last: None,
                            unmonitored: l.unmonitored,
                            monitor: l.monitor,
                            busy: false,
                            generation: 0,
                            next_check: 0.0,
                            lens_status: "OK".into(),
                        },
                    );
                    drop(g);
                    lk(&self.uncalibrated).remove(name);
                }
            }
            changed.push(name.clone());
        }
        *lk(&self.site) = v["site"].clone();
        *lk(&self.report) = v["report"].clone();
        self.save();
        Ok(changed)
    }

    pub fn finish_run(&self, r: &Result<(Vec<String>, Vec<String>), String>) {
        if let Some(run) = lk(&self.run).as_mut() {
            run.finished_at = Some(now_iso());
            match r {
                Ok((lines, changed)) => {
                    run.phase = "done".into();
                    let what = if changed.is_empty() { "nothing changed".into() } else { changed.join(", ") };
                    run.message = match &run.promoted_by {
                        Some(by) => {
                            format!("{} | proposed by {by} (another engineer must confirm): {what}", lines.join(" | "))
                        }
                        None => format!("{} | staged as run {}: not adopted until it is promoted", lines.join(" | "), run.id),
                    };
                }
                Err(e) => {
                    run.phase = "failed".into();
                    run.message = e.clone();
                }
            }
            self.save_run(run);
            if !run.id.is_empty() {
                self.save_run_dir(run, &self.runs_dir().join(&run.id));
            }
        }
        // the snapshots are in runs/<id>/ now (calibrate keeps them, failed or not)
        let _ = std::fs::remove_dir_all(self.pending_dir());
        self.retain_runs();
        self.refresh_last_runs();
    }

    /// After a restart: show the last run, and continue one that was capturing or calibrating from the
    /// snapshots already on disk (one that had all its snapshots is calibrated again at the next frame).
    fn resume_run(&self) {
        let Some(mut r) = std::fs::read_to_string(self.global_run_file()).ok().and_then(|t| serde_json::from_str::<Run>(&t).ok())
        else {
            return;
        };
        if r.id.is_empty() {
            r.id = self.new_run_id();
        }
        if self.runs.ga.is_some() && (r.phase == "capturing" || r.phase == "calibrating") {
            let (mut frames, mut size) = (BTreeMap::new(), BTreeMap::new());
            for (name, _) in &self.run_cameras(&r) {
                let mut v = vec![];
                let mut files: Vec<PathBuf> = std::fs::read_dir(self.pending_dir().join(name))
                    .map(|d| d.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "png")).collect())
                    .unwrap_or_default();
                files.sort();
                for f in files.into_iter().take(self.runs.snapshots) {
                    if let Ok(img) = image::open(&f) {
                        let g = img.to_luma8();
                        let sz = (g.width() as usize, g.height() as usize);
                        if *size.entry(name.clone()).or_insert(sz) == sz {
                            v.push(g.into_raw());
                        }
                    }
                }
                r.captured.insert(name.clone(), v.len());
                frames.insert(name.clone(), v);
            }
            let kept: usize = frames.values().map(|v| v.len()).sum();
            r.phase = "capturing".into();
            r.message = format!(
                "resumed after a restart at {} with {kept} snapshot(s) kept; taking the rest ({} per camera, {} s apart)",
                now_iso(),
                self.runs.snapshots,
                self.runs.snapshot_every_s
            );
            let mut cap = Capture::new(self.next_epoch.fetch_add(1, Ordering::SeqCst), crate::now());
            (cap.frames, cap.size) = (frames, size);
            *lk(&self.capture) = Some(cap);
            self.save_run(&r);
        } else if r.phase == "capturing" || r.phase == "calibrating" {
            r.phase = "failed".into();
            r.message = "interrupted by a restart, and in-app runs are off ([calibration] ga is not set)".into();
        }
        *lk(&self.run) = Some(r);
    }
}

/// The decoder may scale the stream ([decode] width/height); the GA's camera_mounts give each camera's
/// native size: scale the snapshots back so focal lengths and tag sizes are native. Returns notes.
fn rescale_to_ga(ga: &Value, frames: &mut BTreeMap<String, vg360_calib::calibrate::Frames>) -> Result<Vec<String>, String> {
    let mut lines = vec![];
    for m in ga["camera_mounts"].as_array().into_iter().flatten() {
        let (Some(id), Some(w), Some(h)) = (m["camera_id"].as_str(), m["image_size"][0].as_u64(), m["image_size"][1].as_u64())
        else {
            continue;
        };
        if let Some(fr) = frames.get_mut(id) {
            if (fr.w as u64, fr.h as u64) != (w, h) {
                lines.push(format!("{id}: snapshots {}×{} scaled to the GA's {w}×{h}", fr.w, fr.h));
                for g in fr.frames.iter_mut() {
                    let img = image::GrayImage::from_raw(fr.w as u32, fr.h as u32, std::mem::take(g)).ok_or("bad snapshot")?;
                    *g = image::imageops::resize(&img, w as u32, h as u32, image::imageops::FilterType::Triangle).into_raw();
                }
                (fr.w, fr.h) = (w as usize, h as usize);
            }
        }
    }
    Ok(lines)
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

    #[test]
    fn run_due_table() {
        let (up, h, q) = (1000.0, 1.0, 300.0);
        // quiet period after startup, and an active run, block everything
        assert!(!run_due(None, 1200.0, up, h, q, false));
        assert!(!run_due(None, 2000.0, up, h, q, true));
        // no run yet, past the quiet period: due
        assert!(run_due(None, 1300.0, up, h, q, false));
        // last run 30 min ago, every 1 h: not due; 1 h ago: due
        assert!(!run_due(Some(2000.0), 3800.0, up, h, q, false));
        assert!(run_due(Some(2000.0), 5600.0, up, h, q, false));
        // an old run but still quiet: not due
        assert!(!run_due(Some(0.0), 1100.0, up, h, q, false));
    }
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
        Calibrations::load(dir, None, &links(), state, 1.0, 0.10, RunSettings::default()).unwrap()
    }

    fn rgb(img: &image::GrayImage) -> Rgb {
        let data = img.pixels().flat_map(|p| [p.0[0]; 3]).collect();
        Rgb { w: img.width() as usize, h: img.height() as usize, data }
    }

    fn health_of(c: &Calibrations, has_frame: bool) -> crate::health::Status {
        use crate::health::{derive, GuardView, Inputs};
        let g = GuardView { status: "Ok".into(), mode: "Aligned".into(), suspended: None, reference_ready: true };
        derive(&Inputs { stream_error: None, has_frame, guard: Some(g), cal: c.health_view("S1"), run: c.run_view("S1") })
    }

    #[test]
    fn health_follows_the_calibration_lifecycle() {
        use crate::health::{Health, Reason};
        let (dir, state) = setup("health", record("CAM-01", 0.0, "PROPOSED"));
        let c = load(&dir, &state);
        assert!(c.health_view("NOPE").is_none());
        // a camera never proposed starts INVALID in the lifecycle: it reads as "not confirmed", not "moved"
        let s = health_of(&c, true);
        assert_eq!((s.health, s.reason), (Health::NeedsAssistance, Some(Reason::NotConfirmed)), "{s:?}");
        c.propose("S1", "alice").unwrap();
        // proposed but not yet confirmed: still INVALID (only a confirmation makes the state OK)
        assert!(c.health_view("S1").unwrap().pending);
        let s = health_of(&c, true);
        assert_eq!(s.reason, Some(Reason::NotConfirmed));
        assert!(s.detail.contains("awaiting"), "{s:?}");
        c.confirm("S1", "bob").unwrap();
        let s = health_of(&c, true);
        assert_eq!((s.health, s.reason), (Health::Ok, None), "{s:?}");
        // the camera is moved far: the tamper monitor invalidates the calibration
        let moved = rgb(&scene(150));
        let mut t = crate::now();
        for _ in 0..30 {
            t += 2.0;
            c.observe_at("S1", &moved, t);
            if c.health_view("S1").unwrap().state == CalState::Invalid {
                break;
            }
        }
        let v = c.health_view("S1").unwrap();
        assert_eq!(v.state, CalState::Invalid, "{v:?}");
        let s = health_of(&c, true);
        assert_eq!(s.health, Health::NeedsAssistance);
        assert!(matches!(s.reason, Some(Reason::MovedTooFar | Reason::ViewLost | Reason::Blocked)), "{s:?}");
    }

    #[test]
    fn rigid_2d_recovers_a_plan_rotation_and_shift() {
        let (th, tx, ty) = (0.3f64, 12.5, -4.0);
        let a = [[0.0, 0.0], [30.0, 2.0], [14.0, 20.0], [-3.0, 9.0]];
        let b: Vec<[f64; 2]> =
            a.iter().map(|p| [th.cos() * p[0] - th.sin() * p[1] + tx, th.sin() * p[0] + th.cos() * p[1] + ty]).collect();
        let x = rigid_2d(&a, &b);
        assert!((x[0] - th).abs() < 1e-9 && (x[1] - tx).abs() < 1e-9 && (x[2] - ty).abs() < 1e-9, "{x:?}");
        let al = TwinAlign {
            cameras: vec![],
            rotation_deg: 0.0,
            shift_m: [0.0; 2],
            residual_m: 0.0,
            residual_identity_m: 0.0,
            ok: true,
            note: String::new(),
            xf: x,
        };
        for (p, q) in a.iter().zip(&b) {
            let r = al.apply(*p);
            assert!((r[0] - q[0]).hypot(r[1] - q[1]) < 1e-9);
        }
        // one point: no rotation (only the identity is checked)
        assert_eq!(rigid_2d(&a[..1], &b[..1])[0], 0.0);
    }

    /// In-app runs: before any run a linked camera is "not calibrated" (alerts muted); a run's results
    /// are proposed by the engineer who started it, so that engineer cannot confirm them; a camera that a
    /// later run leaves out is dropped from calibration management.
    #[test]
    fn calibration_runs_adopt_results_under_four_eyes() {
        let root = std::env::temp_dir().join(format!("vg360-calib-test-runs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (dir, state) = (root.join("calib"), root.join("state"));
        std::fs::create_dir_all(&dir).unwrap();
        let runs = RunSettings { ga: Some(root.join("ga.json")), snapshots: 3, snapshot_every_s: 0.0, ..Default::default() };
        let c = Calibrations::load(&dir, None, &links(), &state, 1.0, 0.1, runs.clone()).unwrap();
        assert!(c.cams().is_empty());
        let (ok, why) = c.zone_ok("S1").unwrap();
        assert!(!ok && why.contains("not calibrated"), "{why}");
        // a run by omar writes its results
        c.start_run("omar", RunKind::Manual).unwrap();
        assert!(c.start_run("omar", RunKind::Manual).is_err(), "one run at a time");
        for _ in 0..3 {
            c.capture_frame("S1", &rgb(&scene(0)));
        }
        let Some(Taken::Frames(frames)) = c.take_captured() else { panic!("3 snapshots") };
        assert_eq!(frames["CAM-01"].frames.len(), 3);
        write_twin(&dir, record("CAM-01", 0.0, "PROPOSED"), None);
        scene(0).save(dir.join("reference_CAM-01.png")).unwrap();
        scene(0).save(dir.join("overlay_CAM-01.png")).unwrap();
        let changed = c.adopt("omar").unwrap();
        assert_eq!(changed, vec!["S1".to_string()]);
        c.finish_run(&Ok((vec![], changed)));
        assert_eq!(c.run.lock().unwrap().as_ref().unwrap().phase, "done");
        assert!(c.uncalibrated.lock().unwrap().is_empty());
        assert_eq!(c.cams()["S1"].p.proposed_by.as_deref(), Some("omar"));
        assert!(c.confirm("S1", "omar").is_err(), "four eyes");
        c.confirm("S1", "ana").unwrap();
        assert!(c.zone_ok("S1").unwrap().0);
        // the same files again: nothing changes, the confirmation stays
        assert!(c.adopt("omar").unwrap().is_empty());
        assert!(c.zone_ok("S1").unwrap().0);
        // a run that cannot place the camera: dropped, alerts muted again
        let v = json!({"schema": "vg360.twin-cameras/v1", "site": null, "cameras": {}, "report": null});
        std::fs::write(dir.join("twin_cameras.json"), v.to_string()).unwrap();
        assert_eq!(c.adopt("omar").unwrap(), vec!["S1".to_string()]);
        assert!(c.cams().is_empty() && !c.zone_ok("S1").unwrap().0);
        // a restart in the middle of a capture resumes it with the snapshots on disk
        c.start_run("omar", RunKind::Manual).unwrap();
        c.capture_frame("S1", &rgb(&scene(0)));
        drop(c);
        let c2 = Calibrations::load(&dir, None, &links(), &state, 1.0, 0.1, runs).unwrap();
        let r = c2.run.lock().unwrap().clone().unwrap();
        assert_eq!((r.phase.as_str(), r.captured["S1"]), ("capturing", 1), "{}", r.message);
        // without a GA drawing a missing twin_cameras.json is still an error
        let _ = std::fs::remove_file(dir.join("twin_cameras.json"));
        assert!(Calibrations::load(&dir, None, &links(), &state, 1.0, 0.1, RunSettings::default()).is_err());
    }

    /// Two linked cameras (S1 -> CAM-01, S2 -> CAM-02), in-app runs of 3 snapshots, a run started.
    fn two_cameras(tag: &str) -> (Calibrations, u64, f64) {
        let root = std::env::temp_dir().join(format!("vg360-calib-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (dir, state) = (root.join("calib"), root.join("state"));
        std::fs::create_dir_all(&dir).unwrap();
        let runs = RunSettings { ga: Some(root.join("ga.json")), snapshots: 3, snapshot_every_s: 0.0, ..Default::default() };
        let links = vec![("S1".to_string(), "CAM-01".to_string()), ("S2".to_string(), "CAM-02".to_string())];
        let c = Calibrations::load(&dir, None, &links, &state, 1.0, 0.1, runs).unwrap();
        c.start_run("omar", RunKind::Manual).unwrap();
        let plan = c.capture_plan().unwrap();
        assert_eq!(plan.cameras.len(), 2);
        let started = lk(&c.capture).as_ref().unwrap().started;
        (c, plan.epoch, started)
    }

    fn gray_frames(shift: i64) -> Vec<Vec<u8>> {
        (0..3).map(|_| scene(shift).into_raw()).collect()
    }

    #[test]
    fn an_active_camera_and_a_passive_one_complete_a_capture() {
        let (c, epoch, started) = two_cameras("active-passive");
        c.put_captured(epoch, "S1", (W as usize, H as usize), gray_frames(0), "onvif 320×180").unwrap();
        c.note_source(epoch, "S2", "stream (rtsp: no stream)");
        assert!(c.take_captured_at(started + 1.0).is_none(), "S2 has no frames yet");
        assert_eq!(c.capture_plan().unwrap().cameras, vec![("S2".to_string(), "CAM-02".to_string())]);
        for _ in 0..3 {
            c.capture_frame("S2", &rgb(&scene(1)));
        }
        let Some(Taken::Frames(f)) = c.take_captured_at(started + 2.0) else { panic!("both cameras are complete") };
        assert_eq!((f["CAM-01"].frames.len(), f["CAM-02"].frames.len()), (3, 3));
        assert_eq!((f["CAM-01"].w, f["CAM-01"].h), (W as usize, H as usize));
        let r = lk(&c.run).clone().unwrap();
        assert_eq!(r.phase, "calibrating");
        assert_eq!(r.sources["S1"], "onvif 320×180");
        assert_eq!(r.sources["S2"], "stream (rtsp: no stream)");
        assert_eq!((r.captured["S1"], r.captured["S2"]), (3, 3));
        assert!(c.pending_dir().join("S1/frame_02.png").is_file());
        assert!(!c.capture_alive(epoch), "the capture ended");
    }

    #[test]
    fn a_camera_without_frames_past_its_deadline_is_failed_and_the_run_goes_on() {
        let (c, epoch, started) = two_cameras("deadline");
        c.put_captured(epoch, "S1", (W as usize, H as usize), gray_frames(0), "rtsp 320×180").unwrap();
        c.note_source(epoch, "S2", "stream (onvif: not configured)");
        // 3 snapshots x 0 s + 60 s
        assert!(c.take_captured_at(started + 59.0).is_none());
        assert!(lk(&c.run).as_ref().unwrap().outcomes.is_empty());
        let Some(Taken::Frames(f)) = c.take_captured_at(started + 61.0) else { panic!("S1 is complete, S2 failed") };
        assert_eq!(f.keys().collect::<Vec<_>>(), vec!["CAM-01"]);
        let o = lk(&c.run).as_ref().unwrap().outcomes.clone();
        assert_eq!(o["S2"].result, OutcomeResult::Failed);
        assert!(o["S2"].reasons[0].starts_with("capture: no frames within 60 s") && o["S2"].reasons[0].contains("stream (onvif"));
        assert!(!o.contains_key("S1"));
    }

    #[test]
    fn a_failed_capture_outcome_survives_into_the_run() {
        let (c, epoch, started) = two_cameras("explicit-fail");
        c.fail_camera(epoch, "S2", "capture: onvif: http: connection refused");
        c.put_captured(epoch, "S1", (W as usize, H as usize), gray_frames(0), "onvif 320×180").unwrap();
        assert!(
            matches!(c.take_captured_at(started + 1.0), Some(Taken::Frames(_))),
            "all cameras complete or failed: no waiting"
        );
        let o = lk(&c.run).as_ref().unwrap().outcomes.clone();
        assert_eq!(o["S2"].reasons, vec!["capture: onvif: http: connection refused".to_string()]);
    }

    #[test]
    fn all_cameras_failing_fails_the_run_without_calibrating() {
        let (c, epoch, started) = two_cameras("all-fail");
        c.fail_camera(epoch, "S1", "capture: rtsp: no frame within 15 s");
        assert!(c.take_captured_at(started + 1.0).is_none(), "S2 is still capturing");
        let Some(Taken::AllFailed(m)) = c.take_captured_at(started + 61.0) else { panic!("S2 timed out: all failed") };
        assert!(m.contains("S1") && m.contains("S2"), "{m}");
        let r = lk(&c.run).clone().unwrap();
        assert_eq!(r.phase, "failed", "{}", r.message);
        assert!(r.outcomes.values().all(|o| o.result == OutcomeResult::Failed) && r.outcomes.len() == 2);
        assert!(r.manifest_sha256.is_some() && r.finished_at.is_some());
        let saved: Run =
            serde_json::from_str(&std::fs::read_to_string(c.runs_dir().join(&r.id).join("run.json")).unwrap()).unwrap();
        assert_eq!((saved.phase.as_str(), saved.outcomes.len()), ("failed", 2));
        assert!(c.capture_plan().is_none() && !c.pending_dir().exists());
        // and a new run can start
        assert!(c.start_run("omar", RunKind::Manual).is_ok());
    }

    #[test]
    fn the_passive_path_ignores_a_camera_the_active_path_completed() {
        let (c, epoch, started) = two_cameras("ignore-passive");
        let size = (W as usize, H as usize);
        c.put_captured(epoch, "S1", size, gray_frames(0), "onvif 320×180").unwrap();
        let before = lk(&c.capture).as_ref().unwrap().frames["S1"].clone();
        for _ in 0..5 {
            c.capture_frame("S1", &rgb(&scene(40)));
        }
        {
            let g = lk(&c.capture);
            assert_eq!(g.as_ref().unwrap().frames["S1"], before);
            assert_eq!(g.as_ref().unwrap().frames["S1"].len(), 3);
        }
        // too few frames, a stale epoch and a failed camera are refused
        assert!(c.put_captured(epoch, "S2", size, vec![scene(0).into_raw()], "x").is_err());
        assert!(c.put_captured(epoch + 1, "S2", size, gray_frames(0), "x").is_err());
        c.fail_camera(epoch, "S2", "capture: x");
        assert!(c.put_captured(epoch, "S2", size, gray_frames(0), "x").is_err());
        // a cancel ends the capture for the thread, and a new run has its own epoch
        c.cancel_run();
        assert!(!c.capture_alive(epoch));
        assert!(c.put_captured(epoch, "S2", size, gray_frames(0), "x").is_err());
        c.start_run("omar", RunKind::Manual).unwrap();
        let p = c.capture_plan().unwrap();
        assert!(p.epoch != epoch && p.cameras.len() == 2 && !c.capture_alive(epoch));
        let _ = started;
    }

    /// A finished (staged) run in `dir/runs/<id>/`, as `calibrate` leaves it, without running the calibration.
    fn stage_run(c: &Calibrations, id: &str, kind: RunKind, started_at: &str, rec: Value) -> Run {
        let run_dir = c.runs_dir().join(id);
        std::fs::create_dir_all(run_dir.join("snapshots/CAM-01")).unwrap();
        write_twin(&run_dir, rec, None);
        scene(2).save(run_dir.join("reference_CAM-01.png")).unwrap();
        scene(2).save(run_dir.join("overlay_CAM-01.png")).unwrap();
        scene(1).save(run_dir.join("snapshots/CAM-01/frame_00.png")).unwrap();
        let mut run = Run {
            started_by: "pat".into(),
            started_at: started_at.into(),
            phase: "done".into(),
            captured: BTreeMap::new(),
            message: String::new(),
            finished_at: None,
            id: id.into(),
            kind,
            sources: BTreeMap::new(),
            outcomes: c.outcomes_from(&run_dir),
            manifest_sha256: None,
            promoted_by: None,
            promoted_at: None,
            kept: vec![],
            cameras: vec![],
            trigger: None,
            base_twin_sha256: None,
            auto: false,
        };
        c.seal_run(&mut run, &run_dir);
        run
    }

    /// `dir` with the given cameras' records (CAM-01 -> S1, CAM-02 -> S2) and a staged run that has only
    /// CAM-02 (ok) and S1 as `failed`.
    fn kept_setup(tag: &str, current: &[&str]) -> Calibrations {
        let root = std::env::temp_dir().join(format!("vg360-calib-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (dir, state) = (root.join("calib"), root.join("state"));
        std::fs::create_dir_all(&dir).unwrap();
        let cams: serde_json::Map<String, Value> =
            current.iter().map(|id| (id.to_string(), record(id, 0.0, "PROPOSED"))).collect();
        let v = json!({"schema": "vg360.twin-cameras/v1", "site": {"site": "test"}, "cameras": cams, "report": null});
        std::fs::write(dir.join("twin_cameras.json"), v.to_string()).unwrap();
        for id in current {
            scene(0).save(dir.join(format!("reference_{id}.png"))).unwrap();
            scene(0).save(dir.join(format!("overlay_{id}.png"))).unwrap();
        }
        let links = vec![("S1".to_string(), "CAM-01".to_string()), ("S2".to_string(), "CAM-02".to_string())];
        let runs = RunSettings { ga: Some(root.join("ga.json")), snapshots: 3, snapshot_every_s: 1.0, ..Default::default() };
        let c = Calibrations::load(&dir, None, &links, &state, 1.0, 0.1, runs).unwrap();
        let run_dir = c.runs_dir().join("20261210T010203Z");
        std::fs::create_dir_all(&run_dir).unwrap();
        let v = json!({"schema": "vg360.twin-cameras/v1", "site": {"site": "run"}, "cameras": {"CAM-02": record("CAM-02", 3.0, "PROPOSED")}, "report": null});
        std::fs::write(run_dir.join("twin_cameras.json"), v.to_string()).unwrap();
        scene(2).save(run_dir.join("reference_CAM-02.png")).unwrap();
        scene(2).save(run_dir.join("overlay_CAM-02.png")).unwrap();
        let mut run = Run {
            started_by: "pat".into(),
            started_at: now_iso(),
            phase: "done".into(),
            captured: BTreeMap::new(),
            message: String::new(),
            finished_at: None,
            id: "20261210T010203Z".into(),
            kind: RunKind::Scheduled,
            sources: BTreeMap::new(),
            outcomes: c.outcomes_from(&run_dir),
            manifest_sha256: None,
            promoted_by: None,
            promoted_at: None,
            kept: vec![],
            cameras: vec![],
            trigger: None,
            base_twin_sha256: None,
            auto: false,
        };
        run.outcomes.insert(
            "S1".into(),
            Outcome {
                result: OutcomeResult::Failed,
                reasons: vec!["capture: no frames".into()],
                record_sha256: None,
                refit: None,
            },
        );
        c.seal_run(&mut run, &run_dir);
        c
    }

    #[test]
    fn a_camera_that_failed_in_a_run_keeps_its_calibration_on_promote() {
        let c = kept_setup("kept", &["CAM-01", "CAM-02"]);
        for n in ["S1", "S2"] {
            c.propose(n, "alice").unwrap();
            c.confirm(n, "bob").unwrap();
        }
        let sha = c.cams()["S1"].p.record_sha256.clone();
        let ref_sha = file_sha(&c.dir.join("reference_CAM-01.png"));
        let before = c.zone_ok("S1");
        assert!(before.as_ref().unwrap().0);
        assert_eq!(c.promote("20261210T010203Z", "pat").unwrap(), vec!["S2".to_string()]);
        assert_eq!(c.cams()["S1"].p.record_sha256, sha);
        assert_eq!(c.cams()["S1"].p.confirmed_by.as_deref(), Some("bob"));
        assert_eq!(c.zone_ok("S1"), before);
        assert_eq!(file_sha(&c.dir.join("reference_CAM-01.png")), ref_sha);
        assert!(c.dir.join("overlay_CAM-01.png").is_file());
        assert_eq!(c.cams()["S2"].p.proposed_by.as_deref(), Some("pat"));
        assert!(c.cams()["S2"].p.confirmed_by.is_none());
        assert_eq!(c.cams()["S2"].cam.c[0], 3.0);
        let (r, _) = c.run("20261210T010203Z").unwrap();
        assert_eq!(r.kept, vec!["S1".to_string()]);
    }

    #[test]
    fn run_view_follows_the_runs_and_confirmations() {
        use crate::health::RunFailKind;
        let c = kept_setup("run-view", &["CAM-01", "CAM-02"]);
        assert!(c.run_view("nope").is_none());
        // the staged run (S1 failed capture, S2 ok) is not in the cache until a refresh
        assert_eq!(c.run_view("S1").unwrap().last_failed, None);
        c.refresh_last_runs();
        let v = c.run_view("S1").unwrap();
        assert_eq!(v.last_failed, Some((RunFailKind::Capture, "20261210T010203Z".into(), vec!["capture: no frames".into()])));
        assert_eq!(c.run_view("S2").unwrap().last_failed, None);
        // an engineer's confirmation after the run clears it
        c.cams().get_mut("S1").unwrap().p.confirmed_at = Some("2000-01-01T00:00:00Z".into());
        assert!(c.run_view("S1").unwrap().last_failed.is_some(), "a confirmation before the run does not");
        c.cams().get_mut("S1").unwrap().p.confirmed_at = Some("2999-01-01T00:00:00Z".into());
        assert_eq!(c.run_view("S1").unwrap().last_failed, None);
        c.cams().get_mut("S1").unwrap().p.confirmed_at = None;
        assert!(c.run_view("S1").unwrap().last_failed.is_some());
        // a later ok run clears it
        let mut later = c.runs().remove(0);
        later.id = "20261211T000000Z".into();
        later
            .outcomes
            .insert("S1".into(), Outcome { result: OutcomeResult::Ok, reasons: vec![], record_sha256: None, refit: None });
        c.save_run_dir(&later, &c.runs_dir().join(&later.id));
        c.refresh_last_runs();
        assert_eq!(c.run_view("S1").unwrap().last_failed, None);
        // and a later needs-review run raises it again, as a tag problem
        let mut newer = later.clone();
        newer.id = "20261212T000000Z".into();
        newer.outcomes.insert(
            "S1".into(),
            Outcome {
                result: OutcomeResult::NeedsReview,
                reasons: vec!["only 1 tag(s) in the fit".into()],
                record_sha256: None,
                refit: None,
            },
        );
        c.save_run_dir(&newer, &c.runs_dir().join(&newer.id));
        c.refresh_last_runs();
        assert_eq!(c.run_view("S1").unwrap().last_failed.unwrap().0, RunFailKind::Tags);
    }

    #[test]
    fn run_view_shows_an_active_capture_and_a_failed_run() {
        use crate::health::RunFailKind;
        let (c, epoch, started) = two_cameras("run-view-active");
        assert_eq!(c.run_view("S1").unwrap().active.as_deref(), Some("capturing 0/3"));
        c.put_captured(epoch, "S1", (W as usize, H as usize), gray_frames(0), "rtsp").unwrap();
        assert_eq!(c.run_view("S1").unwrap().active.as_deref(), Some("capturing 3/3"));
        assert_eq!(c.run_view("S2").unwrap().active.as_deref(), Some("capturing 0/3"));
        c.fail_camera(epoch, "S2", "capture: rtsp: no frame within 15 s");
        let _ = c.take_captured_at(started + 61.0);
        // S2 failed, S1 is calibrating (no GA here, so the test only looks at the phase set by take)
        assert_eq!(c.run_view("S1").unwrap().active.as_deref(), Some("calibrating"));
        c.finish_run(&Err("done".into()));
        let v = c.run_view("S2").unwrap();
        assert_eq!(v.active, None);
        assert_eq!(v.last_failed.unwrap().0, RunFailKind::Capture);
    }

    #[test]
    fn a_failed_camera_without_a_previous_record_stays_absent() {
        let c = kept_setup("kept-none", &["CAM-02"]);
        assert_eq!(c.promote("20261210T010203Z", "pat").unwrap(), vec!["S2".to_string()]);
        assert!(!c.cams().contains_key("S1") && c.cams().contains_key("S2"));
        assert!(c.uncalibrated.lock().unwrap().contains_key("S1"));
        assert!(c.run("20261210T010203Z").unwrap().0.kept.is_empty());
    }

    fn dir_hashes(dir: &Path) -> BTreeMap<String, String> {
        files_under(dir)
            .iter()
            .map(|p| (rel_slash(dir, p), file_sha(p).unwrap()))
            .filter(|(r, _)| !r.starts_with("runs/"))
            .collect()
    }

    #[test]
    fn a_scheduled_run_leaves_the_current_calibration_alone_until_promoted() {
        let (dir, state) = setup("sched", record("CAM-01", 0.0, "PROPOSED"));
        let c = load(&dir, &state);
        let before = dir_hashes(&dir);
        let run = stage_run(&c, "20261210T010203Z", RunKind::Scheduled, &now_iso(), record("CAM-01", 2.0, "PROPOSED"));
        assert_eq!(dir_hashes(&dir), before, "staging touches nothing in dir");
        let listed = c.runs();
        assert_eq!(listed.len(), 1);
        assert_eq!((listed[0].kind, listed[0].outcomes["S1"].result), (RunKind::Scheduled, OutcomeResult::Ok));
        let (r, m) = c.run("20261210T010203Z").unwrap();
        assert_eq!(r.manifest_sha256, run.manifest_sha256);
        assert!(m["twin_cameras.json"].is_string() && m["snapshots/CAM-01/frame_00.png"].is_string());
        assert!(m.get("run.json").is_none() && m.get("manifest.json").is_none());
        // promote: proposed by the promoter, confirmed by somebody else
        assert_eq!(c.promote("20261210T010203Z", "pat").unwrap(), vec!["S1".to_string()]);
        assert_ne!(dir_hashes(&dir), before);
        assert_eq!(c.cams()["S1"].p.proposed_by.as_deref(), Some("pat"));
        assert!(c.confirm("S1", "pat").is_err(), "four eyes");
        c.confirm("S1", "bob").unwrap();
        let (r, _) = c.run("20261210T010203Z").unwrap();
        assert_eq!(r.promoted_by.as_deref(), Some("pat"));
        assert!(std::fs::read_dir(dir.join("history")).unwrap().count() >= 1, "previous results kept");
    }

    #[test]
    fn a_tampered_run_cannot_be_promoted() {
        let (dir, state) = setup("tamper", record("CAM-01", 0.0, "PROPOSED"));
        let c = load(&dir, &state);
        stage_run(&c, "20261210T010203Z", RunKind::Scheduled, &now_iso(), record("CAM-01", 2.0, "PROPOSED"));
        std::fs::write(c.runs_dir().join("20261210T010203Z/overlay_CAM-01.png"), b"x").unwrap();
        let e = c.promote("20261210T010203Z", "pat").unwrap_err();
        assert!(e.contains("changed on disk: overlay_CAM-01.png"), "{e}");
        // and a run with no camera ok is refused
        stage_run(&c, "20261210T010204Z", RunKind::Scheduled, &now_iso(), record("CAM-01", 2.0, "NEEDS_REVIEW"));
        let (r, _) = c.run("20261210T010204Z").unwrap();
        assert_eq!(r.outcomes["S1"].result, OutcomeResult::NeedsReview);
        assert_eq!(r.outcomes["S1"].reasons, vec!["test".to_string()]);
        assert!(c.promote("20261210T010204Z", "pat").unwrap_err().contains("no camera"));
        assert!(c.promote("../x", "pat").is_err());
    }

    #[test]
    fn retention_keeps_promoted_and_recent_runs() {
        let (dir, state) = setup("retain", record("CAM-01", 0.0, "PROPOSED"));
        let c = load(&dir, &state);
        for n in 0..25 {
            let id = format!("20200101T0000{n:02}Z");
            let at = if n == 1 { now_iso() } else { format!("2020-01-01T00:00:{n:02}Z") };
            let mut r = stage_run(&c, &id, RunKind::Scheduled, &at, record("CAM-01", 2.0, "PROPOSED"));
            if n == 0 {
                r.promoted_by = Some("pat".into());
                c.save_run_dir(&r, &c.runs_dir().join(&id));
            }
        }
        c.retain_runs_at(crate::now());
        let ids: Vec<String> = c.runs().into_iter().map(|r| r.id).collect();
        assert_eq!(ids.len(), 22, "{ids:?}");
        assert!(ids.contains(&"20200101T000000Z".to_string()) && ids.contains(&"20200101T000001Z".to_string()));
        assert!(!ids.contains(&"20200101T000002Z".to_string()));
    }

    #[test]
    fn an_old_run_json_still_loads() {
        let old = r#"{"started_by":"omar","started_at":"2026-01-01T00:00:00Z","phase":"done","captured":{"S1":3},"message":"m","finished_at":null}"#;
        let r: Run = serde_json::from_str(old).unwrap();
        assert!(r.id.is_empty() && r.kind == RunKind::Manual && r.outcomes.is_empty() && r.promoted_by.is_none());
        assert!(r.cameras.is_empty() && r.trigger.is_none() && r.base_twin_sha256.is_none() && !r.auto);
        assert_eq!(serde_json::to_value(RunKind::Refit).unwrap(), json!("refit"));
        assert_eq!(serde_json::to_value(RunKind::Scheduled).unwrap(), json!("scheduled"));
        assert_eq!(serde_json::to_value(OutcomeResult::NeedsReview).unwrap(), json!("needs_review"));
    }

    /// Two confirmed cameras (S1 -> CAM-01, S2 -> CAM-02) in `dir`, in-app runs of 3 snapshots.
    fn refit_setup(tag: &str) -> Calibrations {
        let c = kept_setup(tag, &["CAM-01", "CAM-02"]);
        for n in ["S1", "S2"] {
            c.propose(n, "alice").unwrap();
            c.confirm(n, "bob").unwrap();
        }
        c
    }

    /// A staged re-fit of S1 (CAM-01 moved to x = 2), a complete result set, against the current twin.
    fn stage_refit(c: &Calibrations, id: &str, auto: bool) -> Run {
        let run_dir = c.runs_dir().join(id);
        std::fs::create_dir_all(run_dir.join("snapshots/CAM-01")).unwrap();
        let v = json!({"schema": "vg360.twin-cameras/v1", "site": {"site": "test"}, "report": null,
                       "cameras": {"CAM-01": record("CAM-01", 2.0, "PROPOSED"), "CAM-02": record("CAM-02", 0.0, "PROPOSED")}});
        std::fs::write(run_dir.join("twin_cameras.json"), v.to_string()).unwrap();
        scene(2).save(run_dir.join("reference_CAM-01.png")).unwrap();
        scene(2).save(run_dir.join("overlay_CAM-01.png")).unwrap();
        for f in ["reference_CAM-02.png", "overlay_CAM-02.png"] {
            std::fs::copy(c.dir.join(f), run_dir.join(f)).unwrap();
        }
        scene(1).save(run_dir.join("snapshots/CAM-01/frame_00.png")).unwrap();
        let mut run = Run {
            started_by: "pat".into(),
            started_at: now_iso(),
            phase: "done".into(),
            captured: BTreeMap::new(),
            message: String::new(),
            finished_at: Some(now_iso()),
            id: id.into(),
            kind: RunKind::Refit,
            sources: BTreeMap::new(),
            outcomes: BTreeMap::new(),
            manifest_sha256: None,
            promoted_by: None,
            promoted_at: None,
            kept: vec![],
            cameras: vec!["S1".into()],
            trigger: Some("drift".into()),
            base_twin_sha256: file_sha(&c.dir.join("twin_cameras.json")),
            auto,
        };
        run.outcomes.insert(
            "S1".into(),
            Outcome {
                result: OutcomeResult::Ok,
                reasons: vec![],
                record_sha256: None,
                refit: Some(json!({"rms_px": 0.4, "tags_used": [1, 2, 3], "motion_from": "tags"})),
            },
        );
        c.seal_run(&mut run, &run_dir);
        run
    }

    #[test]
    fn a_refit_run_captures_only_its_camera() {
        let c = refit_setup("refit-capture");
        let v = c.start_refit("S1", "omar", true, "manual").unwrap();
        assert_eq!(
            (v["kind"].as_str(), v["cameras"][0].as_str(), v["trigger"].as_str()),
            (Some("refit"), Some("S1"), Some("manual"))
        );
        assert!(v["base_twin_sha256"].is_string() && v["message"].as_str().unwrap().contains("re-fitting S1"));
        assert_eq!(lk(&c.run).as_ref().unwrap().captured.keys().collect::<Vec<_>>(), vec!["S1"]);
        let plan = c.capture_plan().unwrap();
        assert_eq!(plan.cameras, vec![("S1".to_string(), "CAM-01".to_string())]);
        let (size, epoch) = ((W as usize, H as usize), plan.epoch);
        // the other camera's frames are ignored, and it cannot be delivered
        for _ in 0..5 {
            c.capture_frame("S2", &rgb(&scene(3)));
        }
        assert!(lk(&c.capture).as_ref().unwrap().frames.is_empty());
        assert!(c.put_captured(epoch, "S2", size, gray_frames(0), "x").is_err());
        assert_eq!(c.run_view("S1").unwrap().active.as_deref(), Some("capturing 0/3"));
        assert_eq!(c.run_view("S2").unwrap().active, None);
        // the deadline fails nobody else, and S1 alone completes the capture
        let started = lk(&c.capture).as_ref().unwrap().started;
        c.put_captured(epoch, "S1", size, gray_frames(0), "onvif").unwrap();
        let Some(Taken::Frames(f)) = c.take_captured_at(started + 1.0) else { panic!("S1 is all there is to wait for") };
        assert_eq!(f.keys().collect::<Vec<_>>(), vec!["CAM-01"]);
        assert!(lk(&c.run).as_ref().unwrap().outcomes.is_empty());
        assert_eq!(c.run_view("S2").unwrap().active, None);
    }

    #[test]
    fn a_refit_deadline_fails_only_its_camera() {
        let c = refit_setup("refit-deadline");
        c.start_refit("S2", "omar", true, "manual").unwrap();
        let started = lk(&c.capture).as_ref().unwrap().started;
        let Some(Taken::AllFailed(m)) = c.take_captured_at(started + 100.0) else { panic!("S2 timed out") };
        assert!(m.contains("S2") && !m.contains("S1"), "{m}");
        let r = lk(&c.run).clone().unwrap();
        assert_eq!(r.outcomes.keys().collect::<Vec<_>>(), vec!["S2"]);
    }

    #[test]
    fn a_refit_is_refused_without_a_calibration_a_camera_or_when_busy() {
        let c = kept_setup("refit-refused", &["CAM-02"]);
        c.propose("S2", "alice").unwrap();
        let e = c.start_refit("S1", "omar", true, "manual").unwrap_err();
        assert_eq!(e, "S1: not calibrated: run Calibrate now first");
        assert!(c.start_refit("NOPE", "omar", true, "manual").is_err());
        c.start_refit("S2", "omar", true, "manual").unwrap();
        assert_eq!(c.start_refit("S2", "omar", true, "manual").unwrap_err(), "a calibration run is already in progress");
        assert_eq!(c.start_run("omar", RunKind::Manual).unwrap_err(), "a calibration run is already in progress");
        // no GA: refused like start_run
        let (dir, state) = setup("refit-no-ga", record("CAM-01", 0.0, "PROPOSED"));
        let c = load(&dir, &state);
        c.propose("S1", "alice").unwrap();
        assert!(c.start_refit("S1", "omar", true, "manual").unwrap_err().contains("no GA drawing"));
    }

    #[test]
    fn promoting_a_refit_re_proposes_only_its_camera() {
        let c = refit_setup("refit-promote");
        let run = stage_refit(&c, "20261211T000000Z", true);
        let (id, other_ref) = (run.id.clone(), file_sha(&c.dir.join("reference_CAM-02.png")));
        let s2_sha = c.cams()["S2"].p.record_sha256.clone();
        let s2_by = c.cams()["S2"].p.confirmed_by.clone();
        let hit = c.staged_refit("S1").unwrap();
        assert_eq!(hit.0, id);
        assert_eq!(hit.1["motion_from"], "tags");
        assert!(c.staged_refit("S2").is_none());
        assert_eq!(c.promote(&id, "pat").unwrap(), vec!["S1".to_string()]);
        assert_eq!(c.cams()["S1"].p.proposed_by.as_deref(), Some("pat"));
        assert!(c.cams()["S1"].p.confirmed_by.is_none());
        assert_eq!(c.cams()["S1"].cam.c[0], 2.0);
        // the other camera is untouched: still confirmed, same record and files
        assert_eq!(c.cams()["S2"].p.confirmed_by, s2_by);
        assert_eq!(c.cams()["S2"].p.record_sha256, s2_sha);
        assert_eq!(file_sha(&c.dir.join("reference_CAM-02.png")), other_ref);
        assert!(c.cams()["S2"].p.confirmed_by.as_deref() == Some("bob"));
        // promoted: no longer staged
        assert!(c.staged_refit("S1").is_none());
    }

    #[test]
    fn a_refit_staged_against_an_older_calibration_is_stale() {
        let c = refit_setup("refit-stale");
        let run = stage_refit(&c, "20261211T000000Z", false);
        assert!(c.staged_refit("S1").is_some());
        // somebody promoted another run meanwhile: the twin changed
        let mut v = read_twin(&c.dir).unwrap();
        v["site"]["site"] = json!("changed");
        std::fs::write(c.dir.join("twin_cameras.json"), v.to_string()).unwrap();
        assert!(c.staged_refit("S1").is_none());
        let e = c.promote(&run.id, "pat").unwrap_err();
        assert!(e.contains("changed since re-fit") && e.contains("re-fit again"), "{e}");
        // nothing was moved
        assert!(!c.dir.join("history").exists() || std::fs::read_dir(c.dir.join("history")).unwrap().count() == 0);
    }

    #[test]
    fn refit_due_rules() {
        assert!(refit_due(true, true, false, None, 100.0, 900.0));
        assert!(!refit_due(false, true, false, None, 100.0, 900.0), "auto off");
        assert!(!refit_due(true, false, false, None, 100.0, 900.0), "uncalibrated");
        assert!(!refit_due(true, true, true, None, 100.0, 900.0), "run active");
        assert!(!refit_due(true, true, false, Some(100.0), 999.0, 900.0), "cooldown");
        assert!(refit_due(true, true, false, Some(100.0), 1000.0, 900.0));
        assert!(refit_due(true, true, false, Some(100.0), 100.0, 0.0), "no cooldown");
    }

    #[test]
    fn drift_due_rules() {
        // quiet period, the first check, then every N hours; 0 is off
        assert!(!drift_due(None, 100.0, 0.0, 6.0, 300.0));
        assert!(drift_due(None, 300.0, 0.0, 6.0, 300.0));
        assert!(!drift_due(Some(300.0), 300.0 + 6.0 * 3600.0 - 1.0, 0.0, 6.0, 300.0));
        assert!(drift_due(Some(300.0), 300.0 + 6.0 * 3600.0, 0.0, 6.0, 300.0));
        assert!(!drift_due(None, 1e9, 0.0, 0.0, 300.0));
    }

    #[test]
    fn compensated_stretches_reset_on_a_mode_change() {
        let mut since = None;
        assert_eq!(compensated_for(&mut since, true, 10.0), Some(0.0));
        assert_eq!(compensated_for(&mut since, true, 70.0), Some(60.0));
        assert_eq!(compensated_for(&mut since, false, 80.0), None);
        assert_eq!(compensated_for(&mut since, true, 90.0), Some(0.0));
    }

    #[test]
    fn refit_summary_reads_the_delta() {
        let r = json!({"delta": {"position_m": 0.041, "rotation_deg": 0.62, "focal_pct": 0.1, "deck_shift_p90_m": 0.05}});
        assert_eq!(refit_summary(&r), "moved 4.1 cm, 0.62°, focal +0.1 %, deck p90 5.0 cm");
    }

    #[test]
    fn a_trigger_starts_one_refit_then_waits_out_the_cooldown() {
        let mut c = refit_setup("refit-trigger");
        c.runs.auto_refit = true;
        c.runs.refit_cooldown_s = 900.0;
        // the camera in run_view: not staged, no active refit yet
        let v = c.run_view("S1").unwrap();
        assert!(!v.active_refit && v.staged_refit.is_none());
        assert!(matches!(c.trigger_refit("S1", "tamper: SHIFTED", 1000.0), Trigger::Started(_)));
        let v = c.run_view("S1").unwrap();
        assert!(v.active_refit, "{v:?}");
        assert!(!c.run_view("S2").unwrap().active_refit, "only the re-fitted camera");
        // a run is active: nothing more, and no refusal noise
        assert!(matches!(c.trigger_refit("S2", "x", 1001.0), Trigger::Skipped));
        c.cancel_run();
        // within the cooldown, then after it
        assert!(matches!(c.trigger_refit("S1", "x", 1500.0), Trigger::Skipped));
        assert!(matches!(c.trigger_refit("S1", "x", 1900.0), Trigger::Started(_)));
        // unknown and uncalibrated cameras are never re-fitted
        assert!(matches!(c.trigger_refit("NOPE", "x", 9e9), Trigger::Skipped));
        // auto off
        let mut c = refit_setup("refit-trigger-off");
        c.runs.auto_refit = false;
        assert!(matches!(c.trigger_refit("S1", "x", 1000.0), Trigger::Skipped));
    }

    #[test]
    fn a_staged_refit_reaches_the_run_view_and_blocks_new_triggers() {
        let mut c = refit_setup("refit-view");
        c.runs.auto_refit = true;
        stage_refit(&c, "20261211T000000Z", false);
        let v = c.run_view("S1").unwrap();
        let (id, summary) = v.staged_refit.unwrap();
        assert_eq!(id, "20261211T000000Z");
        assert!(summary.starts_with("moved "), "{summary}");
        assert!(matches!(c.trigger_refit("S1", "x", 1e9), Trigger::Skipped), "already staged");
        assert!(c.run_view("S2").unwrap().staged_refit.is_none());
    }

    #[test]
    fn a_refused_trigger_is_reported_once() {
        let (dir, state) = setup("refit-noga", record("CAM-01", 0.0, "PROPOSED"));
        let runs = RunSettings { auto_refit: true, ..Default::default() };
        let c = Calibrations::load(&dir, None, &links(), &state, 1.0, 0.1, runs).unwrap();
        assert!(matches!(c.trigger_refit("S1", "x", 1.0), Trigger::Refused(e) if e.contains("no GA drawing")));
        assert!(matches!(c.trigger_refit("S1", "x", 2.0), Trigger::Skipped));
    }

    #[test]
    fn a_refit_before_the_cameras_confirmation_is_not_staged() {
        let c = refit_setup("refit-old");
        let mut run = stage_refit(&c, "20261211T000000Z", true);
        run.finished_at = Some("2000-01-01T00:00:00Z".into());
        c.save_run_dir(&run, &c.runs_dir().join(&run.id));
        assert!(c.staged_refit("S1").is_none(), "the confirmation is newer than the re-fit");
        run.finished_at = Some("2999-01-01T00:00:00Z".into());
        c.save_run_dir(&run, &c.runs_dir().join(&run.id));
        assert!(c.staged_refit("S1").is_some());
        run.outcomes.get_mut("S1").unwrap().result = OutcomeResult::NeedsReview;
        c.save_run_dir(&run, &c.runs_dir().join(&run.id));
        assert!(c.staged_refit("S1").is_none());
    }

    #[test]
    fn only_manual_runs_and_requested_refits_promote_themselves() {
        let c = refit_setup("refit-auto");
        let mut r = stage_refit(&c, "20261211T000000Z", false);
        assert!(auto_promotes(&r), "an engineer's re-fit");
        r.auto = true;
        assert!(!auto_promotes(&r), "a triggered re-fit waits for promote");
        r.kind = RunKind::Manual;
        assert!(auto_promotes(&r));
        r.kind = RunKind::Scheduled;
        assert!(!auto_promotes(&r));
    }

    #[test]
    fn run_file_is_strict() {
        let (dir, state) = setup("runfile", record("CAM-01", 0.0, "PROPOSED"));
        let c = load(&dir, &state);
        stage_run(&c, "20261210T010203Z", RunKind::Scheduled, &now_iso(), record("CAM-01", 2.0, "PROPOSED"));
        let id = "20261210T010203Z";
        assert!(c.run_file(id, "twin_cameras.json").is_some());
        assert!(c.run_file(id, "snapshots/CAM-01/frame_00.png").is_some());
        for bad in [
            "../x",
            "..",
            "/etc/passwd",
            "C:/x",
            "snapshots/../twin_cameras.json",
            "snapshots/CAM-01/../../run.json",
            "nope.png",
            "snapshots/CAM-01/x.png",
            "a\\b",
            ".hidden",
            "snapshots/CAM-01",
        ] {
            assert!(c.run_file(id, bad).is_none(), "{bad}");
        }
        assert!(c.run_file("../calib", "twin_cameras.json").is_none());
        assert!(c.run_file("nope", "twin_cameras.json").is_none());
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
        let e = Calibrations::load(&dir, None, &links(), &state, 1.0, 0.1, RunSettings::default()).err().unwrap();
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
        let e = Calibrations::load(&dir, None, &links(), &state, 1.0, 0.1, RunSettings::default()).err().unwrap();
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
