//! `vg360-server run --config site.toml`: the cameras are read in this process by tamserve-boxes'
//! sources (GStreamer, reconnects with backoff, stall detection, ONVIF stream lookup, credentials kept
//! out of URLs and logs), in colour, and every camera's newest frame goes through the camera pipeline
//! at `fps` frames a second. Alerts are logged, appended to `[alerts] jsonl`, and shown with each
//! camera's health on `GET /v1/cameras`. The OpenAI-compatible API keeps working alongside.
//!
//! ```toml
//! bundle = "bundle"            # the notebook's export
//! threads = 4                  # OpenVINO threads
//! fps = 5.0                    # frames per camera per second through the pipeline
//!
//! [http]
//! addr = "0.0.0.0:8443"
//! users = "users.json"         # console logins and API keys (vg360-server user ...); required unless auth = "off"
//! tls_self_signed = true       # or tls_cert = "cert.pem" + tls_key = "key.pem"
//!
//! [rules]
//! gate = "approval+mcc"        # a rule sounds only if approved (four-eyes) and MCC >= its severity floor
//! config = "rules/config.json" # iogp-editor export with approvals (default: the bundle's)
//! validation = "validation.json"  # per-rule MCC (default: the bundle's validation.json)
//!
//! [decode]                     # tamserve-boxes' [decode]: decoder, width/height, tcp, stall_seconds, backoff_*
//! width = 768                  # the camera pipeline wants sides that are multiples of 32
//! height = 448
//!
//! [onvif]                      # tamserve-boxes' [onvif] (needs the `onvif` feature)
//! timeout_seconds = 5
//!
//! [alerts]
//! jsonl = "/var/lib/vg360/alerts.jsonl"
//!
//! [[camera]]
//! name = "RIG7-CAM03"
//! url = "rtsp://10.0.0.21:554/Streaming/Channels/102"   # or  onvif = "10.0.0.21"  (stream = "colour")
//! user = "viewer"
//! password_file = "/etc/vg360/secrets/cam03"            # mode 600; or password_env = "CAM03_PASSWORD"
//! px_per_metre = 14.0                                   # this camera's floor scale (default: the bundle's)
//! [[camera.zone]]                                       # this camera's zones, in its frame pixels
//! id = "Deck-East"
//! noun = "restricted-area"
//! poly = [[420, 160], [745, 160], [745, 434], [420, 434]]
//! ```
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tamserve_boxes::camera::{self, Bell, Opening, Source};
use tamserve_boxes::config::{Camera, DecodeSection, OnvifCamera, OnvifSection};
use vg360_engine::vg360_core::bundle::{zones, ZoneSpec};
use vg360_engine::vg360_core::imageops::Rgb;
use vg360_engine::CameraSite;

fn site_name() -> String {
    "VG360 site".into()
}
fn five() -> f64 {
    5.0
}
fn addr() -> String {
    "0.0.0.0:8000".into()
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Http {
    #[serde(default = "addr")]
    pub addr: String,
    /// users file (argon2id hashes, roles, API key hashes); relative to site.toml
    pub users: Option<PathBuf>,
    /// "on" (default) or "off" (lab only: everyone is admin)
    #[serde(default = "on")]
    pub auth: String,
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    /// generate (once) a self-signed certificate in <state_dir>/tls
    #[serde(default)]
    pub tls_self_signed: bool,
    /// extra DNS names / IPs for the self-signed certificate
    #[serde(default)]
    pub tls_names: Vec<String>,
}
fn on() -> String {
    "on".into()
}
impl Default for Http {
    fn default() -> Self {
        Http { addr: addr(), users: None, auth: on(), tls_cert: None, tls_key: None, tls_self_signed: false, tls_names: vec![] }
    }
}

/// `[calibration]`: vg360-calib's output for this site (see calib.rs).
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct CalibrationSection {
    /// vg360-calib's output directory; relative to site.toml
    pub dir: PathBuf,
    /// the notebook's tamper_model.json; relative to site.toml
    pub tamper_model: Option<PathBuf>,
    #[serde(default = "one")]
    pub every_s: f64,
    #[serde(default = "tol")]
    pub tol_m: f64,
    /// the GA drawing (`vg360.ga-deck/v1` JSON, or a raster sheet with `ga_mounts`): enables
    /// **Calibrate now** in the console; relative to site.toml
    pub ga: Option<PathBuf>,
    /// a raster GA sheet's mast marks, AprilTags and zones (see `vg360-server ga-vectorise`)
    pub ga_mounts: Option<PathBuf>,
    /// snapshots per camera for Calibrate now (at least 3)
    #[serde(default = "snapshots")]
    pub snapshots: usize,
    /// seconds between those snapshots
    #[serde(default = "snapshot_every")]
    pub snapshot_every_s: f64,
    /// Rig Twin zones on calibrated cameras: largest mast-position mismatch (m) between the twin and the
    /// calibration accepted for moving the twin's zones into the GA frame
    #[serde(default = "twin_tol")]
    pub twin_tol_m: f64,
    /// scheduled calibration runs every this many hours (needs `ga`); absent or 0: off
    pub auto_every_h: Option<f64>,
    /// no scheduled run in the first this many seconds after the server started
    #[serde(default = "auto_quiet")]
    pub auto_quiet_s: f64,
    /// start a re-fit of a camera (staged for an engineer) when the tamper monitor, the guard or a drift check
    /// says it moved
    #[serde(default = "yes")]
    pub auto_refit: bool,
    /// at least this many seconds between two triggered re-fits of a camera
    #[serde(default = "refit_cooldown")]
    pub refit_cooldown_s: f64,
    /// the guard compensating this long without a break triggers a re-fit
    #[serde(default = "refit_after_compensated")]
    pub refit_after_compensated_s: f64,
    /// drift check of the permanent tags every this many hours (first one after `auto_quiet_s`); 0: off
    #[serde(default = "drift_every")]
    pub drift_check_every_h: f64,
    /// a drift check with a median tag-corner offset over this many pixels triggers a re-fit
    #[serde(default = "drift_px")]
    pub drift_px: f64,
}
fn auto_quiet() -> f64 {
    300.0
}
fn refit_cooldown() -> f64 {
    900.0
}
fn refit_after_compensated() -> f64 {
    300.0
}
fn drift_every() -> f64 {
    6.0
}
fn drift_px() -> f64 {
    2.0
}
impl CalibrationSection {
    fn check(&self) -> Result<(), String> {
        if self.snapshots < 3 {
            return Err("[calibration] snapshots: at least 3".into());
        }
        if !(self.snapshot_every_s.is_finite() && self.snapshot_every_s > 0.0) {
            return Err("[calibration] snapshot_every_s must be more than 0".into());
        }
        if let Some(h) = self.auto_every_h {
            if !h.is_finite() || (h != 0.0 && h < 0.01) {
                return Err("[calibration] auto_every_h must be 0 (off) or at least 0.01".into());
            }
        }
        if !(self.auto_quiet_s.is_finite() && self.auto_quiet_s >= 0.0) {
            return Err("[calibration] auto_quiet_s must be 0 or more".into());
        }
        if !(self.refit_cooldown_s.is_finite() && self.refit_cooldown_s >= 0.0) {
            return Err("[calibration] refit_cooldown_s must be 0 or more".into());
        }
        if !(self.refit_after_compensated_s.is_finite() && self.refit_after_compensated_s > 0.0) {
            return Err("[calibration] refit_after_compensated_s must be more than 0".into());
        }
        if !self.drift_check_every_h.is_finite() || (self.drift_check_every_h != 0.0 && self.drift_check_every_h < 0.01) {
            return Err("[calibration] drift_check_every_h must be 0 (off) or at least 0.01".into());
        }
        if !(self.drift_px.is_finite() && self.drift_px > 0.0) {
            return Err("[calibration] drift_px must be more than 0".into());
        }
        Ok(())
    }
}
fn snapshots() -> usize {
    9
}
fn snapshot_every() -> f64 {
    2.0
}
fn twin_tol() -> f64 {
    1.0
}
fn one() -> f64 {
    1.0
}
fn tol() -> f64 {
    0.10
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct RulesSection {
    /// "approval+mcc" (default), "mcc" or "off"
    #[serde(default = "approval_mcc")]
    pub gate: String,
    /// iogp-editor export replacing the bundle's config.json
    pub config: Option<PathBuf>,
    /// per-rule MCC (default: <bundle>/validation.json)
    pub validation: Option<PathBuf>,
}
fn approval_mcc() -> String {
    "approval+mcc".into()
}
impl Default for RulesSection {
    fn default() -> Self {
        RulesSection { gate: approval_mcc(), config: None, validation: None }
    }
}

#[derive(Deserialize, Debug, Default)]
#[serde(deny_unknown_fields)]
pub struct Alerts {
    pub jsonl: Option<PathBuf>,
    /// rules whose alerts are recorded but not sounded (`armed: false`)
    #[serde(default)]
    pub shadow: Vec<String>,
}

fn yes() -> bool {
    true
}

/// `[guard]`: the camera guard (moved / blocked / lost views, shift compensation).
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct GuardSection {
    #[serde(default = "yes")]
    pub enabled: bool,
    pub every: Option<u64>,
    pub ref_frames: Option<usize>,
    pub max_shift: Option<f64>,
    pub max_rot_deg: Option<f64>,
    pub max_scale: Option<f64>,
    pub min_inliers: Option<i32>,
}
impl Default for GuardSection {
    fn default() -> Self {
        GuardSection {
            enabled: true,
            every: None,
            ref_frames: None,
            max_shift: None,
            max_rot_deg: None,
            max_scale: None,
            min_inliers: None,
        }
    }
}

/// `[evidence]`: vesdb (dhaneshkk/test1_vesdb). Tokens come from environment variables, never the file.
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct EvidenceSection {
    pub url: String,
    pub rig: Option<String>,
    pub write_token_env: Option<String>,
    pub audit_token_env: Option<String>,
    pub spool: Option<PathBuf>,
}

/// Where calibration runs take their full-resolution stills from (see snapshot.rs).
#[derive(Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum CaptureMode {
    /// ONVIF snapshot if the camera has a device service, else a full-size RTSP grab, else the live stream
    #[default]
    Auto,
    /// ONVIF snapshots only
    Onvif,
    /// a separate full-size RTSP stream only
    Rtsp,
    /// the server's own decoded live frames (upscaled)
    Stream,
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct CameraCfg {
    pub name: String,
    pub url: Option<String>,
    pub onvif: Option<String>,
    /// calibration stills: auto (default), onvif, rtsp or stream
    #[serde(default)]
    pub capture: CaptureMode,
    /// the camera's ONVIF device service URL for snapshots, e.g. `http://10.0.0.21:2020/onvif/device_service`
    /// (http or https, no credentials in it). Defaults to the `onvif` device when that is set; use this with a
    /// `url` camera. (Not named `onvif`: that key already means "find the stream through ONVIF".)
    pub onvif_snapshot: Option<String>,
    /// ONVIF: which stream (default "colour": the pipeline's PPE and fire/smoke classifiers need colour)
    pub stream: Option<String>,
    pub user: Option<String>,
    pub password: Option<String>,
    pub password_file: Option<PathBuf>,
    pub password_env: Option<String>,
    pub px_per_metre: Option<f64>,
    /// this camera's id in the Rig Twin: its deck model and deck zones come from the applied twin
    pub twin_camera: Option<String>,
    /// this camera's id in vg360-calib's twin_cameras.json ([calibration] dir): the calibrated camera model
    /// replaces the twin's (or gives one), under the calibration lifecycle
    pub calibration: Option<String>,
    #[serde(default, rename = "zone")]
    pub zones: Vec<ZoneSpec>,
    /// tamserve-boxes' motion mask (shares of width and height) — kept for its light meter
    #[serde(default)]
    pub motion_mask: Vec<[f32; 4]>,
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct SiteCfg {
    #[serde(default = "site_name")]
    pub name: String,
    pub bundle: PathBuf,
    /// guard references, evidence snapshots, the applied twin (default "state" next to this file)
    pub state_dir: Option<PathBuf>,
    /// a Rig Twin export (`vg360_twin: 1`) applied at start (a twin applied in the console takes precedence)
    pub twin: Option<PathBuf>,
    /// twin zone rule -> zone noun (default red -> restricted-area, height -> height-zone, lift -> drop-zone)
    #[serde(default)]
    pub twin_zone_nouns: BTreeMap<String, String>,
    #[serde(default)]
    pub guard: GuardSection,
    pub evidence: Option<EvidenceSection>,
    pub threads: Option<usize>,
    #[serde(default = "five")]
    pub fps: f64,
    #[serde(default)]
    pub http: Http,
    #[serde(default)]
    pub decode: DecodeSection,
    #[serde(default)]
    pub onvif: OnvifSection,
    #[serde(default)]
    pub alerts: Alerts,
    #[serde(default)]
    pub rules: RulesSection,
    pub calibration: Option<CalibrationSection>,
    #[serde(default, rename = "camera")]
    pub cameras: Vec<CameraCfg>,
}

/// What the calibration capture sources (snapshot.rs) need to know about one camera.
#[derive(Clone)]
pub struct CamInfo {
    pub name: String,
    pub user: Option<String>,
    pub password: Option<String>,
    /// ONVIF device service URL for snapshots
    pub onvif: Option<String>,
    pub capture: CaptureMode,
    /// the camera as the live reader opens it (a full-size RTSP grab opens its own copy)
    pub camera: Camera,
}

impl std::fmt::Debug for CamInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CamInfo")
            .field("name", &self.name)
            .field("onvif", &self.onvif)
            .field("capture", &self.capture)
            .field("password", &self.password.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

impl CamInfo {
    pub fn new(camera: &Camera, onvif: Option<String>, capture: CaptureMode) -> CamInfo {
        CamInfo {
            name: camera.name.clone(),
            user: camera.user.clone(),
            password: camera.password.clone(),
            onvif,
            capture,
            camera: camera.clone(),
        }
    }
}

/// An http(s) URL's authority holds `user@`: credentials do not belong in URLs.
fn url_has_credentials(url: &str) -> bool {
    url.split_once("://").map(|x| x.1).is_some_and(|r| r.split('/').next().unwrap_or("").contains('@'))
}

/// The ONVIF device service URL of a camera: `onvif_snapshot`, else the `onvif` device (a host or a URL).
fn onvif_device_url(c: &CameraCfg) -> Option<String> {
    if let Some(u) = &c.onvif_snapshot {
        return Some(u.clone());
    }
    let d = c.onvif.as_ref()?;
    Some(if d.starts_with("http://") || d.starts_with("https://") {
        d.clone()
    } else {
        format!("http://{}/onvif/device_service", d.trim_end_matches('/'))
    })
}

/// Capture info for every camera of a loaded site (`cams` as returned by [`load`]).
pub fn cam_infos(cfg: &SiteCfg, cams: &[Camera]) -> Vec<CamInfo> {
    cfg.cameras.iter().zip(cams).map(|(c, cam)| CamInfo::new(cam, onvif_device_url(c), c.capture)).collect()
}

/// What a calibration run's capture thread needs at run time: every camera's capture info and `[decode]`.
pub struct CaptureCtx {
    pub cams: Vec<CamInfo>,
    pub decode: DecodeSection,
}

/// Start the capture thread of the calibration run in progress (a run just started, or resumed after a
/// restart): full-resolution stills from each linked camera that has not delivered yet, see snapshot.rs.
/// One thread per run: a thread of an earlier (cancelled) run ends at its next check, and this one waits
/// for it before it starts. The thread also ends the run's capture: it checks the per-camera deadlines
/// once a second, so a run does not wait forever for cameras that never give a frame.
pub fn start_capture(app: &crate::AppRef) {
    let Some(plan) = app.calib.as_ref().and_then(|c| c.capture_plan()) else { return };
    if app.capture_ctx.get().is_none() {
        return;
    }
    let Some(app) = app.me.upgrade() else { return };
    let epoch = plan.epoch;
    if let Err(e) =
        std::thread::Builder::new().name("vg360 calibration capture".into()).spawn(move || capture_thread(&app, epoch))
    {
        eprintln!("calibration capture thread: {e}");
    }
}

fn capture_thread(app: &crate::AppRef, epoch: u64) {
    let (Some(cal), Some(ctx)) = (app.calib.as_ref(), app.capture_ctx.get()) else { return };
    let _only_one = crate::calib::lk(&cal.capture_thread);
    let Some(plan) = cal.capture_plan().filter(|p| p.epoch == epoch) else { return };
    let ga_sizes: BTreeMap<String, (u32, u32)> = match cal.load_ga() {
        Ok(ga) => ga["camera_mounts"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| {
                let (w, h) = (m["image_size"][0].as_u64()?, m["image_size"][1].as_u64()?);
                Some((m["camera_id"].as_str()?.to_string(), (u32::try_from(w).ok()?, u32::try_from(h).ok()?)))
            })
            .collect(),
        Err(e) => {
            eprintln!("calibration capture: GA drawing: {e} (using the live frame size)");
            BTreeMap::new()
        }
    };
    // every camera at once: one after another, the last of many cameras would miss its deadline
    // (snapshots × every + 60 s from the run's start)
    std::thread::scope(|s| {
        let (plan, ga_sizes) = (&plan, &ga_sizes);
        for (name, id) in &plan.cameras {
            s.spawn(move || capture_one(app, cal, ctx, epoch, plan, ga_sizes, name, id));
        }
    });
    // the rest (live-stream cameras) is taken from the frames; this loop enforces the deadlines
    while cal.capture_alive(epoch) {
        if let Some(t) = cal.take_captured() {
            crate::run_taken(app.clone(), t);
            return;
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// One camera of a run's capture: its snapshots from `snapshot::grab`, or the live frames.
#[allow(clippy::too_many_arguments)]
fn capture_one(
    app: &crate::AppRef,
    cal: &crate::calib::Calibrations,
    ctx: &CaptureCtx,
    epoch: u64,
    plan: &crate::calib::CapturePlan,
    ga_sizes: &BTreeMap<String, (u32, u32)>,
    name: &str,
    id: &str,
) {
    {
        if !cal.capture_alive(epoch) {
            return;
        }
        let Some(info) = ctx.cams.iter().find(|c| c.name == name) else {
            cal.note_source(epoch, name, "stream (no capture info for this camera)");
            return;
        };
        let size = ga_sizes
            .get(id)
            .copied()
            .or_else(|| {
                let live = crate::rd(&app.live.cams).get(name).map(|c| (c.size.0 as u32, c.size.1 as u32));
                live.filter(|s| s.0 > 0 && s.1 > 0)
            })
            .or(ctx.decode.width.zip(ctx.decode.height))
            .unwrap_or((768, 448));
        eprintln!("calibration capture {name}: {} snapshots at {}x{} ({:?})", plan.snapshots, size.0, size.1, info.capture);
        let r =
            crate::snapshot::grab(info, info.capture, &ctx.decode, size, plan.snapshots, Duration::from_secs_f64(plan.every_s));
        if !cal.capture_alive(epoch) {
            return; // cancelled (or a newer run): the frames belong to nobody
        }
        match r {
            Ok(g) => {
                let src = crate::snapshot::describe(&g);
                match g.frames {
                    Some(fr) => {
                        let (w, h) = fr.first().map_or((0, 0), |f| (f.w as usize, f.h as usize));
                        let frames: Vec<Vec<u8>> = fr.into_iter().map(|f| f.data).collect();
                        if let Err(e) = cal.put_captured(epoch, name, (w, h), frames, &src) {
                            cal.fail_camera(epoch, name, &format!("capture: {e}"));
                        }
                    }
                    // the live stream's own frames, taken by the frame path
                    None => cal.note_source(epoch, name, &src),
                }
            }
            Err(e) => cal.fail_camera(epoch, name, &format!("capture: {e}")),
        }
    }
}

fn owner_only(path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let m = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if m.mode() & 0o077 != 0 {
            return Err(format!("{} holds a password: make it mode 600 (chmod 600)", path.display()));
        }
    }
    Ok(())
}

/// Read and check the site file: tamserve-boxes cameras (in colour) and each camera's own site.
pub fn load(path: &Path) -> Result<(SiteCfg, Vec<Camera>, Vec<(String, CameraSite)>), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut cfg: SiteCfg = toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let base = path.parent().unwrap_or(Path::new("."));
    let rel = |p: &Path| if p.is_relative() { base.join(p) } else { p.to_path_buf() };
    cfg.bundle = rel(&cfg.bundle);
    cfg.alerts.jsonl = cfg.alerts.jsonl.as_ref().map(|p| rel(p));
    cfg.state_dir = Some(rel(cfg.state_dir.as_deref().unwrap_or(Path::new("state"))));
    cfg.twin = cfg.twin.as_ref().map(|p| rel(p));
    for p in
        [&mut cfg.http.users, &mut cfg.http.tls_cert, &mut cfg.http.tls_key, &mut cfg.rules.config, &mut cfg.rules.validation]
    {
        *p = p.as_ref().map(|x| rel(x));
    }
    if let Some(e) = &mut cfg.evidence {
        e.spool = e.spool.as_ref().map(|p| rel(p));
    }
    if let Some(c) = &mut cfg.calibration {
        c.dir = rel(&c.dir);
        c.tamper_model = c.tamper_model.as_ref().map(|p| rel(p));
        c.ga = c.ga.as_ref().map(|p| rel(p));
        c.ga_mounts = c.ga_mounts.as_ref().map(|p| rel(p));
        c.check()?;
    }
    if !(cfg.fps.is_finite() && cfg.fps > 0.0) {
        return Err("fps must be more than 0".into());
    }
    let (mut seen, mut cams, mut sites, mut inline) = (HashSet::new(), Vec::new(), Vec::new(), false);
    for c in &cfg.cameras {
        let err = |m: &str| format!("camera {:?}: {m}", c.name);
        if !seen.insert(c.name.clone()) {
            return Err(err("two cameras have this name"));
        }
        let (url, onvif) = match (&c.url, &c.onvif) {
            (Some(u), None) => {
                if c.stream.is_some() {
                    return Err(err("`stream` goes with `onvif`, not `url`"));
                }
                (u.clone(), None)
            }
            (None, Some(d)) => {
                if !cfg!(feature = "onvif") {
                    return Err(err("`onvif` needs vg360-server built with the onvif feature"));
                }
                let o = OnvifCamera {
                    device: d.clone(),
                    stream: c.stream.clone().unwrap_or_else(|| "colour".into()),
                    section: cfg.onvif.clone(),
                    min_width: cfg.decode.width,
                };
                (d.clone(), Some(o))
            }
            _ => return Err(err("give one of `url` and `onvif`")),
        };
        if url_has_credentials(&url) {
            return Err(err("put the user and password in `user` and `password_file`, not in the URL"));
        }
        if let Some(u) = &c.onvif_snapshot {
            if !(u.starts_with("http://") || u.starts_with("https://")) {
                return Err(err("`onvif_snapshot` must be an http:// or https:// device service URL"));
            }
            if url_has_credentials(u) {
                return Err(err("put the user and password in `user` and `password_file`, not in `onvif_snapshot`"));
            }
        }
        if c.capture == CaptureMode::Onvif && onvif_device_url(c).is_none() {
            return Err(err("capture = \"onvif\" needs `onvif_snapshot` (or an `onvif` device)"));
        }
        if [c.password.is_some(), c.password_file.is_some(), c.password_env.is_some()].iter().filter(|&&s| s).count() > 1 {
            return Err(err("give one of password, password_file, password_env"));
        }
        let password = if let Some(p) = &c.password {
            inline = true;
            Some(p.clone())
        } else if let Some(f) = &c.password_file {
            Some(tamserve_boxes::config::read_password_file(&rel(f)).map_err(|e| err(&e.to_string()))?)
        } else if let Some(v) = &c.password_env {
            Some(std::env::var(v).map_err(|_| err(&format!("${v} is not set")))?)
        } else {
            None
        };
        if password.is_some() && c.user.is_none() {
            return Err(err("a password needs a `user`"));
        }
        if c.px_per_metre.is_some_and(|p| !(p.is_finite() && p > 0.0)) {
            return Err(err("px_per_metre must be more than 0"));
        }
        let z = zones(&c.zones).map_err(|e| err(&e))?;
        cams.push(Camera {
            name: c.name.clone(),
            url,
            onvif,
            user: c.user.clone(),
            password,
            look_every: None,
            weight: 1.0,
            record: false,
            live: false,
            encode: false,
            colour: true,
            motion_mask: c.motion_mask.clone(),
            safety: None,
            iogp: None,
        });
        if c.twin_camera.is_some() && !c.zones.is_empty() {
            return Err(err("give `twin_camera` (deck zones from the twin) or `[[camera.zone]]` (image zones), not both"));
        }
        if c.calibration.is_some() && !c.zones.is_empty() {
            return Err(err("a calibrated camera works on the deck: take its zones from the Rig Twin (`twin_camera`), not `[[camera.zone]]` image zones"));
        }
        if c.calibration.is_some() && cfg.calibration.is_none() {
            return Err(err("`calibration` needs a [calibration] section (dir = vg360-calib's output)"));
        }
        sites.push((c.name.clone(), CameraSite { zones: z, px_per_metre: c.px_per_metre, camera: None, lens: None }));
    }
    if inline {
        owner_only(path)?;
    }
    if let Some(f) = &cfg.onvif.ca_file {
        let f = rel(f);
        for c in cams.iter_mut() {
            if let Some(o) = &mut c.onvif {
                o.section.ca_file = Some(f.clone());
            }
        }
    }
    Ok((cfg, cams, sites))
}

/// The guard configuration from `[guard]`.
pub fn guard_cfg(cfg: &SiteCfg) -> Option<vg360_engine::GuardCfg> {
    let g = &cfg.guard;
    if !g.enabled {
        return None;
    }
    let d = vg360_engine::GuardCfg::default();
    let l = d.limits;
    Some(vg360_engine::GuardCfg {
        every: g.every.unwrap_or(d.every),
        ref_frames: g.ref_frames.unwrap_or(d.ref_frames),
        limits: vg360_engine::CompLimits {
            max_shift: g.max_shift.unwrap_or(l.max_shift),
            max_rot_deg: g.max_rot_deg.unwrap_or(l.max_rot_deg),
            max_scale: g.max_scale.unwrap_or(l.max_scale),
            min_inliers: g.min_inliers.unwrap_or(l.min_inliers),
        },
        state_dir: cfg.state_dir.clone(),
    })
}

/// vesdb from `[evidence]` (tokens from the named environment variables), else from the environment.
pub fn vesdb(cfg: &SiteCfg) -> Result<Option<vg360_evidence::Vesdb>, String> {
    match &cfg.evidence {
        None => Ok(vg360_evidence::Vesdb::from_env()),
        Some(e) => {
            let wv = e.write_token_env.clone().unwrap_or_else(|| "VG360_VESDB_WRITE_TOKEN".into());
            let w = std::env::var(&wv).map_err(|_| format!("[evidence]: ${wv} (vesdb write token) is not set"))?;
            let a = std::env::var(e.audit_token_env.clone().unwrap_or_else(|| "VG360_VESDB_AUDIT_TOKEN".into())).ok();
            Ok(Some(vg360_evidence::Vesdb::new(&e.url, e.rig.as_deref().unwrap_or(&cfg.name), &w, a.as_deref(), e.spool.clone())))
        }
    }
}

/// Seconds without a frame from a camera after which its stream counts as stalled (the guard's TICK_GAP).
const STALL_S: f64 = 10.0;

/// Read every camera and run each one's newest frame through the engine, `fps` times a second, until
/// the process ends. Runs on its own thread; the HTTP API shares the engine through its lock.
pub fn run(cfg: &SiteCfg, cams: Vec<Camera>, app: crate::AppRef) -> Result<std::thread::JoinHandle<()>, String> {
    camera::init(cfg.decode.decoder).map_err(|e| e.to_string())?;
    let bell = Arc::new(Bell::default());
    let opening = Opening::from(&cfg.decode);
    let sources: Vec<Source> = cams
        .into_iter()
        .map(|c| {
            let label = c.label();
            app.live.register(&c.name, &tamserve_boxes::config::host(&c.url));
            Source::open(c, &opening, bell.clone()).map_err(|e| format!("{label}: {e}"))
        })
        .collect::<Result<_, _>>()?;
    let period = Duration::from_secs_f64(1.0 / cfg.fps);
    let mut jsonl = match &cfg.alerts.jsonl {
        Some(p) => {
            if let Some(d) = p.parent() {
                std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
            }
            Some(std::fs::OpenOptions::new().create(true).append(true).open(p).map_err(|e| format!("{}: {e}", p.display()))?)
        }
        None => None,
    };
    eprintln!("reading {} camera(s) at {} fps through the camera pipeline", sources.len(), cfg.fps);
    std::thread::Builder::new()
        .name("vg360 cameras".into())
        .spawn(move || {
            // supervised: a panic in one frame must not end the cameras for good (alerts would stop silently
            // while the console still answers); the loop restarts with fresh bookkeeping and the panic is evidence
            let mut restarts = 0u32;
            loop {
                let msg = match crate::catch_panic(|| camera_loop(&sources, &bell, period, &app, &mut jsonl)) {
                    Err(m) => m,
                    Ok(()) => "camera loop returned".into(),
                };
                restarts += 1;
                eprintln!("camera loop stopped ({msg}); restarting ({restarts})");
                app.evidence.camera_event(
                    "site",
                    "camera-loop-restarted",
                    json!({"t": crate::now(), "reason": msg, "restarts": restarts}),
                );
                std::thread::sleep(Duration::from_secs(1));
            }
        })
        .map_err(|e| e.to_string())
}

/// The camera loop: every camera's newest frame through the engine at `period`; returns only by panicking.
fn camera_loop(sources: &[Source], bell: &Arc<Bell>, period: Duration, app: &crate::AppRef, jsonl: &mut Option<std::fs::File>) {
    let started = Instant::now();
    let mut last: Vec<Option<Instant>> = vec![None; sources.len()];
    // when each camera last gave the engine a frame, and whether its current silence was reported
    let mut fed: Vec<Option<Instant>> = vec![None; sources.len()];
    let mut stalled: Vec<bool> = vec![false; sources.len()];
    // a slow configured rate must not read as a stall
    let stall_after = Duration::from_secs_f64(STALL_S.max(3.0 * period.as_secs_f64()));
    let mut warned: HashSet<String> = HashSet::new();
    let mut recent: BTreeMap<String, std::collections::VecDeque<Value>> = BTreeMap::new();
    let mut rung = 0;
    loop {
        rung = bell.wait(rung, Duration::from_millis(500));
        for (i, s) in sources.iter().enumerate() {
            let name = s.camera.name.clone();
            let health = json!({"state": s.health.state().as_str(), "frame_age_s": s.health.frame_age(),
                            "last_error": s.health.last_error()});
            let due = last[i].is_none_or(|t| t.elapsed() >= period);
            let frame = if due { s.take() } else { None };
            let Some(f) = frame else {
                // no frame for longer than STALL_S: the guard reports VIEW LOST at once and analytics stay
                // suspended until it confirms the view again (once per stall). Counted from the loop's start for a
                // camera that never gave a frame: one down from the start is stalled too (it has no guard yet, so
                // the event is written regardless)
                if !stalled[i] && fed[i].unwrap_or(started).elapsed() > stall_after {
                    stalled[i] = true;
                    let t = crate::now();
                    let guard = crate::lk(&app.engine).camera.stream_stalled(&name, t);
                    // never fed: either no frame at all since start, or frames that are never in colour
                    let never = fed[i].is_none() && last[i].is_none();
                    let no_colour = fed[i].is_none() && last[i].is_some();
                    app.evidence.camera_event(
                        &name,
                        "stream-stalled",
                        json!({"t": t, "no_frame_s": stall_after.as_secs_f64(), "never_connected": never,
                               "no_colour": no_colour, "guard": guard}),
                    );
                    let why = if never {
                        "no frame since start"
                    } else if no_colour {
                        "no colour frame since start"
                    } else {
                        "no frame"
                    };
                    app.live.set_error(&name, &format!("stream stalled: {why} for {:.0} s", stall_after.as_secs_f64()));
                    crate::update_health(app, &name, None);
                    eprintln!("{}: {why} for {:.0} s: stream stalled", s.camera.label(), stall_after.as_secs_f64());
                }
                crate::lk(&app.status)
                    .entry(name.clone())
                    .or_insert_with(|| json!({}))
                    .as_object_mut()
                    .unwrap()
                    .insert("health".into(), health);
                // a camera with no new frame still gets a status (and reaches STREAM_DOWN after the stall timeout)
                crate::update_health(app, &name, None);
                continue;
            };
            last[i] = Some(Instant::now());
            let Some(rgb) = f.rgb else {
                if warned.insert(name.clone()) {
                    eprintln!("{}: the stream gave no colour frames", s.camera.label());
                }
                continue;
            };
            fed[i] = Some(Instant::now());
            stalled[i] = false;
            let t = crate::now();
            let entry =
                match crate::process(app, &Rgb { w: f.width, h: f.height, data: rgb }, &name, t, crate::FrameSource::Stream) {
                    Ok(v) => {
                        let r = recent.entry(name.clone()).or_default();
                        for e in v["runtime_events"].as_array().into_iter().flatten() {
                            r.push_back(e.clone());
                            if r.len() > 20 {
                                r.pop_front();
                            }
                            let line = json!({"camera": name, "event": e});
                            eprintln!("{line}");
                            if let Some(j) = jsonl.as_mut() {
                                let _ = writeln!(j, "{line}");
                            }
                        }
                        json!({"health": health, "t": t, "width": f.width, "height": f.height,
                       "tracks": v["tracks"].as_array().map(|a| a.len()), "alerts": v["alerts"], "held": v["held"],
                       "guard": v["guard"], "recent_events": r, "timing_ms": v["timing"]})
                    }
                    Err(e) => {
                        app.live.set_error(&name, &e);
                        crate::update_health(app, &name, None);
                        if warned.insert(format!("{name}:{e}")) {
                            eprintln!("{}: {e}", s.camera.label());
                        }
                        json!({"health": health, "error": e})
                    }
                };
            crate::lk(&app.status).insert(name, entry);
        }
    }
}

/// Scheduled calibration runs (`[calibration] auto_every_h`, needs `ga`): a detached thread that lives as
/// long as the process; every 30 s it starts a run when [`crate::calib::run_due`] says so. It never starts
/// a run while one is active. Does nothing when the schedule is off.
pub fn start_scheduler(app: &crate::AppRef) {
    let Some(cal) = app.calib.as_ref() else { return };
    if cal.runs.ga.is_none() || cal.runs.auto_h().is_none() {
        return;
    }
    let Some(app) = app.me.upgrade() else { return };
    let r = std::thread::Builder::new().name("vg360 calibration schedule".into()).spawn(move || loop {
        std::thread::sleep(Duration::from_secs(30));
        let Some(cal) = app.calib.as_ref() else { return };
        if cal.auto_due(crate::now()) {
            // a panic must not end the schedule silently
            match crate::catch_panic(|| crate::begin_run(&app, "scheduler", crate::calib::RunKind::Scheduled)) {
                Ok(Ok(id)) => eprintln!("scheduled calibration run {id} started"),
                Ok(Err(e)) => eprintln!("scheduled calibration run not started: {e}"),
                Err(p) => eprintln!("scheduled calibration run panicked ({p}); the schedule continues"),
            }
        }
    });
    if let Err(e) = r {
        eprintln!("calibration schedule thread: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn section(extra: &str) -> Result<(), String> {
        let c: CalibrationSection = toml::from_str(&format!("dir = \"calib\"\n{extra}")).map_err(|e| e.to_string())?;
        c.check()
    }

    #[test]
    fn auto_schedule_config() {
        let c: CalibrationSection = toml::from_str("dir = \"calib\"").unwrap();
        assert!(c.auto_every_h.is_none() && c.auto_quiet_s == 300.0);
        assert!(section("").is_ok());
        assert!(section("auto_every_h = 0").is_ok());
        assert!(section("auto_every_h = 24.0").is_ok());
        assert!(section("auto_every_h = 0.001").is_err());
        assert!(section("auto_every_h = -1.0").is_err());
        assert!(section("auto_quiet_s = -1.0").is_err());
        assert!(section("auto_quiet_s = 0.0").is_ok());
    }

    #[test]
    fn refit_trigger_config() {
        let c: CalibrationSection = toml::from_str("dir = \"calib\"").unwrap();
        assert!(c.auto_refit);
        assert_eq!(
            (c.refit_cooldown_s, c.refit_after_compensated_s, c.drift_check_every_h, c.drift_px),
            (900.0, 300.0, 6.0, 2.0)
        );
        assert!(section(
            "auto_refit = false
refit_cooldown_s = 0.0
drift_check_every_h = 0.0"
        )
        .is_ok());
        assert!(section("refit_cooldown_s = -1.0").is_err());
        assert!(section("refit_after_compensated_s = 0.0").is_err());
        assert!(section("refit_after_compensated_s = 60.0").is_ok());
        assert!(section("drift_check_every_h = 0.001").is_err());
        assert!(section("drift_check_every_h = -1.0").is_err());
        assert!(section("drift_px = 0.0").is_err());
        assert!(section("drift_px = 1.5").is_ok());
    }
}
