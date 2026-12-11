//! vg360-server — the VG360 cascade behind an OpenAI-compatible API.
//!
//!     vg360-server serve --bundle bundle/ --users users.json [--addr 0.0.0.0:8000] [--threads 4] [--tls-self-signed]
//!     vg360-server user add|key|list|remove --users users.json ...   # console logins and API keys
//!     vg360-server frame --bundle bundle/ picture.png [--camera CAM-01] [--t 0.0]
//!     vg360-server run --config site.toml          # read the cameras too (feature `cameras`, see site.rs)
//!     vg360-server tune-scored --bundle bundle/ --labels review.jsonl [--write] [--validation FILE]
//!                                                  # threshold of a scored-choice rule (PHONE_RA), see tune.rs
//!
//! POST /v1/chat/completions: the last user message's first `image_url` (a data: URL, PNG or JPEG) is
//! the colour frame; body extras `camera` (default "CAM-SYN") and `t` (seconds; default: now). Pictures
//! whose sides, rounded down to multiples of 32, are both larger than the detector input go through
//! the camera pipeline (tracks, stateful per camera); others are resized to the detector input and go
//! through the frame pipeline. Either way a stateful iogp-runtime per camera applies `min_seconds`, grace
//! and cooldown, and `runtime_events` carries what it raised or cleared, with proofs. The assistant
//! message's content is the result as a JSON string (as the notebook's endpoint returns it).
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use vg360_engine::vg360_core::imageops::{resize_bilinear, Rgb};
use vg360_engine::vg360_core::iogp_runtime::fast::Engine as Runtime;
use vg360_engine::{CameraPipeline, FramePipeline};

mod access;
mod auth;
mod calib;
mod console;
mod evidence;
mod gate;
mod health;
mod live;
#[cfg(feature = "cameras")]
mod site;
mod snapshot;
mod tune;
mod twin;

use evidence::Evidence;
use live::{Live, Signals};

pub(crate) struct Engine {
    frame: FramePipeline,
    camera: CameraPipeline,
    runtimes: HashMap<String, Runtime>,
    config: String,
    model_id: String,
}

pub(crate) type Shared = Arc<Mutex<Engine>>;
type Status = Arc<Mutex<std::collections::BTreeMap<String, Value>>>;

/// One configured camera, as the console shows it.
pub(crate) struct CamInfo {
    pub name: String,
    pub source: String,
    pub twin_camera: Option<String>,
    pub calibrated: bool,
    pub zones: usize,
    pub px_per_metre: Option<f64>,
}

/// What the console and the twin endpoints need to know about the site.
pub(crate) struct SiteInfo {
    pub name: String,
    pub cameras: Vec<CamInfo>,
    pub twin: Option<Value>,
    pub twin_applied_at: Option<String>,
    /// where an applied twin is saved (None: not saved)
    pub twin_path: Option<std::path::PathBuf>,
    pub nouns: std::collections::BTreeMap<String, String>,
    pub guard: bool,
    pub guard_text: String,
}

/// Everything the HTTP side shares.
pub(crate) struct App {
    pub engine: Shared,
    pub status: Status,
    pub live: Arc<Live>,
    pub evidence: Arc<Evidence>,
    pub site: Mutex<SiteInfo>,
    /// last (guard label, mode) per camera, to record changes
    pub guard_seen: Mutex<HashMap<String, (String, String)>>,
    /// which rules may sound (approval + MCC); the rest run in shadow
    pub gate: gate::Gate,
    pub security: access::Security,
    /// vg360-calib calibrations under the lifecycle (run mode with [calibration])
    pub calib: Option<calib::Calibrations>,
    /// this app, for background work started from a frame (calibration runs)
    pub me: std::sync::Weak<App>,
    /// each camera's calibration-health verdict (see `update_health`)
    pub health: Mutex<BTreeMap<String, health::Status>>,
    /// each site camera's capture info and `[decode]`, for the active capture of calibration runs
    /// (set at start-up in site run mode, never in the others)
    #[cfg(feature = "cameras")]
    pub capture_ctx: std::sync::OnceLock<site::CaptureCtx>,
}

impl App {
    fn new(
        engine: Engine,
        evidence: Evidence,
        site: SiteInfo,
        gate: gate::Gate,
        security: access::Security,
        calib: Option<calib::Calibrations>,
    ) -> AppRef {
        // provenance of this deployment: rule set and models
        let b = &engine.frame.sh.bundle;
        let models = [("detector", &b.det.model), ("ppe", &b.ppe.model), ("fire", &b.fire.model)]
            .iter()
            .map(|(n, m)| (n.to_string(), evidence::model_sha(&b.path(m)), json!({"file": m, "metrics": b.metrics})))
            .collect();
        evidence.provenance(&engine.config, engine.rule_ids(), models);
        evidence.camera_event("site", "rule-gate", serde_json::to_value(&gate).unwrap());
        let armed: Vec<&str> = gate.rows.iter().filter(|r| r.armed).map(|r| r.id.as_str()).collect();
        eprintln!("rule gate ({}): {} of {} armed {:?}", gate.mode.label(), armed.len(), gate.rows.len(), armed);
        eprintln!("access: {}", security.describe());
        if let Some(c) = &calib {
            for (name, cc) in c.cams().iter() {
                let lc = cc.p.lifecycle.map(|l| format!("{} pending={}", l.state.label(), l.pending)).unwrap_or_default();
                eprintln!(
                    "calibration {name} <- {} ({}): {lc}, confirmed by {:?}",
                    cc.id, cc.record["calibration"]["state"], cc.p.confirmed_by
                );
                evidence.camera_event(name, "calibration-loaded", json!({"calibration": cc.id, "record_sha256": cc.p.record_sha256,
                    "state": cc.record["calibration"]["state"], "lifecycle": cc.p.lifecycle, "proposed_by": cc.p.proposed_by, "confirmed_by": cc.p.confirmed_by,
                    "monitored": cc.unmonitored.is_none(), "unmonitored_reason": cc.unmonitored}));
            }
        }
        Arc::new_cyclic(|me| App {
            me: me.clone(),
            engine: Arc::new(Mutex::new(engine)),
            status: Status::default(),
            live: Arc::new(Live::default()),
            evidence: Arc::new(evidence),
            site: Mutex::new(site),
            guard_seen: Mutex::new(HashMap::new()),
            gate,
            security,
            calib,
            health: Mutex::new(BTreeMap::new()),
            #[cfg(feature = "cameras")]
            capture_ctx: std::sync::OnceLock::new(),
        })
    }
}

pub(crate) fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// The longest side of a picture posted over the API. The camera pipeline's work and memory grow with the
/// frame (detector crops, fire/smoke tiles, PPE crops); site cameras are decoded at `[decode]` size, and
/// API clients send frames of that order (1920x1080 at most).
const MAX_API_SIDE: u32 = 1920;

fn decode_image(url: &str) -> Result<Rgb, String> {
    let b64 = url.split_once(',').map(|x| x.1).unwrap_or(url);
    let bytes = base64::engine::general_purpose::STANDARD.decode(b64.trim()).map_err(|e| format!("image_url: {e}"))?;
    let reader =
        || image::ImageReader::new(std::io::Cursor::new(&bytes)).with_guessed_format().map_err(|e| format!("image: {e}"));
    // checked from the header, before decoding
    let (w, h) = reader()?.into_dimensions().map_err(|e| format!("image: {e}"))?;
    if w.max(h) > MAX_API_SIDE {
        return Err(format!("image is {w}x{h}: the longest side may be at most {MAX_API_SIDE} px; scale it down first"));
    }
    let img = reader()?.decode().map_err(|e| format!("image: {e}"))?.to_rgb8();
    Ok(Rgb { w: img.width() as usize, h: img.height() as usize, data: img.into_raw() })
}

fn first_image(body: &Value) -> Result<Rgb, String> {
    let msgs = body["messages"].as_array().ok_or("messages: expected an array")?;
    let user = msgs.iter().rev().find(|m| m["role"] == "user").ok_or("no user message")?;
    let parts = user["content"].as_array().ok_or("the user message has no image_url part")?;
    let url = parts
        .iter()
        .find(|p| p["type"] == "image_url")
        .and_then(|p| p["image_url"]["url"].as_str())
        .ok_or("the user message has no image_url part")?;
    decode_image(url)
}

fn rule_status(d: &Value) -> (Vec<Value>, Vec<Value>) {
    let certain: Vec<&Value> = d["certain"].as_array().map(|a| a.iter().collect()).unwrap_or_default();
    let alerts = d["raised"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|x| {
            json!({"rule": x[0], "subject": x[1],
        "status": if certain.contains(&x) { "certain" } else { "deferred_fail_safe" }})
        })
        .collect();
    let held = d["held"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|x| json!({"rule": x[0], "subject": x[1], "status": "deferred_hold"}))
        .collect();
    (alerts, held)
}

impl Engine {
    pub(crate) fn rule_ids(&self) -> Vec<String> {
        self.frame.sh.merged.rules.iter().map(|r| r.id.clone()).collect()
    }

    /// (id, LSR, alert, routing policy, text) per rule.
    pub(crate) fn rules_table(&self) -> Vec<(String, String, String, String, String)> {
        let m = &self.frame.sh.merged;
        m.rules
            .iter()
            .map(|r| {
                let pol = m.policy.get(&r.id).map(|p| format!("{p:?}").to_lowercase()).unwrap_or_else(|| "hold".into());
                (r.id.clone(), format!("{} {}", r.alert.lsr, r.alert.rule), r.alert.noun.clone(), pol, r.text.clone())
            })
            .collect()
    }

    /// Forget a camera's pipeline state (tracks, PPE cache, tiles, rule runtime); its guard reference is kept.
    pub(crate) fn reset_camera(&mut self, camera: &str) {
        self.camera.reset(camera);
        self.frame.reset(camera);
        self.runtimes.remove(camera);
    }

    pub(crate) fn set_signals(&mut self, names: Vec<String>) {
        self.camera.signals = names;
    }

    /// Analyse one picture; returns the result and the frame it was analysed at (for the console).
    pub(crate) fn analyse(&mut self, rgb: &Rgb, camera: &str, t: f64) -> Result<(Value, Rgb), String> {
        let img = self.frame.sh.bundle.det.img;
        let (w32, h32) = (rgb.w / 32 * 32, rgb.h / 32 * 32);
        if w32 > img && h32 > img {
            let rgb = if (w32, h32) != (rgb.w, rgb.h) { resize_bilinear(rgb, w32, h32) } else { rgb.clone() };
            let o = self.camera.step(&mut self.frame.sh, camera, &rgb, t)?;
            let mut v = serde_json::to_value(&o).map_err(|e| e.to_string())?;
            let (alerts, held) = rule_status(&v["decision"]);
            let m = v.as_object_mut().unwrap();
            m.remove("decision");
            m.insert("mode".into(), json!("stream"));
            m.insert("alerts".into(), Value::Array(alerts));
            m.insert("held".into(), Value::Array(held));
            let ev = m.remove("events").unwrap_or(Value::Null);
            m.insert("runtime_events".into(), ev);
            let ft = self.frame.sh.bundle.fire.tile;
            m.insert("tile_px".into(), json!(ft));
            m.insert("tile_stride".into(), json!(ft));
            return Ok((v, rgb));
        }
        let rgb = if (rgb.w, rgb.h) != (img, img) { resize_bilinear(rgb, img, img) } else { rgb.clone() };
        let o = self.frame.run(&rgb, camera, t, None)?;
        let rt = match self.runtimes.entry(camera.to_string()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(Runtime::from_config(&self.config).map_err(|e| e.to_string())?)
            }
        };
        let mut f = o.decision.runtime_frame.clone();
        f.t = t;
        for sg in &self.camera.signals {
            f.objects.push(vg360_engine::vg360_core::iogp_runtime::reference::Object {
                id: sg.clone(),
                signal: Some(sg.clone()),
                ..Default::default()
            });
        }
        let events = rt.step(&f);
        let mut v = serde_json::to_value(&o).map_err(|e| e.to_string())?;
        let (alerts, held) = rule_status(&v["decision"]);
        let m = v.as_object_mut().unwrap();
        m.remove("decision");
        m.insert("mode".into(), json!("frame"));
        m.insert("alerts".into(), Value::Array(alerts));
        m.insert("held".into(), Value::Array(held));
        m.insert("runtime_events".into(), serde_json::to_value(events).unwrap());
        m.insert("tile_px".into(), json!(self.frame.sh.bundle.fire.tile));
        m.insert("tile_stride".into(), json!(self.frame.sh.bundle.fire.tile_stride));
        Ok((v, rgb))
    }
}

fn err(code: StatusCode, msg: impl Into<String>) -> Response {
    (code, Json(json!({"error": {"message": msg.into(), "type": "invalid_request_error"}}))).into_response()
}

/// Where a frame came from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum FrameSource {
    /// read by this process from the camera's own stream (site.rs)
    Stream,
    /// posted to `/v1/chat/completions` by a client
    Api,
}

/// Whether a frame feeds the calibration tamper monitor: only frames the server read from a site camera's
/// own stream. A client posting frames under a site camera's name (with any `t`) must not be able to hold
/// off or fake its tamper checks; the monitor's clock is the server's in any case.
pub(crate) fn feeds_tamper_monitor(app: &App, camera: &str, source: FrameSource) -> bool {
    source == FrameSource::Stream || !is_site_camera(app, camera)
}

/// A camera configured in site.toml (read by this server, not pushed over the API).
pub(crate) fn is_site_camera(app: &App, camera: &str) -> bool {
    lk(&app.site).cameras.iter().any(|c| c.name == camera)
}

/// Poison-tolerant lock.
pub(crate) fn lk<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    calib::lk(m)
}

/// Poison-tolerant read lock.
pub(crate) fn rd<T>(l: &std::sync::RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(|e| e.into_inner())
}

/// Poison-tolerant write lock.
pub(crate) fn wr<T>(l: &std::sync::RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(|e| e.into_inner())
}

/// Run the engine on one frame. A panic inside it (a model or pipeline bug on some input) becomes an error for
/// this frame only, and the camera's pipeline state is dropped, since it may have been left half-updated. The
/// engine lock is poison-tolerant, so the other cameras and the API carry on.
fn analyse_guarded(app: &App, rgb: &Rgb, camera: &str, t: f64) -> Result<(Value, Rgb), String> {
    match catch_panic(|| lk(&app.engine).analyse(rgb, camera, t)) {
        Ok(r) => r,
        Err(msg) => {
            lk(&app.engine).reset_camera(camera);
            eprintln!("{camera}: the engine panicked on a frame ({msg}); camera state reset");
            app.evidence.camera_event(camera, "engine-panic", json!({"t": now(), "message": msg}));
            Err(format!("internal error analysing this frame ({msg}); the camera's tracking state was reset"))
        }
    }
}

/// Run `f`, turning a panic into its message.
pub(crate) fn catch_panic<R>(f: impl FnOnce() -> R) -> Result<R, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|p| {
        p.downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| p.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "panic".into())
    })
}

/// The change events of a camera's health verdict: none while health and reason stay as they were.
fn health_events(_camera: &str, prev: Option<&health::Status>, next: &health::Status) -> Vec<(&'static str, Value)> {
    if prev.is_some_and(|p| p.same_state(next)) {
        return Vec::new();
    }
    let reason = |s: &health::Status| s.reason.map(|r| r.label());
    let mut ev = vec![(
        "calibration-health-changed",
        json!({"from": prev.map(|p| p.health.label()), "from_reason": prev.and_then(reason), "to": next.health.label(),
               "reason": reason(next), "detail": next.detail, "next_step": next.next_step}),
    )];
    let was_assist = prev.is_some_and(|p| p.health == health::Health::NeedsAssistance && p.reason == next.reason);
    if next.health == health::Health::NeedsAssistance && !was_assist {
        ev.push((
            "manual-assistance-required",
            json!({"reason": reason(next), "detail": next.detail, "next_step": next.next_step}),
        ));
    }
    ev
}

/// Recompute a camera's calibration health from the stream, the engine's guard and the calibration; record
/// a change in the evidence, and publish it to the console. `guard`: the engine's guard JSON of the frame
/// just analysed (None: the last one in the status). Never holds two locks at once.
pub(crate) fn update_health(app: &App, camera: &str, guard: Option<&Value>) {
    let (stream_error, has_frame) = {
        let cams = rd(&app.live.cams);
        cams.get(camera).map(|c| (c.error.clone(), c.frames > 0)).unwrap_or((None, false))
    };
    let guard = match guard {
        Some(g) => health::GuardView::from_json(g),
        None => {
            let g = lk(&app.status).get(camera).map(|s| s["guard"].clone());
            g.as_ref().and_then(health::GuardView::from_json)
        }
    };
    let cal = app.calib.as_ref().and_then(|c| c.health_view(camera));
    let run = app.calib.as_ref().and_then(|c| c.run_view(camera));
    let status = health::derive(&health::Inputs { stream_error, has_frame, guard, cal, run });
    let prev = {
        let mut h = lk(&app.health);
        h.insert(camera.to_string(), status.clone())
    };
    let events = health_events(camera, prev.as_ref(), &status);
    for (ty, data) in &events {
        app.evidence.camera_event(camera, ty, data.clone());
    }
    if !events.is_empty() {
        let from = prev.as_ref().map(|p| p.health.label()).unwrap_or("none");
        eprintln!(
            "health {camera}: {from} -> {} ({}: {})",
            status.health.label(),
            status.reason.map(|r| r.label()).unwrap_or("-"),
            status.detail
        );
    }
    app.live.set_health(camera, serde_json::to_value(&status).unwrap_or(Value::Null));
}

/// Analyse one picture and feed the console: live frame, alerts with snapshots and evidence, guard changes.
pub(crate) fn process(app: &App, rgb: &Rgb, camera: &str, t: f64, source: FrameSource) -> Result<Value, String> {
    let (v, frame) = analyse_guarded(app, rgb, camera, t)?;
    if let Some(cal) = app.calib.as_ref().filter(|_| feeds_tamper_monitor(app, camera, source)) {
        // the tamper monitor runs on server time, never the frame's `t`
        let seen = cal.observe(camera, rgb);
        let tamper = seen
            .as_ref()
            .map(|(c, _)| (c["check"]["alarm"].as_bool().unwrap_or(false), c["check"]["alarm_class"].as_str().map(String::from)));
        if let Some(l) = seen.as_ref().and_then(|(chk, _)| chk.get("lens_changed")) {
            app.evidence.camera_event(camera, "lens-health-changed", json!({"t": now(), "lens": l}));
            eprintln!(
                "calibration guard {camera}: lens {} -> {} (sharpness {} contrast {} of the reference)",
                l["from"], l["to"], l["sharpness"], l["contrast"]
            );
        }
        if let Some((chk, Some((from, to)))) = seen {
            let voided = from.pending && !to.pending;
            app.evidence.camera_event(camera, "calibration-guard-state-changed",
                json!({"t": chk["t"], "frame_t": t, "from_state": from.state.label(), "to_state": to.state.label(), "proposal_voided": voided, "check": chk["check"]}));
            eprintln!(
                "calibration guard {camera}: {} -> {}{} ({})",
                from.state.label(),
                to.state.label(),
                if voided { ", pending proposal voided" } else { "" },
                chk["check"]["alarm_class"]
            );
        }
        refit_triggers(app, cal, camera, rgb, tamper, &v["guard"]);
        // Calibrate now: snapshots from the cameras' own streams; calibrated off the frame loop
        cal.capture_frame(camera, rgb);
        if let Some(taken) = cal.take_captured() {
            if let Some(me) = app.me.upgrade() {
                std::thread::spawn(move || run_taken(me, taken));
            }
        }
    }
    app.live.frame(camera, &v, &frame);
    update_health(app, camera, Some(&v["guard"]));
    let guard = &v["guard"];
    if !guard.is_null() {
        let now = (guard["label"].to_string(), guard["mode"].to_string());
        let mut last = crate::lk(&app.guard_seen);
        if last.get(camera) != Some(&now) {
            last.insert(camera.to_string(), now);
            app.evidence.camera_event(camera, "camera-guard-changed",
                json!({"t": t, "status": guard["status"], "label": guard["label"], "analytics": guard["mode"], "pose": guard["pose"], "inliers": guard["inliers"]}));
        }
    }
    let raised: Vec<&Value> = v["runtime_events"].as_array().into_iter().flatten().filter(|e| e["kind"] == "raised").collect();
    if !raised.is_empty() {
        let jpg = live::jpeg(&frame, 85);
        for e in raised {
            let subject = e["subject"].as_str().unwrap_or("");
            let track = v["tracks"].as_array().into_iter().flatten().find(|o| o["id"] == subject);
            let rule = e["rule"].as_str().unwrap_or("");
            // a calibrated camera's geometric alerts sound only with a confirmed, valid calibration
            let cal_block = app
                .calib
                .as_ref()
                .and_then(|c| c.zone_ok(camera))
                .filter(|(ok, _)| !ok && app.gate.geometric(rule))
                .map(|(_, why)| why);
            let armed = app.gate.armed(rule) && cal_block.is_none();
            // scored-choice evidence (e.g. PPC's phone answer, threshold, decision path) behind this alert
            let scored: Vec<&Value> = v["scored"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|s| s["rule"] == e["rule"] && s["track"] == e["subject"])
                .collect();
            let extra = json!({"box": track.map(|o| o["box"].clone()), "deck_m": track.map(|o| o["deck_m"].clone()),
                               "guard": guard["status"], "analytics": guard["mode"], "calibration_block": cal_block,
                               "scored": (!scored.is_empty()).then_some(scored)});
            let (incident, sha) = app.evidence.incident(camera, e, extra, &jpg, armed);
            app.live.alert(
                json!({"t": app.live.started.elapsed().as_secs_f64(), "rule": e["rule"], "camera": camera, "track": subject,
                "kind": e["kind"], "alert": e["alert"], "armed": armed, "incident": incident, "snapshot_sha256": sha,
                "severity": e["severity"], "proof": e["proof"]}),
            );
        }
    }
    Ok(v)
}

pub(crate) type AppRef = Arc<App>;

async fn chat(axum::Extension(app): axum::Extension<AppRef>, Json(body): Json<Value>) -> Response {
    if body["stream"].as_bool() == Some(true) {
        return err(StatusCode::BAD_REQUEST, "stream=true is not supported: each frame is one completion");
    }
    let rgb = match first_image(&body) {
        Ok(r) => r,
        Err(m) => return err(StatusCode::BAD_REQUEST, m),
    };
    let camera = body["camera"].as_str().unwrap_or("CAM-SYN").to_string();
    if is_site_camera(&app, &camera) {
        // the server reads this camera itself: posted frames would share its tracker, guard and rule timers
        // (a frame of another size resets them, holding off its alarms) and show on its live view
        return err(
            StatusCode::CONFLICT,
            format!("camera {camera:?} is a site camera read by this server; post frames under another name"),
        );
    }
    let t = body["t"].as_f64().unwrap_or_else(now);
    let model = body["model"].as_str().map(str::to_string);
    let out = tokio::task::spawn_blocking(move || {
        let id = crate::lk(&app.engine).model_id.clone();
        process(&app, &rgb, &camera, t, FrameSource::Api).map(|v| (v, id))
    })
    .await;
    match out {
        Ok(Ok((res, id))) => {
            let ts = now();
            Json(json!({
                "id": format!("chatcmpl-{}", (ts * 1000.0) as u64), "object": "chat.completion", "created": ts as u64,
                "model": model.unwrap_or(id),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": res.to_string()}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}))
            .into_response()
        }
        Ok(Err(m)) => err(StatusCode::UNPROCESSABLE_ENTITY, m),
        Err(j) => err(StatusCode::INTERNAL_SERVER_ERROR, j.to_string()),
    }
}

async fn models(axum::Extension(app): axum::Extension<AppRef>) -> Json<Value> {
    let id = crate::lk(&app.engine).model_id.clone();
    Json(json!({"object": "list", "data": [{"id": id, "object": "model", "owned_by": "innoura"}]}))
}

async fn cameras(axum::Extension(app): axum::Extension<AppRef>) -> Json<Value> {
    let health = crate::lk(&app.health).clone();
    Json(json!({"object": "list", "data": crate::lk(&app.status).iter()
        .map(|(k, v)| json!({"camera": k, "status": v, "calibration_health": health.get(k)})).collect::<Vec<_>>()}))
}

fn html(s: String) -> Response {
    ([(axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8")], s).into_response()
}

fn asset(ct: &'static str, body: &'static str) -> Response {
    ([(axum::http::header::CONTENT_TYPE, ct), (axum::http::header::CACHE_CONTROL, "no-cache")], body).into_response()
}

async fn live_events(
    axum::Extension(app): axum::Extension<AppRef>,
) -> axum::response::sse::Sse<impl futures_util::Stream<Item = Result<axum::response::sse::Event, std::convert::Infallible>>> {
    use axum::response::sse::{Event, KeepAlive, Sse};
    use futures_util::StreamExt;
    let hello = Event::default().event("hello").data(app.live.snapshot().to_string());
    let rx = tokio_stream::wrappers::BroadcastStream::new(app.live.tx.subscribe());
    let rest = rx.filter_map(|m| async move { m.ok().map(|(ev, data)| Ok(Event::default().event(ev).data(data))) });
    Sse::new(futures_util::stream::once(async move { Ok(hello) }).chain(rest)).keep_alive(KeepAlive::default())
}

async fn live_jpeg(
    axum::Extension(app): axum::Extension<AppRef>,
    axum::extract::Path(cam): axum::extract::Path<String>,
) -> Response {
    let j = crate::rd(&app.live.cams).get(&cam).and_then(|c| c.jpeg.clone());
    match j {
        Some(j) => {
            ([(axum::http::header::CONTENT_TYPE, "image/jpeg"), (axum::http::header::CACHE_CONTROL, "no-store")], (*j).clone())
                .into_response()
        }
        None => (StatusCode::NOT_FOUND, "no frame yet").into_response(),
    }
}

async fn evidence_jpeg(
    axum::Extension(app): axum::Extension<AppRef>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    match app.evidence.snapshot_path(&id).and_then(|p| std::fs::read(p).ok()) {
        Some(b) => ([(axum::http::header::CONTENT_TYPE, "image/jpeg")], b).into_response(),
        None => (StatusCode::NOT_FOUND, "no such incident").into_response(),
    }
}

async fn signals(axum::Extension(app): axum::Extension<AppRef>, Json(s): Json<Signals>) -> Json<Value> {
    crate::lk(&app.engine).set_signals(s.names());
    app.live.set_signals(s.clone());
    Json(json!({"ok": true, "signals": s}))
}

async fn reference(
    axum::Extension(app): axum::Extension<AppRef>,
    axum::extract::Path(cam): axum::extract::Path<String>,
) -> Response {
    let ok = crate::lk(&app.engine).camera.reset_reference(&cam);
    if ok {
        app.evidence.camera_event(&cam, "reference-reset", json!({"t": now()}));
        axum::response::Redirect::to("/live").into_response()
    } else {
        err(StatusCode::NOT_FOUND, format!("camera {cam:?} has no guard reference (guard off, or no frames yet)"))
    }
}

async fn twin_get(axum::Extension(app): axum::Extension<AppRef>) -> Json<Value> {
    let s = crate::lk(&app.site);
    Json(
        json!({"twin": s.twin, "applied_at": s.twin_applied_at, "source": s.twin_path.as_ref().map(|p| p.display().to_string())}),
    )
}

async fn twin_post(
    axum::Extension(app): axum::Extension<AppRef>,
    body: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let r = match body {
        Ok(Json(v)) => apply_twin(&app, v, true),
        Err(e) => Err((StatusCode::BAD_REQUEST, format!("twin: {}", e.body_text()))),
    };
    twin_reply(r)
}

/// `POST /api/twin`'s answer: 200 `{ok: true, ...}`, or the error's status with `{ok: false, error}` (400
/// for a twin that does not parse or does not fit the site, 500 when it could not be saved).
fn twin_reply(r: Result<Value, (StatusCode, String)>) -> Response {
    match r {
        Ok(v) => Json(v).into_response(),
        Err((code, e)) => (code, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

/// Apply a Rig Twin: deck models and deck zones for every camera linked to a twin camera. Errors carry
/// their HTTP status: 400 for the twin itself (strict parse, missing or fisheye cameras, bad zones).
/// Write `text` to `p` through a temporary file renamed over it, so a crash never leaves half a file (the
/// saved twin is loaded at start, and a torn one would stop the server from starting).
pub(crate) fn write_atomic(p: &std::path::Path, text: &str) -> Result<(), String> {
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let tmp = p.with_extension("tmp");
    std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, p)).map_err(|e| format!("{}: {e}", p.display()))
}

pub(crate) fn apply_twin(app: &App, v: Value, save: bool) -> Result<Value, (StatusCode, String)> {
    let (links, nouns) = {
        let s = lk(&app.site);
        (s.cameras.iter().filter_map(|c| Some((c.name.clone(), c.twin_camera.clone()?))).collect::<Vec<_>>(), s.nouns.clone())
    };
    // Calibrated cameras live in the GA drawing's plan frame; the twin has its own. Zones drawn on the GA
    // win; otherwise the twin's are moved into the GA frame when the mast positions agree, and dropped
    // (with a warning) when they do not.
    let mut frames = std::collections::BTreeMap::new();
    if let Some(cal) = &app.calib {
        let al = cal.align_twin(&v, &links);
        if let Some(al) = &al {
            for n in &al.cameras {
                frames.insert(n.clone(), if al.ok { twin::ZoneFrame::Moved(al.xf) } else { twin::ZoneFrame::Off });
            }
            eprintln!("calibration: Rig Twin vs GA frame: {}", al.note);
            app.evidence.camera_event("site", "twin-calibration-alignment", serde_json::to_value(al).unwrap_or_default());
        }
        *lk(&cal.twin_align) = al.map(|a| serde_json::to_value(a).unwrap_or_default()).unwrap_or(Value::Null);
    }
    let mut a = twin::apply(&v, &links, &nouns, &frames).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    if let Some(cal) = &app.calib {
        for (name, site) in a.sites.iter_mut() {
            if let Some(c) = cal.runtime_camera(name) {
                site.camera = Some(c); // the calibrated camera replaces the twin's model
                site.lens = cal.runtime_lens(name);
                match cal.ga_zones(name, &nouns) {
                    Some(Ok(z)) => site.zones = z,
                    Some(Err(e)) => return Err((StatusCode::BAD_REQUEST, e)),
                    None => {}
                }
            }
        }
        a.zones = a.sites.iter().map(|(_, s)| s.zones.len()).sum();
    }
    // saved before anything changes: a twin that cannot be saved is not applied (the engine and the console
    // never disagree with the file the next start loads)
    if save {
        let path = lk(&app.site).twin_path.clone();
        if let Some(p) = path {
            write_atomic(&p, &serde_json::to_string_pretty(&v).unwrap_or_default())
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
        }
    }
    {
        let mut e = crate::lk(&app.engine);
        for (name, site) in &a.sites {
            e.camera.set_site(name, site.clone());
        }
    }
    for (name, cal) in &a.calibrations {
        app.evidence.camera_event(name, "calibration-set", cal.clone());
    }
    let mut s = lk(&app.site);
    for c in s.cameras.iter_mut() {
        if let Some((_, site)) = a.sites.iter().find(|(n, _)| n == &c.name) {
            c.calibrated = true;
            c.zones = site.zones.len();
        }
    }
    s.twin = Some(v);
    s.twin_applied_at = Some(format!("applied at unix time {:.0}", now()));
    Ok(
        json!({"ok": true, "cameras": a.cameras, "zones": a.zones, "rules_on": a.rules_on, "evidence_events": a.calibrations.len()}),
    )
}

type Page = fn(&App, &auth::Identity) -> String;

fn page(f: Page) -> axum::routing::MethodRouter {
    use axum::extract::Extension as X;
    get(move |X(a): X<AppRef>, X(w): X<auth::Identity>| async move { html(f(&a, &w)) })
}

async fn calib_file(
    axum::Extension(app): axum::Extension<AppRef>,
    axum::extract::Path(name): axum::extract::Path<String>,
) -> Response {
    let Some(p) = app.calib.as_ref().and_then(|c| c.file(&name)) else {
        return err(StatusCode::NOT_FOUND, "no such calibration file");
    };
    let ct = if name.ends_with(".svg") { "image/svg+xml" } else { "image/png" };
    match std::fs::read(&p) {
        Ok(b) => ([(axum::http::header::CONTENT_TYPE, ct), (axum::http::header::CACHE_CONTROL, "no-cache")], b).into_response(),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn calib_action(
    axum::Extension(app): axum::Extension<AppRef>,
    axum::Extension(who): axum::Extension<auth::Identity>,
    axum::extract::Path((cam, action)): axum::extract::Path<(String, String)>,
) -> Response {
    if app.calib.is_none() {
        return err(StatusCode::NOT_FOUND, "no [calibration] on this site");
    }
    // re-reads vg360-calib's files and decodes the reference image: off the async workers
    let r = tokio::task::spawn_blocking(move || {
        let r = match action.as_str() {
            "confirm" => cal_confirm(&app, &cam, &who.name),
            "propose" => cal_propose(&app, &cam, &who.name),
            "refit" => {
                return begin_refit(&app, &cam, &who.name).map(|_| ()).map_err(|e| (refit_error_status(&e), e));
            }
            _ => return Err((StatusCode::NOT_FOUND, "unknown action".to_string())),
        };
        r.map_err(|e| (StatusCode::CONFLICT, e))
    })
    .await;
    match r {
        Ok(Ok(())) => axum::response::Redirect::to("/calibration").into_response(),
        Ok(Err((code, e))) => err(code, e),
        Err(j) => err(StatusCode::INTERNAL_SERVER_ERROR, j.to_string()),
    }
}

/// The HTTP status of a refused re-fit: a run in progress is a conflict, an unknown or uncalibrated camera
/// is not found, anything else (no GA drawing) is a bad request.
fn refit_error_status(e: &str) -> StatusCode {
    if e.contains("already in progress") {
        StatusCode::CONFLICT
    } else if e.contains("no calibration is linked") || e.contains("not calibrated") {
        StatusCode::NOT_FOUND
    } else {
        StatusCode::BAD_REQUEST
    }
}

/// Propose a camera's calibration (re-read from vg360-calib's output). A calibration that changed on disk
/// (a re-run) replaces the camera's model in the engine and re-captures its guard reference.
fn cal_propose(app: &App, cam: &str, who: &str) -> Result<(), String> {
    let cal = app.calib.as_ref().ok_or("no [calibration] on this site")?;
    let (v, changed) = cal.propose(cam, who)?;
    app.evidence.camera_event(cam, "calibration-proposed", v);
    calibration_to_engine(app, cam, changed, "calibration re-proposed from a re-run of vg360-calib");
    Ok(())
}

/// Confirm a camera's pending calibration: the engine gets its calibrated model again and its guard
/// reference is re-captured at the confirmed pose (the old reference may show the camera before it moved).
fn cal_confirm(app: &App, cam: &str, who: &str) -> Result<(), String> {
    let cal = app.calib.as_ref().ok_or("no [calibration] on this site")?;
    let v = cal.confirm(cam, who)?;
    app.evidence.camera_event(cam, "calibration-confirmed", v);
    calibration_to_engine(app, cam, true, "calibration confirmed");
    Ok(())
}

/// Give the engine camera `cam` (the site camera linked to the calibration; same name in the engine) its
/// calibrated model again: through the applied Rig Twin when it has a `twin_camera` (the calibrated model
/// replaces the twin's), else as its own deck model. With `reset`, its guard reference is re-captured
/// from the next frames.
pub(crate) fn calibration_to_engine(app: &App, cam: &str, reset: bool, why: &str) {
    let Some(cal) = app.calib.as_ref() else { return };
    let (twin, linked) = {
        let s = lk(&app.site);
        (s.twin.clone(), s.cameras.iter().any(|c| c.name == cam && c.twin_camera.is_some()))
    };
    if linked {
        if let Some(v) = twin {
            if let Err((_, e)) = apply_twin(app, v, false) {
                eprintln!("{cam}: re-applying the Rig Twin after a calibration change: {e}");
            }
        }
    } else {
        // no calibration any more (dropped by a run): no calibrated model either; zones from the GA drawing
        let rc = cal.runtime_camera(cam);
        let lens = rc.as_ref().and_then(|_| cal.runtime_lens(cam));
        let nouns = lk(&app.site).nouns.clone();
        let zones = match cal.ga_zones(cam, &nouns) {
            Some(Ok(z)) => z,
            Some(Err(e)) => {
                eprintln!("calibration {cam}: {e}");
                vec![]
            }
            None => vec![],
        };
        lk(&app.engine).camera.set_site(cam, vg360_engine::CameraSite { zones, px_per_metre: None, camera: rc, lens });
    }
    if reset {
        let ok = lk(&app.engine).camera.reset_reference(cam);
        app.evidence.camera_event(cam, "reference-reset", json!({"t": now(), "reason": why, "guard": ok}));
    }
}

/// The end of a run's capture: calibrate the snapshots, or record that no camera delivered any.
pub(crate) fn run_taken(app: AppRef, taken: calib::Taken) {
    match taken {
        calib::Taken::Frames(frames) => calibration_worker(app, frames),
        calib::Taken::AllFailed(e) => {
            eprintln!("calibration run failed: {e}");
            let run = app.calib.as_ref().and_then(|c| calib::lk(&c.run).clone());
            app.evidence.camera_event(
                "site",
                "calibration-run-failed",
                json!({"id": run.as_ref().map(|r| &r.id), "kind": run.as_ref().map(|r| r.kind), "cameras": run.as_ref().map(|r| &r.cameras),
                       "trigger": run.as_ref().map(|r| &r.trigger), "error": e, "outcomes": run.as_ref().map(|r| &r.outcomes)}),
            );
            refresh_run_health(&app);
        }
    }
}

/// A calibration run's snapshots, calibrated in the background: the changed cameras (proposed by the
/// engineer who started the run) get their new model in the engine and a fresh guard reference.
fn calibration_worker(app: AppRef, frames: std::collections::BTreeMap<String, vg360_calib::calibrate::Frames>) {
    let Some(cal) = app.calib.as_ref() else { return };
    let r = cal.calibrate(frames);
    match &r {
        Ok((lines, changed)) => {
            for l in lines {
                eprintln!("calibration run: {l}");
            }
            let run = calib::lk(&cal.run).clone();
            let who = run.as_ref().map(|r| r.started_by.clone()).unwrap_or_default();
            if let Some(r) = &run {
                app.evidence.camera_event(
                    "site",
                    "calibration-run-finished",
                    json!({"id": r.id, "kind": r.kind, "cameras": r.cameras, "trigger": r.trigger, "manifest_sha256": r.manifest_sha256, "outcomes": r.outcomes}),
                );
                if let Some(by) = &r.promoted_by {
                    app.evidence.camera_event("site", "calibration-run-promoted", json!({"id": r.id, "by": by, "kept": r.kept}));
                }
            }
            announce_changed(&app, cal, changed, &who, "calibration run");
        }
        Err(e) => {
            eprintln!("calibration run failed: {e}");
            let run = calib::lk(&cal.run).clone();
            let id = run.as_ref().map(|r| r.id.clone());
            if let Some(r) = run.as_ref().filter(|r| r.manifest_sha256.is_some()) {
                app.evidence.camera_event(
                    "site",
                    "calibration-run-finished",
                    json!({"id": r.id, "kind": r.kind, "cameras": r.cameras, "trigger": r.trigger, "manifest_sha256": r.manifest_sha256, "outcomes": r.outcomes}),
                );
            }
            app.evidence.camera_event("site", "calibration-run-failed", json!({"id": id, "kind": run.as_ref().map(|r| r.kind), "cameras": run.as_ref().map(|r| &r.cameras), "trigger": run.as_ref().map(|r| &r.trigger), "error": e}));
        }
    }
    cal.finish_run(&r);
    refresh_run_health(&app);
}

/// The cameras whose calibration changed (a run's results adopted as PROPOSED by `who`): evidence, and the
/// engine gets the new model with a fresh guard reference.
fn announce_changed(app: &App, cal: &calib::Calibrations, changed: &[String], who: &str, source: &str) {
    for name in changed {
        let state = cal.cams().get(name).map(|c| (c.id.clone(), c.p.clone()));
        app.evidence.camera_event(
            name,
            "calibration-proposed",
            json!({"camera": name, "proposed_by": who, "source": source, "calibration": state.as_ref().map(|s| &s.0),
                   "persisted": state.as_ref().map(|s| &s.1), "dropped": state.is_none()}),
        );
        calibration_to_engine(app, name, true, source);
    }
}

/// Start a calibration run (Calibrate now, or the schedule): evidence, the capture thread of the run, health.
/// Returns the run's id.
pub(crate) fn begin_run(app: &AppRef, who: &str, kind: calib::RunKind) -> Result<String, String> {
    let cal = app.calib.as_ref().ok_or("no [calibration] on this site")?;
    let v = cal.start_run(who, kind)?;
    Ok(run_started(app, v))
}

/// A run was created: evidence, the capture thread of the run (site run mode only), health. Returns its id.
fn run_started(app: &App, v: Value) -> String {
    let id = v["id"].as_str().unwrap_or_default().to_string();
    app.evidence.camera_event("site", "calibration-run-started", v);
    // full-resolution stills from the cameras, on their own thread
    #[cfg(feature = "cameras")]
    if let Some(me) = app.me.upgrade() {
        site::start_capture(&me);
    }
    refresh_run_health(app);
    id
}

/// An engineer's re-fit of one camera against the permanent tags; returns the run's id.
fn begin_refit(app: &App, cam: &str, who: &str) -> Result<String, String> {
    let cal = app.calib.as_ref().ok_or("no [calibration] on this site")?;
    let v = cal.start_refit(cam, who, true, "engineer")?;
    Ok(run_started(app, v))
}

/// A trigger (tamper alarm, guard compensating too long, drift check) asks for a re-fit of `camera`:
/// started when the cooldown and the other rules allow ([`calib::Calibrations::trigger_refit`]), with
/// evidence only when a re-fit starts or the refusal is a new one.
fn refit_trigger(app: &App, camera: &str, trigger: &str, detail: Value) {
    let Some(cal) = app.calib.as_ref() else { return };
    match cal.trigger_refit(camera, trigger, now()) {
        calib::Trigger::Skipped => {}
        calib::Trigger::Started(v) => {
            let run = v["id"].clone();
            app.evidence.camera_event(
                camera,
                "calibration-refit-triggered",
                json!({"camera": camera, "trigger": trigger, "detail": detail, "started": true, "run": run}),
            );
            eprintln!("calibration {camera}: re-fit started ({trigger})");
            run_started(app, v);
        }
        calib::Trigger::Refused(e) => {
            app.evidence.camera_event(
                camera,
                "calibration-refit-triggered",
                json!({"camera": camera, "trigger": trigger, "detail": detail, "started": false, "error": e}),
            );
            eprintln!("calibration {camera}: re-fit not started ({trigger}): {e}");
        }
    }
}

/// The re-fit triggers of one frame of a calibrated camera: a tamper alarm of a shift, the guard
/// compensating for too long, and the periodic drift check of the permanent tags (off the frame loop).
fn refit_triggers(
    app: &App,
    cal: &calib::Calibrations,
    camera: &str,
    rgb: &Rgb,
    tamper: Option<(bool, Option<String>)>,
    guard: &Value,
) {
    if !cal.runs.auto_refit {
        return;
    }
    if let Some((true, Some(class))) = tamper.filter(|(_, c)| matches!(c.as_deref(), Some("SHIFTED" | "SHIFTED_MINOR"))) {
        refit_trigger(app, camera, &format!("tamper: {class}"), json!({"alarm_class": class}));
    }
    let t = now();
    if let Some(mode) = guard["mode"].as_str() {
        if let Some(secs) = cal.note_guard(camera, mode == health::MODE_COMPENSATED, t) {
            if secs > cal.runs.refit_after_compensated_s {
                refit_trigger(
                    app,
                    camera,
                    &format!("guard: compensated for {secs:.0} s"),
                    json!({"compensated_s": secs, "status": guard["status"]}),
                );
            }
        }
    }
    if cal.claim_drift_check(camera, t) {
        if let Some(me) = app.me.upgrade() {
            let (camera, rgb) = (camera.to_string(), rgb.clone());
            std::thread::spawn(move || drift_check(&me, &camera, &rgb));
        }
    }
}

/// One drift check of the permanent tags in `rgb`: evidence, and a re-fit trigger when they moved.
fn drift_check(app: &App, camera: &str, rgb: &Rgb) {
    let Some(cal) = app.calib.as_ref() else { return };
    let r = catch_panic(|| cal.drift_check(camera, rgb));
    let drift = match r {
        Ok(Ok(d)) => d.filter(|d| d.n_tags >= 2),
        Ok(Err(e)) | Err(e) => {
            eprintln!("calibration {camera}: drift check: {e}");
            app.evidence.camera_event(
                camera,
                "calibration-drift-check",
                json!({"camera": camera, "inconclusive": true, "error": e}),
            );
            return;
        }
    };
    let Some(d) = drift else {
        app.evidence.camera_event(
            camera,
            "calibration-drift-check",
            json!({"camera": camera, "n_tags": null, "median_px": null, "max_px": null, "inconclusive": true}),
        );
        return;
    };
    app.evidence.camera_event(
        camera,
        "calibration-drift-check",
        json!({"camera": camera, "n_tags": d.n_tags, "median_px": d.median_px, "max_px": d.max_px, "inconclusive": false}),
    );
    if d.median_px > cal.runs.drift_px {
        refit_trigger(
            app,
            camera,
            &format!("drift: median {:.1} px", d.median_px),
            json!({"n_tags": d.n_tags, "median_px": d.median_px, "max_px": d.max_px}),
        );
    }
}

/// Promote a staged run's results (blocking): evidence, and the changed cameras to the engine.
fn promote_run(app: &App, id: &str, who: &str) -> Result<(), String> {
    let cal = app.calib.as_ref().ok_or("no [calibration] on this site")?;
    let changed = cal.promote(id, who)?;
    let kept = cal.run(id).map(|(r, _)| r.kept).unwrap_or_default();
    app.evidence.camera_event("site", "calibration-run-promoted", json!({"id": id, "by": who, "kept": kept, "changed": changed}));
    announce_changed(app, cal, &changed, who, "calibration run");
    refresh_run_health(app);
    Ok(())
}

/// Re-evaluate every linked camera's health after a run changed state, so the console shows the outcome
/// without waiting for the next frame (a camera that is down may not send one).
fn refresh_run_health(app: &App) {
    let Some(cal) = app.calib.as_ref() else { return };
    for name in cal.linked_names() {
        update_health(app, &name, None);
    }
}

/// `POST /api/calibration/run/start|cancel` (engineers): Calibrate now.
async fn calib_run(
    axum::Extension(app): axum::Extension<AppRef>,
    axum::Extension(who): axum::Extension<auth::Identity>,
    axum::extract::Path(action): axum::extract::Path<String>,
) -> Response {
    let Some(cal) = app.calib.as_ref() else {
        return err(StatusCode::NOT_FOUND, "no [calibration] on this site");
    };
    let r = match action.as_str() {
        "start" => begin_run(&app, &who.name, calib::RunKind::Manual).map(|_| ()),
        "cancel" => {
            cal.cancel_run();
            app.evidence.camera_event("site", "calibration-run-cancelled", json!({"by": who.name}));
            refresh_run_health(&app);
            Ok(())
        }
        _ => return err(StatusCode::NOT_FOUND, "unknown action"),
    };
    match r {
        Ok(()) => axum::response::Redirect::to("/calibration").into_response(),
        Err(e) => err(StatusCode::CONFLICT, e),
    }
}

/// `GET /api/calibration/runs`: every staged run, newest first.
async fn runs_list(axum::Extension(app): axum::Extension<AppRef>) -> Response {
    match app.calib.as_ref() {
        Some(c) => Json(json!({"runs": c.runs()})).into_response(),
        None => err(StatusCode::NOT_FOUND, "no [calibration] on this site"),
    }
}

/// `GET /api/calibration/runs/{id}`: one run with its manifest.
async fn run_get(
    axum::Extension(app): axum::Extension<AppRef>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    match app.calib.as_ref().and_then(|c| c.run(&id)) {
        Some((run, manifest)) => Json(json!({"run": run, "manifest": manifest})).into_response(),
        None => err(StatusCode::NOT_FOUND, "no such run"),
    }
}

/// `GET /api/calibration/runs/{id}/files/{name}`: a file of the run (png, json, svg).
async fn run_file(
    axum::Extension(app): axum::Extension<AppRef>,
    axum::extract::Path((id, name)): axum::extract::Path<(String, String)>,
) -> Response {
    let ct = match name.rsplit('.').next() {
        Some("png") => "image/png",
        Some("json") => "application/json",
        Some("svg") => "image/svg+xml",
        _ => return err(StatusCode::NOT_FOUND, "no such file"),
    };
    let Some(p) = app.calib.as_ref().and_then(|c| c.run_file(&id, &name)) else {
        return err(StatusCode::NOT_FOUND, "no such file");
    };
    match std::fs::read(&p) {
        Ok(b) => ([(axum::http::header::CONTENT_TYPE, ct), (axum::http::header::CACHE_CONTROL, "no-cache")], b).into_response(),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// `POST /api/calibration/runs/{id}/propose` (engineers): make a run's results the current, PROPOSED ones.
async fn run_propose(
    axum::Extension(app): axum::Extension<AppRef>,
    axum::Extension(who): axum::Extension<auth::Identity>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    if app.calib.is_none() {
        return err(StatusCode::NOT_FOUND, "no [calibration] on this site");
    }
    match tokio::task::spawn_blocking(move || promote_run(&app, &id, &who.name)).await {
        Ok(Ok(())) => axum::response::Redirect::to("/calibration").into_response(),
        Ok(Err(e)) => err(StatusCode::CONFLICT, e),
        Err(j) => err(StatusCode::INTERNAL_SERVER_ERROR, j.to_string()),
    }
}

async fn calib_get(axum::Extension(app): axum::Extension<AppRef>) -> Response {
    match app.calib.as_ref() {
        Some(c) => Json(c.summary()).into_response(),
        None => err(StatusCode::NOT_FOUND, "no [calibration] on this site"),
    }
}

fn router(app: AppRef) -> Router {
    use axum::extract::Extension as X;
    Router::new()
        .route("/login", get(access::login_get).post(access::login_post))
        .route("/logout", post(access::logout))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/cameras", get(cameras))
        .route("/", page(console::overview))
        .route("/live", page(console::live))
        .route("/rules", page(console::rules))
        .route("/twin", page(console::twin))
        .route("/settings", page(console::settings))
        .route("/calibration", page(console::calibration))
        .route("/api/calibration", get(calib_get))
        .route("/api/calibration/files/{name}", get(calib_file))
        .route("/api/calibration/run/{action}", post(calib_run))
        .route("/api/calibration/runs", get(runs_list))
        .route("/api/calibration/runs/{id}", get(run_get))
        .route("/api/calibration/runs/{id}/files/{*name}", get(run_file))
        .route("/api/calibration/runs/{id}/propose", post(run_propose))
        .route("/api/calibration/{cam}/{action}", post(calib_action))
        .route("/app.css", get(|| async { asset("text/css", include_str!("../static/app.css")) }))
        .route("/live.js", get(|| async { asset("text/javascript", include_str!("../static/live.js")) }))
        .route("/health.js", get(|| async { asset("text/javascript", include_str!("../static/health.js")) }))
        .route("/twin/index.html", get(|| async { asset("text/html; charset=utf-8", include_str!("../static/twin/index.html")) }))
        .route("/api/live", get(|X(a): X<AppRef>| async move { Json(a.live.snapshot()) }))
        .route("/api/live/events", get(live_events))
        .route("/api/health", get(|X(a): X<AppRef>| async move { Json(json!({"cameras": &*lk(&a.health)})) }))
        .route("/api/live/{cam}/frame.jpg", get(live_jpeg))
        .route("/api/evidence/{id}/snapshot.jpg", get(evidence_jpeg))
        .route("/api/signals", post(signals))
        .route("/api/cameras/{cam}/reference", post(reference))
        .route("/api/twin", get(twin_get).post(twin_post))
        .layer(axum::extract::DefaultBodyLimit::max(32 << 20))
        .layer(axum::middleware::from_fn(access::layer))
        .layer(axum::Extension(app))
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn load(args: &[String]) -> Result<Engine, String> {
    let dir = arg(args, "--bundle").ok_or("--bundle DIR is required")?;
    let threads = arg(args, "--threads").map(|t| t.parse::<usize>().map_err(|e| format!("--threads: {e}"))).transpose()?;
    let rules = arg(args, "--rules-config").map(std::path::PathBuf::from);
    load_bundle(std::path::Path::new(&dir), threads, rules.as_deref())
}

fn load_bundle(dir: &std::path::Path, threads: Option<usize>, rules: Option<&std::path::Path>) -> Result<Engine, String> {
    let (frame, camera) = vg360_engine::load_with(dir, threads, rules)?;
    let b = &frame.sh.bundle;
    let model_id = format!(
        "vg360-merged-det_{}-ppe_{}-fire_{}",
        b.det.precision,
        b.ppe.model.trim_end_matches(".xml").rsplit('_').next().unwrap_or("?"),
        b.fire.model.trim_end_matches(".xml").rsplit('_').next().unwrap_or("?")
    );
    let config = b.config_json()?;
    Ok(Engine { frame, camera, runtimes: HashMap::new(), config, model_id })
}

/// The approval + MCC gate over the rules the engine runs. Validation defaults to the bundle's
/// `validation.json` (the notebook's held-out MCC per rule); without one nothing is validated.
fn make_gate(e: &Engine, validation: Option<std::path::PathBuf>, mode: &str, shadow: &[String]) -> Result<gate::Gate, String> {
    let mode = gate::GateMode::parse(mode)?;
    let path = validation.or_else(|| Some(e.frame.sh.bundle.path("validation.json")).filter(|p| p.exists()));
    let text = path.as_ref().map(|p| std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))).transpose()?;
    let known = e.rule_ids();
    if let Some(bad) = shadow.iter().find(|r| !known.contains(r)) {
        return Err(format!("[alerts] shadow: no rule {bad:?} (rules: {})", known.join(", ")));
    }
    gate::Gate::new(&e.config, text.as_deref(), mode, shadow)
}

struct AccessCfg {
    users: Option<std::path::PathBuf>,
    auth_off: bool,
    cert: Option<std::path::PathBuf>,
    key: Option<std::path::PathBuf>,
    self_signed: bool,
    names: Vec<String>,
    state: std::path::PathBuf,
}

fn make_security(c: AccessCfg) -> Result<access::Security, String> {
    let users = match (&c.users, c.auth_off) {
        (_, true) => None,
        (Some(p), false) => {
            let u = auth::UsersFile::load(p)?;
            if u.users.is_empty() && u.api_keys.is_empty() {
                return Err(format!("{}: no users yet (vg360-server user add --users {} --name ... --role admin)", p.display(), p.display()));
            }
            Some(u)
        }
        (None, false) => {
            return Err("the console needs logins: give a users file ([http] users / --users; make one with `vg360-server user add`), or turn authentication off for lab use ([http] auth = \"off\" / --no-auth)".into())
        }
    };
    let tls = match (c.cert, c.key, c.self_signed) {
        (Some(cert), Some(key), _) => Some((cert, key)),
        (None, None, true) => Some(auth::self_signed(&c.state.join("tls"), &c.names)?),
        (None, None, false) => None,
        _ => return Err("TLS needs both a certificate and a key (tls_cert + tls_key), or tls_self_signed".into()),
    };
    Ok(access::Security { auth: auth::Auth::new(users, tls.is_some()), tls })
}

fn read_password() -> Result<String, String> {
    if let Ok(p) = std::env::var("VG360_PASSWORD") {
        return Ok(p);
    }
    eprint!("password (at least 12 characters; or set VG360_PASSWORD): ");
    let mut l = String::new();
    std::io::stdin().read_line(&mut l).map_err(|e| e.to_string())?;
    Ok(l.trim_end_matches(['\r', '\n']).to_string())
}

/// `vg360-server user add|key|list|remove --users FILE ...`
fn user_cmd(args: &[String]) -> Result<(), String> {
    let path = std::path::PathBuf::from(arg(args, "--users").ok_or("--users FILE is required")?);
    let mut f = if path.exists() { auth::UsersFile::load(&path)? } else { auth::UsersFile::default() };
    let name = || arg(args, "--name").ok_or("--name is required");
    let roles: Vec<auth::Role> =
        args.windows(2).filter(|w| w[0] == "--role").map(|w| auth::Role::parse(&w[1])).collect::<Result<_, _>>()?;
    match args.get(2).map(String::as_str) {
        Some("add") => {
            let n = name()?;
            if roles.is_empty() {
                return Err("give at least one --role (viewer, operator, engineer, admin)".into());
            }
            if roles.contains(&auth::Role::Api) {
                return Err("`api` is for keys: vg360-server user key --name ...".into());
            }
            f.set_user(&n, roles, &read_password()?)?;
            f.save(&path)?;
            eprintln!("user {n} saved in {}", path.display());
        }
        Some("key") => {
            let n = name()?;
            let role = roles.first().copied().unwrap_or(auth::Role::Api);
            let k = f.add_key(&n, role);
            f.save(&path)?;
            eprintln!("API key {n} ({role:?}) saved as its SHA-256 in {}; it is shown only now:", path.display());
            println!("{k}");
        }
        Some("remove") => {
            let n = name()?;
            f.users.retain(|u| u.name != n);
            f.api_keys.retain(|k| k.name != n);
            f.save(&path)?;
        }
        Some("list") => {
            for u in &f.users {
                println!("user {}  {:?}", u.name, u.roles);
            }
            for k in &f.api_keys {
                println!("key  {}  {:?}", k.name, k.role);
            }
        }
        _ => return Err("vg360-server user add|key|list|remove --users FILE [--name NAME] [--role ROLE ...]".into()),
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: vg360-server serve --bundle DIR (--users FILE | --no-auth) [--addr 0.0.0.0:8000] [--threads N] [--state DIR]\n                    [--tls-cert PEM --tls-key PEM | --tls-self-signed] [--gate approval+mcc|mcc|off] [--validation FILE] [--rules-config FILE]\n       vg360-server user add|key|list|remove --users FILE [--name NAME] [--role ROLE ...]\n       vg360-server frame --bundle DIR IMAGE [--camera ID] [--t SECONDS]\n       vg360-server run --config site.toml   (built with the `cameras` feature)\n       vg360-server tune-scored --bundle DIR --labels FILE [--rule ID] [--question ID] [--holdout 0.3] [--seed 1] [--write] [--validation FILE]\n       vg360-server calibrate --ga ga_deck.json --frames DIR --out OUT [--lens lens.json] [--no-lens-estimate]   (rig camera calibration, as vg360-calib)\n       vg360-server ga-vectorise --drawing GA.png --mounts MOUNTS.json --out ga_deck.json [--check CHECK.png]   (GA sheet -> vg360.ga-deck/v1)";
    let run = || -> Result<(), String> {
        match args.get(1).map(String::as_str) {
            Some("serve") => {
                let e = load(&args)?;
                let state = std::path::PathBuf::from(arg(&args, "--state").unwrap_or_else(|| "state".into()));
                let ev = Evidence::new(state.join("evidence"), vg360_evidence::Vesdb::from_env());
                let site = SiteInfo {
                    name: "VG360".into(),
                    cameras: vec![],
                    twin: None,
                    twin_applied_at: None,
                    twin_path: None,
                    nouns: twin::default_nouns(),
                    guard: false,
                    guard_text: "off: frames are pushed over the API (run --config site.toml for cameras with the guard)".into(),
                };
                let g = make_gate(
                    &e,
                    arg(&args, "--validation").map(Into::into),
                    &arg(&args, "--gate").unwrap_or_else(|| "approval+mcc".into()),
                    &[],
                )?;
                let sec = make_security(AccessCfg {
                    users: arg(&args, "--users").map(Into::into),
                    auth_off: args.iter().any(|a| a == "--no-auth"),
                    cert: arg(&args, "--tls-cert").map(Into::into),
                    key: arg(&args, "--tls-key").map(Into::into),
                    self_signed: args.iter().any(|a| a == "--tls-self-signed"),
                    names: vec![],
                    state: state.clone(),
                })?;
                let tls = sec.tls.clone();
                let app = App::new(e, ev, site, g, sec, None);
                let addr = arg(&args, "--addr").unwrap_or_else(|| "0.0.0.0:8000".into());
                access::serve(router(app), &addr, tls)
            }
            #[cfg(feature = "cameras")]
            Some("run") => {
                let path = arg(&args, "--config").ok_or("run needs --config site.toml")?;
                let (cfg, cams, sites) = site::load(std::path::Path::new(&path))?;
                let mut e = load_bundle(&cfg.bundle, cfg.threads, cfg.rules.config.as_deref())?;
                let g = make_gate(&e, cfg.rules.validation.clone(), &cfg.rules.gate, &cfg.alerts.shadow)?;
                let auth_off = match cfg.http.auth.as_str() {
                    "on" => false,
                    "off" => true,
                    o => return Err(format!("[http] auth = {o:?}: use \"on\" or \"off\"")),
                };
                let sec = make_security(AccessCfg {
                    users: cfg.http.users.clone(),
                    auth_off,
                    cert: cfg.http.tls_cert.clone(),
                    key: cfg.http.tls_key.clone(),
                    self_signed: cfg.http.tls_self_signed,
                    names: cfg.http.tls_names.clone(),
                    state: cfg.state_dir.clone().unwrap(),
                })?;
                let tls = sec.tls.clone();
                let gcfg = site::guard_cfg(&cfg);
                let guard_text = match &gcfg {
                    Some(g) => format!("on: measured every {} frames against a reference of {} frames (kept in {}); compensates up to {:.0}% shift, {:.1} deg, {:.0}% zoom with at least {} matched points; larger moves, blocked or lost views pause analytics",
                        g.every, g.ref_frames, cfg.state_dir.as_ref().unwrap().join("reference").display(), g.limits.max_shift * 100.0, g.limits.max_rot_deg, g.limits.max_scale * 100.0, g.limits.min_inliers),
                    None => "off ([guard] enabled = false)".into(),
                };
                if let Some(g) = gcfg.clone() {
                    e.camera.enable_guard(g);
                }
                let mut infos = vec![];
                for (c, (name, s)) in cfg.cameras.iter().zip(sites) {
                    infos.push(CamInfo {
                        name: name.clone(),
                        source: {
                            let u = c.url.as_deref().or(c.onvif.as_deref()).unwrap_or("");
                            let h = tamserve_boxes::config::host(u);
                            if h.is_empty() {
                                // a recording: its file name (no host, nothing secret)
                                format!(
                                    "file {}",
                                    std::path::Path::new(u).file_name().map(|f| f.to_string_lossy()).unwrap_or_default()
                                )
                            } else {
                                h
                            }
                        },
                        twin_camera: c.twin_camera.clone(),
                        calibrated: false,
                        zones: s.zones.len(),
                        px_per_metre: c.px_per_metre,
                    });
                    e.camera.set_site(&name, s);
                }
                let state = cfg.state_dir.clone().unwrap();
                let ev = Evidence::new(state.join("evidence"), site::vesdb(&cfg)?);
                let mut nouns = twin::default_nouns();
                nouns.extend(cfg.twin_zone_nouns.clone());
                let info = SiteInfo {
                    name: cfg.name.clone(),
                    cameras: infos,
                    twin: None,
                    twin_applied_at: None,
                    twin_path: Some(state.join("twin.json")),
                    nouns: nouns.clone(),
                    guard: gcfg.is_some(),
                    guard_text,
                };
                let calib = match &cfg.calibration {
                    Some(c) => {
                        let links: Vec<(String, String)> =
                            cfg.cameras.iter().filter_map(|k| Some((k.name.clone(), k.calibration.clone()?))).collect();
                        let cal = calib::Calibrations::load(
                            &c.dir,
                            c.tamper_model.as_deref(),
                            &links,
                            &state,
                            c.every_s,
                            c.tol_m,
                            calib::RunSettings {
                                ga: c.ga.clone(),
                                ga_mounts: c.ga_mounts.clone(),
                                snapshots: c.snapshots,
                                snapshot_every_s: c.snapshot_every_s,
                                twin_tol_m: c.twin_tol_m,
                                auto_every_h: c.auto_every_h,
                                auto_quiet_s: c.auto_quiet_s,
                                auto_refit: c.auto_refit,
                                refit_cooldown_s: c.refit_cooldown_s,
                                refit_after_compensated_s: c.refit_after_compensated_s,
                                drift_check_every_h: c.drift_check_every_h,
                                drift_px: c.drift_px,
                            },
                        )?;
                        for (name, _) in &links {
                            if let (Some(rc), Some(k)) = (cal.runtime_camera(name), cfg.cameras.iter().find(|k| &k.name == name))
                            {
                                if k.twin_camera.is_none() {
                                    // zones drawn on the GA drawing: in the calibration's frame
                                    let zones = match cal.ga_zones(name, &nouns) {
                                        Some(z) => z?,
                                        None => vec![],
                                    };
                                    e.camera.set_site(
                                        name,
                                        vg360_engine::CameraSite {
                                            zones,
                                            px_per_metre: None,
                                            camera: Some(rc),
                                            lens: cal.runtime_lens(name),
                                        },
                                    );
                                }
                            }
                        }
                        Some(cal)
                    }
                    None => None,
                };
                let capture_ctx = site::CaptureCtx { cams: site::cam_infos(&cfg, &cams), decode: cfg.decode.clone() };
                let app = App::new(e, ev, info, g, sec, calib);
                let _ = app.capture_ctx.set(capture_ctx);
                // the twin applied in the console last time, else the one named in site.toml
                let saved = state.join("twin.json");
                let twin_file = if saved.exists() { Some(saved) } else { cfg.twin.clone() };
                if let Some(p) = twin_file {
                    let v: Value =
                        serde_json::from_str(&std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?)
                            .map_err(|e| format!("{}: {e}", p.display()))?;
                    let r = apply_twin(&app, v, false).map_err(|(_, e)| format!("{}: {e}", p.display()))?;
                    eprintln!("Rig Twin {}: {r}", p.display());
                }
                let _cams = site::run(&cfg, cams, app.clone())?;
                // a run that was capturing when the server stopped carries on with the cameras that lack snapshots
                site::start_capture(&app);
                site::start_scheduler(&app);
                access::serve(router(app), &cfg.http.addr, tls)
            }
            Some("user") => user_cmd(&args),
            Some("tune-scored") => tune::tune_cmd(&args),
            Some("calibrate") => vg360_calib::site::cli(&args[2..]),
            Some("ga-vectorise") => vg360_calib::vectorise::cli(&args[2..]),
            Some("frame") => {
                let mut eng = load(&args)?;
                let path = args
                    .iter()
                    .skip(2)
                    .find(|a| {
                        !a.starts_with("--")
                            && Some(*a) != arg(&args, "--bundle").as_ref()
                            && Some(*a) != arg(&args, "--camera").as_ref()
                            && Some(*a) != arg(&args, "--t").as_ref()
                            && Some(*a) != arg(&args, "--threads").as_ref()
                            && Some(*a) != arg(&args, "--rules-config").as_ref()
                    })
                    .ok_or(usage)?;
                let img = image::open(path).map_err(|e| format!("{path}: {e}"))?.to_rgb8();
                let rgb = Rgb { w: img.width() as usize, h: img.height() as usize, data: img.into_raw() };
                let t = arg(&args, "--t").map(|s| s.parse::<f64>().unwrap_or(0.0)).unwrap_or(0.0);
                let (v, _) = eng.analyse(&rgb, &arg(&args, "--camera").unwrap_or_else(|| "CAM-SYN".into()), t)?;
                println!("{}", serde_json::to_string_pretty(&v).unwrap());
                Ok(())
            }
            _ => Err(usage.into()),
        }
    };
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use health::{Health, Reason, Status};

    fn st(health: Health, reason: Option<Reason>, detail: &str) -> Status {
        Status { health, reason, detail: detail.into(), next_step: "n".into() }
    }

    /// The calibration routes' static and parameter segments (`runs`, `run`) must win over
    /// `/api/calibration/{cam}/{action}`; same route strings as `router`, dummy handlers.
    #[tokio::test]
    async fn calibration_run_routes_win_over_camera_routes() {
        let r = Router::new()
            .route("/api/calibration/files/{name}", get(|| async { "file" }))
            .route("/api/calibration/run/{action}", post(|| async { "run-action" }))
            .route("/api/calibration/runs", get(|| async { "runs" }))
            .route("/api/calibration/runs/{id}", get(|| async { "run" }))
            .route("/api/calibration/runs/{id}/files/{*name}", get(|| async { "run-file" }))
            .route("/api/calibration/runs/{id}/propose", post(|| async { "run-propose" }))
            .route("/api/calibration/{cam}/{action}", post(|| async { "cam-action" }));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = l.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(l, r).await.unwrap() });
        let got = tokio::task::spawn_blocking(move || {
            let u = |p: &str| format!("http://127.0.0.1:{port}{p}");
            let agent: ureq::Agent = ureq::Agent::config_builder().http_status_as_error(false).build().into();
            let g = |p: &str| agent.get(u(p)).call().unwrap().into_body().read_to_string().unwrap();
            let po = |p: &str| agent.post(u(p)).send_empty().unwrap().into_body().read_to_string().unwrap();
            [
                g("/api/calibration/runs"),
                g("/api/calibration/runs/X"),
                g("/api/calibration/runs/X/files/overlay_A.png"),
                g("/api/calibration/runs/X/files/snapshots/CAM/frame_01.png"),
                po("/api/calibration/runs/X/propose"),
                po("/api/calibration/run/start"),
                po("/api/calibration/CAM-1/confirm"),
                po("/api/calibration/CAM/refit"),
            ]
        })
        .await
        .unwrap();
        assert_eq!(got, ["runs", "run", "run-file", "run-file", "run-propose", "run-action", "cam-action", "cam-action"]);
    }

    #[test]
    fn refit_errors_have_the_right_status() {
        assert_eq!(refit_error_status("a calibration run is already in progress"), StatusCode::CONFLICT);
        assert_eq!(refit_error_status("S9: not calibrated: run Calibrate now first"), StatusCode::NOT_FOUND);
        assert_eq!(refit_error_status("S9: no calibration is linked to this camera"), StatusCode::NOT_FOUND);
        assert_eq!(refit_error_status("no GA drawing ([calibration] ga): calibrate offline"), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn health_events_fire_on_state_changes_only() {
        let ok = st(Health::Ok, None, "");
        fn names(v: Vec<(&'static str, Value)>) -> Vec<&'static str> {
            v.into_iter().map(|e| e.0).collect()
        }
        let e = health_events("C", None, &ok);
        assert_eq!(names(e.clone()), ["calibration-health-changed"]);
        assert_eq!((e[0].1["from"].clone(), e[0].1["to"].clone()), (Value::Null, json!("OK")));
        assert!(health_events("C", Some(&ok), &ok).is_empty());
        let down = st(Health::NeedsAssistance, Some(Reason::StreamDown), "a");
        let e = health_events("C", Some(&ok), &down);
        assert_eq!(names(e.clone()), ["calibration-health-changed", "manual-assistance-required"]);
        assert_eq!((e[0].1["from"].clone(), e[0].1["reason"].clone()), (json!("OK"), json!("STREAM_DOWN")));
        assert!(health_events("C", Some(&down), &st(Health::NeedsAssistance, Some(Reason::StreamDown), "b")).is_empty());
        let blocked = st(Health::NeedsAssistance, Some(Reason::Blocked), "x");
        let lost = st(Health::NeedsAssistance, Some(Reason::ViewLost), "y");
        let e = health_events("C", Some(&blocked), &lost);
        assert_eq!(names(e.clone()), ["calibration-health-changed", "manual-assistance-required"]);
        assert_eq!(e[0].1["from_reason"], "BLOCKED");
        // a staged re-fit asks for an engineer once
        let ready = st(Health::NeedsAssistance, Some(Reason::RefitReady), "re-fit run R ready");
        let e = health_events("C", Some(&ok), &ready);
        assert_eq!(names(e.clone()), ["calibration-health-changed", "manual-assistance-required"]);
        assert_eq!(e[1].1["reason"], "REFIT_READY");
        assert!(health_events("C", Some(&ready), &ready).is_empty());
    }

    /// A panic while a lock is held (an engine bug on some frame) must not take every later request down.
    #[test]
    fn locks_survive_a_panic_and_panics_become_errors() {
        let m = Mutex::new(1);
        let l = std::sync::RwLock::new(1);
        let e = catch_panic(|| {
            let _g = m.lock().unwrap();
            let _w = l.write().unwrap();
            panic!("model blew up on frame 7");
        })
        .unwrap_err();
        assert_eq!(e, "model blew up on frame 7");
        assert!(m.is_poisoned() && l.is_poisoned());
        *lk(&m) += 1;
        *wr(&l) += 1;
        assert_eq!((*lk(&m), *rd(&l)), (2, 2), "poisoned locks still usable");
        let e = catch_panic(|| panic!("{} tracks", 3)).unwrap_err();
        assert_eq!(e, "3 tracks", "formatted panic messages too");
        assert_eq!(catch_panic(|| 5), Ok(5));
    }

    /// Pictures larger than the API allows are refused from their header, before decoding.
    #[test]
    fn oversized_api_pictures_are_refused() {
        let png = |w: u32, h: u32| {
            let mut b = Vec::new();
            image::RgbImage::new(w, h).write_to(&mut std::io::Cursor::new(&mut b), image::ImageFormat::Png).unwrap();
            format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(&b))
        };
        let ok = decode_image(&png(1920, 1080)).unwrap();
        assert_eq!((ok.w, ok.h, ok.data.len()), (1920, 1080, 1920 * 1080 * 3));
        let e = decode_image(&png(1921, 100)).err().unwrap();
        assert!(e.contains("1921x100") && e.contains("at most 1920"), "{e}");
        assert!(decode_image(&png(100, 2000)).is_err());
    }

    /// The saved twin is replaced whole, never left torn, and no temporary file stays behind.
    #[test]
    fn twin_files_are_written_atomically() {
        let dir = std::env::temp_dir().join(format!("vg360-atomic-{}", std::process::id()));
        let p = dir.join("sub").join("twin.json");
        write_atomic(&p, "{\"v\": 1}").unwrap();
        write_atomic(&p, "{\"v\": 2}").unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "{\"v\": 2}");
        assert!(!p.with_extension("tmp").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `POST /api/twin` with a twin the strict parser refuses: 400 `{ok: false, error}`, not 200 or 500.
    #[tokio::test]
    async fn a_bad_twin_is_a_400_with_the_reason() {
        let mut t: Value = serde_json::from_str(
            &std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden/rig_twin.json")).unwrap(),
        )
        .unwrap();
        t["cameras"][0]["res"] = json!("0x720");
        let id = t["cameras"][0]["id"].as_str().unwrap().to_string();
        let e = twin::apply(&t, &[("site-cam".into(), id)], &twin::default_nouns(), &Default::default()).err().unwrap();
        let r = twin_reply(Err((StatusCode::BAD_REQUEST, e.clone())));
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v, json!({"ok": false, "error": e}));
        assert!(e.contains("zero side"), "{e}");
        let ok = twin_reply(Ok(json!({"ok": true})));
        assert_eq!(ok.status(), StatusCode::OK);
    }
}
