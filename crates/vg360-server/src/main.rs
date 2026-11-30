//! vg360-server — the VG360 cascade behind an OpenAI-compatible API.
//!
//!     vg360-server serve --bundle bundle/ [--addr 0.0.0.0:8000] [--threads 4]
//!     vg360-server frame --bundle bundle/ picture.png [--camera CAM-01] [--t 0.0]
//!     vg360-server run --config site.toml          # read the cameras too (feature `cameras`, see site.rs)
//!
//! POST /v1/chat/completions: the last user message's first `image_url` (a data: URL, PNG or JPEG) is
//! the colour frame; body extras `camera` (default "CAM-SYN") and `t` (seconds; default: now). Pictures
//! whose sides, rounded down to multiples of 32, are both larger than the detector input go through
//! the camera pipeline (tracks, stateful per camera); others are resized to the detector input and go
//! through the frame pipeline. Either way a stateful iogp-runtime per camera applies `min_seconds`, grace
//! and cooldown, and `runtime_events` carries what it raised or cleared, with proofs. The assistant
//! message's content is the result as a JSON string (as the notebook's endpoint returns it).
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use vg360_engine::vg360_core::imageops::{resize_bilinear, Rgb};
use vg360_engine::vg360_core::iogp_runtime::fast::Engine as Runtime;
use vg360_engine::{CameraPipeline, FramePipeline};

#[cfg(feature = "cameras")]
mod site;

pub(crate) struct Engine {
    frame: FramePipeline,
    camera: CameraPipeline,
    runtimes: HashMap<String, Runtime>,
    config: String,
    model_id: String,
}

pub(crate) type Shared = Arc<Mutex<Engine>>;
type Status = Arc<Mutex<std::collections::BTreeMap<String, Value>>>;

pub(crate) fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

fn decode_image(url: &str) -> Result<Rgb, String> {
    let b64 = url.split_once(',').map(|x| x.1).unwrap_or(url);
    let bytes = base64::engine::general_purpose::STANDARD.decode(b64.trim()).map_err(|e| format!("image_url: {e}"))?;
    let img = image::load_from_memory(&bytes).map_err(|e| format!("image: {e}"))?.to_rgb8();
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
    pub(crate) fn analyse(&mut self, rgb: Rgb, camera: &str, t: f64) -> Result<Value, String> {
        let img = self.frame.sh.bundle.det.img;
        let (w32, h32) = (rgb.w / 32 * 32, rgb.h / 32 * 32);
        if w32 > img && h32 > img {
            let rgb = if (w32, h32) != (rgb.w, rgb.h) { resize_bilinear(&rgb, w32, h32) } else { rgb };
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
            return Ok(v);
        }
        let rgb = if (rgb.w, rgb.h) != (img, img) { resize_bilinear(&rgb, img, img) } else { rgb };
        let o = self.frame.run(&rgb, camera, t, None)?;
        let rt = match self.runtimes.entry(camera.to_string()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(Runtime::from_config(&self.config).map_err(|e| e.to_string())?)
            }
        };
        let mut f = o.decision.runtime_frame.clone();
        f.t = t;
        let events = rt.step(&f);
        let mut v = serde_json::to_value(&o).map_err(|e| e.to_string())?;
        let (alerts, held) = rule_status(&v["decision"]);
        let m = v.as_object_mut().unwrap();
        m.remove("decision");
        m.insert("mode".into(), json!("frame"));
        m.insert("alerts".into(), Value::Array(alerts));
        m.insert("held".into(), Value::Array(held));
        m.insert("runtime_events".into(), serde_json::to_value(events).unwrap());
        Ok(v)
    }
}

fn err(code: StatusCode, msg: impl Into<String>) -> Response {
    (code, Json(json!({"error": {"message": msg.into(), "type": "invalid_request_error"}}))).into_response()
}

async fn models(State(e): State<Shared>) -> Json<Value> {
    let id = e.lock().unwrap().model_id.clone();
    Json(json!({"object": "list", "data": [{"id": id, "object": "model", "owned_by": "innoura"}]}))
}

async fn chat(State(e): State<Shared>, Json(body): Json<Value>) -> Response {
    if body["stream"].as_bool() == Some(true) {
        return err(StatusCode::BAD_REQUEST, "stream=true is not supported: each frame is one completion");
    }
    let rgb = match first_image(&body) {
        Ok(r) => r,
        Err(m) => return err(StatusCode::BAD_REQUEST, m),
    };
    let camera = body["camera"].as_str().unwrap_or("CAM-SYN").to_string();
    let t = body["t"].as_f64().unwrap_or_else(now);
    let model = body["model"].as_str().map(str::to_string);
    let e2 = e.clone();
    let out = tokio::task::spawn_blocking(move || {
        let mut g = e2.lock().unwrap();
        let id = g.model_id.clone();
        g.analyse(rgb, &camera, t).map(|v| (v, id))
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

async fn cameras(axum::Extension(st): axum::Extension<Status>) -> Json<Value> {
    Json(
        json!({"object": "list", "data": st.lock().unwrap().iter().map(|(k, v)| json!({"camera": k, "status": v})).collect::<Vec<_>>()}),
    )
}

fn router(eng: Shared, status: Status) -> Router {
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/cameras", get(cameras))
        .layer(axum::Extension(status))
        .with_state(eng)
}

fn serve(app: Router, addr: &str) -> Result<(), String> {
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(|e| e.to_string())?;
    rt.block_on(async {
        let l = tokio::net::TcpListener::bind(addr).await.map_err(|e| format!("{addr}: {e}"))?;
        eprintln!("vg360-server on http://{addr}  (GET /v1/models, POST /v1/chat/completions, GET /v1/cameras)");
        axum::serve(l, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
            .map_err(|e| e.to_string())
    })
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn load(args: &[String]) -> Result<Engine, String> {
    let dir = arg(args, "--bundle").ok_or("--bundle DIR is required")?;
    let threads = arg(args, "--threads").map(|t| t.parse::<usize>().map_err(|e| format!("--threads: {e}"))).transpose()?;
    load_bundle(std::path::Path::new(&dir), threads)
}

fn load_bundle(dir: &std::path::Path, threads: Option<usize>) -> Result<Engine, String> {
    let (frame, camera) = vg360_engine::load(dir, threads)?;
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: vg360-server serve --bundle DIR [--addr 0.0.0.0:8000] [--threads N]\n       vg360-server frame --bundle DIR IMAGE [--camera ID] [--t SECONDS]\n       vg360-server run --config site.toml   (built with the `cameras` feature)";
    let run = || -> Result<(), String> {
        match args.get(1).map(String::as_str) {
            Some("serve") => {
                let eng = Arc::new(Mutex::new(load(&args)?));
                let addr = arg(&args, "--addr").unwrap_or_else(|| "0.0.0.0:8000".into());
                serve(router(eng, Status::default()), &addr)
            }
            #[cfg(feature = "cameras")]
            Some("run") => {
                let path = arg(&args, "--config").ok_or("run needs --config site.toml")?;
                let (cfg, cams, sites) = site::load(std::path::Path::new(&path))?;
                let mut e = load_bundle(&cfg.bundle, cfg.threads)?;
                for (name, s) in sites {
                    e.camera.set_site(&name, s);
                }
                let eng = Arc::new(Mutex::new(e));
                let status = Status::default();
                let _cams = site::run(&cfg, cams, eng.clone(), status.clone())?;
                serve(router(eng, status), &cfg.http.addr)
            }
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
                    })
                    .ok_or(usage)?;
                let img = image::open(path).map_err(|e| format!("{path}: {e}"))?.to_rgb8();
                let rgb = Rgb { w: img.width() as usize, h: img.height() as usize, data: img.into_raw() };
                let t = arg(&args, "--t").map(|s| s.parse::<f64>().unwrap_or(0.0)).unwrap_or(0.0);
                let v = eng.analyse(rgb, &arg(&args, "--camera").unwrap_or_else(|| "CAM-SYN".into()), t)?;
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
