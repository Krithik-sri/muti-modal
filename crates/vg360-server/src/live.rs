//! Live state for the operator console: each camera's latest summary and JPEG, the alert feed, the site
//! signals, and a broadcast channel that `/api/live/events` streams as server-sent events (`hello`,
//! `frame` at most 4 times a second per camera, `alert` immediately, `signals`). The message shapes are
//! the ones test_clifford's console script (`static/live.js`) reads.
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, RwLock};
use std::time::Instant;
use tokio::sync::broadcast;
use vg360_engine::vg360_core::imageops::Rgb;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Signals {
    #[serde(default)]
    pub suspended_load: bool,
    #[serde(default)]
    pub active: Vec<String>,
}

impl Signals {
    /// Signal objects for the rules ("suspended-load" plus every active one).
    pub fn names(&self) -> Vec<String> {
        let mut v = self.active.clone();
        if self.suspended_load {
            v.push("suspended-load".into());
        }
        v
    }
}

pub struct CamLive {
    pub source: String,
    pub summary: Option<Value>,
    pub jpeg: Option<Arc<Vec<u8>>>,
    pub frames: u64,
    pub fps: f64,
    pub error: Option<String>,
    /// the calibration-health verdict (`health::Status` as JSON)
    pub health: Option<Value>,
    pub size: (usize, usize),
    last_push: Option<Instant>,
    last_frame: Option<Instant>,
}

pub struct Live {
    pub cams: RwLock<BTreeMap<String, CamLive>>,
    pub alerts: RwLock<VecDeque<Value>>,
    pub signals: RwLock<Signals>,
    pub tx: broadcast::Sender<(String, String)>,
    pub started: Instant,
}

pub fn jpeg(rgb: &Rgb, quality: u8) -> Vec<u8> {
    let mut out = Vec::new();
    let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality);
    let _ = image::ImageEncoder::write_image(enc, &rgb.data, rgb.w as u32, rgb.h as u32, image::ExtendedColorType::Rgb8);
    out
}

impl Default for Live {
    fn default() -> Self {
        Live {
            cams: RwLock::new(BTreeMap::new()),
            alerts: RwLock::new(VecDeque::new()),
            signals: RwLock::new(Signals::default()),
            tx: broadcast::channel(256).0,
            started: Instant::now(),
        }
    }
}

impl Live {
    pub fn is_running(&self) -> bool {
        !crate::rd(&self.cams).is_empty()
    }

    pub fn register(&self, camera: &str, source: &str) {
        crate::wr(&self.cams).entry(camera.to_string()).or_insert(CamLive {
            source: source.to_string(),
            summary: None,
            jpeg: None,
            frames: 0,
            fps: 0.0,
            error: None,
            health: None,
            size: (768, 448),
            last_push: None,
            last_frame: None,
        });
    }

    pub fn snapshot(&self) -> Value {
        let cams = crate::rd(&self.cams);
        let sig = crate::rd(&self.signals);
        json!({
            "cameras": cams.iter().map(|(id, c)| json!({"id": id, "label": c.source, "source": c.source, "frames": c.frames,
                "w": c.size.0, "h": c.size.1, "fisheye": false, "fps": c.fps, "error": c.error, "health": c.health, "latest": c.summary})).collect::<Vec<_>>(),
            "alerts": crate::rd(&self.alerts).iter().cloned().collect::<Vec<_>>(),
            "signals": {"suspended_load": sig.suspended_load, "active": sig.active},
        })
    }

    pub fn set_error(&self, camera: &str, e: &str) {
        if let Some(c) = crate::wr(&self.cams).get_mut(camera) {
            c.error = Some(e.to_string());
        }
    }

    /// The camera's calibration-health verdict; sent to console clients with the next frame and in `hello`.
    pub fn set_health(&self, camera: &str, h: Value) {
        let mut cams = crate::wr(&self.cams);
        let c = cams.entry(camera.to_string()).or_insert(CamLive {
            source: "pushed over /v1/chat/completions".into(),
            summary: None,
            jpeg: None,
            frames: 0,
            fps: 0.0,
            error: None,
            health: None,
            size: (768, 448),
            last_push: None,
            last_frame: None,
        });
        c.health = Some(h);
    }

    /// One analysed frame (the engine's result as JSON, the frame it was computed on).
    pub fn frame(&self, camera: &str, v: &Value, rgb: &Rgb) {
        let mut cams = crate::wr(&self.cams);
        let c = cams.entry(camera.to_string()).or_insert(CamLive {
            source: "pushed over /v1/chat/completions".into(),
            summary: None,
            jpeg: None,
            frames: 0,
            fps: 0.0,
            error: None,
            health: None,
            size: (rgb.w, rgb.h),
            last_push: None,
            last_frame: None,
        });
        let now = Instant::now();
        if let Some(l) = c.last_frame {
            let dt = now.duration_since(l).as_secs_f64().max(1e-3);
            c.fps = if c.fps == 0.0 { 1.0 / dt } else { 0.8 * c.fps + 0.2 / dt };
        }
        c.last_frame = Some(now);
        c.frames += 1;
        c.error = v["error"].as_str().map(str::to_string);
        c.size = (rgb.w, rgb.h);
        let s = summary(camera, v, self.started.elapsed().as_secs_f64());
        c.summary = Some(s.clone());
        if c.last_push.is_none_or(|t| now.duration_since(t).as_secs_f64() >= 0.25) {
            c.last_push = Some(now);
            c.jpeg = Some(Arc::new(jpeg(rgb, 75)));
            let _ = self.tx.send(("frame".into(), json!({"fps": c.fps, "latest": s, "health": c.health}).to_string()));
        }
    }

    pub fn alert(&self, a: Value) {
        {
            let mut al = crate::wr(&self.alerts);
            al.push_back(a.clone());
            while al.len() > 200 {
                al.pop_front();
            }
        }
        let _ = self.tx.send(("alert".into(), a.to_string()));
    }

    pub fn set_signals(&self, s: Signals) {
        *crate::wr(&self.signals) = s.clone();
        let _ = self.tx.send(("signals".into(), serde_json::to_string(&s).unwrap()));
    }
}

/// The console's per-frame summary (`latest` in live.js) from the engine's result.
pub fn summary(camera: &str, v: &Value, t: f64) -> Value {
    let guard = &v["guard"];
    let ppe = &v["ppe"];
    let people: Vec<Value> = v["tracks"]
        .as_array()
        .or(v["objects"].as_array())
        .into_iter()
        .flatten()
        .map(|o| {
            let id = o["id"].as_str().unwrap_or("");
            let helmet = ppe[id]["p_hardhat"].get(1).cloned().unwrap_or(Value::Null);
            let inside: Vec<Value> =
                o["inside"].as_array().into_iter().flatten().filter(|z| z.as_str() != Some("Deck-All")).cloned().collect();
            // person-down from the engine's 3-D pose (calibrated cameras only; `Track::pose`)
            let pose = &o["pose"];
            json!({"box": o["box"], "track": id, "cls": o["cls"], "helmet": helmet, "inside": inside,
                   "down": pose["down"].as_bool().unwrap_or(false), "fallen": pose["fallen"].as_bool().unwrap_or(false),
                   "head_z_m": pose["head_z"], "deck_m": o["deck_m"], "fused": ppe[id]["helmet_fused"], "vest": ppe[id]["vest"]})
        })
        .collect();
    let tile = v["tile_px"].as_u64().unwrap_or(32) as i64;
    let tiles: Vec<Value> = v["tiles"]
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(k, t)| {
            let (r, c) = k.strip_prefix('r')?.split_once('c')?;
            let (r, c) = (r.parse::<i64>().ok()?, c.parse::<i64>().ok()?);
            Some(json!({"box": [c * tile, r * tile, (c + 1) * tile, (r + 1) * tile], "cls": t["cls"], "state": t["state"]}))
        })
        .collect();
    json!({
        "camera": camera, "t": (t * 1000.0).round() / 1000.0,
        "ms": v["timing"]["total_ms"].as_f64().unwrap_or(0.0),
        "mode": guard["mode"].as_str(),
        "status": guard["status"].as_str().unwrap_or("Ok"),
        "guard_label": guard["label"], "guidance": guard["guidance"], "ref_box": guard["ref_box"],
        "calibrating": guard["reference_ready"] == false,
        "height_m": v["height_m"],
        "people": people, "tiles": tiles,
        "alerts": v["alerts"], "held": v["held"], "tracks_n": v["tracks"].as_array().map(|a| a.len()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_reports_the_engines_person_down_state() {
        let v = json!({"tracks": [
            {"id": "p1", "cls": "person", "box": [0, 0, 10, 10], "inside": [], "pose": {"head_z": 0.3, "tilt": 70.0, "down": true, "fallen": true}},
            {"id": "p2", "cls": "person", "box": [0, 0, 10, 10], "inside": [], "pose": {"head_z": 1.7, "tilt": 5.0, "down": false, "fallen": false}},
            {"id": "p3", "cls": "person", "box": [0, 0, 10, 10], "inside": []}
        ]});
        let s = summary("C", &v, 1.0);
        let p = s["people"].as_array().unwrap();
        assert_eq!((p[0]["down"].clone(), p[0]["fallen"].clone()), (json!(true), json!(true)));
        assert_eq!(p[1]["down"], false);
        assert_eq!(p[2]["down"], false, "no pose (uncalibrated camera): not down");
    }
}
