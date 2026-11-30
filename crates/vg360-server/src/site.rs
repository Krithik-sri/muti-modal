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
//! addr = "0.0.0.0:8000"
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
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tamserve_boxes::camera::{self, Bell, Opening, Source};
use tamserve_boxes::config::{Camera, DecodeSection, OnvifCamera, OnvifSection};
use vg360_engine::vg360_core::bundle::{zones, ZoneSpec};
use vg360_engine::vg360_core::imageops::Rgb;
use vg360_engine::CameraSite;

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
}
impl Default for Http {
    fn default() -> Self {
        Http { addr: addr() }
    }
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Alerts {
    pub jsonl: PathBuf,
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct CameraCfg {
    pub name: String,
    pub url: Option<String>,
    pub onvif: Option<String>,
    /// ONVIF: which stream (default "colour": the pipeline's PPE and fire/smoke classifiers need colour)
    pub stream: Option<String>,
    pub user: Option<String>,
    pub password: Option<String>,
    pub password_file: Option<PathBuf>,
    pub password_env: Option<String>,
    pub px_per_metre: Option<f64>,
    #[serde(default, rename = "zone")]
    pub zones: Vec<ZoneSpec>,
    /// tamserve-boxes' motion mask (shares of width and height) — kept for its light meter
    #[serde(default)]
    pub motion_mask: Vec<[f32; 4]>,
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct SiteCfg {
    pub bundle: PathBuf,
    pub threads: Option<usize>,
    #[serde(default = "five")]
    pub fps: f64,
    #[serde(default)]
    pub http: Http,
    #[serde(default)]
    pub decode: DecodeSection,
    #[serde(default)]
    pub onvif: OnvifSection,
    pub alerts: Option<Alerts>,
    #[serde(default, rename = "camera")]
    pub cameras: Vec<CameraCfg>,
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
    if let Some(a) = &mut cfg.alerts {
        a.jsonl = rel(&a.jsonl);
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
        if url.split_once("://").map(|x| x.1).is_some_and(|r| r.split('/').next().unwrap_or("").contains('@')) {
            return Err(err("put the user and password in `user` and `password_file`, not in the URL"));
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
        sites.push((c.name.clone(), CameraSite { zones: z, px_per_metre: c.px_per_metre }));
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

pub type Status = Arc<Mutex<BTreeMap<String, Value>>>;

/// Read every camera and run each one's newest frame through the engine, `fps` times a second, until
/// the process ends. Runs on its own thread; the HTTP API shares the engine through its lock.
pub fn run(
    cfg: &SiteCfg,
    cams: Vec<Camera>,
    engine: crate::Shared,
    status: Status,
) -> Result<std::thread::JoinHandle<()>, String> {
    camera::init(cfg.decode.decoder).map_err(|e| e.to_string())?;
    let bell = Arc::new(Bell::default());
    let opening = Opening::from(&cfg.decode);
    let sources: Vec<Source> = cams
        .into_iter()
        .map(|c| {
            let label = c.label();
            Source::open(c, &opening, bell.clone()).map_err(|e| format!("{label}: {e}"))
        })
        .collect::<Result<_, _>>()?;
    let period = Duration::from_secs_f64(1.0 / cfg.fps);
    let mut jsonl = match &cfg.alerts {
        Some(a) => {
            if let Some(d) = a.jsonl.parent() {
                std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
            }
            Some(
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&a.jsonl)
                    .map_err(|e| format!("{}: {e}", a.jsonl.display()))?,
            )
        }
        None => None,
    };
    eprintln!("reading {} camera(s) at {} fps through the camera pipeline", sources.len(), cfg.fps);
    std::thread::Builder::new()
        .name("vg360 cameras".into())
        .spawn(move || {
            let mut last: Vec<Option<Instant>> = vec![None; sources.len()];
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
                        status
                            .lock()
                            .unwrap()
                            .entry(name)
                            .or_insert_with(|| json!({}))
                            .as_object_mut()
                            .unwrap()
                            .insert("health".into(), health);
                        continue;
                    };
                    last[i] = Some(Instant::now());
                    let Some(rgb) = f.rgb else {
                        if warned.insert(name.clone()) {
                            eprintln!("{}: the stream gave no colour frames", s.camera.label());
                        }
                        continue;
                    };
                    let t = crate::now();
                    let out = engine.lock().unwrap().analyse(Rgb { w: f.width, h: f.height, data: rgb }, &name, t);
                    let entry = match out {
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
                                   "recent_events": r, "timing_ms": v["timing"]})
                        }
                        Err(e) => {
                            if warned.insert(format!("{name}:{e}")) {
                                eprintln!("{}: {e}", s.camera.label());
                            }
                            json!({"health": health, "error": e})
                        }
                    };
                    status.lock().unwrap().insert(name, entry);
                }
            }
        })
        .map_err(|e| e.to_string())
}
