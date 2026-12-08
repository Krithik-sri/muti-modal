//! The camera pipeline at realistic resolution — the notebook's `CameraPipeline` (14d), step for step:
//! tile delta (gray) -> moved boxes -> tamserve-boxes `BoxTracker::step_regions` (regions around what
//! moved and what is followed, a whole-frame look every `full_every` frames, ByteTrack + Kalman) with
//! every look cut into model-size crops at FULL resolution, inferred in one OpenVINO batch, decoded +
//! NMS-ed here and joined with `regions::join` -> PPE per TRACK (cached, staggered refresh) -> gated
//! fire/smoke tiles (round-robin) -> fusion -> routing -> iogp-runtime per camera. With `bundle.phone`, hands on
//! the colour frame -> PPC answers per person -> the scored-choice bridge, which adds `hold` facts for the
//! phone rule before the runtime evaluates the frame.
use crate::fall::{Falls, Pose as FallPose};
use crate::frame::{PpeOut, Shared};
use crate::guard::{apply, to_reference, CamGuard, GuardCfg, GuardOut, Mode, I3};
use crate::ov::{OvModel, Result};
use crate::phone::HandOut;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;
use tamserve_boxes::regions::{self, Regions, Square};
use tamserve_boxes::{BoxTracker, Detect, Finds, GrayFrame, LookEvery, TrackerOptions};
use vg360_core::adapter::Obj;
use vg360_core::bundle::Bundle;
use vg360_core::deck::{mul3, DeckMap, M3};
use vg360_core::decode::Head;
use vg360_core::fusion::Ppe;
use vg360_core::fusion::{build_merged_frame, Extras};
use vg360_core::geometry::Zone;
use vg360_core::imageops::{canvas_tiles, luma, Rgb};
use vg360_core::iogp_runtime::fast::Engine as Runtime;
use vg360_core::iogp_runtime::reference::AlertEvent;
use vg360_core::iogp_runtime::scored::{Bridge, Evidence, ScoreIssue, ScoredConfig, Scores};
use vg360_core::motion::{grid_boxes, motion_grid};
use vg360_core::routing::{route, Decision};
use vg360_core::states::{tile_state, Tile, TileState};
use vg360_core::{obj_id, CLASS_NAMES, DETECTOR_NAMES, PERSON};

fn starts(extent: usize, size: usize, stride: usize) -> Vec<usize> {
    if extent <= size {
        return vec![0];
    }
    let mut v = Vec::new();
    let mut x = 0;
    while x + size < extent {
        v.push(x);
        x += stride;
    }
    v.push(extent - size);
    v.dedup();
    v
}

/// `Detect` for tamserve-boxes' tracker: each frame or region square is cut into model-size crops at
/// native resolution (overlap >= the largest object, so a cut object is whole in a neighbour), inferred
/// in one batch, decoded, and joined back into frame pixels.
pub struct RegionDetector {
    pub model: OvModel,
    pub head: Head,
    pub min_score: f32,
    pub overlap: usize,
    names: Vec<String>,
    pub crops: usize,
    pub det_ms: f64,
    pub dec_ms: f64,
}

impl Detect for RegionDetector {
    fn names(&self) -> &[String] {
        &self.names
    }
    fn detect(&mut self, frames: &[GrayFrame]) -> tamserve_boxes::Result<Vec<Finds>> {
        let size = self.head.img;
        let stride = size - self.overlap;
        let mut x: Vec<f32> = Vec::new();
        let mut plan: Vec<Vec<Square>> = Vec::with_capacity(frames.len());
        for f in frames {
            let mut sq = Vec::new();
            for &y0 in &starts(f.height, size, stride) {
                for &x0 in &starts(f.width, size, stride) {
                    for y in 0..size {
                        let yy = y0 + y;
                        for xx in x0..x0 + size {
                            // a frame smaller than the model input is padded with black
                            let v = if yy < f.height && xx < f.width { f.pixels[yy * f.stride + xx] } else { 0 };
                            x.push(v as f32 / 255.0);
                        }
                    }
                    sq.push([x0, y0, size]);
                }
            }
            plan.push(sq);
        }
        let n: usize = plan.iter().map(|p| p.len()).sum();
        if n == 0 {
            return Ok(Vec::new());
        }
        self.crops += n;
        let t0 = Instant::now();
        let raw = self.model.infer(&x, n).map_err(tamserve_boxes::Error::OpenVino)?;
        self.det_ms += t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let per = self.head.per_crop();
        let s = size as f32;
        let mut finds = (0..n).map(|i| {
            let mut f = Finds::default();
            for d in self.head.decode_raw(&raw[i * per..(i + 1) * per], self.min_score) {
                f.boxes.push(d.b.map(|v| v.clamp(0.0, s)));
                f.scores.push(d.score);
                f.labels.push(d.cls);
            }
            f
        });
        let out = frames
            .iter()
            .zip(&plan)
            .map(|(f, sq)| {
                if sq.len() == 1 {
                    return finds.next().unwrap_or_default();
                }
                let parts: Vec<(Finds, Square)> = sq.iter().map(|&q| (finds.next().unwrap_or_default(), q)).collect();
                regions::join(&parts, f.width, f.height).0
            })
            .collect();
        self.dec_ms += t1.elapsed().as_secs_f64() * 1e3;
        Ok(out)
    }
}

struct Cam {
    k: u64,
    prev: Option<Vec<f32>>,
    ppe: HashMap<String, (u64, Ppe, Vec<f32>, Vec<f32>)>,
    tiles: Option<Vec<[f32; 3]>>,
    tmoved: Vec<bool>,
    rt: Runtime,
    /// scored-choice bridge bound to `rt`'s rules (bundles with `phone`)
    bridge: Option<Bridge>,
    /// last possession probability per person track (display)
    phone_p: HashMap<String, f32>,
    size: (usize, usize),
}

/// A camera's runtime: plain, or (with `bundle.phone`) bound to the scored-choice bridge, whose rule
/// relations it rewrites, so it is built from the same rules.
fn runtime_for(config: &str, b: &Bundle) -> Result<(Runtime, Option<Bridge>)> {
    let Some(p) = &b.phone else {
        return Ok((Runtime::from_config(config).map_err(|e| e.to_string())?, None));
    };
    let read = |rel: &str| std::fs::read_to_string(b.path(rel)).map_err(|e| format!("{rel}: {e}"));
    let mut set = vg360_core::iogp_runtime::load_config(config).map_err(|e| e.to_string())?;
    let sc = ScoredConfig::from_json(&read(&p.scored)?).map_err(|e| e.to_string())?;
    let q =
        sc.questions.iter().find(|q| q.id == p.question).ok_or_else(|| format!("{}: no question {:?}", p.scored, p.question))?;
    if q.present != p.present || q.absent != p.absent {
        return Err(format!(
            "{}: question {:?} has choices {:?}/{:?}, bundle.json phone says {:?}/{:?}",
            p.scored, p.question, q.present, q.absent, p.present, p.absent
        ));
    }
    let mut bridge = Bridge::bind(&sc, &mut set.rules).map_err(|e| e.to_string())?;
    if let Some(t) = &p.thresholds {
        bridge.load_thresholds(&read(t)?).map_err(|e| e.to_string())?;
    }
    Ok((Runtime::new(set.rules, set.grace_seconds, set.cooldown_seconds), Some(bridge)))
}

#[derive(Clone, Debug, Serialize)]
pub struct Track {
    pub id: String,
    pub cls: &'static str,
    #[serde(rename = "box")]
    pub b: [i64; 4],
    pub score: f32,
    /// zones the track's foot is in (this frame's certified `in` facts, uncertain ones excluded)
    pub inside: Vec<String>,
    /// foot point on the deck, metres (calibrated cameras only)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deck_m: Option<[f64; 2]>,
    /// head height, tilt, down / fallen (calibrated cameras only)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pose: Option<FallPose>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CameraResult {
    pub tracks: Vec<Track>,
    pub ppe: BTreeMap<String, PpeOut>,
    pub tiles: BTreeMap<String, Tile>,
    pub decision: Decision,
    /// iogp-runtime events (raised / cleared, with proofs) — durations, grace and cooldown applied
    pub events: Vec<AlertEvent>,
    pub crops: usize,
    pub full_pass: bool,
    pub tiles_classified: usize,
    pub timing: BTreeMap<&'static str, f64>,
    /// camera guard (when enabled): status, analytics mode, measured shift, guidance
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guard: Option<GuardOut>,
    /// phone possession probability per person track (last PPC answer; bundles with `phone`)
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub phone: BTreeMap<String, f32>,
    /// this frame's hands, when the hand detector ran
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phone_hands: Option<Vec<HandOut>>,
    /// scored evidence (scores, threshold, decision path) behind this frame's events
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub scored: Vec<Evidence>,
    /// classifier answers the bridge rejected this frame (counted as abstentions)
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub scored_issues: Vec<ScoreIssue>,
}

/// A camera's own site.
///
/// * Image zones: `zones` are polygons in frame pixels, `near` uses `px_per_metre`.
/// * Calibrated: `camera` is its deck model (at its calibration resolution `(w, h)`, e.g. from the Rig
///   Twin) and `zones` are deck polygons in **millimetres**; `in` and `near` are measured on the deck.
#[derive(Clone, Debug, Default)]
pub struct CameraSite {
    pub zones: Vec<Zone>,
    pub px_per_metre: Option<f64>,
    pub camera: Option<(vg360_geom::camera::Camera, (u32, u32))>,
    /// Radial lens of `camera` (raw detections are undistorted before the deck lookup). None: pinhole.
    pub lens: Option<crate::lens::RadialLens>,
}

/// Pixel -> deck-metre homography of a pinhole camera over a flat deck (`vg360_geom::camera::Camera::ground`
/// in homogeneous form), for frames `sx`, `sy` times the calibration resolution.
pub fn deck_homography(cam: &vg360_geom::camera::Camera, sx: f64, sy: f64) -> M3 {
    let c = cam;
    // the world ray is affine in the calibration pixel (u, v): w = A [u, v, 1]
    let (r0, ru, rv) = (c.ray(0.0, 0.0), c.ray(1.0, 0.0), c.ray(0.0, 1.0));
    let a: [[f64; 3]; 3] = std::array::from_fn(|i| [ru[i] - r0[i], rv[i] - r0[i], r0[i]]);
    // X = x0 + h wx / (-wz)  ->  (X W, Y W, W) = (-x0 wz + h wx, -y0 wz + h wy, -wz)
    let mut m = [[0.0; 3]; 3];
    for j in 0..3 {
        m[0][j] = -c.x0 * a[2][j] + c.height_m * a[0][j];
        m[1][j] = -c.y0 * a[2][j] + c.height_m * a[1][j];
        m[2][j] = -a[2][j];
    }
    // frame pixels -> calibration pixels: (u / sx, v / sy)
    mul3(&m, &[[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]])
}

/// The integer deck map of a pinhole camera for frames `sx`, `sy` times its calibration resolution, with
/// live pixels first mapped through `cur_to_ref` (the guard's compensation; identity when aligned). Feet
/// the float model refuses (`Camera::ground`: within 0.057 deg of the horizon, or more than 500 m away)
/// have no deck point ([`DeckMap::with_reach`]).
pub fn deck_map(cam: &vg360_geom::camera::Camera, sx: f64, sy: f64, cur_to_ref: &M3) -> Option<DeckMap> {
    DeckMap::from_pixel_homography(&mul3(&deck_homography(cam, sx, sy), cur_to_ref))
        .map(|m| m.with_reach(cam.x0, cam.y0, cam.height_m))
}

pub struct CameraPipeline {
    tracker: BoxTracker<RegionDetector, String>,
    regions: Regions,
    cams: HashMap<String, Cam>,
    sites: HashMap<String, CameraSite>,
    guards: HashMap<String, CamGuard>,
    guard_cfg: Option<GuardCfg>,
    falls: HashMap<String, Falls>,
    config: String,
    /// site signals from the rig control system (e.g. "pipe-handling"), sent to the rules as signal objects
    pub signals: Vec<String>,
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

impl CameraPipeline {
    pub fn new(b: &Bundle, threads: Option<usize>) -> Result<CameraPipeline> {
        let d = &b.det;
        let tau_min = d.tau.iter().cloned().fold(f64::INFINITY, f64::min);
        let head = Head::new(d.img, b.classes.len(), &d.strides, d.t as f32, d.nms_iou as f32);
        let det = RegionDetector {
            model: OvModel::load(b.path(&d.model), (1, d.img, d.img), threads)?,
            head,
            min_score: (d.boost_ratio * tau_min) as f32,
            overlap: b.camera.overlap,
            names: DETECTOR_NAMES.iter().map(|s| s.to_string()).collect(),
            crops: 0,
            det_ms: 0.0,
            dec_ms: 0.0,
        };
        let c = &b.camera;
        let regions = Regions { size: d.img, most: c.regions_most, margin: c.regions_margin, full_share: c.regions_full_share };
        let opts = TrackerOptions {
            look_every: LookEvery::All(c.look_every),
            hold: c.hold,
            start: tau_min as f32,
            high: tau_min as f32,
            regions: Some(regions.clone()),
        };
        let tracker = BoxTracker::new(det, opts).map_err(|e| e.to_string())?;
        Ok(CameraPipeline {
            tracker,
            regions,
            cams: HashMap::new(),
            sites: HashMap::new(),
            guards: HashMap::new(),
            guard_cfg: None,
            falls: HashMap::new(),
            config: b.config_json()?,
            signals: Vec::new(),
        })
    }

    /// Give a camera its own zones and floor scale (otherwise: the bundle's camera zones, or the
    /// notebook's canvas zone, and the bundle's `px_per_metre`). Empty `zones` keeps the default zones.
    pub fn set_site(&mut self, camera: &str, site: CameraSite) {
        self.sites.insert(camera.to_string(), site);
    }

    /// Watch every camera with the camera guard (see [`crate::guard`]).
    pub fn enable_guard(&mut self, cfg: GuardCfg) {
        self.guard_cfg = Some(cfg);
    }

    /// Re-capture a camera's guard reference from its next frames (after re-aiming it, or when its
    /// calibration changed): deletes the saved `<state>/reference/<camera>.png`, resets the guard, and runs
    /// the camera Aligned (identity) until the new reference is in. False: no guard for this camera yet
    /// (guard off, or no frame seen); the first frames then capture a reference anyway.
    pub fn reset_reference(&mut self, camera: &str) -> bool {
        match self.guards.get_mut(camera) {
            Some(g) => {
                g.reset_reference();
                true
            }
            None => false,
        }
    }

    /// The camera's stream gave no frame for too long: its guard reports VIEW LOST at once and analytics
    /// stay suspended until the guard confirms the view again. False: no guard for this camera.
    pub fn stream_stalled(&mut self, camera: &str, t: f64) -> bool {
        match self.guards.get_mut(camera) {
            Some(g) => {
                g.stream_stalled(t);
                if let Some(st) = self.cams.get_mut(camera) {
                    st.prev = None;
                }
                true
            }
            None => false,
        }
    }

    pub fn reset(&mut self, camera: &str) {
        self.tracker.drop_camera(&camera.to_string());
        self.cams.remove(camera);
    }

    fn paused(&self, sh: &Shared, camera: &str, t: f64, guard: GuardOut, tm: BTreeMap<&'static str, f64>) -> CameraResult {
        let frame = vg360_core::iogp_runtime::reference::Frame { t, objects: vec![], facts: vec![], camera: Some(camera.into()) };
        CameraResult {
            tracks: vec![],
            ppe: BTreeMap::new(),
            tiles: BTreeMap::new(),
            decision: route(&frame, &[], &sh.merged.rules, sh.merged.route_cap),
            events: vec![],
            crops: 0,
            full_pass: false,
            tiles_classified: 0,
            timing: tm,
            guard: Some(guard),
            phone: BTreeMap::new(),
            phone_hands: None,
            scored: vec![],
            scored_issues: vec![],
        }
    }

    /// One camera-frame. `rgb` sides must be multiples of the motion tile and the fire tile (32).
    pub fn step(&mut self, sh: &mut Shared, camera: &str, rgb: &Rgb, t: f64) -> Result<CameraResult> {
        let c = sh.bundle.camera.clone();
        let (w, h) = (rgb.w, rgb.h);
        let ft = sh.bundle.fire.tile;
        if w % c.motion_tile != 0
            || h % c.motion_tile != 0
            || w % ft != 0
            || h % ft != 0
            || w < sh.bundle.det.img
            || h < sh.bundle.det.img
        {
            return Err(format!(
                "camera frames must be at least {0}x{0} with sides that are multiples of {1}; got {w}x{h}",
                sh.bundle.det.img,
                c.motion_tile.max(ft)
            ));
        }
        if self.cams.get(camera).is_some_and(|s| s.size != (w, h)) {
            self.reset(camera);
        }
        if !self.cams.contains_key(camera) {
            let (rt, bridge) = runtime_for(&self.config, &sh.bundle)?;
            self.cams.insert(
                camera.to_string(),
                Cam {
                    k: 0,
                    prev: None,
                    ppe: HashMap::new(),
                    tiles: None,
                    tmoved: Vec::new(),
                    rt,
                    bridge,
                    phone_p: HashMap::new(),
                    size: (w, h),
                },
            );
        }
        let mut tm = BTreeMap::new();
        let t0 = Instant::now();
        // ---- camera guard: is this still the view the zones / calibration belong to? ----
        let guard = match &self.guard_cfg {
            Some(cfg) => {
                let g = self.guards.entry(camera.to_string()).or_insert_with(|| CamGuard::new(camera, cfg.clone()));
                Some(g.step(rgb, t))
            }
            None => None,
        };
        tm.insert("guard_ms", ms(t0));
        if let Some(g) = guard.as_ref().filter(|g| !g.analytics()) {
            // no analytics on a view that is not (or not yet confirmed as) the calibrated one: paused, or
            // suspended from the first bad guard tick; the runtime keeps its state
            tm.insert("total_ms", ms(t0));
            let g = g.clone();
            if let Some(st) = self.cams.get_mut(camera) {
                st.prev = None;
            }
            return Ok(self.paused(sh, camera, t, g, tm));
        }
        let (ref_to_cur, cur_to_ref) = match self.guards.get(camera).filter(|g| g.mode() == Mode::Compensated) {
            Some(g) => (Some(g.ref_to_cur), g.cur_to_ref),
            None => (None, I3),
        };
        let gray = luma(rgb);
        let st = self.cams.get_mut(camera).unwrap();
        let (nr, nc) = (h / c.motion_tile, w / c.motion_tile);
        let moved: Vec<[f32; 4]> = match &st.prev {
            Some(p) => grid_boxes(&motion_grid(p, &gray, w, h, c.motion_tile, c.motion_thr), nr, nc, c.motion_tile),
            None => Vec::new(),
        };
        let full = st.k % c.full_every == 0;
        tm.insert("motion_ms", ms(t0));
        // ---- detector + tracker ----
        let g8: Vec<u8> = gray.iter().map(|v| (v * 255.0) as u8).collect();
        let frame = GrayFrame::new(&g8, w, h).map_err(|e| e.to_string())?;
        self.tracker.opts.regions = if full { None } else { Some(self.regions.clone()) };
        {
            let d = &mut self.tracker.detector;
            d.crops = 0;
            d.det_ms = 0.0;
            d.dec_ms = 0.0;
        }
        let quiet = moved.is_empty() && !full;
        let ts = Instant::now();
        let key = camera.to_string();
        let res =
            self.tracker.step_regions(&[(key.clone(), frame)], &|_| quiet, &|_| moved.clone()).map_err(|e| e.to_string())?;
        let step_ms = ms(ts);
        let d = &self.tracker.detector;
        tm.insert("detector_ms", d.det_ms);
        tm.insert("decode_nms_join_ms", d.dec_ms);
        tm.insert("track_ms", (step_ms - d.det_ms - d.dec_ms).max(0.0));
        let crops = d.crops;
        let t1 = Instant::now();
        let mut rows: Vec<(usize, u32, [f32; 4], f32)> = res
            .get(&key)
            .map(|m| {
                m.iter()
                    .filter_map(|(id, f)| {
                        DETECTOR_NAMES.iter().position(|n| *n == f.label).map(|cls| (cls, *id, f.bbox, f.score))
                    })
                    .collect()
            })
            .unwrap_or_default();
        rows.sort_by_key(|r| (r.0, r.1));
        let hi = [w as f32 - 1.0, h as f32 - 1.0, w as f32 - 1.0, h as f32 - 1.0];
        let mut objs: Vec<(Obj, f32)> = Vec::new();
        for (cls, id, bb, sc) in rows {
            let b = [0, 1, 2, 3].map(|i| bb[i].round_ties_even().clamp(0.0, hi[i]) as i64);
            if b[2] > b[0] && b[3] > b[1] {
                let mut oid = obj_id(cls, 0);
                oid.pop();
                objs.push((Obj { id: format!("{oid}{id}"), cls, b }, sc));
            }
        }
        // ---- PPE per track: new tracks now, refresh every ppe_every frames off the full-pass frames ----
        let st = self.cams.get_mut(camera).unwrap();
        let persons: Vec<&Obj> = objs.iter().map(|o| &o.0).filter(|o| o.cls == PERSON).collect();
        let need: Vec<&Obj> = persons
            .iter()
            .copied()
            .filter(|o| match st.ppe.get(&o.id) {
                None => true,
                Some((k, ..)) => st.k % c.ppe_every == 3 && st.k - k >= c.ppe_every,
            })
            .collect();
        let k_now = st.k;
        let boxes: Vec<[i64; 4]> = need.iter().map(|o| o.b).collect();
        let states = sh.ppe_states(rgb, &boxes)?;
        let st = self.cams.get_mut(camera).unwrap();
        for (o, s) in need.iter().zip(states) {
            st.ppe.insert(o.id.clone(), (k_now, s.0, s.1, s.2));
        }
        let live: HashSet<&str> = persons.iter().map(|o| o.id.as_str()).collect();
        st.ppe.retain(|k, _| live.contains(k.as_str()));
        tm.insert("ppe_ms", ms(t1));
        // ---- phone possession: hands on the colour frame every phone.every frames while persons are tracked;
        //      frames without a run give no answers (the bridge's hold covers them) ----
        let tp = Instant::now();
        let mut phone_answers: Vec<Scores> = Vec::new();
        let mut phone_hands = None;
        if let (Some(p), Some(pm)) = (sh.bundle.phone.as_ref(), sh.models.phone.as_mut()) {
            if !persons.is_empty() && st.k % p.every == 1 % p.every {
                let pp: Vec<(String, [i64; 4])> = persons.iter().map(|o| (o.id.clone(), o.b)).collect();
                let run = pm.run(rgb, &pp)?;
                for a in &run.answers {
                    if let Some(v) = a.scores.get(&p.present) {
                        st.phone_p.insert(a.track.clone(), *v as f32);
                    }
                }
                phone_answers = run.answers;
                phone_hands = Some(run.hands);
            }
        }
        st.phone_p.retain(|k, _| live.contains(k.as_str()));
        tm.insert("phone_ms", ms(tp));
        // ---- fire/smoke tiles: a tile_every cadence, motion + active + round-robin share ----
        let t2 = Instant::now();
        let (tr, tc) = (h / ft, w / ft);
        let nt = tr * tc;
        let idx: Vec<usize> = match (&st.tiles, &st.prev) {
            (Some(probs), Some(prev)) => {
                for (m, v) in st.tmoved.iter_mut().zip(motion_grid(prev, &gray, w, h, ft, c.motion_thr)) {
                    *m |= v;
                }
                if st.k % c.tile_every != 2 {
                    Vec::new()
                } else {
                    let per = nt.div_ceil((c.tile_full_every / c.tile_every).max(1) as usize);
                    let j = ((st.k / c.tile_every) as usize * per) % nt;
                    let idx = (0..nt).filter(|&k| st.tmoved[k] || sh.tile_active(&probs[k]) || (k >= j && k < j + per)).collect();
                    st.tmoved.iter_mut().for_each(|m| *m = false);
                    idx
                }
            }
            _ => {
                st.tiles = Some(vec![[0.0; 3]; nt]);
                st.tmoved = vec![false; nt];
                (0..nt).collect()
            }
        };
        if !idx.is_empty() {
            let crops_t = canvas_tiles(rgb, ft, sh.bundle.fire.hw, &idx);
            let p = sh.tile_probs(&crops_t)?;
            let st = self.cams.get_mut(camera).unwrap();
            let probs = st.tiles.as_mut().unwrap();
            for (k, v) in idx.iter().zip(p) {
                probs[*k] = v;
            }
        }
        let st = self.cams.get_mut(camera).unwrap();
        let b = &sh.bundle;
        let tiles: Vec<((usize, usize), Tile)> = st
            .tiles
            .as_ref()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(k, p)| ((k / tc, k % tc), tile_state(p, &b.fire.cal, b.routing.tile_unc_ratio)))
            .collect();
        tm.insert("tiles_ms", ms(t2));
        // ---- fusion -> routing -> runtime ----
        let t3 = Instant::now();
        let site = self.sites.get(camera);
        let mut geometry = b.geometry.clone();
        if let Some(p) = site.and_then(|s| s.px_per_metre) {
            geometry.px_per_metre = p;
        }
        let lens = site.and_then(|s| s.lens);
        // boxes for the deck lookup: raw, or (lens) undistorted after the guard's compensation
        let mut grounded: Vec<vg360_core::geometry::IBox> = objs.iter().map(|o| o.0.b).collect();
        let zones = match site.and_then(|s| s.camera.as_ref()) {
            Some((cam, (cw, ch))) => {
                // calibrated: deck zones (mm); a compensated move composes the ground map with H^-1
                let (sx, sy) = (w as f64 / *cw as f64, h as f64 / *ch as f64);
                geometry.deck = match &lens {
                    Some(l) => {
                        for (g, o) in grounded.iter_mut().zip(&objs) {
                            *g = l.undistort_ibox(&o.0.b, &cur_to_ref, sx, sy);
                        }
                        deck_map(cam, sx, sy, &I3)
                    }
                    None => deck_map(cam, sx, sy, &cur_to_ref),
                };
                site.map(|s| s.zones.clone()).unwrap_or_default()
            }
            None => {
                let z = match site {
                    Some(s) if !s.zones.is_empty() => s.zones.clone(),
                    _ => b.camera_zones(w, h)?,
                };
                match ref_to_cur {
                    // image zones follow the view through H
                    Some(hm) => z
                        .iter()
                        .map(|z| {
                            let poly: Vec<(i64, i64)> = z
                                .poly
                                .iter()
                                .map(|&(x, y)| {
                                    let (u, v) = apply(&hm, x as f64, y as f64);
                                    (u.round() as i64, v.round() as i64)
                                })
                                .collect();
                            Zone::new(&z.id, &z.noun, &poly)
                        })
                        .collect::<std::result::Result<Vec<_>, _>>()?,
                    None => z,
                }
            }
        };
        geometry.zone_near = sh.merged.zone_near.clone();
        // person-down: 3-D pose of each person on the deck (calibrated cameras only)
        let mut poses: HashMap<String, FallPose> = HashMap::new();
        if let Some((cam, (cw, ch))) = site.and_then(|s| s.camera.as_ref()) {
            let (sx, sy) = (w as f64 / *cw as f64, h as f64 / *ch as f64);
            let falls = self.falls.entry(camera.to_string()).or_default();
            for o in &persons {
                // the box in the calibration view: through the guard's H^-1 (feet mapped, width kept, so a
                // rotated view does not inflate it), then to calibration pixels
                let r = to_reference(&cur_to_ref, o.b.map(|v| v as f64));
                let mut bx = [r[0] / sx, r[1] / sy, r[2] / sx, r[3] / sy];
                if let Some(l) = &lens {
                    match l.undistort_box_cal(bx) {
                        Some(u) => bx = u,
                        None => continue,
                    }
                }
                if let Some((_, head_z, tilt, _)) = vg360_scene::scene::box_geometry(cam, bx) {
                    poses.insert(o.id.clone(), falls.step(&o.id, t, head_z, tilt));
                }
            }
            let live: HashSet<String> = persons.iter().map(|o| o.id.clone()).collect();
            falls.retain(&|k| live.contains(k));
        }
        let extras = Extras {
            signals: self.signals.clone(),
            fallen: poses.iter().filter(|(_, p)| p.fallen).map(|(k, _)| k.clone()).collect(),
        };
        let ppe: Vec<(String, Ppe)> = persons.iter().map(|o| (o.id.clone(), st.ppe[&o.id].1.clone())).collect();
        let plain: Vec<Obj> = objs.iter().zip(&grounded).map(|(o, g)| Obj { b: *g, ..o.0.clone() }).collect();
        let fz = build_merged_frame(&plain, &ppe, &tiles, &zones, &geometry, &sh.merged, camera, t, &HashSet::new(), &extras);
        let decision = route(&fz.frame, &fz.unc, &sh.merged.rules, sh.merged.route_cap);
        let mut rf = decision.runtime_frame.clone();
        rf.t = t;
        for sg in &self.signals {
            rf.objects.push(vg360_core::iogp_runtime::reference::Object {
                id: sg.clone(),
                signal: Some(sg.clone()),
                ..Default::default()
            });
        }
        let mut scored_issues = Vec::new();
        if let Some(br) = st.bridge.as_mut() {
            let ids: Vec<&str> = persons.iter().map(|o| o.id.as_str()).collect();
            scored_issues = br.apply(&mut rf, t, &ids, &phone_answers);
        }
        let events = st.rt.step(&rf);
        let scored: Vec<Evidence> = match &st.bridge {
            Some(br) => events.iter().flat_map(|e| br.evidence_for(&e.rule, &e.subject).into_iter().cloned()).collect(),
            None => Vec::new(),
        };
        tm.insert("symbolic_runtime_ms", ms(t3));
        tm.insert("total_ms", ms(t0));
        let mut ppe_out = BTreeMap::new();
        for hf in &fz.helmets {
            let (_, s, ph, pv) = &st.ppe[&hf.person];
            ppe_out.insert(
                hf.person.clone(),
                PpeOut {
                    hardhat: s.hardhat,
                    vest: s.vest,
                    helmet_fused: hf.fused,
                    helmet_sources: [("crop", hf.crop.as_str().to_string()), ("detector", hf.detector.to_string())]
                        .into_iter()
                        .collect(),
                    p_hardhat: ph.clone(),
                    p_vest: pv.clone(),
                    goggles: s.goggles,
                },
            );
        }
        st.prev = Some(gray);
        st.k += 1;
        Ok(CameraResult {
            tracks: objs
                .iter()
                .zip(&grounded)
                .map(|((o, s), g)| Track {
                    id: o.id.clone(),
                    cls: CLASS_NAMES[o.cls],
                    b: o.b,
                    score: *s,
                    inside: fz.frame.facts.iter().filter(|f| f.0 == "in" && f.1 == o.id).map(|f| f.2.clone()).collect(),
                    deck_m: geometry.deck.as_ref().and_then(|m| m.foot(g)).map(|(x, y)| [x as f64 / 1000.0, y as f64 / 1000.0]),
                    pose: poses.get(&o.id).copied(),
                })
                .collect(),
            ppe: ppe_out,
            tiles: tiles
                .into_iter()
                .filter(|(_, v)| v.state != TileState::None)
                .map(|((r, c), v)| (format!("r{r}c{c}"), v))
                .collect(),
            decision,
            events,
            crops,
            full_pass: full,
            tiles_classified: idx.len(),
            timing: tm,
            guard,
            phone: st.phone_p.iter().map(|(k, v)| (k.clone(), *v)).collect(),
            phone_hands,
            scored,
            scored_issues,
        })
    }
}
