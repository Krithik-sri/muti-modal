//! Camera guard per camera (test_clifford's `vg360-guard`, pure Rust, no OpenCV): is the view still the
//! reference view the zones and the deck calibration were drawn on?
//!
//! * The first `ref_frames` frames become the reference (only background points that stay put across
//!   them are kept), saved to `<state>/reference/<camera>.png` and reloaded on restart, so a camera that
//!   was knocked while the server was down is still caught. `reset_reference` re-captures it.
//! * Every `every` frames the live view is matched to the reference (features -> ratio test -> robust
//!   homography H, reference -> current). The guard's state machine (hold times, hysteresis) turns the
//!   measurements into OK / MOVED / BLOCKED / VIEW LOST / REALIGNING.
//! * Analytics mode, as test_clifford's `vg360-pipeline`: `Aligned` (zones and calibration as drawn),
//!   `Compensated` (a small measured move: zones are carried through H, the deck map through H^-1, so
//!   rules keep working while the technician alarm asks for the camera to be re-aimed), or `Paused`
//!   (the move is too large to trust, or the view is blocked or lost: no detections, no rules).
use serde::Serialize;
use std::path::PathBuf;
use vg360_core::imageops::Rgb;
use vg360_guard::aligner::{Aligner, Measure};
use vg360_guard::config::{ANALYSIS_W, CONFIRM_INLIERS};
use vg360_guard::policy::{guidance, is_aligned, Guard, Observation, Pose, Status};
use vg360_vision::img::Bgr;
use vg360_vision::robust::{invert, mul};

pub type M3 = [[f64; 3]; 3];
pub const I3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Mode {
    Aligned,
    Compensated,
    Paused,
}

/// How far a moved camera may be before its calibration is no longer trusted, even with compensation.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct CompLimits {
    pub max_shift: f64,
    pub max_rot_deg: f64,
    pub max_scale: f64,
    pub min_inliers: i32,
}

impl Default for CompLimits {
    fn default() -> Self {
        CompLimits { max_shift: 0.08, max_rot_deg: 5.0, max_scale: 0.06, min_inliers: CONFIRM_INLIERS }
    }
}

#[derive(Clone, Debug)]
pub struct GuardCfg {
    /// measure every this many frames (at 5 fps, 5 = once a second)
    pub every: u64,
    /// frames that make the reference
    pub ref_frames: usize,
    pub limits: CompLimits,
    /// where references are kept (None: in memory only)
    pub state_dir: Option<PathBuf>,
}

impl Default for GuardCfg {
    fn default() -> Self {
        GuardCfg { every: 5, ref_frames: 5, limits: CompLimits::default(), state_dir: None }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct GuardOut {
    /// "POSITION CORRECT", "CAMERA MOVED", "CAMERA BLOCKED", "VIEW LOST", "REALIGNING", or "CAPTURING REFERENCE"
    pub label: &'static str,
    pub status: Status,
    pub mode: Mode,
    pub pose: Option<Pose>,
    pub inliers: i32,
    /// the reference frame's corners in current pixels (the blue box the technician follows)
    pub ref_box: Option<[[f64; 2]; 4]>,
    pub guidance: Vec<String>,
    pub reference_ready: bool,
}

pub struct CamGuard {
    cfg: GuardCfg,
    path: Option<PathBuf>,
    aligner: Aligner,
    guard: Guard,
    mode: Mode,
    refs: Vec<Bgr>,
    ready: bool,
    frame_no: u64,
    last: Option<Measure>,
    /// reference -> current and current -> reference, full-resolution pixels (identity unless Compensated)
    pub ref_to_cur: M3,
    pub cur_to_ref: M3,
}

fn bgr(rgb: &Rgb) -> Bgr {
    let mut d = rgb.data.clone();
    for p in d.chunks_exact_mut(3) {
        p.swap(0, 2);
    }
    Bgr::from_raw(rgb.w, rgb.h, d)
}

fn safe(name: &str) -> String {
    name.chars().map(|c| if c.is_ascii_alphanumeric() || "-_.".contains(c) { c } else { '_' }).collect()
}

impl CamGuard {
    pub fn new(camera: &str, cfg: GuardCfg) -> CamGuard {
        let path = cfg.state_dir.as_ref().map(|d| d.join("reference").join(format!("{}.png", safe(camera))));
        let mut g = CamGuard {
            cfg,
            path,
            aligner: Aligner::new(),
            guard: Guard::default(),
            mode: Mode::Aligned,
            refs: Vec::new(),
            ready: false,
            frame_no: 0,
            last: None,
            ref_to_cur: I3,
            cur_to_ref: I3,
        };
        if let Some(img) = g.path.as_ref().filter(|p| p.exists()).and_then(|p| Bgr::load(p).ok()) {
            g.aligner.set_reference(&img, &[], None);
            g.ready = true;
        }
        g
    }

    /// Forget the reference and capture a new one from the next frames (after re-aiming a camera).
    pub fn reset_reference(&mut self) {
        if let Some(p) = &self.path {
            let _ = std::fs::remove_file(p);
        }
        self.refs.clear();
        self.ready = false;
        self.guard = Guard::default();
        self.mode = Mode::Aligned;
        self.last = None;
        self.ref_to_cur = I3;
        self.cur_to_ref = I3;
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    fn decide(&self, m: &Measure, img_w: usize) -> (Mode, M3, M3) {
        let l = &self.cfg.limits;
        if !m.ok {
            return (Mode::Paused, I3, I3);
        }
        let p = &m.pose;
        if is_aligned(p) {
            return (Mode::Aligned, I3, I3);
        }
        let ok = p.dx.abs() <= l.max_shift
            && p.dy.abs() <= l.max_shift
            && p.angle.abs() <= l.max_rot_deg
            && (p.scale - 1.0).abs() <= l.max_scale
            && m.inliers >= l.min_inliers;
        if !ok {
            return (Mode::Paused, I3, I3);
        }
        // the aligner's H is reference -> live at analysis resolution: lift to full resolution
        let s = ANALYSIS_W as f64 / img_w as f64;
        let sm: M3 = [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, 1.0]];
        let si: M3 = [[1.0 / s, 0.0, 0.0], [0.0, 1.0 / s, 0.0], [0.0, 0.0, 1.0]];
        let ref_to_cur = mul(&si, &mul(&m.h, &sm));
        match invert(&ref_to_cur) {
            Some(cur_to_ref) => (Mode::Compensated, ref_to_cur, cur_to_ref),
            None => (Mode::Paused, I3, I3),
        }
    }

    /// One frame. Returns the guard's view of this camera; `mode` says whether analytics may run.
    pub fn step(&mut self, rgb: &Rgb, t: f64) -> GuardOut {
        let img = bgr(rgb);
        if !self.ready {
            self.refs.push(img);
            if self.refs.len() >= self.cfg.ref_frames.max(1) {
                self.aligner.set_reference(&self.refs[0], &self.refs[1..], None);
                if let Some(p) = &self.path {
                    if let Some(d) = p.parent() {
                        let _ = std::fs::create_dir_all(d);
                    }
                    let _ = self.refs[0].save(p);
                }
                self.refs.clear();
                self.ready = true;
            }
            return GuardOut {
                label: "CAPTURING REFERENCE",
                status: Status::Ok,
                mode: Mode::Aligned,
                pose: None,
                inliers: 0,
                ref_box: None,
                guidance: vec![],
                reference_ready: false,
            };
        }
        if self.frame_no % self.cfg.every.max(1) == 0 {
            let m = self.aligner.measure(&img);
            let obs = if m.blocked {
                Observation::Blocked
            } else if m.ok {
                Observation::Fix(m.pose)
            } else {
                Observation::NoFix
            };
            self.guard.step(t, obs);
            let (mode, f, b) = self.decide(&m, img.w);
            // blocked / lost only pause once the guard has confirmed it (its hold time), like the alarm
            self.mode = match (mode, self.guard.status) {
                (Mode::Paused, Status::Ok) if !m.ok => self.mode,
                _ => mode,
            };
            match self.mode {
                Mode::Compensated => {
                    self.ref_to_cur = f;
                    self.cur_to_ref = b;
                }
                Mode::Aligned => {
                    self.ref_to_cur = I3;
                    self.cur_to_ref = I3;
                }
                Mode::Paused => {}
            }
            self.last = Some(m);
        }
        self.frame_no += 1;
        let (pose, inliers, ref_box) =
            self.last.as_ref().map_or((None, 0, None), |m| (m.ok.then_some(m.pose), m.inliers, m.ok.then_some(m.boxq)));
        GuardOut {
            label: self.guard.status.label(),
            status: self.guard.status,
            mode: self.mode,
            guidance: pose.map(|p| guidance(&p)).unwrap_or_default(),
            pose,
            inliers,
            ref_box,
            reference_ready: true,
        }
    }
}

/// Apply a homography to a pixel.
pub fn apply(h: &M3, x: f64, y: f64) -> (f64, f64) {
    let w = h[2][0] * x + h[2][1] * y + h[2][2];
    ((h[0][0] * x + h[0][1] * y + h[0][2]) / w, (h[1][0] * x + h[1][1] * y + h[1][2]) / w)
}
