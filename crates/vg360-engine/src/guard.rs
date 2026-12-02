//! Camera guard per camera (test_clifford's `vg360-guard`, pure Rust, no OpenCV): is the view still the
//! reference view the zones and the deck calibration were drawn on?
//!
//! * The first `ref_frames` frames become the reference (only background points that stay put across
//!   them are kept), saved to `<state>/reference/<camera>.png` and reloaded on restart, so a camera that
//!   was knocked while the server was down is still caught. `reset_reference` re-captures it.
//! * Every `every` frames the live view is matched to the reference (features -> ratio test -> robust
//!   homography H, reference -> current). The guard's state machine (hold times, hysteresis, median of the
//!   last fixes) turns the measurements into OK / MOVED / BLOCKED / VIEW LOST / REALIGNING.
//! * Analytics mode, as test_clifford's `vg360-pipeline` (`CameraWorker::guard_tick`): `Aligned` (zones and
//!   calibration as drawn), `Compensated` (a small measured move, on the raw fix AND the guard's smoothed
//!   pose: zones are carried through H, the deck map through H^-1, so rules keep working while the
//!   technician alarm asks for the camera to be re-aimed), or `Paused` (the move is too large to trust, or
//!   the view is blocked or lost: no detections, no rules). A failed tick never replaces the last good
//!   compensation matrices.
//! * `suspended`: analytics stop from the first bad tick ("lens blocked", "view not recognised"), and after
//!   Blocked / ViewLost / a stalled stream they resume only once the guard has confirmed the view again
//!   ("view not yet confirmed"), while the alarm status follows the hold times.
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

/// The pose is small enough to compensate (inliers are checked separately).
pub fn within(l: &CompLimits, p: &Pose) -> bool {
    p.dx.abs() <= l.max_shift
        && p.dy.abs() <= l.max_shift
        && p.angle.abs() <= l.max_rot_deg
        && (p.scale - 1.0).abs() <= l.max_scale
}

/// The aligner's H (reference -> live, analysis resolution) lifted to full-resolution pixels of a frame
/// `img_w` wide: `(ref_to_cur, cur_to_ref)` = `(S^-1 H S, (S^-1 H S)^-1)` with `s = ANALYSIS_W / img_w`.
/// None when it is singular or any entry of either matrix is not finite.
pub fn lift(h: &M3, img_w: usize) -> Option<(M3, M3)> {
    let s = ANALYSIS_W as f64 / img_w as f64;
    let sm: M3 = [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, 1.0]];
    let si: M3 = [[1.0 / s, 0.0, 0.0], [0.0, 1.0 / s, 0.0], [0.0, 0.0, 1.0]];
    let f = mul(&si, &mul(h, &sm));
    let b = invert(&f)?;
    let finite = |m: &M3| m.iter().flatten().all(|v| v.is_finite());
    (finite(&f) && finite(&b)).then_some((f, b))
}

/// Map a live-image box `[x1, y1, x2, y2]` into reference pixels through `cur_to_ref` without inflating it
/// under rotation (test_clifford's `CameraWorker::to_reference`). x: the mapped feet (bottom centre) at the
/// original width. y: the vertical extent of the mapped corners (head row = higher top corner, feet row =
/// lower bottom corner); it exceeds the true height by only ~1 % per 1.5 degrees of rotation.
pub fn to_reference(cur_to_ref: &M3, b: [f64; 4]) -> [f64; 4] {
    let [x1, y1, x2, y2] = b;
    let (xc, w) = ((x1 + x2) / 2.0, x2 - x1);
    let c = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)].map(|(x, y)| apply(cur_to_ref, x, y));
    let foot = apply(cur_to_ref, xc, y2);
    [foot.0 - w / 2.0, c[0].1.min(c[1].1), foot.0 + w / 2.0, c[2].1.max(c[3].1)]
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
    /// why no analytics run on this frame, although the alarm may not be raised yet: "lens blocked",
    /// "view not recognised", "view not yet confirmed" (after Blocked / ViewLost / a stall, until the guard
    /// confirms the view again) or "stream stalled". None: analytics may run (unless `mode` is Paused).
    pub suspended: Option<&'static str>,
    pub pose: Option<Pose>,
    /// median of the guard's last fixes (what the status and the compensation decision follow)
    pub smoothed_pose: Option<Pose>,
    pub inliers: i32,
    /// the reference frame's corners in current pixels (the blue box the technician follows)
    pub ref_box: Option<[[f64; 2]; 4]>,
    pub guidance: Vec<String>,
    pub reference_ready: bool,
}

impl GuardOut {
    /// Detections, zones and rules may run on this frame (not suspended, not paused).
    pub fn analytics(&self) -> bool {
        self.suspended.is_none() && self.mode != Mode::Paused
    }
}

pub struct CamGuard {
    cfg: GuardCfg,
    path: Option<PathBuf>,
    aligner: Aligner,
    guard: Guard,
    mode: Mode,
    suspended: Option<&'static str>,
    refs: Vec<Bgr>,
    ready: bool,
    frame_no: u64,
    last: Option<Measure>,
    /// reference -> current and current -> reference, full-resolution pixels. Identity while Aligned, the
    /// lifted H while Compensated; while Paused, the last good matrices (a failed tick never resets them).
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
            suspended: None,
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

    /// Forget the reference and capture a new one from the next `ref_frames` frames (after re-aiming a
    /// camera, or when its calibration changed): deletes the saved `<state>/reference/<camera>.png`, resets
    /// the guard's state machine, and sets mode Aligned with identity matrices.
    pub fn reset_reference(&mut self) {
        if let Some(p) = &self.path {
            let _ = std::fs::remove_file(p);
        }
        self.refs.clear();
        self.ready = false;
        self.guard.reset();
        self.mode = Mode::Aligned;
        self.suspended = None;
        self.frame_no = 0;
        self.last = None;
        self.ref_to_cur = I3;
        self.cur_to_ref = I3;
    }

    /// The stream delivered no frame for longer than any hold time: the view is lost now (no hold time),
    /// analytics pause, and they resume only after the guard confirms the view again. The next frame is
    /// measured at once; a reference capture in progress starts again. The matrices are kept.
    pub fn stream_stalled(&mut self, t: f64) {
        self.guard.stream_lost(t);
        self.mode = Mode::Paused;
        self.suspended = Some("stream stalled");
        self.refs.clear();
        self.frame_no = 0;
        self.last = None;
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Why analytics are suspended (see [`GuardOut::suspended`]).
    pub fn suspended(&self) -> Option<&'static str> {
        self.suspended
    }

    pub fn status(&self) -> Status {
        self.guard.status
    }

    /// A reference is in place (false while one is being captured).
    pub fn reference_ready(&self) -> bool {
        self.ready
    }

    /// Mode and, unless Paused, the `(ref_to_cur, cur_to_ref)` matrices for a fix (`m.ok`). Aligned only if
    /// the raw pose and the guard's smoothed pose both are; Compensated only if both are within the limits,
    /// the fix has `min_inliers`, and the lifted matrices are finite. Paused otherwise.
    fn decide(&self, m: &Measure, smoothed: &Pose, img_w: usize) -> (Mode, Option<(M3, M3)>) {
        let l = &self.cfg.limits;
        if is_aligned(&m.pose) && is_aligned(smoothed) {
            return (Mode::Aligned, Some((I3, I3)));
        }
        if within(l, &m.pose) && within(l, smoothed) && m.inliers >= l.min_inliers {
            if let Some(f) = lift(&m.h, img_w) {
                return (Mode::Compensated, Some(f));
            }
        }
        (Mode::Paused, None)
    }

    /// One guard measurement: status, analytics suspension, mode and compensation matrices.
    fn tick(&mut self, img: &Bgr, t: f64) {
        let m = self.aligner.measure(img);
        let obs = if m.blocked {
            Observation::Blocked
        } else if m.ok {
            Observation::Fix(m.pose, m.inliers)
        } else {
            Observation::NoFix
        };
        self.guard.step(t, obs);
        // the first bad tick stops analytics at once; the alarm status follows the hold times. After
        // Blocked / ViewLost they resume only once the guard has confirmed the view, never on the first fix.
        self.suspended = if m.blocked {
            Some("lens blocked")
        } else if !m.ok {
            Some("view not recognised")
        } else if !self.guard.view_confirmed() {
            Some("view not yet confirmed")
        } else {
            None
        };
        if m.ok {
            let sp = self.guard.smoothed_pose().unwrap_or(m.pose);
            let (mode, mats) = self.decide(&m, &sp, img.w);
            self.mode = mode;
            // only ever replaced by a valid fit: Paused keeps the last good matrices
            if let Some((f, b)) = mats {
                self.ref_to_cur = f;
                self.cur_to_ref = b;
            }
        } else if matches!(self.guard.status, Status::Blocked | Status::ViewLost) {
            // blocked / lost pause once the guard has confirmed it (its hold time), like the alarm
            self.mode = Mode::Paused;
        }
        self.last = Some(m);
    }

    /// One frame. Returns the guard's view of this camera; [`GuardOut::analytics`] says whether analytics may run.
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
                // a new reference defines the view: nothing measured against an older one carries over
                self.guard.reset();
                self.mode = Mode::Aligned;
                self.suspended = None;
                self.frame_no = 0;
                self.last = None;
                self.ref_to_cur = I3;
                self.cur_to_ref = I3;
            }
            return GuardOut {
                label: "CAPTURING REFERENCE",
                status: Status::Ok,
                mode: Mode::Aligned,
                suspended: None,
                pose: None,
                smoothed_pose: None,
                inliers: 0,
                ref_box: None,
                guidance: vec![],
                reference_ready: false,
            };
        }
        if self.frame_no % self.cfg.every.max(1) == 0 {
            self.tick(&img, t);
        }
        self.frame_no += 1;
        let (pose, inliers, ref_box) =
            self.last.as_ref().map_or((None, 0, None), |m| (m.ok.then_some(m.pose), m.inliers, m.ok.then_some(m.boxq)));
        GuardOut {
            label: self.guard.status.label(),
            status: self.guard.status,
            mode: self.mode,
            suspended: self.suspended,
            guidance: pose.map(|p| guidance(&p)).unwrap_or_default(),
            pose,
            smoothed_pose: self.guard.smoothed_pose(),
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
