//! Calibration guard (notebook sections 10–11 and 21.2): the camera calibration lifecycle (the Lean 4
//! model in `proofs/Calibration.lean`), the 5-class tamper classifier (features of a frame against the
//! calibration reference, softmax trained with SAM in the notebook), the metric deck-shift test (how far a
//! measured camera rotation moves the deck mapping), and the k-consecutive debounce (Lean `count`).
use crate::geom::{backproject_ground, percentile, project, Cam, M3, V2, V3};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------- lifecycle (mirrors the Lean model)

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum CalState {
    Ok,
    Degraded,
    Invalid,
}

impl CalState {
    pub fn rank(self) -> u8 {
        match self {
            CalState::Ok => 0,
            CalState::Degraded => 1,
            CalState::Invalid => 2,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            CalState::Ok => "OK",
            CalState::Degraded => "DEGRADED",
            CalState::Invalid => "INVALID",
        }
    }
}

/// Drift score (thousandths) → state (Lean `classify`; monotone: `classify_monotone`).
pub fn classify(degraded_at: u32, invalid_at: u32, d: u32) -> CalState {
    if invalid_at <= d {
        CalState::Invalid
    } else if degraded_at <= d {
        CalState::Degraded
    } else {
        CalState::Ok
    }
}

/// Lean `worse`.
pub fn worse(a: CalState, b: CalState) -> CalState {
    if b.rank() <= a.rank() {
        a
    } else {
        b
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lifecycle {
    pub state: CalState,
    /// a calibration has been proposed and awaits an engineer's confirmation
    pub pending: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ev {
    Observe(CalState),
    Propose,
    Confirm,
}

impl Lifecycle {
    /// Lean `step`. An INVALID observation (camera moved) also voids a pending proposal: a calibration
    /// proposed before the camera moved can never be confirmed afterwards.
    pub fn step(self, e: Ev) -> Lifecycle {
        match e {
            Ev::Observe(s) => Lifecycle { state: worse(self.state, s), pending: self.pending && s != CalState::Invalid },
            Ev::Propose => Lifecycle { pending: true, ..self },
            Ev::Confirm => {
                if self.pending {
                    Lifecycle { state: CalState::Ok, pending: false }
                } else {
                    self
                }
            }
        }
    }
}

/// Lean `mayEmitZoneAlert`: zone alerts are suppressed while INVALID.
pub fn may_emit_zone_alert(s: CalState) -> bool {
    s != CalState::Invalid
}

// ---------------------------------------------------------------- tamper classifier

pub const CLASSES: [&str; 5] = ["OK", "SHIFTED", "OCCLUDED", "DEFOCUSED", "VIEW_LOST"];
/// Tamper analysis resolution (the tamper notebook's W × H).
pub const TW: usize = 640;
pub const TH: usize = 360;

/// Gray image (row-major).
#[derive(Clone)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub d: Vec<u8>,
}

impl Gray {
    /// OpenCV INTER_AREA-like box downscale (any factor).
    pub fn resize_area(&self, w: usize, h: usize) -> Gray {
        let g = vg360_vision::img::Gray { w: self.w, h: self.h, data: self.d.clone() }.resize_area(w, h);
        Gray { w: g.w, h: g.h, d: g.data }
    }
    fn vision(&self) -> vg360_vision::img::Gray {
        vg360_vision::img::Gray { w: self.w, h: self.h, data: self.d.clone() }
    }
}

/// Variance of the Laplacian of the normalised half-resolution image (`lap_sharp`): pyrDown (5-tap
/// Gaussian, BORDER_REFLECT_101), standardise, 4-neighbour Laplacian, variance.
pub fn lap_sharp(g: &Gray) -> f64 {
    let k = [1.0, 4.0, 6.0, 4.0, 1.0];
    let refl = |i: isize, n: isize| -> usize {
        let mut i = i;
        if i < 0 {
            i = -i;
        }
        if i >= n {
            i = 2 * n - 2 - i;
        }
        i.clamp(0, n - 1) as usize
    };
    let (w, h) = (g.w as isize, g.h as isize);
    let (w2, h2) = (((g.w + 1) / 2), ((g.h + 1) / 2));
    let mut tmp = vec![0f64; g.w * h2];
    for y in 0..h2 {
        for x in 0..g.w {
            let mut a = 0.0;
            for (i, kv) in k.iter().enumerate() {
                a += kv * g.d[refl(2 * y as isize + i as isize - 2, h) * g.w + x] as f64;
            }
            tmp[y * g.w + x] = a / 16.0;
        }
    }
    let mut p = vec![0f64; w2 * h2];
    for y in 0..h2 {
        for x in 0..w2 {
            let mut a = 0.0;
            for (i, kv) in k.iter().enumerate() {
                a += kv * tmp[y * g.w + refl(2 * x as isize + i as isize - 2, w)];
            }
            p[y * w2 + x] = a / 16.0;
        }
    }
    let n = p.len() as f64;
    let mean = p.iter().sum::<f64>() / n;
    let sd = (p.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
    p.iter_mut().for_each(|v| *v = (*v - mean) / (sd + 1e-6));
    let at = |x: isize, y: isize| p[refl(y, h2 as isize) * w2 + refl(x, w2 as isize)];
    let mut lap = Vec::with_capacity(p.len());
    for y in 0..h2 as isize {
        for x in 0..w2 as isize {
            lap.push(at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - 4.0 * at(x, y));
        }
    }
    let m = lap.iter().sum::<f64>() / lap.len() as f64;
    lap.iter().map(|v| (v - m).powi(2)).sum::<f64>() / lap.len() as f64
}

/// Share of 20-px tiles whose standard deviation is below 0.12 of the frame's (`flat_frac`).
pub fn flat_frac(g: &Gray) -> f64 {
    let t = 20;
    let (hh, ww) = (g.h - g.h % t, g.w - g.w % t);
    let n = (hh * ww) as f64;
    let mean = (0..hh).flat_map(|y| (0..ww).map(move |x| (x, y))).map(|(x, y)| g.d[y * g.w + x] as f64).sum::<f64>() / n;
    let gsd =
        ((0..hh).flat_map(|y| (0..ww).map(move |x| (x, y))).map(|(x, y)| (g.d[y * g.w + x] as f64 - mean).powi(2)).sum::<f64>()
            / n)
            .sqrt();
    let (mut flat, mut tiles) = (0, 0);
    for ty in 0..hh / t {
        for tx in 0..ww / t {
            let vals: Vec<f64> = (0..t)
                .flat_map(|y| (0..t).map(move |x| (x, y)))
                .map(|(x, y)| g.d[(ty * t + y) * g.w + tx * t + x] as f64)
                .collect();
            let m = vals.iter().sum::<f64>() / vals.len() as f64;
            let sd = (vals.iter().map(|v| (v - m).powi(2)).sum::<f64>() / vals.len() as f64).sqrt();
            if sd / (gsd + 1e-6) < 0.12 {
                flat += 1;
            }
            tiles += 1;
        }
    }
    flat as f64 / tiles.max(1) as f64
}

fn mean(g: &Gray) -> f64 {
    g.d.iter().map(|&v| v as f64).sum::<f64>() / g.d.len() as f64
}

/// The calibration reference the guard compares against (640 × 360).
pub struct Reference {
    pub img: Gray,
    keys: Vec<[f64; 2]>,
    desc: Vec<vg360_vision::features::Desc>,
    pub sharp: f64,
    pub flat: f64,
    pub mean: f64,
}

fn detector() -> vg360_vision::features::Detector {
    vg360_vision::features::Detector { max_keys: 1500, ..Default::default() }
}

impl Reference {
    pub fn new(img: Gray) -> Reference {
        let (k, desc) = detector().detect(&img.vision(), |_, _| true);
        Reference {
            keys: k.iter().map(|k| [k.x as f64, k.y as f64]).collect(),
            desc,
            sharp: lap_sharp(&img),
            flat: flat_frac(&img),
            mean: mean(&img),
            img,
        }
    }
}

pub const FEAT_NAMES: [&str; 7] =
    ["log_inliers", "inlier_ratio", "log_disp", "log_sharp_ratio", "flat_delta", "log_brightness", "log_matches"];

/// Largest displacement of the frame corners under H (`corner_disp`).
pub fn corner_disp(h: &M3, w: usize, hh: usize) -> f64 {
    [[0.0, 0.0], [(w - 1) as f64, 0.0], [(w - 1) as f64, (hh - 1) as f64], [0.0, (hh - 1) as f64]]
        .iter()
        .map(|c| {
            let q = h * V3::new(c[0], c[1], 1.0);
            (q[0] / q[2] - c[0]).hypot(q[1] / q[2] - c[1])
        })
        .fold(0.0, f64::max)
}

/// Features of a frame against the reference, and the reference → frame homography when found. The
/// matcher is the camera guard's (pure-Rust FAST/BRIEF, ratio test, MSAC homography) in place of the
/// notebook's ORB + RANSAC: the geometric features are on the same scale but not bit-identical, which is
/// why the classifier's MCC must be re-measured on site footage before it gates anything.
pub fn features(r: &Reference, img: &Gray) -> ([f64; 7], Option<M3>) {
    let (keys, desc) = detector().detect(&img.vision(), |_, _| true);
    let (mut n_m, mut n_in, mut ratio, mut disp, mut hm) = (0usize, 0usize, 0.0, 1e3, None);
    if keys.len() >= 8 && !r.desc.is_empty() {
        let m = vg360_vision::features::ratio_match(&r.desc, &desc, 0.8);
        n_m = m.len();
        if n_m >= 12 {
            let src: Vec<[f64; 2]> = m.iter().map(|x| r.keys[x.query]).collect();
            let dst: Vec<[f64; 2]> = m.iter().map(|x| [keys[x.train].x as f64, keys[x.train].y as f64]).collect();
            if let Some(f) = vg360_vision::robust::fit(vg360_vision::robust::Model::Homography, &src, &dst, 2.0, 2000, 0.999) {
                n_in = f.n_inliers;
                ratio = n_in as f64 / n_m as f64;
                if n_in >= 8 {
                    let h = M3::from_fn(|i, j| f.model[i][j]);
                    disp = corner_disp(&h, img.w, img.h).min(1e3);
                    hm = Some(h);
                }
            }
        }
    }
    let x = [
        (n_in as f64).ln_1p(),
        ratio,
        disp.ln_1p(),
        (lap_sharp(img) / r.sharp).ln(),
        flat_frac(img) - r.flat,
        ((mean(img) + 1.0) / (r.mean + 1.0)).ln(),
        (n_m as f64).ln_1p(),
    ];
    (x, hm)
}

/// The notebook's rule baseline (used when no trained model is given).
pub fn rules(x: &[f64; 7]) -> usize {
    let (log_in, ratio, log_disp, log_sh, flat_d) = (x[0], x[1], x[2], x[3], x[4]);
    if flat_d > 0.25 {
        2
    } else if log_sh < 0.35f64.ln() {
        3
    } else if log_in < 20f64.ln_1p() || ratio < 0.12 {
        4
    } else if log_disp.exp_m1() > 6.0 {
        1
    } else {
        0
    }
}

/// Softmax classifier trained in the notebook (`train_tamper_classifier`, SAM): x' = (x − μ)/σ,
/// class = argmax [x', 1] · W.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TamperModel {
    pub classes: Vec<String>,
    pub mu: Vec<f64>,
    pub sd: Vec<f64>,
    /// (d + 1) × K
    #[serde(rename = "W")]
    pub w: Vec<Vec<f64>>,
    #[serde(default = "k3")]
    pub k_debounce: u32,
    #[serde(default)]
    pub report: serde_json::Value,
}

fn k3() -> u32 {
    3
}

impl TamperModel {
    pub fn predict(&self, x: &[f64; 7]) -> usize {
        let z: Vec<f64> = (0..7).map(|i| (x[i] - self.mu[i]) / self.sd[i]).chain([1.0]).collect();
        let k = self.w[0].len();
        (0..k)
            .max_by(|&a, &b| {
                let sa: f64 = z.iter().zip(&self.w).map(|(v, row)| v * row[a]).sum();
                let sb: f64 = z.iter().zip(&self.w).map(|(v, row)| v * row[b]).sum();
                sa.total_cmp(&sb)
            })
            .unwrap_or(0)
    }
}

/// Camera rotates by `rd` about its centre but the stored calibration is used: the 90th percentile of
/// how far each visible deck point's mapped ground position moves (1 m grid over `bounds`).
pub fn ground_displacement_p90(cam: &Cam, rd: &M3, bounds: [f64; 4], range_max: f64) -> f64 {
    let k = cam.k();
    let rn = rd * cam.r;
    let mut d = vec![];
    let mut y = bounds[1] + 0.5;
    while y < bounds[3] {
        let mut x = bounds[0] + 0.5;
        while x < bounds[2] {
            let g = V3::new(x, y, 0.0);
            let (uv, z) = project(&g, &k, &rn, &cam.c);
            if z > 0.5
                && uv[0] >= 0.0
                && uv[0] < cam.size.0 as f64
                && uv[1] >= 0.0
                && uv[1] < cam.size.1 as f64
                && (g - cam.c).norm() <= range_max
            {
                if let Some(pb) = backproject_ground(&V2::new(uv[0], uv[1]), &k, &cam.r, &cam.c, 0.0) {
                    d.push((pb.xy() - g.xy()).norm());
                }
            }
            x += 1.0;
        }
        y += 1.0;
    }
    if d.len() < 10 {
        return f64::INFINITY;
    }
    percentile(&mut d, 90.0)
}

/// Pure-rotation reading of a reference → live homography (in full-resolution pixels):
/// R_d = polar(K⁻¹ H K); returns (deck shift p90 in metres, rotation in degrees).
pub fn deck_shift_from_homography(h: &M3, cam: &Cam, bounds: [f64; 4], range_max: f64) -> (f64, f64) {
    let k = cam.k();
    let m = k.try_inverse().unwrap() * h * k;
    let svd = m.svd(true, true);
    let mut rd = svd.u.unwrap() * svd.v_t.unwrap();
    if rd.determinant() < 0.0 {
        rd = -rd;
    }
    let angle = nalgebra::Rotation3::from_matrix_unchecked(rd).angle().to_degrees();
    (ground_displacement_p90(cam, &rd, bounds, range_max), angle)
}

/// Tamper class + metric test + debounce → guard observation, per check.
#[derive(Clone, Debug, Serialize)]
pub struct Check {
    pub tamper_class: String,
    pub class: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deck_shift_p90_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rotation_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corner_shift_px640: Option<f64>,
    pub consecutive: u32,
    pub alarm: bool,
    pub alarm_class: String,
    pub observation: CalState,
}

pub fn tamper_to_guard(class: &str) -> CalState {
    match class {
        "SHIFTED" | "VIEW_LOST" => CalState::Invalid,
        "OCCLUDED" | "DEFOCUSED" => CalState::Degraded,
        _ => CalState::Ok,
    }
}

/// Per camera: 5-class tamper on a 640 × 360 copy → for OK / SHIFTED the metric test decides (deck shift
/// > tolerance → SHIFTED: zone rules invalid; a small pixel shift → SHIFTED_MINOR: zones re-mapped,
/// logged) → k-consecutive debounce (Lean `count`) → observation for the lifecycle.
pub struct TamperMonitor {
    pub model: Option<TamperModel>,
    pub cam: Cam,
    pub bounds: [f64; 4],
    pub range_max: f64,
    pub tol_m: f64,
    pub k: u32,
    reference: Reference,
    count: u32,
    hist: Vec<String>,
}

impl TamperMonitor {
    pub fn new(
        model: Option<TamperModel>,
        cam: Cam,
        reference_full: &Gray,
        bounds: [f64; 4],
        range_max: f64,
        tol_m: f64,
    ) -> TamperMonitor {
        let k = model.as_ref().map(|m| m.k_debounce).unwrap_or(3);
        TamperMonitor {
            model,
            cam,
            bounds,
            range_max,
            tol_m,
            k,
            reference: Reference::new(reference_full.resize_area(TW, TH)),
            count: 0,
            hist: vec![],
        }
    }

    pub fn classify(&self, full: &Gray) -> (String, Check) {
        let small = full.resize_area(TW, TH);
        let (x, hm) = features(&self.reference, &small);
        let ci = self.model.as_ref().map(|m| m.predict(&x)).unwrap_or_else(|| rules(&x));
        let tclass = self.model.as_ref().and_then(|m| m.classes.get(ci).cloned()).unwrap_or_else(|| CLASSES[ci].to_string());
        let mut c = Check {
            tamper_class: tclass.clone(),
            class: tclass.clone(),
            deck_shift_p90_m: None,
            rotation_deg: None,
            corner_shift_px640: None,
            consecutive: 0,
            alarm: false,
            alarm_class: "OK".into(),
            observation: CalState::Ok,
        };
        if tclass == "OK" || tclass == "SHIFTED" {
            match hm {
                None => {
                    if tclass == "SHIFTED" {
                        c.class = "VIEW_LOST".into();
                    }
                }
                Some(h640) => {
                    // 640×360 homography → full-resolution pixels
                    let (sx, sy) = (full.w as f64 / TW as f64, full.h as f64 / TH as f64);
                    let s = M3::new(sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 1.0);
                    let hf = s * h640 * s.try_inverse().unwrap();
                    let (disp, rot) = deck_shift_from_homography(&hf, &self.cam, self.bounds, self.range_max);
                    let px = corner_disp(&h640, TW, TH);
                    c.deck_shift_p90_m = Some(crate::coverage::round(disp, 3));
                    c.rotation_deg = Some(crate::coverage::round(rot, 3));
                    c.corner_shift_px640 = Some(crate::coverage::round(px, 2));
                    c.class = if disp > self.tol_m {
                        "SHIFTED"
                    } else if px > 1.0 {
                        "SHIFTED_MINOR"
                    } else {
                        "OK"
                    }
                    .into();
                }
            }
        }
        (c.class.clone(), c)
    }

    pub fn step(&mut self, full: &Gray) -> Check {
        let (cls, mut c) = self.classify(full);
        let tamper = cls != "OK" && cls != "SHIFTED_MINOR";
        self.count = if tamper { self.count + 1 } else { 0 }; // Lean `count`
        self.hist.push(cls);
        if self.hist.len() > self.k as usize {
            self.hist.remove(0);
        }
        c.consecutive = self.count;
        c.alarm = self.count >= self.k;
        c.alarm_class = if c.alarm {
            let mut best = ("OK".to_string(), 0);
            for h in &self.hist {
                let n = self.hist.iter().filter(|x| *x == h).count();
                if n > best.1 {
                    best = (h.clone(), n);
                }
            }
            best.0
        } else {
            "OK".into()
        };
        c.observation = tamper_to_guard(&c.alarm_class);
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const ALL: [CalState; 3] = [CalState::Ok, CalState::Degraded, CalState::Invalid];

    /// The Lean theorems, checked exhaustively on the Rust state machine.
    #[test]
    fn lifecycle_satisfies_the_lean_theorems() {
        for a in 0..1200u32 {
            for b in a..1200 {
                assert!(classify(300, 700, a).rank() <= classify(300, 700, b).rank());
                // classify_monotone
            }
        }
        assert_eq!(classify(300, 700, 650), CalState::Degraded);
        assert_eq!(classify(300, 700, 700), CalState::Invalid);
        assert_eq!(classify(300, 700, 299), CalState::Ok);
        let evs: Vec<Ev> = ALL.iter().map(|s| Ev::Observe(*s)).chain([Ev::Propose, Ev::Confirm]).collect();
        for s in ALL {
            for p in [false, true] {
                let c = Lifecycle { state: s, pending: p };
                for o in ALL {
                    assert!(s.rank() <= c.step(Ev::Observe(o)).state.rank()); // observe_never_improves
                }
                assert!(!c.step(Ev::Observe(CalState::Invalid)).pending); // invalid_observation_voids_proposal
                for e in &evs {
                    // only_confirm_clears_invalid
                    if s == CalState::Invalid && c.step(*e).state == CalState::Ok {
                        assert!(*e == Ev::Confirm && p);
                    }
                }
            }
            assert_eq!(may_emit_zone_alert(s), s != CalState::Invalid); // no_zone_alert_when_invalid
        }
        // every sequence of up to 5 events from INVALID: OK only after propose … confirm with no INVALID in between
        let mut seqs: Vec<Vec<Ev>> = vec![vec![]];
        for _ in 0..5 {
            seqs = seqs
                .into_iter()
                .flat_map(|s| {
                    evs.iter().map(move |e| {
                        let mut t = s.clone();
                        t.push(*e);
                        t
                    })
                })
                .collect();
        }
        for s in seqs {
            let end = s.iter().fold(Lifecycle { state: CalState::Invalid, pending: false }, |c, e| c.step(*e));
            if end.state == CalState::Ok {
                let last_c = s.iter().rposition(|e| *e == Ev::Confirm).unwrap();
                let last_p = s[..last_c].iter().rposition(|e| *e == Ev::Propose).unwrap();
                assert!(!s[last_p..last_c].contains(&Ev::Observe(CalState::Invalid)), "{s:?}");
            }
        }
    }

    #[test]
    fn rotation_reads_back_and_moves_the_deck() {
        let cam = Cam { f: 900.0, r: crate::geom::r_from_ypr(0.5, 0.45, 0.0), c: V3::new(0.0, 0.0, 9.0), size: (1280, 720) };
        let rd = nalgebra::Rotation3::from_euler_angles(0.0, 0.8f64.to_radians(), 0.0).into_inner();
        let k = cam.k();
        let h = k * rd * k.try_inverse().unwrap();
        let (disp, rot) = deck_shift_from_homography(&h, &cam, [0.0, 0.0, 36.0, 24.0], 32.0);
        assert!((rot - 0.8).abs() < 1e-6, "{rot}");
        assert!(disp > 0.10, "a 0.8° knock moves the far deck by more than 10 cm: {disp}");
        let (d0, _) = deck_shift_from_homography(&M3::identity(), &cam, [0.0, 0.0, 36.0, 24.0], 32.0);
        assert!(d0 < 1e-9);
    }
}
