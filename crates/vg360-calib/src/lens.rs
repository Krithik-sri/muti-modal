//! Radial lens distortion: undistortion of the gray median and the plumb-line estimate.
//!
//! Wide-angle CCTV lenses bend straight deck edges; a pinhole calibration then biases f and breaks the
//! AprilTag chain. The calibrator undistorts the temporal median first and runs everything else (LSD,
//! vanishing points, tags, bundle adjustment) on the straightened image, so the pinhole maths is unchanged.
//!
//! Conventions. `Lens { k1, k2 }` is OpenCV's: `x_d = x_u (1 + k1 r² + k2 r⁴)` with `r` the undistorted
//! radius normalised by f about the image centre. Before f is known the estimate works in a radius
//! normalised by the half-diagonal `r_d = hypot(w, h) / 2` with coefficients `kd1, kd2`:
//! `k1_cv = kd1 (f / r_d)²`, `k2_cv = kd2 (f / r_d)⁴`.

/// Where a camera's lens came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LensSource {
    None,
    File,
    PlumbLine,
}

impl LensSource {
    pub fn as_str(&self) -> &'static str {
        match self {
            LensSource::None => "none",
            LensSource::File => "file",
            LensSource::PlumbLine => "plumb-line",
        }
    }
}

/// OpenCV radial coefficients (k1, k2) as given in a lens file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    pub k1: f64,
    pub k2: f64,
}

/// Lens options of a calibration: per-camera entries (+ "default") from a file, and whether to estimate
/// the rest from straight lines.
#[derive(Clone, Debug)]
pub struct LensOpts {
    pub file: std::collections::BTreeMap<String, Lens>,
    pub estimate: bool,
}

impl Default for LensOpts {
    fn default() -> Self {
        LensOpts { file: Default::default(), estimate: true }
    }
}

impl LensOpts {
    /// The `--lens` JSON: `{"CAM-01": {"k1": -0.2, "k2": 0.0}, "default": {...}}`.
    pub fn parse_file(text: &str) -> Result<std::collections::BTreeMap<String, Lens>, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let o = v.as_object().ok_or("lens file: a JSON object {camera: {k1, k2}}")?;
        o.iter()
            .map(|(c, e)| {
                let k1 = e["k1"].as_f64().ok_or_else(|| format!("lens file {c}: k1 (number) missing"))?;
                let k2 = e["k2"].as_f64().unwrap_or(0.0);
                Ok((c.clone(), Lens { k1, k2 }))
            })
            .collect()
    }

    pub fn entry(&self, cam: &str) -> Option<Lens> {
        self.file.get(cam).or_else(|| self.file.get("default")).copied()
    }
}

pub fn half_diag(w: usize, h: usize) -> f64 {
    (w as f64).hypot(h as f64) / 2.0
}

/// OpenCV (k1, k2) from half-diagonal coefficients at focal `f` (pixels).
pub fn kd_to_cv(kd1: f64, kd2: f64, f: f64, w: usize, h: usize) -> (f64, f64) {
    let s = f / half_diag(w, h);
    (kd1 * s * s, kd2 * s.powi(4))
}

/// Half-diagonal coefficients from OpenCV ones at focal `f`.
pub fn cv_to_kd(k1: f64, k2: f64, f: f64, w: usize, h: usize) -> (f64, f64) {
    let s = half_diag(w, h) / f;
    (k1 * s * s, k2 * s.powi(4))
}

/// Straightened copy of `gray` (same size): every output (undistorted) pixel samples the distorted
/// source at `c + (p − c)(1 + kd1 ρ² + kd2 ρ⁴)`, ρ = |p − c| / r_d, bicubic, edge-clamped.
pub fn undistort_gray(gray: &[u8], w: usize, h: usize, kd1: f64, kd2: f64) -> Vec<u8> {
    if kd1 == 0.0 && kd2 == 0.0 {
        return gray.to_vec();
    }
    let rd = half_diag(w, h);
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = (x as f64 - cx, y as f64 - cy);
            let r2 = (dx * dx + dy * dy) / (rd * rd);
            let s = 1.0 + kd1 * r2 + kd2 * r2 * r2;
            let (u, v) = ((cx + dx * s).clamp(0.0, w as f64 - 1.0), (cy + dy * s).clamp(0.0, h as f64 - 1.0));
            // Catmull-Rom (a = -0.5) bicubic: keeps the small deck tags sharp where bilinear would blur them
            let (x0, y0) = (u.floor() as i64, v.floor() as i64);
            let (fx, fy) = (u - x0 as f64, v - y0 as f64);
            let cw = |t: f64| {
                [
                    ((-0.5 * t + 1.0) * t - 0.5) * t,
                    (1.5 * t - 2.5) * t * t + 1.0,
                    ((-1.5 * t + 2.0) * t + 0.5) * t,
                    (0.5 * t - 0.5) * t * t,
                ]
            };
            let (wx, wy) = (cw(fx), cw(fy));
            let mut acc = 0.0;
            for (j, wj) in wy.iter().enumerate() {
                let yy = (y0 + j as i64 - 1).clamp(0, h as i64 - 1) as usize;
                let mut row = 0.0;
                for (i, wi) in wx.iter().enumerate() {
                    let xx = (x0 + i as i64 - 1).clamp(0, w as i64 - 1) as usize;
                    row += wi * gray[yy * w + xx] as f64;
                }
                acc += wj * row;
            }
            out[y * w + x] = (acc + 0.5).clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// A non-zero lens is accepted only when its score beats kd1 = 0 by this factor.
pub const MIN_GAIN: f64 = 1.10;

/// Edge chains of the raw median: non-maximum-suppressed Sobel gradient above a threshold (sub-pixel
/// along the gradient), joined into 8-connected chains whose tangent changes by < 20° from pixel to
/// pixel (so corners and junctions split them), chains of ≥ [`MIN_CHAIN`] points kept. Extracted once;
/// every candidate lens then maps the chain points instead of resampling the image.
pub fn edge_chains(gray: &[u8], w: usize, h: usize) -> Vec<Vec<[f64; 2]>> {
    // [1 2 1] blur against sensor grain, then Sobel
    let mut b = vec![0f32; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let g = |dx: usize, dy: usize| gray[(y + dy - 1) * w + x + dx - 1] as f32;
            b[y * w + x] = (g(0, 0)
                + 2.0 * g(1, 0)
                + g(2, 0)
                + 2.0 * g(0, 1)
                + 4.0 * g(1, 1)
                + 2.0 * g(2, 1)
                + g(0, 2)
                + 2.0 * g(1, 2)
                + g(2, 2))
                / 16.0;
        }
    }
    let mut mag = vec![0f32; w * h];
    let mut gr = vec![(0f32, 0f32); w * h];
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let p = |dx: usize, dy: usize| b[(y + dy - 1) * w + x + dx - 1];
            let gx = (p(2, 0) + 2.0 * p(2, 1) + p(2, 2)) - (p(0, 0) + 2.0 * p(0, 1) + p(0, 2));
            let gy = (p(0, 2) + 2.0 * p(1, 2) + p(2, 2)) - (p(0, 0) + 2.0 * p(1, 0) + p(2, 0));
            gr[y * w + x] = (gx, gy);
            mag[y * w + x] = gx.hypot(gy);
        }
    }
    let mut sorted: Vec<f32> = mag.iter().copied().filter(|m| *m > 0.0).collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p995 = sorted.get(sorted.len() * 995 / 1000).copied().unwrap_or(0.0);
    let thr = (0.15 * p995).max(24.0);
    // NMS: position (sub-pixel) and tangent angle per kept pixel
    let mut pos = vec![None::<([f64; 2], f64)>; w * h];
    for y in 3..h - 3 {
        for x in 3..w - 3 {
            let m = mag[y * w + x];
            if m < thr {
                continue;
            }
            let (gx, gy) = gr[y * w + x];
            let (ux, uy) = (gx / m, gy / m);
            let at = |s: f32| mag[((y as f32 + s * uy).round() as usize) * w + (x as f32 + s * ux).round() as usize];
            let (m1, m2) = (at(-1.0), at(1.0));
            if m >= m2 && m > m1 {
                let den = m1 - 2.0 * m + m2;
                let off = if den < -1e-6 { (0.5 * (m1 - m2) / den).clamp(-0.5, 0.5) as f64 } else { 0.0 };
                pos[y * w + x] =
                    Some(([x as f64 + off * ux as f64, y as f64 + off * uy as f64], (gx as f64).atan2(-(gy as f64))));
            }
        }
    }
    // forward half of the 5x5 window (the NMS leaves one-pixel gaps on diagonal edges)
    const LINKS: [(i64, i64); 12] =
        [(1, 0), (2, 0), (-2, 1), (-1, 1), (0, 1), (1, 1), (2, 1), (-2, 2), (-1, 2), (0, 2), (1, 2), (2, 2)];
    // union-find over forward neighbours with a similar tangent
    let mut parent: Vec<u32> = (0..(w * h) as u32).collect();
    fn find(p: &mut [u32], mut i: u32) -> u32 {
        while p[i as usize] != i {
            p[i as usize] = p[p[i as usize] as usize];
            i = p[i as usize];
        }
        i
    }
    for y in 3..h - 3 {
        for x in 3..w - 3 {
            let Some((_, a)) = pos[y * w + x] else { continue };
            for (dx, dy) in LINKS {
                let j = ((y as i64 + dy) as usize).min(h - 1) * w + (x as i64 + dx) as usize;
                if let Some((_, a2)) = pos[j] {
                    if (a - a2).cos() > 0.94 {
                        let (ra, rb) = (find(&mut parent, (y * w + x) as u32), find(&mut parent, j as u32));
                        parent[ra as usize] = rb;
                    }
                }
            }
        }
    }
    let mut groups: std::collections::HashMap<u32, Vec<[f64; 2]>> = Default::default();
    for (i, q) in pos.iter().enumerate() {
        if let Some((p, _)) = q {
            groups.entry(find(&mut parent, i as u32)).or_default().push(*p);
        }
    }
    let mut out: Vec<Vec<[f64; 2]>> = vec![];
    for g in groups.into_values().filter(|g| g.len() >= MIN_CHAIN) {
        split_chain(g, &mut out);
    }
    out.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
    out
}

pub const MIN_CHAIN: usize = 40;

/// Order a chain along its principal axis and cut it at the point farthest from the end-to-end chord
/// while that point is more than 8 % of the length away (a junction of two lines; a lens bends a
/// chain by far less than that), recursively.
fn split_chain(mut g: Vec<[f64; 2]>, out: &mut Vec<Vec<[f64; 2]>>) {
    if g.len() < MIN_CHAIN {
        return;
    }
    let n = g.len() as f64;
    let (mx, my) = (g.iter().map(|p| p[0]).sum::<f64>() / n, g.iter().map(|p| p[1]).sum::<f64>() / n);
    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    for p in &g {
        let (dx, dy) = (p[0] - mx, p[1] - my);
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    let th = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let (ax, ay) = (th.cos(), th.sin());
    g.sort_by(|a, b| ((a[0] - mx) * ax + (a[1] - my) * ay).total_cmp(&((b[0] - mx) * ax + (b[1] - my) * ay)));
    let (p0, p1) = (g[0], g[g.len() - 1]);
    let (cx, cy) = (p1[0] - p0[0], p1[1] - p0[1]);
    let len = cx.hypot(cy);
    if len < 1.0 {
        return;
    }
    let dev = |p: &[f64; 2]| ((p[0] - p0[0]) * cy - (p[1] - p0[1]) * cx).abs() / len;
    let (i, d) = g.iter().enumerate().map(|(i, p)| (i, dev(p))).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
    if d > 0.08 * len && i >= MIN_CHAIN && g.len() - i >= MIN_CHAIN {
        let tail = g.split_off(i);
        split_chain(g, out);
        split_chain(tail, out);
    } else {
        out.push(g);
    }
}

/// Undistorted radius ρ_u (half-diagonal units) of a distorted radius ρ_d under
/// `ρ_d = ρ_u (1 + kd1 ρ_u² + kd2 ρ_u⁴)`; None where the model folds back (no undistorted point maps there).
fn invert_radius(rd: f64, kd1: f64, kd2: f64) -> Option<f64> {
    let fwd = |r: f64| r * (1.0 + kd1 * r * r + kd2 * r.powi(4));
    // the monotone branch from the centre: scan until ρ_d stops increasing
    let (mut hi, mut prev) = (0.0, 0.0);
    loop {
        let next = hi + 0.01;
        if next > 2.5 || fwd(next) <= prev {
            break;
        }
        hi = next;
        prev = fwd(next);
        if prev >= rd {
            break;
        }
    }
    if prev < rd {
        return None;
    }
    let mut lo = (hi - 0.01).max(0.0);
    for _ in 0..40 {
        let m = 0.5 * (lo + hi);
        if fwd(m) < rd {
            lo = m;
        } else {
            hi = m;
        }
    }
    Some(0.5 * (lo + hi))
}

fn undistort_pt(x: f64, y: f64, c: (f64, f64), rd: f64, kd1: f64, kd2: f64) -> Option<(f64, f64)> {
    let (dx, dy) = ((x - c.0) / rd, (y - c.1) / rd);
    let r = dx.hypot(dy);
    if r < 1e-12 {
        return Some((dx, dy));
    }
    let u = invert_radius(r, kd1, kd2)?;
    Some((dx * u / r, dy * u / r))
}

/// A raw pixel position → its position in the straightened image (None where the model folds back).
pub fn undistort_pixel(x: f64, y: f64, w: usize, h: usize, kd1: f64, kd2: f64) -> Option<(f64, f64)> {
    let (rd, c) = (half_diag(w, h), (w as f64 / 2.0, h as f64 / 2.0));
    undistort_pt(x, y, c, rd, kd1, kd2).map(|(ux, uy)| (c.0 + ux * rd, c.1 + uy * rd))
}

/// Plumb-line score of a candidate lens: every chain is mapped through it and fitted by a line (θ, ρ);
/// the fits vote, weighted by chain length, into an accumulator (θ 0.5°, ρ 1.5 px, two half-bin shifted
/// grids). Fragments of one physical straight line (a tile joint broken at every crossing, a deck edge
/// behind a post) land in one bin only when the lens makes them collinear, so the score is
/// Σ bin weight² / (Σ weight)². Undistortion also rescales the image (k > 0 shrinks it), which alone would
/// pack lines into fewer bins; the scale of the mid-image radius is therefore held fixed.
pub fn plumb_score(chains: &[Vec<[f64; 2]>], w: usize, h: usize, kd1: f64) -> f64 {
    const NT: usize = 360;
    let rd = half_diag(w, h);
    let c = (w as f64 / 2.0, h as f64 / 2.0);
    let ref_r = 0.3;
    let scale = invert_radius(ref_r, kd1, 0.0).unwrap_or(ref_r) / ref_r;
    let px = rd / scale; // mapped (half-diagonal) units -> pixels at the reference scale
    let nr = (3.4 * rd / 1.5) as usize + 4;
    let mut acc = [vec![0f64; NT * nr], vec![0f64; NT * nr]];
    let mut total = 0.0;
    for ch in chains {
        let n = ch.len() as f64;
        total += n;
        let Some(m) = ch.iter().map(|p| undistort_pt(p[0], p[1], c, rd, kd1, 0.0)).collect::<Option<Vec<_>>>() else { continue };
        let (mx, my) = (m.iter().map(|p| p.0).sum::<f64>() / n, m.iter().map(|p| p.1).sum::<f64>() / n);
        let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
        for p in &m {
            let (dx, dy) = (p.0 - mx, p.1 - my);
            sxx += dx * dx;
            sxy += dx * dy;
            syy += dy * dy;
        }
        // principal direction angle; the line normal is 90° from it
        let dir = 0.5 * (2.0 * sxy).atan2(sxx - syy);
        let mut th = dir + std::f64::consts::FRAC_PI_2;
        let (mut cth, mut sth) = (th.cos(), th.sin());
        if th >= std::f64::consts::PI {
            th -= std::f64::consts::PI;
            (cth, sth) = (-cth, -sth);
        }
        let rho = (mx * cth + my * sth) * px;
        for (g, a) in acc.iter_mut().enumerate() {
            let off = 0.5 * g as f64;
            let ti = (th / std::f64::consts::PI * NT as f64 + off) as usize % NT;
            let ri = (rho / 1.5 + off + 0.5 * nr as f64).floor();
            if ri >= 0.0 && (ri as usize) < nr {
                a[ti * nr + ri as usize] += n;
            }
        }
    }
    if total == 0.0 {
        return 0.0;
    }
    acc.iter().map(|a| a.iter().map(|v| v * v).sum::<f64>()).sum::<f64>() / (2.0 * total * total)
}

#[derive(Clone, Debug)]
pub struct PlumbFit {
    /// accepted half-diagonal k1 (0 when the lens was rejected)
    pub kd1: f64,
    pub score0: f64,
    pub score_best: f64,
    /// best candidate before the acceptance test
    pub kd1_best: f64,
    pub curve: Vec<(f64, f64)>,
}

impl PlumbFit {
    pub fn gain(&self) -> f64 {
        if self.score0 > 0.0 {
            self.score_best / self.score0 - 1.0
        } else {
            0.0
        }
    }
    pub fn accepted(&self) -> bool {
        self.kd1 != 0.0
    }
}

/// kd1 from the straight-line score on a median image: coarse grid on [−0.6, 0.1], golden-section
/// refinement around the best cell, accepted only if it beats kd1 = 0 by [`MIN_GAIN`].
pub fn estimate_plumb(gray: &[u8], w: usize, h: usize) -> PlumbFit {
    let mut curve: Vec<(f64, f64)> = vec![];
    let edges = edge_chains(gray, w, h);
    let sc = |k: f64, curve: &mut Vec<(f64, f64)>| {
        let s = plumb_score(&edges, w, h, k);
        curve.push((k, s));
        s
    };
    let score0 = sc(0.0, &mut curve);
    let grid: Vec<f64> = (0..=14).map(|i| -0.6 + 0.05 * i as f64).collect();
    let mut best = (0.0, score0);
    for &k in &grid {
        if k.abs() < 1e-9 {
            continue;
        }
        let s = sc(k, &mut curve);
        if s > best.1 {
            best = (k, s);
        }
    }
    // golden-section on [best − 0.05, best + 0.05]
    let (mut a, mut b) = (best.0 - 0.05, best.0 + 0.05);
    let g = 0.618_033_988_75;
    let (mut c, mut d) = (b - g * (b - a), a + g * (b - a));
    let (mut fc, mut fd) = (sc(c, &mut curve), sc(d, &mut curve));
    for _ in 0..7 {
        if fc > fd {
            b = d;
            d = c;
            fd = fc;
            c = b - g * (b - a);
            fc = sc(c, &mut curve);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + g * (b - a);
            fd = sc(d, &mut curve);
        }
    }
    for (k, s) in [(c, fc), (d, fd)] {
        if s > best.1 {
            best = (k, s);
        }
    }
    curve.sort_by(|x, y| x.0.total_cmp(&y.0));
    let ok = best.1 >= MIN_GAIN * score0 && best.0.abs() >= 0.02;
    PlumbFit { kd1: if ok { best.0 } else { 0.0 }, score0, score_best: best.1, kd1_best: best.0, curve }
}

/// Lens of one camera as reported (OpenCV units).
#[derive(Clone, Debug)]
pub struct LensResult {
    pub k1: f64,
    pub k2: f64,
    pub source: LensSource,
    /// half-diagonal k1 used to straighten the image
    pub kd1: f64,
    pub kd2: f64,
    pub plumb: Option<PlumbFit>,
}

impl LensResult {
    pub fn none() -> Self {
        LensResult { k1: 0.0, k2: 0.0, source: LensSource::None, kd1: 0.0, kd2: 0.0, plumb: None }
    }
    /// Coefficients in OpenCV units at the final focal: a plumb-line lens is converted with `f`, a file
    /// lens keeps the coefficients it was given.
    pub fn at_focal(&self, f: f64, w: usize, h: usize) -> LensResult {
        let mut r = self.clone();
        if r.source == LensSource::PlumbLine {
            (r.k1, r.k2) = kd_to_cv(r.kd1, r.kd2, f, w, h);
        }
        r
    }
    pub fn used(&self) -> bool {
        self.source != LensSource::None
    }
    /// `{"model":"radial","k1":..,"k2":..,"source":..}` or the string "none".
    pub fn distortion_json(&self) -> serde_json::Value {
        if !self.used() || (self.k1 == 0.0 && self.k2 == 0.0) {
            return serde_json::json!("none");
        }
        serde_json::json!({"model": "radial", "k1": r6(self.k1), "k2": r6(self.k2), "source": self.source.as_str()})
    }
    /// `report.json` entry: coefficients, source and a compact score curve.
    pub fn report_json(&self) -> serde_json::Value {
        serde_json::json!({
            "k1": r6(self.k1), "k2": r6(self.k2), "source": self.source.as_str(),
            "k1_half_diagonal": r6(self.kd1),
            "plumb_line": self.plumb.as_ref().map(|p| serde_json::json!({
                "accepted": p.accepted(), "kd1_best": r6(p.kd1_best), "gain_pct": (p.gain() * 1000.0).round() / 10.0,
                "score_zero": p.score0.round(), "score_best": p.score_best.round(),
                "curve": p.curve.iter().map(|(k, s)| [r6(*k), s.round()]).collect::<Vec<_>>(),
            })),
        })
    }
    pub fn status(&self) -> String {
        if self.used() && (self.k1 != 0.0 || self.k2 != 0.0) {
            format!(" · lens k1 {:+.3} ({})", self.k1, self.source.as_str())
        } else {
            String::new()
        }
    }
}

fn r6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Straight-line scene: a grid plus diagonals, thick enough for bilinear resampling.
    fn scene(w: usize, h: usize) -> Vec<u8> {
        let mut g = vec![200u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let (xi, yi) = (x as i64, y as i64);
                let grid = (xi - 40).rem_euclid(120) < 4 || (yi - 20).rem_euclid(100) < 4;
                let diag = (xi - 2 * yi - 150).rem_euclid(400) < 5 || (xi + yi - 300).rem_euclid(500) < 5;
                if grid || diag {
                    g[y * w + x] = 30;
                }
            }
        }
        g
    }

    /// Barrel-distort a straight scene: each distorted pixel finds its undistorted source by fixed point.
    fn distort(src: &[u8], w: usize, h: usize, kd1: f64) -> Vec<u8> {
        let rd = half_diag(w, h);
        let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = ((x as f64 - cx) / rd, (y as f64 - cy) / rd);
                let (mut ux, mut uy) = (dx, dy);
                for _ in 0..30 {
                    let s = 1.0 + kd1 * (ux * ux + uy * uy);
                    ux = dx / s;
                    uy = dy / s;
                }
                let (px, py) = ((cx + ux * rd).clamp(0.0, w as f64 - 1.0), (cy + uy * rd).clamp(0.0, h as f64 - 1.0));
                out[y * w + x] = src[py.round() as usize * w + px.round() as usize];
            }
        }
        out
    }

    fn mad(a: &[u8], b: &[u8]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).sum::<f64>() / a.len() as f64
    }

    #[test]
    fn undistort_round_trip_restores_straight_lines() {
        let (w, h) = (640, 360);
        let truth = scene(w, h);
        let d = distort(&truth, w, h, -0.25);
        let back = undistort_gray(&d, w, h, -0.25, 0.0);
        let (before, after) = (mad(&d, &truth), mad(&back, &truth));
        assert!(after < 0.35 * before, "MAD {before:.2} -> {after:.2}");
        assert_eq!(undistort_gray(&truth, w, h, 0.0, 0.0), truth);
    }

    #[test]
    fn plumb_line_is_zero_on_straight_lines_and_recovers_a_known_k() {
        let (w, h) = (640, 360);
        let truth = scene(w, h);
        let f0 = estimate_plumb(&truth, w, h);
        assert_eq!(f0.kd1, 0.0, "straight image: {:?}", f0.curve);
        for k in [-0.15, -0.3] {
            let f = estimate_plumb(&distort(&truth, w, h, k), w, h);
            assert!((f.kd1 - k).abs() < 0.03, "k {k}: got {} (gain {:.0} %) {:?}", f.kd1, 100.0 * f.gain(), f.curve);
        }
    }

    #[test]
    fn conversion_between_units_round_trips() {
        let (k1, k2) = kd_to_cv(-0.2, 0.05, 900.0, 1280, 720);
        let (a, b) = cv_to_kd(k1, k2, 900.0, 1280, 720);
        assert!((a + 0.2).abs() < 1e-12 && (b - 0.05).abs() < 1e-12);
    }
}
