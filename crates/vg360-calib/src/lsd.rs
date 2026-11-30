//! LSD line segment detector (Grompone von Gioi, Jakubowicz, Morel, Randall, IPOL 2012), with the defaults
//! and refinement of OpenCV's `createLineSegmentDetector()` that the notebook calls: scale 0.8,
//! sigma_scale 0.6, quant 2.0, ang_th 22.5°, density_th 0.7, 1024 bins, `LSD_REFINE_STD` (density
//! refinement, no NFA rectangle improvement). Output: segments `[x1, y1, x2, y2]` in input pixels.
use std::f64::consts::PI;

const NOTDEF: f64 = -1024.0;
const SCALE: f64 = 0.8;
const SIGMA_SCALE: f64 = 0.6;
const QUANT: f64 = 2.0;
const ANG_TH: f64 = 22.5;
const DENSITY_TH: f64 = 0.7;
const N_BINS: usize = 1024;

struct Img {
    w: usize,
    h: usize,
    d: Vec<f64>,
}

fn reflect101(i: isize, n: isize) -> usize {
    if n == 1 {
        return 0;
    }
    let mut i = i;
    loop {
        if i < 0 {
            i = -i;
        } else if i >= n {
            i = 2 * n - 2 - i;
        } else {
            return i as usize;
        }
    }
}

/// OpenCV `GaussianBlur(ksize = 1 + 2h, sigma)` (separable, BORDER_REFLECT_101) on doubles.
fn gaussian_blur(src: &Img, sigma: f64, h: usize) -> Img {
    let n = 2 * h + 1;
    let mut k: Vec<f64> = (0..n).map(|i| (-((i as f64 - h as f64).powi(2)) / (2.0 * sigma * sigma)).exp()).collect();
    let s: f64 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= s);
    let (w, hh) = (src.w, src.h);
    let mut tmp = vec![0.0; w * hh];
    for y in 0..hh {
        for x in 0..w {
            let mut a = 0.0;
            for (i, kv) in k.iter().enumerate() {
                a += kv * src.d[y * w + reflect101(x as isize + i as isize - h as isize, w as isize)];
            }
            tmp[y * w + x] = a;
        }
    }
    let mut out = vec![0.0; w * hh];
    for y in 0..hh {
        for x in 0..w {
            let mut a = 0.0;
            for (i, kv) in k.iter().enumerate() {
                a += kv * tmp[reflect101(y as isize + i as isize - h as isize, hh as isize) * w + x];
            }
            out[y * w + x] = a;
        }
    }
    Img { w, h: hh, d: out }
}

/// OpenCV `resize(fx = fy = s, INTER_LINEAR)` with half-pixel centres.
fn resize_linear(src: &Img, s: f64) -> Img {
    let (nw, nh) = ((src.w as f64 * s).round() as usize, (src.h as f64 * s).round() as usize);
    let mut d = vec![0.0; nw * nh];
    let map = |o: usize, n: usize| {
        let f = ((o as f64 + 0.5) / s - 0.5).max(0.0);
        let i0 = (f.floor() as usize).min(n - 1);
        let i1 = (i0 + 1).min(n - 1);
        (i0, i1, f - i0 as f64)
    };
    for y in 0..nh {
        let (y0, y1, fy) = map(y, src.h);
        for x in 0..nw {
            let (x0, x1, fx) = map(x, src.w);
            let p = |xx: usize, yy: usize| src.d[yy * src.w + xx];
            d[y * nw + x] =
                (1.0 - fy) * ((1.0 - fx) * p(x0, y0) + fx * p(x1, y0)) + fy * ((1.0 - fx) * p(x0, y1) + fx * p(x1, y1));
        }
    }
    Img { w: nw, h: nh, d }
}

#[derive(Clone, Copy, Default)]
struct Rect {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    width: f64,
}

fn angle_diff_signed(a: f64, b: f64) -> f64 {
    let mut a = a - b;
    while a <= -PI {
        a += 2.0 * PI;
    }
    while a > PI {
        a -= 2.0 * PI;
    }
    a
}

fn angle_diff(a: f64, b: f64) -> f64 {
    angle_diff_signed(a, b).abs()
}

fn dist(x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    (x2 - x1).hypot(y2 - y1)
}

struct Lsd {
    w: usize,
    h: usize,
    angles: Vec<f64>,
    modgrad: Vec<f64>,
    used: Vec<bool>,
    prec: f64,
}

impl Lsd {
    fn is_aligned(&self, i: usize, theta: f64, prec: f64) -> bool {
        let a = self.angles[i];
        if a == NOTDEF {
            return false;
        }
        let mut t = (theta - a).abs();
        if t > 1.5 * PI {
            t = (t - 2.0 * PI).abs();
        }
        t <= prec
    }

    fn region_grow(&mut self, s: usize, prec: f64) -> (Vec<usize>, f64) {
        let mut reg = vec![s];
        let mut ang = self.angles[s];
        let (mut sx, mut sy) = (ang.cos(), ang.sin());
        self.used[s] = true;
        let mut i = 0;
        while i < reg.len() {
            let (x, y) = ((reg[i] % self.w) as isize, (reg[i] / self.w) as isize);
            for yy in (y - 1)..=(y + 1) {
                for xx in (x - 1)..=(x + 1) {
                    if xx < 0 || yy < 0 || xx >= self.w as isize || yy >= self.h as isize {
                        continue;
                    }
                    let j = yy as usize * self.w + xx as usize;
                    if !self.used[j] && self.is_aligned(j, ang, prec) {
                        self.used[j] = true;
                        reg.push(j);
                        sx += self.angles[j].cos();
                        sy += self.angles[j].sin();
                        ang = sy.atan2(sx);
                    }
                }
            }
            i += 1;
        }
        (reg, ang)
    }

    fn region2rect(&self, reg: &[usize], reg_angle: f64, prec: f64) -> Option<Rect> {
        let (mut x, mut y, mut sum) = (0.0, 0.0, 0.0);
        for &p in reg {
            let wgt = self.modgrad[p];
            x += (p % self.w) as f64 * wgt;
            y += (p / self.w) as f64 * wgt;
            sum += wgt;
        }
        if sum <= 0.0 {
            return None;
        }
        x /= sum;
        y /= sum;
        // orientation from the inertia matrix
        let (mut ixx, mut iyy, mut ixy) = (0.0, 0.0, 0.0);
        for &p in reg {
            let wgt = self.modgrad[p];
            let (px, py) = ((p % self.w) as f64, (p / self.w) as f64);
            ixx += (py - y) * (py - y) * wgt;
            iyy += (px - x) * (px - x) * wgt;
            ixy -= (px - x) * (py - y) * wgt;
        }
        if ixx == 0.0 && iyy == 0.0 && ixy == 0.0 {
            return None;
        }
        let lambda = 0.5 * (ixx + iyy - ((ixx - iyy) * (ixx - iyy) + 4.0 * ixy * ixy).sqrt());
        let mut theta = if ixx.abs() > iyy.abs() { (lambda - ixx).atan2(ixy) } else { ixy.atan2(lambda - iyy) };
        if angle_diff(theta, reg_angle) > prec {
            theta += PI;
        }
        let (dx, dy) = (theta.cos(), theta.sin());
        let (mut lmin, mut lmax, mut wmin, mut wmax) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for &p in reg {
            let (px, py) = ((p % self.w) as f64 - x, (p / self.w) as f64 - y);
            let l = px * dx + py * dy;
            let wv = -px * dy + py * dx;
            lmax = lmax.max(l);
            lmin = lmin.min(l);
            wmax = wmax.max(wv);
            wmin = wmin.min(wv);
        }
        Some(Rect { x1: x + lmin * dx, y1: y + lmin * dy, x2: x + lmax * dx, y2: y + lmax * dy, width: (wmax - wmin).max(1.0) })
    }

    fn density(reg: &[usize], r: &Rect) -> f64 {
        reg.len() as f64 / (dist(r.x1, r.y1, r.x2, r.y2) * r.width)
    }

    fn reduce_region_radius(&mut self, reg: &mut Vec<usize>, reg_angle: f64, rect: &mut Rect) -> bool {
        let mut density = Self::density(reg, rect);
        if density >= DENSITY_TH {
            return true;
        }
        let (xc, yc) = ((reg[0] % self.w) as f64, (reg[0] / self.w) as f64);
        let mut rad = dist(xc, yc, rect.x1, rect.y1).max(dist(xc, yc, rect.x2, rect.y2));
        while density < DENSITY_TH {
            rad *= 0.75;
            let mut i = 0;
            while i < reg.len() {
                let p = reg[i];
                if dist(xc, yc, (p % self.w) as f64, (p / self.w) as f64) > rad {
                    self.used[p] = false;
                    reg.swap_remove(i);
                } else {
                    i += 1;
                }
            }
            if reg.len() < 2 {
                return false;
            }
            match self.region2rect(reg, reg_angle, self.prec) {
                Some(r) => *rect = r,
                None => return false,
            }
            density = Self::density(reg, rect);
        }
        true
    }

    fn refine(&mut self, reg: &mut Vec<usize>, reg_angle: &mut f64, rect: &mut Rect) -> bool {
        if Self::density(reg, rect) >= DENSITY_TH {
            return true;
        }
        // try a tighter angle tolerance, from the seed
        let s = reg[0];
        let (xc, yc) = ((s % self.w) as f64, (s / self.w) as f64);
        let ang_c = self.angles[s];
        let (mut sum, mut s_sum, mut n) = (0.0, 0.0, 0.0);
        for &p in reg.iter() {
            self.used[p] = false;
            if dist(xc, yc, (p % self.w) as f64, (p / self.w) as f64) < rect.width {
                let d = angle_diff_signed(self.angles[p], ang_c);
                sum += d;
                s_sum += d * d;
                n += 1.0;
            }
        }
        if n == 0.0 {
            return false;
        }
        let mean = sum / n;
        let tau = 2.0 * ((s_sum - 2.0 * mean * sum) / n + mean * mean).max(0.0).sqrt();
        let (r2, a2) = self.region_grow(s, tau);
        *reg = r2;
        *reg_angle = a2;
        if reg.len() < 2 {
            return false;
        }
        match self.region2rect(reg, *reg_angle, self.prec) {
            Some(r) => *rect = r,
            None => return false,
        }
        if Self::density(reg, rect) < DENSITY_TH {
            return self.reduce_region_radius(reg, *reg_angle, rect);
        }
        true
    }
}

/// Detect line segments in a gray image (row-major `w × h` bytes).
pub fn detect(gray: &[u8], w: usize, h: usize) -> Vec<[f64; 4]> {
    let src = Img { w, h, d: gray.iter().map(|&v| v as f64).collect() };
    let sigma = SIGMA_SCALE / SCALE;
    let hk = (sigma * (2.0 * 3.0 * 10f64.ln()).sqrt()).ceil() as usize;
    let img = resize_linear(&gaussian_blur(&src, sigma, hk), SCALE);
    let (iw, ih) = (img.w, img.h);
    if iw < 2 || ih < 2 {
        return vec![];
    }
    let prec = PI * ANG_TH / 180.0;
    let p = ANG_TH / 180.0;
    let rho = QUANT / prec.sin();
    let mut angles = vec![NOTDEF; iw * ih];
    let mut modgrad = vec![0.0; iw * ih];
    let mut max_grad = 0.0f64;
    for y in 0..ih - 1 {
        for x in 0..iw - 1 {
            let i = y * iw + x;
            let da = img.d[i + iw + 1] - img.d[i];
            let bc = img.d[i + 1] - img.d[i + iw];
            let gx = da + bc;
            let gy = da - bc;
            let norm = ((gx * gx + gy * gy) / 4.0).sqrt();
            modgrad[i] = norm;
            if norm > rho {
                let mut a = gx.atan2(-gy);
                if a < 0.0 {
                    a += 2.0 * PI; // OpenCV fastAtan2 range [0, 2π)
                }
                angles[i] = a;
                max_grad = max_grad.max(norm);
            }
        }
    }
    // pseudo-ordering by gradient magnitude (descending bins, then row-major)
    let coef = if max_grad > 0.0 { (N_BINS - 1) as f64 / max_grad } else { 0.0 };
    let mut order: Vec<(usize, usize)> = (0..ih - 1)
        .flat_map(|y| (0..iw - 1).map(move |x| y * iw + x))
        .filter(|&i| angles[i] != NOTDEF)
        .map(|i| ((modgrad[i] * coef) as usize, i))
        .collect();
    order.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let log_nt = 5.0 * ((iw as f64).log10() + (ih as f64).log10()) / 2.0 + 11f64.log10();
    let min_reg = (-log_nt / p.log10()) as usize;
    let mut lsd = Lsd { w: iw, h: ih, angles, modgrad, used: vec![false; iw * ih], prec };
    let mut out = Vec::new();
    for (_, s) in order {
        if lsd.used[s] || lsd.angles[s] == NOTDEF {
            continue;
        }
        let (mut reg, mut ang) = lsd.region_grow(s, prec);
        if reg.len() < min_reg {
            continue;
        }
        let Some(mut rect) = lsd.region2rect(&reg, ang, prec) else { continue };
        if !lsd.refine(&mut reg, &mut ang, &mut rect) {
            continue;
        }
        let f = |v: f64| (v + 0.5) / SCALE;
        out.push([f(rect.x1), f(rect.y1), f(rect.x2), f(rect.y2)]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finds_the_edges_of_a_rectangle() {
        let (w, h) = (200, 150);
        let mut g = vec![40u8; w * h];
        for y in 40..110 {
            for x in 50..160 {
                g[y * w + x] = 200;
            }
        }
        let segs = detect(&g, w, h);
        let long: Vec<_> = segs.iter().filter(|s| (s[2] - s[0]).hypot(s[3] - s[1]) > 50.0).collect();
        assert!(long.len() >= 4, "{segs:?}");
        // a horizontal edge near y = 40 and a vertical edge near x = 50
        assert!(long.iter().any(|s| (s[1] - 40.0).abs() < 1.5 && (s[3] - 40.0).abs() < 1.5), "{long:?}");
        assert!(long.iter().any(|s| (s[0] - 50.0).abs() < 1.5 && (s[2] - 50.0).abs() < 1.5), "{long:?}");
    }
}
