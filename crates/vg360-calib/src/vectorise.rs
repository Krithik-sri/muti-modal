//! GA drawing vectoriser: a scanned or exported General Arrangement sheet (raster) → the deck outline,
//! equipment footprints and stairs, and the `vg360.ga-deck/v1` JSON the calibration consumes. Port of
//! the twin notebook's `vectorize_ga` + `ga_json_from_drawing` (embedded in
//! `notebooks/vg360_rig_calibration.ipynb`), on its classic path (LSD lines instead of the LINEAE
//! network, which stays in the notebook):
//!
//! 1. **Deskew**: the dominant orientation of long LSD segments (mod 90°) is rotated out.
//! 2. **Ink**: 3×3 Gaussian, Otsu threshold, specks under 6 px removed (an opening would delete thin
//!    hatching).
//! 3. **Deck outline**: the outer boundary of the biggest ink component, simplified
//!    (Douglas–Peucker, 0.4 % of the perimeter) and moved half a stroke inwards onto the line's centre.
//! 4. **Equipment**: enclosed paper regions (holes in the ink) inside the deck, bigger than
//!    `min_equipment_m2` and smaller than half the deck, simplified (1.5 px) and grown by half a stroke
//!    (the median stroke of the closed outlines) onto their outline's centre line.
//! 5. **Stairs**: blocks that a 7 × 7 closing makes solid and that hold ≥ 6 evenly spaced treads.
//!
//! Plan frame: drawing units (1 du = 1 sheet pixel, the metric scale comes from the AprilTags later),
//! X right, Y up, origin at the bottom-left of the deck outline's bounding box. The camera mast marks,
//! clicked on the sheet in pixels, go through the same deskew and origin.
use crate::lsd;
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub type P2 = [f64; 2];

/// Sheet pixels ↔ plan drawing units (deskew rotation, then origin and y flip).
#[derive(Clone, Debug)]
pub struct SheetFrame {
    pub deskew_deg: f64,
    /// 2×3 affine of the deskew (OpenCV `getRotationMatrix2D` about the sheet centre)
    pub rot: [[f64; 3]; 2],
    pub origin_px: P2,
    pub m_per_px: f64,
}

impl SheetFrame {
    /// Sheet pixel (as drawn, before deskew) → plan units.
    pub fn sheet_to_plan(&self, p: P2) -> P2 {
        let r = &self.rot;
        let q = [r[0][0] * p[0] + r[0][1] * p[1] + r[0][2], r[1][0] * p[0] + r[1][1] * p[1] + r[1][2]];
        self.work_to_plan(q)
    }
    /// Deskewed (working) pixel → plan units.
    pub fn work_to_plan(&self, q: P2) -> P2 {
        [(q[0] - self.origin_px[0]) * self.m_per_px, (self.origin_px[1] - q[1]) * self.m_per_px]
    }
    /// Plan units → sheet pixel (as drawn).
    pub fn plan_to_sheet(&self, p: P2) -> P2 {
        let q = [p[0] / self.m_per_px + self.origin_px[0], self.origin_px[1] - p[1] / self.m_per_px];
        let r = &self.rot;
        // inverse of the rotation part (orthonormal) and its translation
        let (a, b, c, d) = (r[0][0], r[0][1], r[1][0], r[1][1]);
        let det = a * d - b * c;
        let (x, y) = (q[0] - r[0][2], q[1] - r[1][2]);
        [(d * x - b * y) / det, (-c * x + a * y) / det]
    }
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub frame: SheetFrame,
    pub stroke_px: f64,
    pub outline: Vec<P2>,
    pub equipment: Vec<(Vec<P2>, f64)>,
    pub stairs: Vec<Vec<P2>>,
    pub structure_lines: Vec<[f64; 4]>,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub m_per_px: f64,
    pub deskew: bool,
    pub min_equipment_m2: f64,
}

impl Default for Options {
    fn default() -> Self {
        Options { m_per_px: 1.0, deskew: true, min_equipment_m2: 0.5 }
    }
}

// ------------------------------------------------------------------ raster helpers

/// OpenCV `getRotationMatrix2D(centre, deg, 1)`.
pub fn rotation_matrix(cx: f64, cy: f64, deg: f64) -> [[f64; 3]; 2] {
    let (a, b) = (deg.to_radians().cos(), deg.to_radians().sin());
    [[a, b, (1.0 - a) * cx - b * cy], [-b, a, b * cx + (1.0 - a) * cy]]
}

/// `warpAffine(img, M, size, INTER_LINEAR, borderValue = 255)`.
fn warp_affine(g: &[u8], w: usize, h: usize, m: &[[f64; 3]; 2]) -> Vec<u8> {
    let (a, b, c, d) = (m[0][0], m[0][1], m[1][0], m[1][1]);
    let det = a * d - b * c;
    let mut out = vec![255u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let (xx, yy) = (x as f64 - m[0][2], y as f64 - m[1][2]);
            let (sx, sy) = ((d * xx - b * yy) / det, (-c * xx + a * yy) / det);
            let (x0, y0) = (sx.floor(), sy.floor());
            let (fx, fy) = (sx - x0, sy - y0);
            let px = |xi: f64, yi: f64| -> f64 {
                if xi < 0.0 || yi < 0.0 || xi >= w as f64 || yi >= h as f64 {
                    255.0
                } else {
                    g[yi as usize * w + xi as usize] as f64
                }
            };
            let v = px(x0, y0) * (1.0 - fx) * (1.0 - fy)
                + px(x0 + 1.0, y0) * fx * (1.0 - fy)
                + px(x0, y0 + 1.0) * (1.0 - fx) * fy
                + px(x0 + 1.0, y0 + 1.0) * fx * fy;
            out[y * w + x] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn gaussian3(g: &[u8], w: usize, h: usize) -> Vec<u8> {
    // OpenCV GaussianBlur((3,3), 0): kernel [1 2 1]/4, BORDER_REFLECT_101
    let refl = |i: isize, n: usize| -> usize {
        if i < 0 {
            (-i) as usize
        } else if i as usize >= n {
            2 * n - 2 - i as usize
        } else {
            i as usize
        }
    };
    let mut t = vec![0u32; w * h];
    for y in 0..h {
        for x in 0..w {
            let s =
                g[y * w + refl(x as isize - 1, w)] as u32 + 2 * g[y * w + x] as u32 + g[y * w + refl(x as isize + 1, w)] as u32;
            t[y * w + x] = s;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let s = t[refl(y as isize - 1, h) * w + x] + 2 * t[y * w + x] + t[refl(y as isize + 1, h) * w + x];
            out[y * w + x] = ((s + 8) / 16) as u8;
        }
    }
    out
}

/// Otsu's threshold (OpenCV `THRESH_OTSU`).
pub fn otsu(g: &[u8]) -> u8 {
    let mut hist = [0f64; 256];
    for &v in g {
        hist[v as usize] += 1.0;
    }
    let n = g.len() as f64;
    let mu: f64 = (0..256).map(|i| i as f64 * hist[i]).sum::<f64>() / n;
    let (mut q1, mut mu1, mut best, mut t) = (0.0, 0.0, -1.0, 0u8);
    for i in 0..256 {
        let p = hist[i] / n;
        let q = q1 + p;
        if q > 0.0 && q < 1.0 {
            let m1 = (mu1 * q1 + i as f64 * p) / q;
            let m2 = (mu - q * m1) / (1.0 - q);
            let s = q * (1.0 - q) * (m1 - m2).powi(2);
            if s > best {
                best = s;
                t = i as u8;
            }
            mu1 = m1;
        } else if q > 0.0 {
            mu1 = (mu1 * q1 + i as f64 * p) / q.max(1e-12);
        }
        q1 = q;
    }
    t
}

/// Connected components of `mask` (8- or 4-connected): labels (0 = background) and per label
/// (area, x0, y0, x1, y1).
pub fn components(mask: &[bool], w: usize, h: usize, eight: bool) -> (Vec<u32>, Vec<(usize, usize, usize, usize, usize)>) {
    let mut lab = vec![0u32; w * h];
    let mut stats = vec![(0, 0, 0, 0, 0)];
    let mut stack = vec![];
    for s in 0..w * h {
        if !mask[s] || lab[s] != 0 {
            continue;
        }
        let id = stats.len() as u32;
        let (mut area, mut x0, mut y0, mut x1, mut y1) = (0usize, usize::MAX, usize::MAX, 0usize, 0usize);
        lab[s] = id;
        stack.push(s);
        while let Some(p) = stack.pop() {
            let (x, y) = (p % w, p / w);
            area += 1;
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
            for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)]
                .into_iter()
                .take(if eight { 8 } else { 4 })
            {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    continue;
                }
                let q = ny as usize * w + nx as usize;
                if mask[q] && lab[q] == 0 {
                    lab[q] = id;
                    stack.push(q);
                }
            }
        }
        stats.push((area, x0, y0, x1, y1));
    }
    (lab, stats)
}

/// Outer boundary of the region `lab == id` (Moore-neighbour tracing, 8-connected, clockwise in image
/// coordinates), pixel centres.
pub fn trace_boundary(lab: &[u32], w: usize, h: usize, id: u32, bbox: (usize, usize)) -> Vec<P2> {
    let inside = |x: i32, y: i32| x >= 0 && y >= 0 && x < w as i32 && y < h as i32 && lab[y as usize * w + x as usize] == id;
    // start: the first pixel of the region in raster order (its top row)
    let (mut sx, mut sy) = (-1i32, -1i32);
    'find: for y in bbox.1..h {
        for x in 0..w {
            if lab[y * w + x] == id {
                sx = x as i32;
                sy = y as i32;
                break 'find;
            }
        }
    }
    if sx < 0 {
        return vec![];
    }
    // 8 neighbours clockwise starting west
    const D: [(i32, i32); 8] = [(-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1)];
    let mut pts = vec![[sx as f64, sy as f64]];
    let (mut cx, mut cy) = (sx, sy);
    let mut back = 0usize; // west of the first raster pixel is outside
    let mut first_dir: Option<usize> = None;
    loop {
        let mut found = None;
        for k in 1..=8 {
            let di = (back + k) % 8;
            if inside(cx + D[di].0, cy + D[di].1) {
                found = Some(di);
                break;
            }
        }
        let Some(di) = found else { break }; // a single pixel
        if cx == sx && cy == sy {
            match first_dir {
                None => first_dir = Some(di),
                Some(f) if f == di => break, // back at the start, leaving the same way: closed
                _ => {}
            }
        }
        cx += D[di].0;
        cy += D[di].1;
        back = (di + 4) % 8; // scan on clockwise from the pixel we came from
        if !(cx == sx && cy == sy) {
            pts.push([cx as f64, cy as f64]);
        }
        if pts.len() > 4 * w * h {
            break;
        }
    }
    // drop the duplicate closing point if any
    while pts.len() > 1 && pts.last() == pts.first() {
        pts.pop();
    }
    pts
}

pub fn arc_length(p: &[P2]) -> f64 {
    (0..p.len()).map(|i| dist(p[i], p[(i + 1) % p.len()])).sum()
}

fn dist(a: P2, b: P2) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

pub fn signed_area(p: &[P2]) -> f64 {
    0.5 * (0..p.len()).map(|i| p[i][0] * p[(i + 1) % p.len()][1] - p[(i + 1) % p.len()][0] * p[i][1]).sum::<f64>()
}

fn seg_dist(p: P2, a: P2, b: P2) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dy * dy;
    if l2 < 1e-12 {
        return dist(p, a);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0);
    dist(p, [a[0] + t * dx, a[1] + t * dy])
}

fn rdp(p: &[P2], eps: f64, out: &mut Vec<P2>) {
    if p.len() < 3 {
        out.push(p[0]);
        return;
    }
    let (a, b) = (p[0], p[p.len() - 1]);
    let (mut k, mut dm) = (0, -1.0);
    for (i, q) in p.iter().enumerate().take(p.len() - 1).skip(1) {
        let d = seg_dist(*q, a, b);
        if d > dm {
            dm = d;
            k = i;
        }
    }
    if dm > eps {
        rdp(&p[..=k], eps, out);
        rdp(&p[k..], eps, out);
    } else {
        out.push(a);
    }
}

/// Douglas–Peucker on a closed curve (OpenCV `approxPolyDP(closed = true)`).
pub fn approx_poly(p: &[P2], eps: f64) -> Vec<P2> {
    if p.len() < 4 {
        return p.to_vec();
    }
    // split at the point farthest from the first
    let far = (1..p.len()).max_by(|&i, &j| dist(p[0], p[i]).total_cmp(&dist(p[0], p[j]))).unwrap();
    let mut a: Vec<P2> = p[..=far].to_vec();
    let mut b: Vec<P2> = p[far..].to_vec();
    b.push(p[0]);
    let mut out = vec![];
    rdp(&a, eps, &mut out);
    rdp(&b, eps, &mut out);
    a.clear();
    // remove consecutive duplicates
    out.dedup_by(|x, y| dist(*x, *y) < 1e-9);
    while out.len() > 1 && dist(out[0], *out.last().unwrap()) < 1e-9 {
        out.pop();
    }
    out
}

/// Mitre offset of a simple polygon by `d` (> 0 grows, < 0 shrinks; shapely `buffer(d, join_style=2)`
/// with its mitre limit 5).
pub fn offset_polygon(p: &[P2], d: f64) -> Option<Vec<P2>> {
    let n = p.len();
    if n < 3 {
        return None;
    }
    let orient = signed_area(p).signum(); // > 0: counter-clockwise in a y-up frame
    if orient == 0.0 {
        return None;
    }
    // outward normal of edge i (p[i] -> p[i+1])
    let normal = |i: usize| {
        let (a, b) = (p[i], p[(i + 1) % n]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dy).max(1e-12);
        // for ccw (positive area), outward is to the right of the direction: (dy, -dx)
        [orient * dy / l, -orient * dx / l]
    };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (n0, n1) = (normal((i + n - 1) % n), normal(i));
        let (a0, a1) =
            ([p[(i + n - 1) % n][0] + d * n0[0], p[(i + n - 1) % n][1] + d * n0[1]], [p[i][0] + d * n1[0], p[i][1] + d * n1[1]]);
        let (d0, d1) = (
            [p[i][0] - p[(i + n - 1) % n][0], p[i][1] - p[(i + n - 1) % n][1]],
            [p[(i + 1) % n][0] - p[i][0], p[(i + 1) % n][1] - p[i][1]],
        );
        let den = d0[0] * d1[1] - d0[1] * d1[0];
        let q = if den.abs() < 1e-9 * (d0[0].hypot(d0[1]) * d1[0].hypot(d1[1])).max(1e-12) {
            [p[i][0] + d * n1[0], p[i][1] + d * n1[1]]
        } else {
            let r = [a1[0] - a0[0], a1[1] - a0[1]];
            let t = (r[0] * d1[1] - r[1] * d1[0]) / den;
            [a0[0] + t * d0[0], a0[1] + t * d0[1]]
        };
        // mitre limit 5: clamp the corner's distance from the vertex
        let (vx, vy) = (q[0] - p[i][0], q[1] - p[i][1]);
        let l = vx.hypot(vy);
        let lim = 5.0 * d.abs();
        out.push(if l > lim { [p[i][0] + vx / l * lim, p[i][1] + vy / l * lim] } else { q });
    }
    let a = signed_area(&out);
    if a.signum() != orient || a.abs() < 1e-9 {
        return None;
    }
    Some(out)
}

pub fn point_in_polygon(q: P2, p: &[P2]) -> bool {
    let mut inside = false;
    let n = p.len();
    let mut j = n - 1;
    for i in 0..n {
        let (a, b) = (p[i], p[j]);
        if (a[1] > q[1]) != (b[1] > q[1]) && q[0] < (b[0] - a[0]) * (q[1] - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn convex_hull(pts: &[P2]) -> Vec<P2> {
    let mut p: Vec<P2> = pts.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cross = |o: P2, a: P2, b: P2| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut lo: Vec<P2> = vec![];
    for q in &p {
        while lo.len() >= 2 && cross(lo[lo.len() - 2], lo[lo.len() - 1], *q) <= 0.0 {
            lo.pop();
        }
        lo.push(*q);
    }
    let mut up: Vec<P2> = vec![];
    for q in p.iter().rev() {
        while up.len() >= 2 && cross(up[up.len() - 2], up[up.len() - 1], *q) <= 0.0 {
            up.pop();
        }
        up.push(*q);
    }
    lo.pop();
    up.pop();
    lo.extend(up);
    lo
}

/// Minimum-area rectangle (OpenCV `minAreaRect`): centre, (along, across) sizes, angle (rad) of the
/// `along` side.
pub fn min_area_rect(pts: &[P2]) -> Option<(P2, [f64; 2], f64)> {
    let h = convex_hull(pts);
    if h.len() < 3 {
        return None;
    }
    let mut best: Option<(f64, P2, [f64; 2], f64)> = None;
    for i in 0..h.len() {
        let (a, b) = (h[i], h[(i + 1) % h.len()]);
        let th = (b[1] - a[1]).atan2(b[0] - a[0]);
        let (c, s) = (th.cos(), th.sin());
        let (mut u0, mut u1, mut v0, mut v1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for q in &h {
            let (u, v) = (c * q[0] + s * q[1], -s * q[0] + c * q[1]);
            u0 = u0.min(u);
            u1 = u1.max(u);
            v0 = v0.min(v);
            v1 = v1.max(v);
        }
        let area = (u1 - u0) * (v1 - v0);
        if best.as_ref().is_none_or(|b| area < b.0) {
            let (um, vm) = (0.5 * (u0 + u1), 0.5 * (v0 + v1));
            best = Some((area, [c * um - s * vm, s * um + c * vm], [u1 - u0, v1 - v0], th));
        }
    }
    best.map(|b| (b.1, b.2, b.3))
}

// ------------------------------------------------------------------ the notebook's steps

/// Dominant drawing orientation (deg in [−45, 45)) from segments at least `min_len` long.
pub fn deskew_angle(segs: &[[f64; 4]], min_len: f64) -> f64 {
    let long: Vec<(f64, f64)> = segs
        .iter()
        .filter_map(|s| {
            let l = (s[2] - s[0]).hypot(s[3] - s[1]);
            (l >= min_len).then(|| {
                let mut a = (s[3] - s[1]).atan2(s[2] - s[0]).to_degrees().rem_euclid(90.0);
                if a >= 45.0 {
                    a -= 90.0;
                }
                (a, l)
            })
        })
        .collect();
    if long.len() < 5 {
        return 0.0;
    }
    let mut hist = [0f64; 180];
    for (a, l) in &long {
        let k = (((a + 45.0) / 0.5) as usize).min(179);
        hist[k] += l;
    }
    let k = (0..180).max_by(|&i, &j| hist[i].total_cmp(&hist[j])).unwrap();
    let (lo, hi) = (-45.0 + 0.5 * k.saturating_sub(1) as f64, -45.0 + 0.5 * (k + 2).min(180) as f64);
    let (mut s, mut sw) = (0.0, 0.0);
    for (a, l) in &long {
        if *a >= lo && *a <= hi {
            s += a * l;
            sw += l;
        }
    }
    if sw > 0.0 {
        s / sw
    } else {
        0.0
    }
}

/// Longest run of evenly spaced stripe starts (`_regular_run`): (stripes, first index, last index).
fn regular_run(starts: &[usize]) -> (usize, usize, usize) {
    if starts.len() < 3 {
        return (0, 0, 0);
    }
    let gaps: Vec<f64> = starts.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
    let mut g = gaps.clone();
    g.sort_by(|a, b| a.total_cmp(b));
    let med = if g.len() % 2 == 1 { g[g.len() / 2] } else { 0.5 * (g[g.len() / 2 - 1] + g[g.len() / 2]) };
    let (mut best, mut cur, mut end) = (0usize, 0usize, 0usize);
    for (k, gp) in gaps.iter().enumerate() {
        cur = if (gp - med).abs() < 0.35 * med { cur + 1 } else { 0 };
        if cur > best {
            best = cur;
            end = k + 1;
        }
    }
    if best == 0 {
        (0, 0, 0)
    } else {
        (best + 1, end - best, end)
    }
}

/// Treads of a stair block (`stair_score`): the number of evenly spaced ink stripes across the block
/// and the tread box (sheet pixels).
fn stair_score(ink: &[bool], w: usize, h: usize, rect: (P2, [f64; 2], f64)) -> (usize, Option<Vec<P2>>) {
    let (c, sz, th) = rect;
    let (bw, bh) = (sz[0].round() as usize + 2, sz[1].round() as usize + 2);
    if sz[0] < 4.0 || sz[1] < 4.0 {
        return (0, None);
    }
    let (cs, sn) = (th.cos(), th.sin());
    let to_sheet = |u: f64, v: f64| {
        let (x, y) = (u - bw as f64 / 2.0, v - bh as f64 / 2.0);
        [c[0] + cs * x - sn * y, c[1] + sn * x + cs * y]
    };
    let crop: Vec<bool> = (0..bh)
        .flat_map(|v| (0..bw).map(move |u| (u, v)))
        .map(|(u, v)| {
            let q = to_sheet(u as f64, v as f64);
            let (x, y) = (q[0].round(), q[1].round());
            x >= 0.0 && y >= 0.0 && (x as usize) < w && (y as usize) < h && ink[y as usize * w + x as usize]
        })
        .collect();
    let mut best: (usize, Option<Vec<P2>>) = (0, None);
    for axis in 0..2 {
        // stripes run along `cols` of C: C(r, col)
        let (nr, nc) = if axis == 0 { (bh, bw) } else { (bw, bh) };
        let at = |r: usize, col: usize| if axis == 0 { crop[r * bw + col] } else { crop[col * bw + r] };
        let prof: Vec<f64> = (0..nc).map(|col| (0..nr).filter(|&r| at(r, col)).count() as f64 / nr as f64).collect();
        let mut sorted = prof.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let p95 = sorted[((sorted.len() - 1) as f64 * 0.95).round() as usize];
        let thr = 0.25f64.max(0.6 * p95);
        let on: Vec<bool> = prof.iter().map(|v| *v > thr).collect();
        let starts: Vec<usize> = (1..on.len()).filter(|&i| on[i] && !on[i - 1]).collect();
        let (n, i0, i1) = regular_run(&starts);
        if n <= best.0 {
            continue;
        }
        let (c0, c1) = (starts[i0], (starts[i1] + 2).min(nc));
        let rows: Vec<usize> =
            (0..nr).filter(|&r| (c0..c1).filter(|&col| at(r, col)).count() as f64 / (c1 - c0).max(1) as f64 > 0.3).collect();
        let (Some(&r0), Some(&r1)) = (rows.first(), rows.last()) else { continue };
        let corners = [[c0, r0], [c1, r0], [c1, r1], [c0, r1]];
        let poly: Vec<P2> = corners
            .iter()
            .map(|&[col, r]| if axis == 0 { to_sheet(col as f64, r as f64) } else { to_sheet(r as f64, col as f64) })
            .collect();
        best = (n, Some(poly));
    }
    best
}

/// Vectorise a GA sheet (gray, row-major).
pub fn vectorise(gray: &[u8], w: usize, h: usize, o: &Options) -> Result<Plan, String> {
    if gray.len() != w * h || w < 16 || h < 16 {
        return Err("GA drawing: empty or bad image".into());
    }
    // 1. deskew from long LSD segments
    let segs0 = lsd::detect(gray, w, h);
    let mut angle = 0.0;
    let mut rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mut work = gray.to_vec();
    if o.deskew && !segs0.is_empty() {
        angle = deskew_angle(&segs0, 40.0);
        if angle.abs() > 0.2 {
            rot = rotation_matrix(w as f64 / 2.0, h as f64 / 2.0, angle);
            work = warp_affine(gray, w, h, &rot);
        } else {
            angle = 0.0;
        }
    }
    let segs = if angle != 0.0 { lsd::detect(&work, w, h) } else { segs0 };
    // 2. ink
    let g = gaussian3(&work, w, h);
    let t = otsu(&g);
    let mut ink: Vec<bool> = g.iter().map(|&v| v <= t).collect();
    let (lab0, st0) = components(&ink, w, h, true);
    for (i, l) in lab0.iter().enumerate() {
        if *l > 0 && st0[*l as usize].0 < 6 {
            ink[i] = false;
        }
    }
    let (lab, stats) = components(&ink, w, h, true);
    if stats.len() < 2 {
        return Err("GA drawing: no ink found".into());
    }
    // 3. deck outline: the biggest ink component (area × bbox)
    let big = (1..stats.len())
        .max_by(|&i, &j| {
            let f = |k: usize| {
                let s = stats[k];
                s.0 as f64 * (s.3 - s.1 + 1) as f64 * (s.4 - s.2 + 1) as f64
            };
            f(i).total_cmp(&f(j))
        })
        .unwrap();
    let raw = trace_boundary(&lab, w, h, big as u32, (stats[big].1, stats[big].2));
    let outer0 = approx_poly(&raw, 0.004 * arc_length(&raw));
    if outer0.len() < 3 {
        return Err("GA drawing: no closed deck outline".into());
    }
    let deck_stroke = stats[big].0 as f64 / arc_length(&outer0).max(1.0);
    let outer = offset_polygon(&outer0, -deck_stroke / 2.0).unwrap_or(outer0);
    let (ox, oy) = (outer.iter().map(|p| p[0]).fold(f64::MAX, f64::min), outer.iter().map(|p| p[1]).fold(f64::MIN, f64::max));
    let frame = SheetFrame { deskew_deg: angle, rot, origin_px: [ox, oy], m_per_px: o.m_per_px };
    // stroke: ink area / perimeter over the closed outlines (ink components with a hole)
    let bg: Vec<bool> = ink.iter().map(|v| !v).collect();
    let (hl, hs) = components(&bg, w, h, false);
    let mut with_hole = vec![false; stats.len()];
    let mut holes = vec![];
    for (k, s) in hs.iter().enumerate().skip(1) {
        let touches = s.1 == 0 || s.2 == 0 || s.3 == w - 1 || s.4 == h - 1;
        if touches {
            continue;
        }
        // the ink component just left of the hole's first raster pixel encloses it
        let first = (s.2 * w..(s.2 + 1) * w).find(|&i| hl[i] == k as u32).unwrap();
        if first % w > 0 {
            let enc = lab[first - 1] as usize;
            if enc > 0 {
                with_hole[enc] = true;
            }
        }
        holes.push(k);
    }
    let mut strokes = vec![];
    for k in 1..stats.len() {
        if with_hole[k] {
            let b = trace_boundary(&lab, w, h, k as u32, (stats[k].1, stats[k].2));
            let l = arc_length(&b);
            if l > 40.0 {
                strokes.push(stats[k].0 as f64 / l);
            }
        }
    }
    strokes.sort_by(|a, b| a.total_cmp(b));
    let stroke = if strokes.is_empty() { 2.0 } else { strokes[strokes.len() / 2] };
    // 4. equipment: enclosed paper regions inside the deck
    let deck_area = signed_area(&outer).abs();
    let min_px = o.min_equipment_m2 / (o.m_per_px * o.m_per_px);
    let mut regions: Vec<(Vec<P2>, f64)> = vec![];
    for &k in &holes {
        let s = hs[k];
        let a = s.0 as f64;
        if a < min_px || a > 0.5 * deck_area {
            continue;
        }
        let b = trace_boundary(&hl, w, h, k as u32, (s.1, s.2));
        if b.len() < 3 {
            continue;
        }
        let n = b.len() as f64;
        let cen = [b.iter().map(|p| p[0]).sum::<f64>() / n, b.iter().map(|p| p[1]).sum::<f64>() / n];
        if !point_in_polygon(cen, &outer) {
            continue;
        }
        let poly = approx_poly(&b, 1.5);
        if poly.len() < 3 {
            continue; // the notebook's shapely trips over these (a hole that is a thin sliver)
        }
        // the traced boundary is on the paper pixels next to the ink: grow onto the line's centre
        let Some(grown) = offset_polygon(&poly, stroke / 2.0 + 1.0) else { continue };
        let rect = min_area_rect(&b).map(|r| r.1[0] * r.1[1]).unwrap_or(f64::MAX);
        let rectangularity = (a / rect.max(1e-9)).min(1.0);
        regions.push((grown, rectangularity));
    }
    // 5. stairs: hatched blocks made solid by a 7×7 closing, confirmed by evenly spaced treads
    let closed = close(&ink, w, h, 3);
    let (l2, s2) = components(&closed, w, h, true);
    let mut stairs: Vec<Vec<P2>> = vec![];
    for k in 1..s2.len() {
        let (ak, x0, y0, x1, y1) = s2[k];
        let (wk, hk) = (x1 - x0 + 1, y1 - y0 + 1);
        if (ak as f64) * o.m_per_px * o.m_per_px < 0.8 || (ak as f64) < 0.6 * (wk * hk) as f64 || k == big && wk * hk > w * h / 4
        {
            continue;
        }
        let b = trace_boundary(&l2, w, h, k as u32, (x0, y0));
        let Some(rect) = min_area_rect(&b) else { continue };
        let (n, bx) = stair_score(&ink, w, h, rect);
        if n >= 6 {
            if let Some(bx) = bx {
                stairs.push(bx);
            }
        }
    }
    regions.retain(|(r, _)| {
        !stairs.iter().any(|s| {
            let sg = offset_polygon(s, 3.0).unwrap_or_else(|| s.clone());
            r.iter().all(|p| point_in_polygon(*p, &sg))
        })
    });
    let to_plan = |pts: &[P2]| pts.iter().map(|p| frame.work_to_plan(*p)).collect::<Vec<_>>();
    Ok(Plan {
        outline: to_plan(&outer),
        equipment: regions.iter().map(|(r, q)| (to_plan(r), *q)).collect(),
        stairs: stairs.iter().map(|s| to_plan(s)).collect(),
        structure_lines: segs
            .iter()
            .map(|s| {
                let (a, b) = (frame.work_to_plan([s[0], s[1]]), frame.work_to_plan([s[2], s[3]]));
                [a[0], a[1], b[0], b[1]]
            })
            .collect(),
        stroke_px: stroke,
        frame,
    })
}

/// Binary closing with a (2r+1)² square (dilate, then erode).
fn close(m: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    let pass = |src: &[bool], dilate: bool| -> Vec<bool> {
        // separable: rows then columns
        let mut t = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let (a, b) = (x.saturating_sub(r), (x + r).min(w - 1));
                t[y * w + x] = if dilate { (a..=b).any(|i| src[y * w + i]) } else { (a..=b).all(|i| src[y * w + i]) };
            }
        }
        let mut o = vec![false; w * h];
        for y in 0..h {
            let (a, b) = (y.saturating_sub(r), (y + r).min(h - 1));
            for x in 0..w {
                o[y * w + x] = if dilate { (a..=b).any(|i| t[i * w + x]) } else { (a..=b).all(|i| t[i * w + x]) };
            }
        }
        o
    };
    pass(&pass(m, true), false)
}

/// Camera mast marks clicked on the sheet, the AprilTag list and names: what the vectorised drawing
/// needs to become a `vg360.ga-deck/v1` file (the notebook's `ga_json_from_drawing` inputs).
pub struct SheetInputs {
    pub site: String,
    pub deck: String,
    /// camera id → (mast mark in sheet pixels, image size, mount height if known)
    pub mounts: BTreeMap<String, (P2, (u32, u32), Option<f64>)>,
    pub apriltags: Value,
    /// optional zones drawn on the sheet (pixels): same schema as GA zones
    pub zones: Vec<Value>,
    pub handrails: bool,
    pub default_height_m: f64,
}

impl SheetInputs {
    /// `{site, deck, camera_mounts: [{camera_id, mast_px: [x, y], image_size, height_m?}], apriltags,
    /// zones?: [{id, rules, polygon_px | center_px + r_px}], handrails?, default_height_m?}`
    pub fn from_json(v: &Value) -> Result<SheetInputs, String> {
        let mut mounts = BTreeMap::new();
        for m in v["camera_mounts"].as_array().ok_or("mounts file: no camera_mounts")? {
            let id = m["camera_id"].as_str().ok_or("camera_mounts[]: no camera_id")?;
            let p = [
                m["mast_px"][0].as_f64().ok_or(format!("{id}: no mast_px"))?,
                m["mast_px"][1].as_f64().ok_or(format!("{id}: no mast_px"))?,
            ];
            let sz = (m["image_size"][0].as_u64().unwrap_or(1280) as u32, m["image_size"][1].as_u64().unwrap_or(720) as u32);
            mounts.insert(id.to_string(), (p, sz, m["height_m"].as_f64()));
        }
        if !v["apriltags"].is_array() {
            return Err("mounts file: no apriltags list [{id, size_m, mount}]".into());
        }
        Ok(SheetInputs {
            site: v["site"].as_str().unwrap_or("SITE").into(),
            deck: v["deck"].as_str().unwrap_or("DECK").into(),
            mounts,
            apriltags: v["apriltags"].clone(),
            zones: v["zones"].as_array().cloned().unwrap_or_default(),
            handrails: v["handrails"].as_bool().unwrap_or(true),
            default_height_m: v["default_height_m"].as_f64().unwrap_or(2.5),
        })
    }
}

fn r3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn pj(p: P2) -> Value {
    json!([r3(p[0]), r3(p[1])])
}

/// The notebook's `ga_json_from_drawing`: outline edges (ground + handrails at 0.55 / 1.1 m), equipment
/// footprints (default height, `height_source: default`) and their edges, stairs, named outline
/// corners, the mast marks through the sheet frame; drawing units.
pub fn ga_json(plan: &Plan, inp: &SheetInputs) -> Value {
    let mut lines = vec![];
    let o = &plan.outline;
    for i in 0..o.len() {
        let (a, b) = (o[i], o[(i + 1) % o.len()]);
        lines.push(json!({"a": pj(a), "b": pj(b), "z_m": 0.0, "kind": "ground"}));
        if inp.handrails {
            for z in [0.55, 1.1] {
                lines.push(json!({"a": pj(a), "b": pj(b), "z_m": z, "kind": "handrail"}));
            }
        }
    }
    let mut fps = vec![];
    for (k, (poly, rect)) in plan.equipment.iter().enumerate() {
        fps.push(json!({"name": format!("GA-E{:03}", k + 1), "polygon": poly.iter().map(|p| pj(*p)).collect::<Vec<_>>(),
                        "height_m": inp.default_height_m, "height_source": "default", "rectangularity": r3(*rect)}));
        for i in 0..poly.len() {
            lines.push(json!({"a": pj(poly[i]), "b": pj(poly[(i + 1) % poly.len()]), "z_m": 0.0, "kind": "ground"}));
        }
    }
    for (k, s) in plan.stairs.iter().enumerate() {
        fps.push(json!({"name": format!("GA-S{:02}", k + 1), "polygon": s.iter().map(|p| pj(*p)).collect::<Vec<_>>(),
                        "height_m": 0.3, "height_source": "stair", "kind": "stair"}));
    }
    let named: serde_json::Map<String, Value> = o.iter().enumerate().map(|(i, p)| (format!("outline_{i}"), pj(*p))).collect();
    let mounts: Vec<Value> = inp
        .mounts
        .iter()
        .map(|(id, (p, sz, hgt))| {
            json!({"camera_id": id, "mast_du": pj(plan.frame.sheet_to_plan(*p)), "height_m": hgt, "image_size": [sz.0, sz.1], "ptz_preset": "1"})
        })
        .collect();
    let zones: Vec<Value> = inp
        .zones
        .iter()
        .map(|z| {
            let mut z2 = z.clone();
            let m = z.as_object().cloned().unwrap_or_default();
            if let Some(p) = m.get("polygon_px").and_then(|p| p.as_array()) {
                let pts: Vec<Value> = p
                    .iter()
                    .map(|q| pj(plan.frame.sheet_to_plan([q[0].as_f64().unwrap_or(0.0), q[1].as_f64().unwrap_or(0.0)])))
                    .collect();
                z2["polygon"] = json!(pts);
                z2.as_object_mut().unwrap().remove("polygon_px");
            }
            if let (Some(cx), Some(cy)) = (z["center_px"][0].as_f64(), z["center_px"][1].as_f64()) {
                z2["center"] = pj(plan.frame.sheet_to_plan([cx, cy]));
                z2["r"] = json!(r3(z["r_px"].as_f64().unwrap_or(0.0) * plan.frame.m_per_px));
                let o = z2.as_object_mut().unwrap();
                o.remove("center_px");
                o.remove("r_px");
            }
            z2
        })
        .collect();
    json!({
        "schema": "vg360.ga-deck/v1", "site": inp.site, "deck": inp.deck, "units": "drawing_units",
        "source": "GA drawing vectorised in Rust (vg360-calib vectorise: LSD deskew + ink topology)",
        "deskew_deg": r3(plan.frame.deskew_deg), "stroke_px": r3(plan.stroke_px),
        "sheet_frame": {"rot": plan.frame.rot, "origin_px": pj(plan.frame.origin_px), "du_per_px": plan.frame.m_per_px},
        "outline": o.iter().map(|p| pj(*p)).collect::<Vec<_>>(), "lines": lines, "footprints": fps,
        "named_points": named, "tape_measurements": [], "apriltags": inp.apriltags, "camera_mounts": mounts, "zones": zones,
    })
}

/// An RGB check image: the sheet with the vectorised outline (blue), equipment (green), stairs (orange)
/// and mast marks (red) drawn on it, for the engineer to compare with the drawing.
pub fn check_image(gray: &[u8], w: usize, h: usize, plan: &Plan, inp: Option<&SheetInputs>) -> image::RgbImage {
    let mut img = image::RgbImage::from_fn(w as u32, h as u32, |x, y| {
        let v = gray[y as usize * w + x as usize] / 2 + 120;
        image::Rgb([v, v, v])
    });
    let mut line = |a: P2, b: P2, c: [u8; 3]| {
        let n = (dist(a, b) * 2.0).ceil().max(1.0) as usize;
        for i in 0..=n {
            let t = i as f64 / n as f64;
            let (x, y) = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (xx, yy) = (x.round() as i64 + dx, y.round() as i64 + dy);
                if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                    img.put_pixel(xx as u32, yy as u32, image::Rgb(c));
                }
            }
        }
    };
    let ring = |pts: &[P2], c: [u8; 3], line: &mut dyn FnMut(P2, P2, [u8; 3])| {
        let s: Vec<P2> = pts.iter().map(|p| plan.frame.plan_to_sheet(*p)).collect();
        for i in 0..s.len() {
            line(s[i], s[(i + 1) % s.len()], c);
        }
    };
    ring(&plan.outline, [21, 101, 192], &mut line);
    for (e, _) in &plan.equipment {
        ring(e, [46, 125, 50], &mut line);
    }
    for s in &plan.stairs {
        ring(s, [239, 108, 0], &mut line);
    }
    if let Some(inp) = inp {
        for (p, _, _) in inp.mounts.values() {
            line([p[0] - 6.0, p[1] - 6.0], [p[0] + 6.0, p[1] + 6.0], [198, 40, 40]);
            line([p[0] - 6.0, p[1] + 6.0], [p[0] + 6.0, p[1] - 6.0], [198, 40, 40]);
        }
    }
    img
}

/// `vg360-calib ga-vectorise --drawing ga.png --mounts mounts.json --out ga_deck.json [--check check.png]
/// [--no-deskew] [--min-equipment-m2 0.5]`
pub fn cli(args: &[String]) -> Result<(), String> {
    let usage = "ga-vectorise --drawing GA.png --mounts MOUNTS.json --out GA_DECK.json [--check CHECK.png] [--no-deskew] [--min-equipment-m2 0.5]";
    let arg = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let drawing = arg("--drawing").ok_or(usage)?;
    let out = arg("--out").ok_or(usage)?;
    let img = image::open(&drawing)
        .map_err(|e| format!("{drawing}: {e} (export a PDF sheet to PNG at about 200 dpi first)"))?
        .to_luma8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let o = Options {
        deskew: !args.iter().any(|a| a == "--no-deskew"),
        min_equipment_m2: arg("--min-equipment-m2").and_then(|s| s.parse().ok()).unwrap_or(0.5),
        ..Default::default()
    };
    let inp = match arg("--mounts") {
        Some(m) => Some(SheetInputs::from_json(
            &serde_json::from_str(&std::fs::read_to_string(&m).map_err(|e| format!("{m}: {e}"))?)
                .map_err(|e| format!("{m}: {e}"))?,
        )?),
        None => None,
    };
    let t0 = std::time::Instant::now();
    let plan = vectorise(img.as_raw(), w, h, &o)?;
    let ga = match &inp {
        Some(i) => ga_json(&plan, i),
        None => ga_json(
            &plan,
            &SheetInputs {
                site: "SITE".into(),
                deck: "DECK".into(),
                mounts: BTreeMap::new(),
                apriltags: json!([]),
                zones: vec![],
                handrails: true,
                default_height_m: 2.5,
            },
        ),
    };
    std::fs::write(&out, serde_json::to_string_pretty(&ga).unwrap()).map_err(|e| format!("{out}: {e}"))?;
    if let Some(c) = arg("--check") {
        check_image(img.as_raw(), w, h, &plan, inp.as_ref()).save(&c).map_err(|e| format!("{c}: {e}"))?;
    }
    println!(
        "GA drawing {w}x{h}: deskew {:.2}°, stroke {:.1} px, outline {} corners, {} equipment footprint(s), {} stair(s), {} mast mark(s); {:.1} s -> {out}",
        plan.frame.deskew_deg,
        plan.stroke_px,
        plan.outline.len(),
        plan.equipment.len(),
        plan.stairs.len(),
        inp.as_ref().map(|i| i.mounts.len()).unwrap_or(0),
        t0.elapsed().as_secs_f64()
    );
    if inp.is_none() {
        println!("no --mounts: the JSON has no camera_mounts or apriltags yet; add them before calibrating");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_helpers() {
        let sq = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let g = offset_polygon(&sq, 1.0).unwrap();
        assert!((signed_area(&g) - 144.0).abs() < 1e-9, "{g:?}");
        let s = offset_polygon(&sq, -1.0).unwrap();
        assert!((signed_area(&s) - 64.0).abs() < 1e-9);
        // clockwise input too
        let cw: Vec<P2> = sq.iter().rev().cloned().collect();
        assert!((signed_area(&offset_polygon(&cw, 1.0).unwrap()).abs() - 144.0).abs() < 1e-9);
        let (c, sz, _) = min_area_rect(&[[0.0, 0.0], [4.0, 4.0], [2.0, 6.0], [-2.0, 2.0]]).unwrap();
        assert!((sz[0] * sz[1] - 16.0).abs() < 1e-6 && (c[0] - 1.0).abs() < 1e-9 && (c[1] - 3.0).abs() < 1e-9, "{c:?} {sz:?}");
        assert!(point_in_polygon([5.0, 5.0], &sq) && !point_in_polygon([11.0, 5.0], &sq));
        let dense: Vec<P2> = (0..40)
            .map(|i| [i as f64 * 0.25, 0.01 * ((i % 2) as f64)])
            .chain((0..40).map(|i| [10.0, i as f64 * 0.25]))
            .chain((0..40).map(|i| [10.0 - i as f64 * 0.25, 10.0]))
            .chain((0..40).map(|i| [0.0, 10.0 - i as f64 * 0.25]))
            .collect();
        assert_eq!(approx_poly(&dense, 0.5).len(), 4);
        let m = rotation_matrix(50.0, 40.0, 1.2);
        let f = SheetFrame { deskew_deg: 1.2, rot: m, origin_px: [10.0, 90.0], m_per_px: 1.0 };
        let p = [33.0, 21.0];
        let q = f.plan_to_sheet(f.sheet_to_plan(p));
        assert!(dist(p, q) < 1e-9);
    }

    /// A drawn sheet: thick deck outline, three equipment boxes, a label touching one, 1.5° skew.
    #[test]
    fn vectorises_a_drawn_sheet() {
        let (w, h) = (700usize, 500usize);
        let mut g = vec![250u8; w * h];
        let rect = |g: &mut Vec<u8>, x0: usize, y0: usize, x1: usize, y1: usize, t: usize| {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    if x < x0 + t || x + t > x1 || y < y0 + t || y + t > y1 {
                        g[y * w + x] = 20;
                    }
                }
            }
        };
        rect(&mut g, 50, 50, 650, 450, 5);
        rect(&mut g, 100, 100, 200, 180, 2);
        rect(&mut g, 300, 120, 420, 260, 2);
        rect(&mut g, 480, 300, 600, 400, 2);
        for x in 310..330 {
            g[190 * w + x] = 20; // a label stroke inside a box
        }
        let m = rotation_matrix(w as f64 / 2.0, h as f64 / 2.0, -1.5);
        let sheet = warp_affine(&g, w, h, &m);
        let plan = vectorise(&sheet, w, h, &Options::default()).unwrap();
        assert!((plan.frame.deskew_deg - 1.5).abs() < 0.2, "deskew {}", plan.frame.deskew_deg);
        assert_eq!(plan.outline.len(), 4, "{:?}", plan.outline);
        // the outline's centre line: 600 - 5 = 595 by 395 drawing units
        let xs: Vec<f64> = plan.outline.iter().map(|p| p[0]).collect();
        let ys: Vec<f64> = plan.outline.iter().map(|p| p[1]).collect();
        let (bw, bh) = (
            xs.iter().cloned().fold(f64::MIN, f64::max) - xs.iter().cloned().fold(f64::MAX, f64::min),
            ys.iter().cloned().fold(f64::MIN, f64::max) - ys.iter().cloned().fold(f64::MAX, f64::min),
        );
        assert!((bw - 595.0).abs() < 3.0 && (bh - 395.0).abs() < 3.0, "{bw} x {bh}");
        let mut areas: Vec<f64> = plan.equipment.iter().map(|(p, _)| signed_area(p).abs()).collect();
        areas.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(areas.len(), 3, "{areas:?}");
        // centre-line areas: 99x79, 119x139, 119x99
        for (a, t) in areas.iter().zip([99.0 * 79.0, 119.0 * 99.0, 119.0 * 139.0]) {
            assert!((a / t - 1.0).abs() < 0.04, "{a} vs {t}");
        }
    }
}
