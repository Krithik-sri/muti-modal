//! Temporal median, duplicate-line merging (notebook section 2), vanishing points by sequential RANSAC
//! (section 3) and the camera from vanishing points (section 4).
use crate::geom::{k_matrix, weighted_median, Rng, M3, V3};

pub type Seg = [f64; 4];

pub fn seg_len(s: &Seg) -> f64 {
    (s[2] - s[0]).hypot(s[3] - s[1])
}

/// Median of N gray frames: people, vehicles and swinging loads that cover a pixel in fewer than half
/// the frames disappear; fixed structure stays. (numpy median of an even count averages the middle two.)
pub fn temporal_median(frames: &[&[u8]]) -> Vec<u8> {
    let n = frames.len();
    let len = frames[0].len();
    let mut v = vec![0u8; n];
    (0..len)
        .map(|i| {
            for (k, f) in frames.iter().enumerate() {
                v[k] = f[i];
            }
            v.sort_unstable();
            if n % 2 == 1 {
                v[n / 2]
            } else {
                // numpy: mean of the middle two, then astype(uint8) truncates
                ((v[n / 2 - 1] as f64 + v[n / 2] as f64) / 2.0) as u8
            }
        })
        .collect()
}

/// Keep the longest of near-identical segments (same orientation, close, overlapping): LSD reports both
/// edges of a painted line.
pub fn merge_duplicate_lines(lines: &[Seg], ang_tol: f64, dist_tol: f64) -> Vec<Seg> {
    let l: Vec<f64> = lines.iter().map(seg_len).collect();
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
    let ang: Vec<f64> = lines.iter().map(|s| (s[3] - s[1]).atan2(s[2] - s[0]).to_degrees().rem_euclid(180.0)).collect();
    let mut keep: Vec<usize> = Vec::new();
    for &i in &order {
        let mid = [(lines[i][0] + lines[i][2]) / 2.0, (lines[i][1] + lines[i][3]) / 2.0];
        let dup = keep.iter().any(|&j| {
            let da = (ang[i] - ang[j]).abs();
            if da.min(180.0 - da) > ang_tol {
                return false;
            }
            let s = &lines[j];
            let n = l[j] + 1e-9;
            let d = [(s[2] - s[0]) / n, (s[3] - s[1]) / n];
            let rel = [mid[0] - s[0], mid[1] - s[1]];
            if (rel[0] * -d[1] + rel[1] * d[0]).abs() > dist_tol {
                return false;
            }
            let t = rel[0] * d[0] + rel[1] * d[1];
            (-2.0..=l[j] + 2.0).contains(&t)
        });
        if !dup {
            keep.push(i);
        }
    }
    keep.iter().map(|&i| lines[i]).collect()
}

/// The notebook's LSD path: segments ≥ 20 px, duplicates merged.
pub fn lsd_lines(gray: &[u8], w: usize, h: usize) -> Vec<Seg> {
    let raw: Vec<Seg> = crate::lsd::detect(gray, w, h).into_iter().filter(|s| seg_len(s) >= 20.0).collect();
    merge_duplicate_lines(&raw, 2.0, 2.5)
}

fn homog_line(s: &Seg) -> V3 {
    let l = V3::new(s[0], s[1], 1.0).cross(&V3::new(s[2], s[3], 1.0));
    l / (l[0].hypot(l[1]) + 1e-12)
}

/// Angle (deg) between a segment and the line from its midpoint to the VP (the VP may be at infinity).
pub fn vp_angular_error(s: &Seg, vp: &V3) -> f64 {
    let mid = [(s[0] + s[2]) / 2.0, (s[1] + s[3]) / 2.0];
    let d = [s[2] - s[0], s[3] - s[1]];
    let e = if vp[2].abs() > 1e-9 { [vp[0] / vp[2] - mid[0], vp[1] / vp[2] - mid[1]] } else { [vp[0], vp[1]] };
    let c = (d[0] * e[0] + d[1] * e[1]).abs() / (d[0].hypot(d[1]) * e[0].hypot(e[1]) + 1e-12);
    c.clamp(0.0, 1.0).acos().to_degrees()
}

/// Sine of the largest angle between two segment directions of the group (0 when all are parallel or
/// collinear in the image: no VP can be located from them). Segments shorter than 1e-9 are ignored.
pub fn direction_spread(lines: &[Seg], idx: &[usize]) -> f64 {
    let dirs: Vec<[f64; 2]> = idx
        .iter()
        .filter_map(|&i| {
            let s = &lines[i];
            let (dx, dy) = (s[2] - s[0], s[3] - s[1]);
            let n = dx.hypot(dy);
            (n > 1e-9).then(|| [dx / n, dy / n])
        })
        .collect();
    let mut m = 0.0f64;
    for (a, p) in dirs.iter().enumerate() {
        for q in &dirs[a + 1..] {
            m = m.max((p[0] * q[1] - p[1] * q[0]).abs());
        }
    }
    m
}

/// A line group whose directions spread less than this has no locatable VP (test_clifford `vp_calibrate`).
pub const MIN_DIRECTION_SPREAD: f64 = 1e-6;

/// Least-squares intersection of lines: min Σ w_i (l_i·v)², |v| = 1 (the notebook's `refine_vp`,
/// length-weighted). Hartley-normalised as test_clifford's `vanishing_point`: segment end points are
/// moved to their centroid and scaled to mean distance √2 before the eigen-solve (pixel coordinates
/// in the hundreds make the 3 × 3 scatter matrix badly conditioned), and the normalisation is undone
/// on the homogeneous result, so VPs at infinity (v_z ≈ 0) stay representable. None for a degenerate
/// group (< 2 usable segments, or all directions within [`MIN_DIRECTION_SPREAD`]).
fn refine_vp(lines: &[Seg], idx: &[usize], w: &[f64]) -> Option<V3> {
    let usable: Vec<usize> = idx.iter().copied().filter(|&i| seg_len(&lines[i]) > 1e-9).collect();
    if usable.len() < 2 || direction_spread(lines, &usable) < MIN_DIRECTION_SPREAD {
        return None;
    }
    let k = 2.0 * usable.len() as f64;
    let (mut mx, mut my) = (0.0, 0.0);
    for &i in &usable {
        let s = &lines[i];
        mx += s[0] + s[2];
        my += s[1] + s[3];
    }
    let (mx, my) = (mx / k, my / k);
    let md = usable
        .iter()
        .map(|&i| (lines[i][0] - mx).hypot(lines[i][1] - my) + (lines[i][2] - mx).hypot(lines[i][3] - my))
        .sum::<f64>()
        / k;
    if md < 1e-12 {
        return None;
    }
    let sc = std::f64::consts::SQRT_2 / md;
    let mut a = M3::zeros();
    for &i in &usable {
        let s = &lines[i];
        let n = [(s[0] - mx) * sc, (s[1] - my) * sc, (s[2] - mx) * sc, (s[3] - my) * sc];
        let l = homog_line(&n) * w[i];
        a += l * l.transpose();
    }
    let e = a.symmetric_eigen();
    let kmin = (0..3).min_by(|&x, &y| e.eigenvalues[x].total_cmp(&e.eigenvalues[y]))?;
    let vn: V3 = e.eigenvectors.column(kmin).into_owned();
    // undo: p_n = T p with T = [[sc, 0, −sc·mx], [0, sc, −sc·my], [0, 0, 1]]  →  v = T⁻¹ v_n
    let v = V3::new(vn[0] / sc + mx * vn[2], vn[1] / sc + my * vn[2], vn[2]);
    let n = v.norm();
    (n.is_finite() && n > 0.0).then(|| v / n)
}

#[derive(Clone, Debug)]
pub struct Vp {
    pub vp: V3,
    pub inliers: Vec<usize>,
    /// length-weighted share of all segments
    pub support: f64,
}

/// Sequential RANSAC: pairs drawn with probability ∝ length, score = inlier length, 3 refinement passes.
pub fn find_vanishing_points(lines: &[Seg], max_vps: usize, iters: usize, tol_deg: f64, min_support: f64, seed: u64) -> Vec<Vp> {
    let mut rng = Rng::new(seed);
    let l: Vec<f64> = lines.iter().map(seg_len).collect();
    let hl: Vec<V3> = lines.iter().map(homog_line).collect();
    let total: f64 = l.iter().sum();
    let mut remaining: Vec<usize> = (0..lines.len()).collect();
    let mut out = Vec::new();
    for _ in 0..max_vps {
        if remaining.len() < 6 {
            break;
        }
        let mut cum = Vec::with_capacity(remaining.len());
        let mut acc = 0.0;
        for &i in &remaining {
            acc += l[i];
            cum.push(acc);
        }
        let (mut best, mut best_score) = (None, 0.0);
        for _ in 0..iters {
            let i = remaining[rng.weighted(&cum)];
            let j = remaining[rng.weighted(&cum)];
            if i == j {
                continue;
            }
            let v = hl[i].cross(&hl[j]);
            let n = v.norm();
            if n < 1e-12 {
                continue;
            }
            let v = v / n;
            let score: f64 = remaining.iter().filter(|&&k| vp_angular_error(&lines[k], &v) < tol_deg).map(|&k| l[k]).sum();
            if score > best_score {
                best = Some(v);
                best_score = score;
            }
        }
        let Some(mut v) = best else { break };
        if best_score < min_support * total {
            break;
        }
        let mut inl: Vec<usize> = remaining.iter().copied().filter(|&k| vp_angular_error(&lines[k], &v) < tol_deg).collect();
        let mut degenerate = false;
        for _ in 0..3 {
            let Some(r) = refine_vp(lines, &inl, &l) else {
                degenerate = true;
                break;
            };
            v = r;
            inl = remaining.iter().copied().filter(|&k| vp_angular_error(&lines[k], &v) < tol_deg).collect();
        }
        if degenerate {
            // all inliers parallel / collinear in the image: no VP can be located from them; drop the
            // group so the next round looks at the other lines
            remaining.retain(|k| !inl.contains(k));
            continue;
        }
        let support = inl.iter().map(|&k| l[k]).sum::<f64>() / total;
        remaining.retain(|k| !inl.contains(k));
        out.push(Vp { vp: v, inliers: inl, support });
    }
    out
}

pub fn vp_direction(vp: &V3, k: &M3) -> V3 {
    (k.try_inverse().unwrap() * vp).normalize()
}

/// f² = −(v1 − p)·(v2 − p) for VPs of orthogonal 3D directions (Lean: `focal_from_orthogonal_vps`).
pub fn focal_from_orthogonal_vps(v1: &V3, v2: &V3, pp: [f64; 2]) -> Option<f64> {
    if v1[2].abs() < 1e-9 || v2[2].abs() < 1e-9 {
        return None;
    }
    let a = [v1[0] / v1[2] - pp[0], v1[1] / v1[2] - pp[1]];
    let b = [v2[0] / v2[2] - pp[0], v2[1] / v2[2] - pp[1]];
    let f2 = -(a[0] * b[0] + a[1] * b[1]);
    (f2 > 0.0).then(|| f2.sqrt())
}

/// A VP farther than this many image sizes (max(w, h)) from the principal point is treated as at
/// infinity for the focal length (test_clifford `vp_calibrate`).
pub const FAR_VP_IMAGE_SIZES: f64 = 50.0;

/// True when the VP is at infinity (v_z ≈ 0, non-finite) or farther than `far` px from `pp`.
pub fn vp_at_infinity(v: &V3, pp: [f64; 2], far: f64) -> bool {
    if v[2].abs() < 1e-9 {
        return true;
    }
    let (x, y) = (v[0] / v[2], v[1] / v[2]);
    !(x.is_finite() && y.is_finite()) || (x - pp[0]).hypot(y - pp[1]) > far
}

#[derive(Clone, Debug)]
pub struct HDir {
    /// unit direction orthogonalised against world up (horizontal by construction)
    pub dir: V3,
    pub vp: V3,
    pub support: f64,
}

impl HDir {
    /// The raw (not orthogonalised) unit direction of the VP in camera coordinates, K⁻¹ vp: the one to
    /// test for "is this VP horizontal" (notebook `calibrate_with_tags`).
    pub fn raw_dir(&self, k: &M3) -> V3 {
        vp_direction(&self.vp, k)
    }
}

#[derive(Clone, Debug)]
pub struct VpCamera {
    pub k: M3,
    pub f: f64,
    pub f_spread: f64,
    /// world up in camera coordinates
    pub up: V3,
    /// horizontal VP directions (deck axes and oblique structures), orthogonalised against `up`
    pub hdirs: Vec<HDir>,
    pub vertical: bool,
    pub roll_deg: f64,
    pub pitch_deg: f64,
    pub vps: Vec<V3>,
}

/// Identify the vertical VP (segments near image-vertical), estimate f from vertical × horizontal pairs,
/// return world-up in camera coordinates and the horizontal directions.
pub fn camera_from_vps(vps: &[Vp], lines: &[Seg], size: (u32, u32), f_prior: Option<f64>) -> VpCamera {
    let (w, h) = (size.0 as f64, size.1 as f64);
    let pp = [w / 2.0, h / 2.0];
    let (mut vert, mut best) = (None, 90.0);
    for (k, v) in vps.iter().enumerate() {
        let mut ang: Vec<f64> = v
            .inliers
            .iter()
            .map(|&i| {
                let s = &lines[i];
                (s[2] - s[0]).abs().atan2((s[3] - s[1]).abs()).to_degrees()
            })
            .collect();
        if ang.is_empty() {
            continue;
        }
        let med = crate::geom::percentile(&mut ang, 50.0);
        if med < 20.0 && med < best && v.support > 0.03 {
            vert = Some(k);
            best = med;
        }
    }
    let horiz: Vec<&Vp> = vps.iter().enumerate().filter(|(k, _)| Some(*k) != vert).map(|(_, v)| v).collect();
    // f² = −(v1 − p)·(v2 − p) only for VPs that are located: one farther than 50 image sizes is taken as
    // at infinity and gives no focal estimate (test_clifford `vp_calibrate` NearInfinity)
    let far = FAR_VP_IMAGE_SIZES * w.max(h);
    let focal = |a: &V3, b: &V3| -> Option<f64> {
        if vp_at_infinity(a, pp, far) || vp_at_infinity(b, pp, far) {
            return None;
        }
        focal_from_orthogonal_vps(a, b, pp)
    };
    let (mut fs, mut ws) = (vec![], vec![]);
    if let Some(vi) = vert {
        for hv in &horiz {
            if let Some(f) = focal(&vps[vi].vp, &hv.vp) {
                if 0.3 * w < f && f < 4.0 * w {
                    let v = hv.vp;
                    let far = if v[2].abs() > 1e-9 { (v[0] / v[2] - pp[0]).hypot(v[1] / v[2] - pp[1]) / w } else { 1e3 };
                    fs.push(f);
                    ws.push(hv.support / (1.0 + far).powi(2));
                }
            }
        }
    }
    if fs.is_empty() && horiz.len() >= 2 {
        if let Some(f) = focal(&horiz[0].vp, &horiz[1].vp) {
            if 0.3 * w < f && f < 4.0 * w {
                fs.push(f);
                ws.push(1.0);
            }
        }
    }
    let (f, f_spread) = if fs.is_empty() {
        (f_prior.unwrap_or(0.9 * w), f64::NAN)
    } else {
        let mean = fs.iter().sum::<f64>() / fs.len() as f64;
        let sd =
            if fs.len() > 1 { (fs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / fs.len() as f64).sqrt() } else { f64::NAN };
        (weighted_median(&fs, &ws), sd)
    };
    let k = k_matrix(f, w, h);
    let mut up = match vert {
        Some(vi) => vp_direction(&vps[vi].vp, &k),
        None if horiz.len() >= 2 => vp_direction(&horiz[0].vp, &k).cross(&vp_direction(&horiz[1].vp, &k)).normalize(),
        None => V3::new(0.0, -1.0, 0.0),
    };
    if up[1] > 0.0 {
        up = -up; // world up points to the top of the image
    }
    let mut hdirs = Vec::new();
    for hv in &horiz {
        let d = vp_direction(&hv.vp, &k);
        let d = d - d.dot(&up) * up;
        if d.norm() < 1e-6 {
            continue;
        }
        hdirs.push(HDir { dir: d.normalize(), vp: hv.vp, support: hv.support });
    }
    VpCamera {
        k,
        f,
        f_spread,
        up,
        hdirs,
        vertical: vert.is_some(),
        roll_deg: (-up[0]).atan2(-up[1]).to_degrees(),
        pitch_deg: (-up[2]).clamp(-1.0, 1.0).asin().to_degrees(),
        vps: vps.iter().map(|v| v.vp).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{project, r_from_ypr};

    #[test]
    fn vanishing_points_recover_focal_pitch_and_roll() {
        // synthetic deck grid + vertical posts seen by a known camera
        let (f, size) = (1000.0, (1280u32, 720u32));
        let k = k_matrix(f, 1280.0, 720.0);
        let r = r_from_ypr(0.6, 25f64.to_radians(), 2f64.to_radians());
        let c = V3::new(-6.0, -9.0, 10.0);
        let mut segs = Vec::new();
        // each 3D line in 1 m pieces; pieces fully inside the image become segments
        let mut add = |a: V3, b: V3| {
            let n = ((b - a).norm().ceil() as usize).max(1);
            for i in 0..n {
                let (p, q) = (a + (b - a) * (i as f64 / n as f64), a + (b - a) * ((i + 1) as f64 / n as f64));
                let (pa, za) = project(&p, &k, &r, &c);
                let (pb, zb) = project(&q, &k, &r, &c);
                if za > 0.5
                    && zb > 0.5
                    && [pa, pb].iter().all(|p| p[0] > 0.0 && p[0] < 1280.0 && p[1] > 0.0 && p[1] < 720.0)
                    && (pa - pb).norm() > 8.0
                {
                    segs.push([pa[0], pa[1], pb[0], pb[1]]);
                }
            }
        };
        for i in 0..12 {
            let t = i as f64 * 2.4;
            add(V3::new(t, 0.0, 0.0), V3::new(t, 25.0, 0.0));
            add(V3::new(0.0, t, 0.0), V3::new(25.0, t, 0.0));
            for j in 0..6 {
                add(V3::new(t, j as f64 * 4.0, 0.0), V3::new(t, j as f64 * 4.0, 3.0));
            }
        }
        let vps = find_vanishing_points(&segs, 4, 2000, 1.5, 0.05, 0);
        assert!(
            vps.len() >= 3,
            "{} segments, vps {:?}",
            segs.len(),
            vps.iter().map(|v| (v.support, v.inliers.len())).collect::<Vec<_>>()
        );
        let cam = camera_from_vps(&vps, &segs, size, None);
        assert!(cam.vertical);
        assert!((cam.f - f).abs() / f < 0.01, "f {}", cam.f);
        assert!((cam.pitch_deg - 25.0).abs() < 0.3, "pitch {}", cam.pitch_deg);
        let up_true = r * V3::z();
        assert!(cam.up.dot(&up_true) > 0.9999);
    }

    #[test]
    fn normalised_refinement_finds_finite_and_infinite_vps_and_rejects_degenerate_groups() {
        // lines through (5000, −3000), far outside a 1280 × 720 image
        let p = [5000.0, -3000.0];
        let seg = |x: f64, y: f64, t: f64| -> Seg { [x, y, x + t * (p[0] - x), y + t * (p[1] - y)] };
        let lines: Vec<Seg> = (0..8).map(|i| seg(100.0 + 140.0 * i as f64, 650.0 - 20.0 * i as f64, 0.05)).collect();
        let idx: Vec<usize> = (0..lines.len()).collect();
        let w: Vec<f64> = lines.iter().map(seg_len).collect();
        let v = refine_vp(&lines, &idx, &w).unwrap();
        assert!((v[0] / v[2] - p[0]).abs() < 1e-6 && (v[1] / v[2] - p[1]).abs() < 1e-6, "{v:?}");
        // exactly parallel or collinear image lines: a degenerate group (test_clifford rejects it)
        let par: Vec<Seg> = (0..6).map(|i| [0.0, 10.0 * i as f64, 300.0, 10.0 * i as f64 + 100.0]).collect();
        assert!(refine_vp(&par, &[0, 1, 2, 3, 4, 5], &[1.0; 6]).is_none());
        let col: Vec<Seg> = vec![[0.0, 0.0, 100.0, 0.0], [200.0, 0.0, 300.0, 0.0], [400.0, 0.0, 500.0, 0.0]];
        assert!(direction_spread(&col, &[0, 1, 2]) < MIN_DIRECTION_SPREAD);
        assert!(refine_vp(&col, &[0, 1, 2], &[1.0; 3]).is_none());
        // nearly parallel (not degenerate): lines y = 10i + (100 + 0.01i) x / 300 meet at (−3e5, −1e5)
        let near: Vec<Seg> = (0..6).map(|i| [0.0, 10.0 * i as f64, 300.0, 10.0 * i as f64 * 1.001 + 100.0]).collect();
        let v = refine_vp(&near, &[0, 1, 2, 3, 4, 5], &[1.0; 6]).unwrap();
        assert!((v[0] / v[2] + 3e5).abs() < 100.0 && (v[1] / v[2] + 1e5).abs() < 100.0, "{v:?}");
        assert!(vp_at_infinity(&v, [640.0, 360.0], 50.0 * 1280.0));
        // find_vanishing_points drops a degenerate group instead of returning a VP from it
        assert!(find_vanishing_points(&par, 2, 200, 1.5, 0.05, 0).is_empty());
    }

    #[test]
    fn a_vp_beyond_fifty_image_sizes_gives_no_focal() {
        let (w, h) = (1280u32, 720u32);
        let pp = [640.0, 360.0];
        assert!(vp_at_infinity(&V3::new(1.0, 0.0, 0.0), pp, 64000.0));
        assert!(vp_at_infinity(&V3::new(70000.0, 360.0, 1.0), pp, 64000.0));
        assert!(!vp_at_infinity(&V3::new(6000.0, 360.0, 1.0), pp, 64000.0));
        // vertical VP below the image, a horizontal VP 100 000 px away (f² would come out positive)
        let mk = |vp: V3| {
            let lines: Vec<Seg> = (0..6)
                .map(|i| {
                    let (x, y) = (200.0 + 150.0 * i as f64, 100.0 + 40.0 * i as f64);
                    let (dx, dy) = (vp[0] / vp[2] - x, vp[1] / vp[2] - y);
                    let n = dx.hypot(dy);
                    [x, y, x + 60.0 * dx / n, y + 60.0 * dy / n]
                })
                .collect();
            (vp, lines)
        };
        let (vv, mut lines) = mk(V3::new(700.0, 3000.0, 1.0));
        let (hv, hl) = mk(V3::new(-100_000.0, 200.0, 1.0));
        lines.extend(hl);
        let vps = vec![
            Vp { vp: vv / vv.norm(), inliers: (0..6).collect(), support: 0.5 },
            Vp { vp: hv / hv.norm(), inliers: (6..12).collect(), support: 0.5 },
        ];
        assert!(focal_from_orthogonal_vps(&vps[0].vp, &vps[1].vp, pp).is_some());
        let cam = camera_from_vps(&vps, &lines, (w, h), Some(777.0));
        assert!(cam.vertical);
        assert_eq!(cam.f, 777.0, "the far VP must not give the focal");
        assert!(cam.f_spread.is_nan());
    }

    #[test]
    fn median_and_merging() {
        let a = [10u8, 200, 30];
        let b = [12u8, 0, 30];
        let c = [11u8, 0, 31];
        assert_eq!(temporal_median(&[&a, &b, &c]), vec![11, 0, 30]);
        let l = merge_duplicate_lines(&[[0.0, 0.0, 100.0, 0.0], [10.0, 1.0, 60.0, 1.0], [0.0, 10.0, 100.0, 10.0]], 2.0, 2.5);
        assert_eq!(l.len(), 2);
    }
}
