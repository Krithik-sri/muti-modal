//! Camera geometry (notebook section 1). Conventions as in the notebook:
//! plan / world in metres, x along the deck, y across, z up, deck surface z = 0;
//! camera OpenCV (x right, y down, z forward), `X_cam = R (X_world − C)`, `u ~ K X_cam`.
use nalgebra::{Matrix3, Rotation3, Vector2, Vector3};

pub type M3 = Matrix3<f64>;
pub type V3 = Vector3<f64>;
pub type V2 = Vector2<f64>;

/// Pinhole intrinsics with the principal point at the image centre.
pub fn k_matrix(f: f64, w: f64, h: f64) -> M3 {
    M3::new(f, 0.0, w / 2.0, 0.0, f, h / 2.0, 0.0, 0.0, 1.0)
}

/// yaw: heading of the optical axis in plan (rad, CCW from +x); pitch: down-tilt (rad, > 0 looks down);
/// roll: about the optical axis. Rows of R are the camera axes in world coordinates.
pub fn r_from_ypr(yaw: f64, pitch: f64, roll: f64) -> M3 {
    let fwd = V3::new(pitch.cos() * yaw.cos(), pitch.cos() * yaw.sin(), -pitch.sin());
    let right = fwd.cross(&V3::z()).normalize();
    let down = fwd.cross(&right);
    let (c, s) = (roll.cos(), roll.sin());
    let (r2, d2) = (c * right + s * down, -s * right + c * down);
    M3::from_rows(&[r2.transpose(), d2.transpose(), fwd.transpose()])
}

pub fn ypr_from_r(r: &M3) -> (f64, f64, f64) {
    let (fwd, right) = (r.row(2).transpose(), r.row(0).transpose());
    let pitch = -fwd[2].clamp(-1.0, 1.0).asin();
    let yaw = fwd[1].atan2(fwd[0]);
    let r0 = r_from_ypr(yaw, pitch, 0.0);
    let roll = right.dot(&r0.row(1).transpose()).atan2(right.dot(&r0.row(0).transpose()));
    (yaw, pitch, roll)
}

/// World points → (pixel, depth). Points behind the camera give a meaningless pixel and depth ≤ 0.
pub fn project(p: &V3, k: &M3, r: &M3, c: &V3) -> (V2, f64) {
    let xc = r * (p - c);
    let uv = k * xc;
    (V2::new(uv[0] / uv[2], uv[1] / uv[2]), xc[2])
}

/// Farthest ground point `backproject_ground` returns (m along the ray), as test_clifford's
/// `Camera::ground`: beyond it a pixel's deck position is meaningless.
pub const GROUND_MAX_RANGE_M: f64 = 500.0;

/// Pixel → point on the plane z = `z_plane` below the camera; None when the ray points at or above the
/// horizon, is within ~0.057° of it (|w_z| < 1e-3 |w|), or meets the plane beyond
/// [`GROUND_MAX_RANGE_M`] (the guards of test_clifford's `Camera::ground`).
pub fn backproject_ground(uv: &V2, k: &M3, r: &M3, c: &V3, z_plane: f64) -> Option<V3> {
    let w = r.transpose() * (k.try_inverse()? * V3::new(uv[0], uv[1], 1.0));
    let wn = w.norm();
    if !wn.is_finite() || w[2] >= -1e-9 || -w[2] < 1e-3 * wn {
        return None;
    }
    let t = (c[2] - z_plane) / -w[2];
    if !(t.is_finite() && t > 0.0) || t * wn > GROUND_MAX_RANGE_M {
        return None;
    }
    Some(c + t * w)
}

/// Plan metres (x, y, 1) on z = 0 → image pixels.
pub fn ground_homography(k: &M3, r: &M3, c: &V3) -> M3 {
    let t = -(r * c);
    let m = M3::from_columns(&[r.column(0).into_owned(), r.column(1).into_owned(), t]);
    k * m
}

pub fn rot_from_rotvec(v: &V3) -> M3 {
    Rotation3::new(*v).into_inner()
}

pub fn rotvec_from_rot(r: &M3) -> V3 {
    Rotation3::from_matrix_unchecked(*r).scaled_axis()
}

/// Calibrated camera: intrinsics, world→camera rotation, centre, image size.
#[derive(Clone, Debug)]
pub struct Cam {
    pub f: f64,
    pub r: M3,
    pub c: V3,
    pub size: (u32, u32),
}

impl Cam {
    pub fn k(&self) -> M3 {
        k_matrix(self.f, self.size.0 as f64, self.size.1 as f64)
    }
    pub fn project(&self, p: &V3) -> (V2, f64) {
        project(p, &self.k(), &self.r, &self.c)
    }
    pub fn ground(&self, uv: &V2) -> Option<V3> {
        backproject_ground(uv, &self.k(), &self.r, &self.c, 0.0)
    }
    /// The runtime camera model of the engine (test_clifford's `vg360_geom::camera::Camera`: compass yaw,
    /// clockwise from +y; same right/down/forward construction), so deck grounding and the fall model use
    /// this calibration directly.
    pub fn to_runtime(&self) -> vg360_geom::camera::Camera {
        let fwd = self.r.row(2).transpose();
        let right = self.r.row(0).transpose();
        let pitch = (-fwd[2]).clamp(-1.0, 1.0).asin();
        let yaw = fwd[0].atan2(fwd[1]);
        let n = fwd[0].hypot(fwd[1]);
        let r0 = V3::new(fwd[1] / n, -fwd[0] / n, 0.0);
        let d0 = fwd.cross(&r0);
        let roll = right.dot(&d0).atan2(right.dot(&r0));
        vg360_geom::camera::Camera {
            f_px: self.f,
            cx: self.size.0 as f64 / 2.0,
            cy: self.size.1 as f64 / 2.0,
            height_m: self.c[2],
            pitch_deg: pitch.to_degrees(),
            yaw_deg: yaw.to_degrees(),
            roll_deg: roll.to_degrees(),
            x0: self.c[0],
            y0: self.c[1],
        }
    }
}

/// Weighted median of `xs`.
pub fn weighted_median(xs: &[f64], ws: &[f64]) -> f64 {
    let mut o: Vec<usize> = (0..xs.len()).collect();
    o.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    let total: f64 = ws.iter().sum();
    let mut acc = 0.0;
    for &i in &o {
        acc += ws[i];
        if acc >= total / 2.0 {
            return xs[i];
        }
    }
    xs[*o.last().unwrap()]
}

pub fn percentile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    // numpy's default linear interpolation
    let pos = q / 100.0 * (v.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
}

/// Small deterministic PRNG (SplitMix64) for RANSAC.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Index drawn with probability proportional to `cum` increments (`cum` = cumulative weights).
    pub fn weighted(&mut self, cum: &[f64]) -> usize {
        let x = self.uniform() * cum[cum.len() - 1];
        cum.partition_point(|&c| c <= x).min(cum.len() - 1)
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conventions_round_trip_and_match_the_runtime_camera() {
        let r = r_from_ypr(0.7, 0.4, 0.05);
        let (y, p, ro) = ypr_from_r(&r);
        assert!((y - 0.7).abs() < 1e-12 && (p - 0.4).abs() < 1e-12 && (ro - 0.05).abs() < 1e-12);
        let cam = Cam { f: 900.0, r, c: V3::new(3.0, -4.0, 9.0), size: (1280, 720) };
        let rt = cam.to_runtime();
        for (u, v) in [(640.0, 500.0), (100.0, 700.0), (1200.0, 400.0)] {
            let a = cam.ground(&V2::new(u, v)).unwrap();
            let b = rt.ground(u, v).unwrap();
            assert!((a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9, "{a:?} {b:?}");
            let (uv, z) = cam.project(&a);
            assert!(z > 0.0 && (uv[0] - u).abs() < 1e-7 && (uv[1] - v).abs() < 1e-7);
        }
        let h = ground_homography(&cam.k(), &cam.r, &cam.c);
        let g = cam.ground(&V2::new(640.0, 500.0)).unwrap();
        let q = h * V3::new(g[0], g[1], 1.0);
        assert!((q[0] / q[2] - 640.0).abs() < 1e-7 && (q[1] / q[2] - 500.0).abs() < 1e-7);
        let rv = rotvec_from_rot(&r);
        assert!((rot_from_rotvec(&rv) - r).abs().max() < 1e-12);
    }

    #[test]
    fn ground_rejects_the_horizon_and_far_points_like_the_runtime_camera() {
        // level camera 10 m up: image row v looks down by atan((v − cy)/f)
        let cam = Cam { f: 1000.0, r: r_from_ypr(0.0, 0.0, 0.0), c: V3::new(0.0, 0.0, 10.0), size: (1280, 720) };
        let rt = cam.to_runtime();
        let row = |deg: f64| 360.0 + 1000.0 * deg.to_radians().tan();
        for (deg, some) in [
            (-5.0, false), // above the horizon
            (0.0, false),  // on it
            (0.03, false), // within 0.057° of it
            (0.5, false),  // hits the deck ~1146 m out: beyond 500 m
            (1.5, true),   // ~382 m
            (30.0, true),
        ] {
            let g = cam.ground(&V2::new(640.0, row(deg)));
            assert_eq!(g.is_some(), some, "{deg}°: {g:?}");
            assert_eq!(rt.ground(640.0, row(deg)).is_some(), some, "runtime camera at {deg}°");
            if let Some(p) = g {
                assert!(p[2].abs() < 1e-9 && (p - cam.c).norm() <= GROUND_MAX_RANGE_M);
            }
        }
        // a plane above the camera is never hit (the ray would have to point up)
        assert!(backproject_ground(&V2::new(640.0, 100.0), &cam.k(), &cam.r, &cam.c, 20.0).is_none());
    }
}
