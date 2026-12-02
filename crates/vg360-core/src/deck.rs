//! Deck (floor-plane) grounding with exact integer certificates.
//!
//! A calibrated camera maps a foot pixel to a point on the deck through a homography. Here that map is
//! **integer**: with the foot point at 2x scale `(u2, v2) = (x1 + x2, 2 * y2)`,
//!
//! ```text
//!   W  = w0*u2 + w1*v2 + w2          (> 0 below the horizon)
//!   X  = floor((nx0*u2 + nx1*v2 + nx2) / W)   millimetres east
//!   Y  = floor((ny0*u2 + ny1*v2 + ny2) / W)   millimetres north
//! ```
//!
//! The integer coefficients ARE the calibration the rules use (built from the floating-point camera model
//! at ~1e-9 relative precision; the difference to the true camera is part of the calibration error that
//! `calib_eps_m` covers). Everything after that is exact integer arithmetic, so the certificates below are
//! sound for this map — `proofs/DeckCerts.lean` proves the facts they rest on:
//!
//! * a linear-fractional function `(a*u + b) / (g*u + d)` with a positive denominator on `[u0, u1]` lies
//!   between its values at the ends (cross identity `N(u)W(u0) - N(u0)W(u) = (a*d - b*g)(u - u0)`), so over a
//!   box of foot points X and Y take their extremes at the four corners — and so does `floor(N/W)`;
//! * a half-plane holds on an axis box iff it holds at the box's corners;
//! * `|Xa - Xb|` over two intervals is at most `max(xa1 - xb0, xb1 - xa0)` and at least
//!   `max(0, xa0 - xb1, xb0 - xa1)`.
//!
//! A box jittered by `t` px on each coordinate moves `(u2, v2)` by at most `2t` each.
//!
//! **Reach** ([`DeckMap::with_reach`]). `vg360_geom::camera::Camera::ground` refuses a ray within 0.057° of
//! the horizon (`-w_z < 1e-3 |w|`) or a deck point more than 500 m from the camera (`t |w| > 500`). For a
//! ray that meets the deck, `t |w|` is the distance `D` from the camera centre to the deck point and
//! `-w_z / |w| = h / D`, so both rules are one: refuse when `D > R = min(500 m, 1000 h)`, i.e. when the deck
//! point lies outside the disc `(X - x0)^2 + (Y - y0)^2 <= R^2 - h^2` around the camera's foot. That is an
//! exact integer test on the (floored) deck point, so [`DeckMap::ground2`] applies it with no float. For
//! the certificates, [`DeckMap::range2`] also requires the four corners of the bounding box
//! `[xmin, xmax] x [ymin, ymax]` to lie in the disc: every floored deck point of the jitter box lies in that
//! bounding box (`corners_bound`), and a disc is convex, so no jittered foot point can fall outside the
//! reach — the certificates stay sound with no new arithmetic fact beyond `corners_bound`.
use crate::geometry::{IBox, Zone};
use serde::{Deserialize, Serialize};

/// Integer ground homography (2x-scale foot pixel -> deck millimetres).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeckMap {
    pub nx: [i64; 3],
    pub ny: [i64; 3],
    pub w: [i64; 3],
    /// Deck points farther than this from the camera are refused (see the module docs). None: no limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reach: Option<Reach>,
}

/// The disc of deck points close enough to the camera: centre = the camera's foot `(x0, y0)` and the
/// horizontal radius `r`, all millimetres.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reach {
    pub x0: i64,
    pub y0: i64,
    pub r: i64,
}

impl Reach {
    /// The deck point (mm) is within reach (exact, no overflow).
    pub fn holds(&self, x: i64, y: i64) -> bool {
        let (dx, dy) = (x as i128 - self.x0 as i128, y as i128 - self.y0 as i128);
        let r = self.r as i128;
        dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy)) <= r * r
    }
}

pub type M3 = [[f64; 3]; 3];

fn div_floor(a: i128, b: i128) -> i64 {
    a.div_euclid(b) as i64 // b > 0: Euclidean division = floor
}

impl DeckMap {
    /// From a floating-point homography `g` mapping homogeneous **pixel** coordinates `(u, v, 1)` to
    /// homogeneous deck **metres** `(X*W, Y*W, W)`. Coefficients are scaled to integers with ~50 bits (products stay well inside i128).
    pub fn from_pixel_homography(g: &M3) -> Option<DeckMap> {
        // pixel (u, v) = (u2 / 2, v2 / 2); metres -> millimetres on the numerators
        let col = |r: usize, s: f64| [g[r][0] * 0.5 * s, g[r][1] * 0.5 * s, g[r][2] * s];
        let (nx, ny, w) = (col(0, 1000.0), col(1, 1000.0), col(2, 1.0));
        let m = nx.iter().chain(&ny).chain(&w).fold(0f64, |a, v| a.max(v.abs()));
        if !(m.is_finite() && m > 0.0) {
            return None;
        }
        let k = (1u64 << 50) as f64 / m;
        let q = |a: [f64; 3]| a.map(|v| (v * k).round() as i64);
        Some(DeckMap { nx: q(nx), ny: q(ny), w: q(w), reach: None })
    }

    /// Refuse deck points the float camera model refuses (`Camera::ground`): rays within 0.057° of the
    /// horizon or points more than 500 m away, for a camera `height_m` above the deck over `(x0_m, y0_m)`.
    /// A non-finite or non-positive height leaves the map unchanged.
    pub fn with_reach(mut self, x0_m: f64, y0_m: f64, height_m: f64) -> DeckMap {
        if !(height_m.is_finite() && height_m > 0.0 && x0_m.is_finite() && y0_m.is_finite()) {
            return self;
        }
        let d = (500.0f64).min(1000.0 * height_m);
        let r = ((d * d - height_m * height_m).max(0.0).sqrt() * 1000.0).floor();
        self.reach = Some(Reach { x0: (x0_m * 1000.0).round() as i64, y0: (y0_m * 1000.0).round() as i64, r: r as i64 });
        self
    }

    #[inline]
    fn lin(c: &[i64; 3], u2: i64, v2: i64) -> i128 {
        c[0] as i128 * u2 as i128 + c[1] as i128 * v2 as i128 + c[2] as i128
    }

    /// Deck point (mm) of a 2x-scale foot point; None at or above the horizon, or beyond the reach.
    pub fn ground2(&self, u2: i64, v2: i64) -> Option<(i64, i64)> {
        let w = Self::lin(&self.w, u2, v2);
        if w <= 0 {
            return None;
        }
        let p = (div_floor(Self::lin(&self.nx, u2, v2), w), div_floor(Self::lin(&self.ny, u2, v2), w));
        match self.reach {
            Some(r) if !r.holds(p.0, p.1) => None,
            _ => Some(p),
        }
    }

    /// The box's foot point on the deck (mm).
    pub fn foot(&self, b: &IBox) -> Option<(i64, i64)> {
        self.ground2(b[0] + b[2], 2 * b[3])
    }

    /// `([xmin, xmax], [ymin, ymax])` of the deck point over all foot points within `r` (2x units) of
    /// `(u2, v2)`: the extremes at the four corners. None if the box reaches the horizon, or if the
    /// bounding box of the extremes leaves the reach (then some foot point of the box might).
    pub fn range2(&self, u2: i64, v2: i64, r: i64) -> Option<([i64; 2], [i64; 2])> {
        let mut x = [i64::MAX, i64::MIN];
        let mut y = [i64::MAX, i64::MIN];
        for (du, dv) in [(-r, -r), (r, -r), (-r, r), (r, r)] {
            let (px, py) = self.ground2(u2 + du, v2 + dv)?;
            x = [x[0].min(px), x[1].max(px)];
            y = [y[0].min(py), y[1].max(py)];
        }
        if let Some(reach) = self.reach {
            if ![(x[0], y[0]), (x[1], y[0]), (x[0], y[1]), (x[1], y[1])].iter().all(|&(a, b)| reach.holds(a, b)) {
                return None;
            }
        }
        Some((x, y))
    }
}

/// A zone drawn on the deck plan (mm). Same half-plane form as image zones (`Zone`), evaluated on the
/// deck point at 2x scale.
pub fn deck_zone(id: &str, noun: &str, poly_mm: &[(i64, i64)]) -> Result<Zone, String> {
    Zone::new(id, noun, poly_mm)
}

fn hp_at(z: &Zone, x: i64, y: i64) -> impl Iterator<Item = i128> + '_ {
    z.hps.iter().map(move |&(a, b, c)| c as i128 - a as i128 * (2 * x) as i128 - b as i128 * (2 * y) as i128)
}

/// Deck point inside the zone.
pub fn inside_deck(p: (i64, i64), z: &Zone) -> bool {
    hp_at(z, p.0, p.1).all(|s| s >= 0)
}

/// `(holds, delta)` for "the box's foot is in the deck zone": delta = the largest jitter t (px, <= 64)
/// for which every jittered box gives the same answer; -1 when the foot is above the horizon.
pub fn cert_deck_in(b: &IBox, z: &Zone, m: &DeckMap) -> (bool, i64) {
    let (u2, v2) = (b[0] + b[2], 2 * b[3]);
    let Some(p) = m.ground2(u2, v2) else { return (false, -1) };
    let holds = inside_deck(p, z);
    let ok = |t: i64| -> bool {
        let Some((x, y)) = m.range2(u2, v2, 2 * t) else { return false };
        let corners = [(x[0], y[0]), (x[1], y[0]), (x[0], y[1]), (x[1], y[1])];
        if holds {
            corners.iter().all(|&c| inside_deck(c, z))
        } else {
            // one edge excludes the whole box
            (0..z.hps.len()).any(|k| corners.iter().all(|&c| hp_at(z, c.0, c.1).nth(k).unwrap() < 0))
        }
    };
    let mut t = -1;
    while t < 64 && ok(t + 1) {
        t += 1;
    }
    (holds, t)
}

/// "Within `metres` on the deck" between two boxes' feet (exact on the integer map).
pub fn near_deck(a: &IBox, b: &IBox, metres: f64, m: &DeckMap) -> Option<bool> {
    let (pa, pb) = (m.foot(a)?, m.foot(b)?);
    let d = (metres * 1000.0).round() as i128;
    let (dx, dy) = ((pa.0 - pb.0) as i128, (pa.1 - pb.1) as i128);
    Some(dx * dx + dy * dy <= d * d)
}

/// `(holds, t)`: nearness on the deck under box jitter t px AND a calibration error of `calib_eps_m`.
/// t = -1 inside the calibration band or when a foot is above the horizon.
pub fn cert_deck_near(a: &IBox, b: &IBox, metres: f64, calib_eps_m: f64, m: &DeckMap) -> (bool, i64) {
    let Some(holds) = near_deck(a, b, metres, m) else { return (false, -1) };
    let dd = if holds { ((metres - calib_eps_m) * 1000.0).floor() } else { ((metres + calib_eps_m) * 1000.0).ceil() } as i128;
    let (ua, va, ub, vb) = (a[0] + a[2], 2 * a[3], b[0] + b[2], 2 * b[3]);
    let ok = |t: i64| -> bool {
        let (Some((xa, ya)), Some((xb, yb))) = (m.range2(ua, va, 2 * t), m.range2(ub, vb, 2 * t)) else { return false };
        let wide = |p: [i64; 2], q: [i64; 2]| ((p[1] - q[0]).max(q[1] - p[0])) as i128;
        let narrow = |p: [i64; 2], q: [i64; 2]| (p[0] - q[1]).max(q[0] - p[1]).max(0) as i128;
        if holds {
            let (x, y) = (wide(xa, xb), wide(ya, yb));
            x * x + y * y <= dd * dd
        } else {
            let (x, y) = (narrow(xa, xb), narrow(ya, yb));
            dd * dd < x * x + y * y
        }
    };
    let mut t = -1;
    while t < 64 && ok(t + 1) {
        t += 1;
    }
    (holds, t)
}

/// 3x3 product `a * b`.
pub fn mul3(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// a camera 10 m up looking down 35 degrees north over x0 = 0, y0 = 0 (f = 600, 768x448)
    fn cam_h() -> M3 {
        let (f, cx, cy, h, th) = (600.0f64, 384.0, 224.0, 10.0, 35f64.to_radians());
        // camera axes in world: right = +x, down = (0, -sin, -cos)... forward = (0, cos, -sin)
        let right = [1.0, 0.0, 0.0];
        let down = [0.0, -th.sin(), -th.cos()];
        let fwd = [0.0, th.cos(), -th.sin()];
        // w(u, v) = right*(u-cx)/f + down*(v-cy)/f + fwd
        let a: M3 = std::array::from_fn(|i| [right[i] / f, down[i] / f, fwd[i] - right[i] * cx / f - down[i] * cy / f]);
        // (X W, Y W, W) = (0*(-wz) + h*wx, 0*(-wz) + h*wy, -wz)
        [[h * a[0][0], h * a[0][1], h * a[0][2]], [h * a[1][0], h * a[1][1], h * a[1][2]], [-a[2][0], -a[2][1], -a[2][2]]]
    }

    #[test]
    fn integer_map_matches_float_and_certs_are_sound() {
        let g = cam_h();
        let m = DeckMap::from_pixel_homography(&g).unwrap();
        // float reference
        for (u, v) in [(384.0, 224.0), (100.0, 400.0), (700.0, 300.0)] {
            let w = g[2][0] * u + g[2][1] * v + g[2][2];
            let (x, y) = ((g[0][0] * u + g[0][1] * v + g[0][2]) / w, (g[1][0] * u + g[1][1] * v + g[1][2]) / w);
            let (xi, yi) = m.ground2((2.0 * u) as i64, (2.0 * v) as i64).unwrap();
            assert!((xi as f64 / 1000.0 - x).abs() < 0.002 && (yi as f64 / 1000.0 - y).abs() < 0.002, "{xi} {yi} vs {x} {y}");
        }
        assert!(m.ground2(768, -2000).is_none(), "above the horizon");
        // soundness by brute force: every jitter within delta keeps the decision
        let z = deck_zone("Z", "restricted-area", &[(-3000, 12000), (3000, 12000), (3000, 20000), (-3000, 20000)]).unwrap();
        let mut seen = (0, 0);
        let mut certified = 0;
        for x in (0..700).step_by(37) {
            for y in (120..440).step_by(29) {
                let b: IBox = [x, y - 30, x + 14, y];
                let (h, d) = cert_deck_in(&b, &z, &m);
                let off = if (x / 37 + y / 29) % 2 == 0 { 20 } else { 90 };
                let f = [x + off, y - 40, x + off + 30, y - 6];
                let (hn, dn) = cert_deck_near(&b, &f, 4.0, 0.25, &m);
                seen.0 += h as i32;
                seen.1 += hn as i32;
                certified += (d >= 1) as i32 + (dn >= 1) as i32;
                for t in [d.min(3), dn.min(3)] {
                    if t < 0 {
                        continue;
                    }
                    for dx1 in -t..=t {
                        for dx2 in -t..=t {
                            for dy in -t..=t {
                                let bj: IBox = [b[0] + dx1, b[1], b[2] + dx2, b[3] + dy];
                                if t <= d {
                                    assert_eq!(m.foot(&bj).map(|p| inside_deck(p, &z)), Some(h), "in {b:?} {bj:?} d={d}");
                                }
                                if t <= dn {
                                    assert_eq!(near_deck(&bj, &f, 4.0, &m), Some(hn), "near {b:?} {bj:?} d={dn}");
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(seen.0 > 0 && seen.1 > 0, "the test must see both outcomes: {seen:?}");
        assert!(certified > 100, "most decisions survive >= 1 px: {certified}");
    }

    /// Distance from the camera (10 m up over the origin) to the deck point of pixel (u, v), float model.
    fn dist(g: &M3, u: f64, v: f64) -> Option<f64> {
        let w = g[2][0] * u + g[2][1] * v + g[2][2];
        (w > 0.0).then(|| {
            let (x, y) = ((g[0][0] * u + g[0][1] * v + g[0][2]) / w, (g[1][0] * u + g[1][1] * v + g[1][2]) / w);
            (x * x + y * y + 100.0).sqrt()
        })
    }

    #[test]
    fn reach_refuses_far_and_near_horizon_points_like_camera_ground() {
        let g = cam_h();
        let free = DeckMap::from_pixel_homography(&g).unwrap();
        let m = free.clone().with_reach(0.0, 0.0, 10.0);
        // the horizon is at v = 224 - 600 tan 35 deg = -196.1: just below it the deck point is ~1.4 km away
        assert!(free.ground2(768, 2 * -190).is_some());
        assert!(dist(&g, 384.0, -190.0).unwrap() > 500.0);
        assert!(m.ground2(768, 2 * -190).is_none(), "beyond 500 m");
        // the same answer as the float rule (D <= 500 m) away from the 1 mm boundary
        for v in -196..448 {
            let Some(d) = dist(&g, 384.0, v as f64) else { continue };
            if (d - 500.0).abs() < 0.01 {
                continue;
            }
            assert_eq!(m.ground2(768, 2 * v).is_some(), d <= 500.0, "v = {v}, {d} m");
        }
        // a low camera: the 0.057 deg horizon rule (D > 1000 h) is the tighter one
        let low = DeckMap::from_pixel_homography(&g).unwrap().with_reach(0.0, 0.0, 0.2);
        assert_eq!(low.reach.unwrap().r, ((200.0f64 * 200.0 - 0.04).sqrt() * 1000.0).floor() as i64);
        // in-image boxes keep their certificates; a box reaching past the reach has none
        let z = deck_zone("Z", "restricted-area", &[(-3000, 12000), (3000, 12000), (3000, 20000), (-3000, 20000)]).unwrap();
        assert_eq!(cert_deck_in(&[370, 270, 398, 300], &z, &m), cert_deck_in(&[370, 270, 398, 300], &z, &free));
        assert_eq!(cert_deck_in(&[370, -220, 398, -190], &z, &m), (false, -1));
        // jitter boxes straddling the reach boundary are never certified
        let vb = (-196..0).find(|&v| m.ground2(768, 2 * v).is_some()).unwrap();
        assert!(m.range2(768, 2 * vb, 2).is_none());
        // serialised maps without a reach still load
        let js = serde_json::to_string(&free).unwrap();
        assert!(!js.contains("reach"));
        assert_eq!(serde_json::from_str::<DeckMap>(&js).unwrap(), free);
        assert_eq!(serde_json::from_str::<DeckMap>(&serde_json::to_string(&m).unwrap()).unwrap(), m);
    }
}
