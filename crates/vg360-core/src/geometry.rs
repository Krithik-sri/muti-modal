//! Integer-pixel symbol grounding — a line-by-line port of the notebook's section 6 / 7c predicates,
//! which mirror the Lean definitions (`inZone`, `near`, `headOf`, `certInB`, `certNearB`) checked by the
//! Lean kernel in the training notebook. Everything is integer arithmetic at 2x scale except the metric
//! distance, which follows the notebook exactly (float threshold, integer squared distance).

/// Integer box `[x1, y1, x2, y2]` in frame pixels.
pub type IBox = [i64; 4];

/// 2 x centre — stays integral.
#[inline]
pub fn c2(b: &IBox) -> (i64, i64) {
    (b[0] + b[2], b[1] + b[3])
}

/// Foot point at 2x scale (bottom-centre).
#[inline]
pub fn foot2(b: &IBox) -> (i64, i64) {
    (b[0] + b[2], 2 * b[3])
}

/// (intersection, union) in integer pixels.
pub fn iou_int(a: &IBox, b: &IBox) -> (i64, i64) {
    let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0);
    let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0);
    let inter = ix * iy;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    (inter, union)
}

/// Convex zone polygon as half-planes `a*x + b*y <= c` at 2x scale (Lean: `edgeHP`, `inZone`).
#[derive(Clone, Debug)]
pub struct Zone {
    pub id: String,
    pub noun: String,
    pub poly: Vec<(i64, i64)>,
    pub hps: Vec<(i64, i64, i64)>,
}

impl Zone {
    pub fn new(id: &str, noun: &str, poly: &[(i64, i64)]) -> Result<Zone, String> {
        if poly.len() < 3 {
            return Err(format!("zone {id}: needs at least 3 vertices"));
        }
        let mut v: Vec<(i64, i64)> = poly.iter().map(|&(x, y)| (2 * x, 2 * y)).collect();
        let hps_of = |v: &[(i64, i64)]| -> Vec<(i64, i64, i64)> {
            (0..v.len())
                .map(|i| {
                    let (x1, y1) = v[i];
                    let (x2, y2) = v[(i + 1) % v.len()];
                    (y2 - y1, x1 - x2, (y2 - y1) * x1 + (x1 - x2) * y1)
                })
                .collect()
        };
        let n = v.len() as i64;
        let cx = v.iter().map(|p| p.0).sum::<i64>().div_euclid(n);
        let cy = v.iter().map(|p| p.1).sum::<i64>().div_euclid(n);
        let inside = |h: &[(i64, i64, i64)]| h.iter().all(|&(a, b, c)| a * cx + b * cy <= c);
        let mut h = hps_of(&v);
        if !inside(&h) {
            v.reverse();
            h = hps_of(&v);
        }
        if !inside(&h) {
            return Err(format!("zone {id} is not convex / degenerate"));
        }
        Ok(Zone { id: id.into(), noun: noun.into(), poly: poly.to_vec(), hps: h })
    }
}

/// Smallest g >= 0 with g*g >= n (integer square root, rounded up).
pub fn isqrt_ceil(n: i128) -> i128 {
    if n <= 0 {
        return 0;
    }
    let mut g = (n as f64).sqrt() as i128;
    while g * g < n {
        g += 1;
    }
    while g > 0 && (g - 1) * (g - 1) >= n {
        g -= 1;
    }
    g
}

impl Zone {
    /// The zone grown outward by `d2` (in the zone's 2x units) along every edge: each half-plane
    /// `a*x + b*y <= c` becomes `a*x + b*y <= c + g` with `g = ceil(sqrt(a^2 + b^2) * d2)`. Every point
    /// within Euclidean distance `d2` of the zone lies inside (`proofs/DeckCerts.lean`, `grown_contains`),
    /// so "near a zone" is "in the grown zone" and keeps the same exact certificates.
    pub fn grown(&self, d2: i64) -> Zone {
        let hps = self
            .hps
            .iter()
            .map(|&(a, b, c)| {
                let g = isqrt_ceil((a as i128 * a as i128 + b as i128 * b as i128) * (d2 as i128 * d2 as i128));
                (a, b, c + g as i64)
            })
            .collect();
        Zone { id: self.id.clone(), noun: self.noun.clone(), poly: self.poly.clone(), hps }
    }
}

/// Lean `inZone` on the foot point.
pub fn inside_zone(b: &IBox, z: &Zone) -> bool {
    let (x, y) = foot2(b);
    z.hps.iter().all(|&(a, bb, c)| a * x + bb * y <= c)
}

/// Lean `headOf`: the hard hat's centre is over the person's box and in the head band.
pub fn head_of(h: &IBox, p: &IBox) -> bool {
    let (hx2, hy2) = c2(h);
    let ph = p[3] - p[1];
    2 * p[0] <= hx2 && hx2 <= 2 * p[2] && 6 * hy2 >= 12 * p[1] - 2 * ph && 6 * hy2 <= 12 * p[1] + 4 * ph
}

/// Metric nearness between box centres (notebook `near_px`).
pub fn near_px(a: &IBox, b: &IBox, metres: f64, px_per_m: f64) -> bool {
    let ((ax, ay), (bx, by)) = (c2(a), c2(b));
    let d = 2.0 * metres * px_per_m;
    (((ax - bx).pow(2) + (ay - by).pow(2)) as f64) <= d * d
}

/// `(holds, delta)`: holds iff every slack >= 0; delta = the largest radius for which the outcome is certified.
pub fn slack_cert(s: &[i64], m: &[i64]) -> (bool, i64) {
    if s.iter().all(|&x| x >= 0) {
        (true, s.iter().zip(m).map(|(&si, &mi)| si.div_euclid(mi)).min().unwrap_or(i64::MAX))
    } else {
        (false, s.iter().zip(m).filter(|(&si, _)| si < 0).map(|(&si, &mi)| (-si - 1).div_euclid(mi)).max().unwrap_or(-1))
    }
}

/// Zone membership certificate: `(holds, d2)` with `d2` in 2x units (box jitter of d px moves the foot <= 2d).
pub fn cert_in(b: &IBox, z: &Zone) -> (bool, i64) {
    let (x, y) = foot2(b);
    let s: Vec<i64> = z.hps.iter().map(|&(a, bb, c)| c - a * x - bb * y).collect();
    let m: Vec<i64> = z.hps.iter().map(|&(a, bb, _)| a.abs() + bb.abs()).collect();
    slack_cert(&s, &m)
}

/// Hard-hat-on-head certificate (hb = hard hat, pb = person).
pub fn cert_wear(hb: &IBox, pb: &IBox) -> (bool, i64) {
    let [a, b, c, d] = *hb;
    let [e, f, g, hh] = *pb;
    slack_cert(
        &[a + c - 2 * e, 2 * g - (a + c), 6 * (b + d) - (12 * f - 2 * (hh - f)), 12 * f + 4 * (hh - f) - 6 * (b + d)],
        &[4, 4, 28, 24],
    )
}

/// Nearness certificate under box jitter AND a calibration error of `calib_eps_m` metres.
/// Returns `(holds, t)` with `t = -1` inside the calibration band.
pub fn cert_near(ab: &IBox, bb: &IBox, metres: f64, px_per_m: f64, calib_eps_m: f64) -> (bool, i64) {
    let ((ax, ay), (bx, by)) = (c2(ab), c2(bb));
    let (dx, dy) = ((ax - bx).abs(), (ay - by).abs());
    let holds = near_px(ab, bb, metres, px_per_m);
    let dd = if holds {
        (2.0 * (metres - calib_eps_m) * px_per_m).floor() as i64
    } else {
        (2.0 * (metres + calib_eps_m) * px_per_m).ceil() as i64
    };
    let ok = |t: i64| -> bool {
        if holds {
            (dx + 4 * t).pow(2) + (dy + 4 * t).pow(2) <= dd * dd
        } else {
            dd * dd < (dx - 4 * t).max(0).pow(2) + (dy - 4 * t).max(0).pow(2)
        }
    };
    let mut t = -1;
    while t < 64 && ok(t + 1) {
        t += 1;
    }
    (holds, t)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zone_orientation_and_membership() {
        let z = Zone::new("Z", "restricted-area", &[(10, 10), (60, 10), (60, 60), (10, 60)]).unwrap();
        let zr = Zone::new("Z", "restricted-area", &[(10, 60), (60, 60), (60, 10), (10, 10)]).unwrap();
        for b in [[20, 20, 30, 50], [0, 0, 5, 5], [55, 30, 70, 60]] {
            assert_eq!(inside_zone(&b, &z), inside_zone(&b, &zr));
        }
        assert!(inside_zone(&[20, 20, 30, 50], &z));
        assert!(!inside_zone(&[0, 0, 5, 5], &z));
    }
    #[test]
    fn grown_zone_contains_the_neighbourhood() {
        let z = Zone::new("Z", "height-zone", &[(10, 10), (60, 15), (55, 70), (12, 60)]).unwrap();
        let g = z.grown(16); // 16 in 2x units = 8 px
        for x in -20..90i64 {
            for y in -20..100i64 {
                let p = [x, y, x, y];
                // distance (2x units) from (2x, 2y) to the polygon, sampled on its boundary and inside
                let near = (0..=200).any(|k| {
                    let (qx, qy) = (k as i64 % 15 * 4 + 8, k as i64 / 15 * 6 + 8);
                    inside_zone(&[qx / 2, qy / 2, qx / 2, qy / 2], &z) && (2 * x - qx).pow(2) + (2 * y - qy).pow(2) <= 16 * 16
                });
                if near {
                    assert!(inside_zone(&p, &g), "({x}, {y}) is within 8 px of the zone");
                }
            }
        }
        assert!(inside_zone(&[5, 30, 5, 30], &g) && !inside_zone(&[5, 30, 5, 30], &z));
    }
    #[test]
    fn certificates_are_consistent_with_predicates() {
        let z = Zone::new("Z", "r", &[(70, 45), (125, 45), (125, 125), (70, 125)]).unwrap();
        for x in 0..120 {
            let b = [x, 30, x + 12, 70];
            assert_eq!(cert_in(&b, &z).0, inside_zone(&b, &z));
            let h = [x + 2, 28, x + 10, 34];
            let p = [40, 30, 52, 70];
            assert_eq!(cert_wear(&h, &p).0, head_of(&h, &p));
            assert_eq!(cert_near(&b, &p, 4.0, 10.0, 0.25).0, near_px(&b, &p, 4.0, 10.0));
        }
    }
}
