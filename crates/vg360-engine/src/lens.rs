//! Radial lens distortion of a calibrated camera, for deck grounding.
//!
//! The calibration's pinhole camera describes the UNDISTORTED image; live frames and detections are RAW.
//! `RadialLens` is OpenCV's model: with `x = (u - cx) / f`, `y = (v - cy) / f`, `r² = x² + y²`, the raw
//! pixel is the undistorted one with `x, y` scaled by `1 + k1 r² + k2 r⁴`. All coordinates here are in
//! calibration-resolution pixels; [`RadialLens::undistort_box`] takes live frame pixels and does the scaling.
//!
//! The deck map stays a homography: a detection's box is undistorted first (feet, width and head row),
//! then looked up as before. A camera without a lens never reaches this module.
use crate::guard::to_reference;
use vg360_core::deck::M3;
use vg360_core::geometry::IBox;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadialLens {
    pub k1: f64,
    pub k2: f64,
    pub cx: f64,
    pub cy: f64,
    pub f: f64,
}

/// Fixed-point iterations of the inverse (cv::undistortPoints uses 5; 20 is ample for |k r²| < 1).
const ITERS: usize = 20;

impl RadialLens {
    /// Undistorted calibration pixel -> raw pixel.
    pub fn distort(&self, u: f64, v: f64) -> (f64, f64) {
        let (x, y) = ((u - self.cx) / self.f, (v - self.cy) / self.f);
        let r2 = x * x + y * y;
        let s = 1.0 + self.k1 * r2 + self.k2 * r2 * r2;
        (self.cx + self.f * x * s, self.cy + self.f * y * s)
    }

    /// Raw calibration pixel -> undistorted pixel (iterative inverse). None if it does not converge to
    /// 1e-6 normalised units, or is not finite: the point is outside the lens model's valid range.
    pub fn undistort(&self, u: f64, v: f64) -> Option<(f64, f64)> {
        let (xd, yd) = ((u - self.cx) / self.f, (v - self.cy) / self.f);
        let (mut x, mut y) = (xd, yd);
        for _ in 0..ITERS {
            let r2 = x * x + y * y;
            let s = 1.0 + self.k1 * r2 + self.k2 * r2 * r2;
            if !(s.is_finite() && s > 1e-3) {
                return None;
            }
            (x, y) = (xd / s, yd / s);
        }
        let r2 = x * x + y * y;
        let s = 1.0 + self.k1 * r2 + self.k2 * r2 * r2;
        let err = ((x * s - xd).abs()).max((y * s - yd).abs());
        (err < 1e-6 && x.is_finite() && y.is_finite()).then_some((self.cx + self.f * x, self.cy + self.f * y))
    }

    /// A raw box in calibration pixels -> the box of the undistorted image: the foot (bottom-centre) and the
    /// bottom corners are undistorted, the head row is the undistorted top-centre. None if any fails.
    pub fn undistort_box_cal(&self, b: [f64; 4]) -> Option<[f64; 4]> {
        let [x1, y1, x2, y2] = b;
        let xc = (x1 + x2) / 2.0;
        let foot = self.undistort(xc, y2)?;
        let l = self.undistort(x1, y2)?;
        let r = self.undistort(x2, y2)?;
        let head = self.undistort(xc, y1)?;
        let hw = (foot.0 - l.0).max(r.0 - foot.0);
        Some([foot.0 - hw, head.1.min(foot.1), foot.0 + hw, foot.1])
    }

    /// A live detection box (frame pixels, `sx`, `sy` times the calibration resolution) -> the box in
    /// UNDISTORTED frame pixels for the deck homography: mapped through the guard's `cur_to_ref` first (the
    /// guard compares raw frames, so its compensation lives in raw pixels), then undistorted.
    pub fn undistort_box(&self, b: [f64; 4], cur_to_ref: &M3, sx: f64, sy: f64) -> Option<[f64; 4]> {
        let r = to_reference(cur_to_ref, b);
        let u = self.undistort_box_cal([r[0] / sx, r[1] / sy, r[2] / sx, r[3] / sy])?;
        Some([u[0] * sx, u[1] * sy, u[2] * sx, u[3] * sy])
    }

    /// As [`Self::undistort_box`] to an integer box. A box the lens cannot undistort is put above the
    /// horizon, so it has no deck point (never a wrong one).
    pub fn undistort_ibox(&self, b: &IBox, cur_to_ref: &M3, sx: f64, sy: f64) -> IBox {
        match self.undistort_box(b.map(|v| v as f64), cur_to_ref, sx, sy) {
            Some(u) => u.map(|v| v.round() as i64),
            None => [0, -1_000_000, 1, -1_000_000],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let l = RadialLens { k1: -0.25, k2: 0.05, cx: 640.0, cy: 360.0, f: 700.0 };
        for (u, v) in [(640.0, 360.0), (10.0, 10.0), (1270.0, 700.0), (300.0, 600.0)] {
            let (du, dv) = l.distort(u, v);
            let (uu, uv) = l.undistort(du, dv).unwrap();
            assert!((uu - u).abs() < 1e-5 && (uv - v).abs() < 1e-5, "{u},{v} -> {uu},{uv}");
        }
        assert_eq!(l.undistort(640.0, 360.0), Some((640.0, 360.0)));
    }

    #[test]
    fn no_convergence_is_none() {
        let l = RadialLens { k1: 5.0, k2: 0.0, cx: 0.0, cy: 0.0, f: 1.0 };
        assert!(l.undistort(f64::NAN, 0.0).is_none());
        let l = RadialLens { k1: -3.0, k2: 0.0, cx: 0.0, cy: 0.0, f: 1.0 };
        assert!(l.undistort(5.0, 5.0).is_none());
    }
}
