//! Levenberg–Marquardt least squares with the soft-L1 robust loss (the notebook's
//! `scipy.optimize.least_squares(loss="soft_l1", f_scale=c, x_scale="jac")`), numerical Jacobian.
//! Residuals after the first `n_robust` are plain quadratic (the notebook's priors, which it passes
//! through `_unrobust` so the robust loss does not down-weight them).
use nalgebra::{DMatrix, DVector};

pub struct Opts {
    pub f_scale: f64,
    pub max_iter: usize,
    pub tol: f64,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { f_scale: 1.0, max_iter: 100, tol: 1e-10 }
    }
}

pub struct Result {
    pub x: Vec<f64>,
    pub residuals: Vec<f64>,
    pub cost: f64,
    pub iterations: usize,
}

/// soft-L1: ρ(z) = 2(√(1+z) − 1), z = (r/c)²; cost = c² ρ.
fn cost(r: &[f64], n_robust: usize, c: f64) -> f64 {
    r.iter()
        .enumerate()
        .map(|(i, &v)| if i < n_robust { 2.0 * c * c * ((1.0 + (v / c).powi(2)).sqrt() - 1.0) } else { v * v })
        .sum::<f64>()
        * 0.5
}

pub fn minimize(f: &dyn Fn(&[f64]) -> Vec<f64>, x0: &[f64], n_robust: usize, o: &Opts) -> Result {
    let n = x0.len();
    let mut x = x0.to_vec();
    let mut r = f(&x);
    let mut c0 = cost(&r, n_robust, o.f_scale);
    let mut lambda = 1e-3;
    let mut it = 0;
    while it < o.max_iter {
        it += 1;
        let m = r.len();
        // numerical Jacobian (forward differences)
        let mut j = DMatrix::<f64>::zeros(m, n);
        for k in 0..n {
            let h = 1e-6 * x[k].abs().max(1.0);
            let mut xp = x.clone();
            xp[k] += h;
            let rp = f(&xp);
            for i in 0..m {
                j[(i, k)] = (rp[i] - r[i]) / h;
            }
        }
        // IRLS weights of the robust part: ρ'(z) = 1/√(1+z)
        let w: Vec<f64> =
            (0..m).map(|i| if i < n_robust { 1.0 / (1.0 + (r[i] / o.f_scale).powi(2)).sqrt() } else { 1.0 }).collect();
        let mut jtj = DMatrix::<f64>::zeros(n, n);
        let mut jtr = DVector::<f64>::zeros(n);
        for i in 0..m {
            let row = j.row(i);
            for a in 0..n {
                let ja = row[a] * w[i];
                if ja == 0.0 {
                    continue;
                }
                jtr[a] += ja * r[i];
                for b in a..n {
                    jtj[(a, b)] += ja * row[b];
                }
            }
        }
        for a in 0..n {
            for b in 0..a {
                jtj[(a, b)] = jtj[(b, a)];
            }
        }
        let mut improved = false;
        for _ in 0..12 {
            let mut a = jtj.clone();
            for k in 0..n {
                a[(k, k)] += lambda * jtj[(k, k)].max(1e-12);
            }
            let Some(chol) = a.cholesky() else {
                lambda *= 10.0;
                continue;
            };
            let dx = chol.solve(&(-&jtr));
            let xn: Vec<f64> = x.iter().zip(dx.iter()).map(|(a, b)| a + b).collect();
            let rn = f(&xn);
            let cn = cost(&rn, n_robust, o.f_scale);
            if cn.is_finite() && cn < c0 {
                let rel = (c0 - cn) / c0.max(1e-300);
                x = xn;
                r = rn;
                c0 = cn;
                lambda = (lambda / 3.0).max(1e-12);
                improved = true;
                if rel < o.tol || dx.norm() < 1e-12 * (1.0 + x.iter().map(|v| v * v).sum::<f64>().sqrt()) {
                    return Result { x, residuals: r, cost: c0, iterations: it };
                }
                break;
            }
            lambda *= 4.0;
        }
        if !improved {
            break;
        }
    }
    Result { x, residuals: r, cost: c0, iterations: it }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fits_a_line_through_outliers() {
        // y = 2x + 1 with three gross outliers: soft-L1 stays near the truth
        let xs: Vec<f64> = (0..30).map(|i| i as f64 / 3.0).collect();
        let ys: Vec<f64> = xs.iter().enumerate().map(|(i, x)| 2.0 * x + 1.0 + if i % 10 == 3 { 25.0 } else { 0.0 }).collect();
        let f = |p: &[f64]| xs.iter().zip(&ys).map(|(x, y)| p[0] * x + p[1] - y).collect::<Vec<_>>();
        let r = minimize(&f, &[0.0, 0.0], 30, &Opts::default());
        assert!((r.x[0] - 2.0).abs() < 0.05 && (r.x[1] - 1.0).abs() < 0.3, "{:?}", r.x);
    }
}
