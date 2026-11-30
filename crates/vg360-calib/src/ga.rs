//! The GA drawing as a 3D line model (`vg360.ga-deck/v1` JSON, notebook section 5), occlusion by
//! equipment prisms, orientation-aware chamfer fields of detected lines (section 6), and the GA + tags
//! alignment (section 18 `align_ga_to_tags`): the tags give metric, mutually consistent cameras; the GA
//! only needs a similarity (scale, rotation, translation) into that frame, fitted on every camera's
//! detected lines. Then each camera may be refined on the GA lines around its tag solution
//! (`register_camera` with `init`), kept only if it still agrees with its tags.
use crate::geom::{rot_from_rotvec, Cam, M3, V2, V3};
use crate::lm;
use crate::vp::Seg;
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct Footprint {
    pub name: String,
    pub polygon: Vec<[f64; 2]>,
    pub height_m: f64,
    pub base_m: f64,
    pub height_source: String,
}

#[derive(Clone, Debug)]
pub struct Mount {
    pub xy: [f64; 2],
    pub height: Option<f64>,
    pub size: (u32, u32),
    pub preset: Option<String>,
}

/// GA model in metres (or drawing units when the scale is 1).
#[derive(Clone, Debug)]
pub struct Model {
    pub site: String,
    pub deck: String,
    pub scale_m_per_du: f64,
    pub outline: Vec<[f64; 2]>,
    pub lines: Vec<(V3, V3)>,
    pub footprints: Vec<Footprint>,
    pub mounts: BTreeMap<String, Mount>,
}

fn pt(v: &Value) -> [f64; 2] {
    [v[0].as_f64().unwrap_or(0.0), v[1].as_f64().unwrap_or(0.0)]
}

impl Model {
    /// `ga_to_metric` with a given scale (m per drawing unit). Footprint corners add vertical edges.
    pub fn from_ga(ga: &Value, scale: f64) -> Result<Model, String> {
        if ga["schema"].as_str().is_some_and(|s| s != "vg360.ga-deck/v1") {
            return Err(format!("GA JSON: schema {:?}, expected vg360.ga-deck/v1", ga["schema"]));
        }
        let m = |p: [f64; 2]| [p[0] * scale, p[1] * scale];
        let outline = ga["outline"].as_array().ok_or("GA JSON: no outline")?.iter().map(|p| m(pt(p))).collect();
        let mut lines: Vec<(V3, V3)> = ga["lines"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|l| {
                        let (a, b, z) = (m(pt(&l["a"])), m(pt(&l["b"])), l["z_m"].as_f64().unwrap_or(0.0));
                        (V3::new(a[0], a[1], z), V3::new(b[0], b[1], z))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let footprints: Vec<Footprint> = ga["footprints"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|f| Footprint {
                        name: f["name"].as_str().unwrap_or("").into(),
                        polygon: f["polygon"].as_array().map(|p| p.iter().map(|q| m(pt(q))).collect()).unwrap_or_default(),
                        height_m: f["height_m"].as_f64().unwrap_or(2.0),
                        base_m: f["elevated_from_m"].as_f64().unwrap_or(0.0),
                        height_source: f["height_source"].as_str().unwrap_or("ga").into(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        for f in &footprints {
            for p in &f.polygon {
                lines.push((V3::new(p[0], p[1], f.base_m), V3::new(p[0], p[1], f.height_m)));
            }
        }
        let mounts = ga["camera_mounts"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|mt| {
                        Some((
                            mt["camera_id"].as_str()?.to_string(),
                            Mount {
                                xy: m(pt(&mt["mast_du"])),
                                height: mt["height_m"].as_f64(),
                                size: (
                                    mt["image_size"][0].as_u64().unwrap_or(0) as u32,
                                    mt["image_size"][1].as_u64().unwrap_or(0) as u32,
                                ),
                                preset: mt["ptz_preset"].as_str().map(str::to_string),
                            },
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(Model {
            site: ga["site"].as_str().unwrap_or("SITE").into(),
            deck: ga["deck"].as_str().unwrap_or("DECK").into(),
            scale_m_per_du: scale,
            outline,
            lines,
            footprints,
            mounts,
        })
    }

    /// `ga_model_for_fit`: deck-level lines, handrails, and top/vertical edges only of footprints whose
    /// height is confirmed (not "default"); all footprints stay in for occlusion.
    pub fn for_fit(&self) -> Model {
        let mut m = self.clone();
        let fp_h: Vec<f64> = self.footprints.iter().map(|f| f.height_m).collect();
        let mut lines: Vec<(V3, V3)> =
            self.lines.iter().filter(|(p, q)| p[2].abs() < 1e-6 && q[2].abs() < 1e-6).cloned().collect();
        lines.extend(
            self.lines
                .iter()
                .filter(|(p, q)| (p[2] - q[2]).abs() < 1e-6 && p[2] > 0.0 && !fp_h.iter().any(|h| (p[2] - h).abs() < 1e-6))
                .cloned(),
        );
        for f in self.footprints.iter().filter(|f| f.height_source != "default") {
            let n = f.polygon.len();
            for i in 0..n {
                let (a, b) = (f.polygon[i], f.polygon[(i + 1) % n]);
                lines.push((V3::new(a[0], a[1], f.height_m), V3::new(b[0], b[1], f.height_m)));
                lines.push((V3::new(a[0], a[1], f.base_m), V3::new(a[0], a[1], f.height_m)));
            }
        }
        m.lines = lines;
        m
    }
}

/// GA lines sampled every `step`; each sample weighted 1/√n where n counts GA lines of the same
/// direction and elevation (periodic plate seams match one period over; unique structure decides).
pub struct Samples {
    pub p: Vec<V3>,
    pub seg: Vec<usize>,
    pub a: Vec<V3>,
    pub b: Vec<V3>,
    pub sqw: Vec<f64>,
}

pub fn sample_model_lines(lines: &[(V3, V3)], step: f64) -> Samples {
    let horiz: Vec<bool> = lines.iter().map(|(a, b)| (b - a).xy().norm() > 1e-6).collect();
    let ang: Vec<f64> = lines.iter().map(|(a, b)| (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees().rem_euclid(180.0)).collect();
    let zc: Vec<f64> = lines.iter().map(|(a, b)| (a[2] + b[2]) / 2.0).collect();
    let wline: Vec<f64> = (0..lines.len())
        .map(|k| {
            if !horiz[k] {
                return 1.0;
            }
            let fam = (0..lines.len())
                .filter(|&j| {
                    let da = (ang[j] - ang[k]).abs();
                    horiz[j] && da.min(180.0 - da) < 2.0 && (zc[j] - zc[k]).abs() < 0.05
                })
                .count();
            1.0 / (fam as f64).sqrt()
        })
        .collect();
    let (mut p, mut seg, mut w) = (vec![], vec![], vec![]);
    for (k, (a, b)) in lines.iter().enumerate() {
        let n = (((b - a).norm() / step) as usize + 1).max(2);
        for i in 0..n {
            p.push(a + (b - a) * (i as f64 / (n - 1) as f64));
            seg.push(k);
            w.push(wline[k]);
        }
    }
    let mean = w.iter().sum::<f64>() / w.len().max(1) as f64;
    Samples {
        p,
        seg,
        a: lines.iter().map(|l| l.0).collect(),
        b: lines.iter().map(|l| l.1).collect(),
        sqw: w.iter().map(|x| (x / mean).sqrt()).collect(),
    }
}

/// True where the open segment C → P passes through the vertical prism `poly × [zlo, zhi]`
/// (Cyrus–Beck clipping, then a z-interval test).
pub fn segment_prism_hit(c: &V3, p: &V3, poly: &[[f64; 2]], zlo: f64, zhi: f64) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let area2: f64 = (0..n).map(|i| poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1]).sum();
    let ccw = area2 >= 0.0;
    let d = p - c;
    let (mut t0, mut t1) = (0.0f64, 0.999f64);
    for i in 0..n {
        let (a, b) = if ccw { (poly[i], poly[(i + 1) % n]) } else { (poly[n - 1 - i], poly[(2 * n - 2 - i) % n]) };
        let e = [b[0] - a[0], b[1] - a[1]];
        let nin = [-e[1], e[0]];
        let num = (c[0] - a[0]) * nin[0] + (c[1] - a[1]) * nin[1];
        let den = d[0] * nin[0] + d[1] * nin[1];
        if den > 0.0 {
            t0 = t0.max(-num / den);
        } else if den < 0.0 {
            t1 = t1.min(-num / den);
        } else if num < 0.0 {
            return false;
        }
    }
    if t1 <= t0 {
        return false;
    }
    let (za, zb) = (c[2] + d[2] * t0, c[2] + d[2] * t1);
    za.max(zb) >= zlo && za.min(zb) <= zhi
}

pub fn occluded(footprints: &[Footprint], p: &[V3], c: &V3) -> Vec<bool> {
    p.iter().map(|q| footprints.iter().any(|f| segment_prism_hit(c, q, &f.polygon, f.base_m - 1e-3, f.height_m + 1e-3))).collect()
}

/// Exact Euclidean distance transform (Felzenszwalb–Huttenlocher) of a binary image (true = feature).
pub fn edt(feature: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF: f64 = 1e20;
    fn dt1(f: &[f64], d: &mut [f64]) {
        let n = f.len();
        let mut v = vec![0usize; n];
        let mut z = vec![0f64; n + 1];
        let mut k = 0usize;
        z[0] = -INF;
        z[1] = INF;
        let sect = |q: usize, p: usize| ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * q as f64 - 2.0 * p as f64);
        for q in 1..n {
            let mut s = sect(q, v[k]);
            while s <= z[k] {
                k -= 1; // z[0] = −∞ stops this at k = 0
                s = sect(q, v[k]);
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = INF;
        }
        k = 0;
        for q in 0..n {
            while z[k + 1] < q as f64 {
                k += 1;
            }
            let p = v[k];
            d[q] = (q as f64 - p as f64).powi(2) + f[p];
        }
    }
    let mut g = vec![0f64; w * h];
    let mut col = vec![0f64; h];
    let mut out = vec![0f64; h];
    for x in 0..w {
        for y in 0..h {
            col[y] = if feature[y * w + x] { 0.0 } else { INF };
        }
        dt1(&col, &mut out);
        for y in 0..h {
            g[y * w + x] = out[y];
        }
    }
    let mut row = vec![0f64; w];
    let mut outr = vec![0f64; w];
    let mut res = vec![0f32; w * h];
    for y in 0..h {
        row.copy_from_slice(&g[y * w..(y + 1) * w]);
        dt1(&row, &mut outr);
        for x in 0..w {
            res[y * w + x] = outr[x].sqrt() as f32;
        }
    }
    res
}

/// Bresenham line into a mask (OpenCV `line(thickness = 1)`, 8-connected).
pub fn draw_line(mask: &mut [bool], w: usize, h: usize, a: (i64, i64), b: (i64, i64)) {
    let (mut x0, mut y0) = a;
    let (dx, dy) = ((b.0 - x0).abs(), -(b.1 - y0).abs());
    let (sx, sy) = (if x0 < b.0 { 1 } else { -1 }, if y0 < b.1 { 1 } else { -1 });
    let mut err = dx + dy;
    loop {
        if x0 >= 0 && y0 >= 0 && (x0 as usize) < w && (y0 as usize) < h {
            mask[y0 as usize * w + x0 as usize] = true;
        }
        if x0 == b.0 && y0 == b.1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
        if (x0 - a.0).abs() > 100_000 || (y0 - a.1).abs() > 100_000 {
            break;
        }
    }
}

/// Distance transforms of detected lines, one per 15° orientation bin (each also holding the two
/// neighbouring bins), capped at 40 px.
pub struct LineField {
    pub w: usize,
    pub h: usize,
    pub cap: f32,
    nbins: usize,
    dts: Vec<Vec<f32>>,
}

impl LineField {
    pub fn new(lines: &[Seg], size: (u32, u32)) -> LineField {
        let (w, h) = (size.0 as usize, size.1 as usize);
        let (nbins, cap) = (12usize, 40f32);
        let bins: Vec<usize> = lines
            .iter()
            .map(|s| (((s[3] - s[1]).atan2(s[2] - s[0]).to_degrees().rem_euclid(180.0) / 15.0) as usize) % nbins)
            .collect();
        let dts = (0..nbins)
            .map(|k| {
                let mut m = vec![false; w * h];
                for (s, &b) in lines.iter().zip(&bins) {
                    if b == k || b == (k + 1) % nbins || b == (k + nbins - 1) % nbins {
                        draw_line(
                            &mut m,
                            w,
                            h,
                            (s[0].round() as i64, s[1].round() as i64),
                            (s[2].round() as i64, s[3].round() as i64),
                        );
                    }
                }
                edt(&m, w, h).into_iter().map(|v| v.min(cap)).collect()
            })
            .collect();
        LineField { w, h, cap, nbins, dts }
    }

    pub fn sample(&self, uv: &V2, ang_deg: f64) -> f64 {
        let (x, y) = (uv[0], uv[1]);
        if !(x >= 0.0 && x < (self.w - 1) as f64 && y >= 0.0 && y < (self.h - 1) as f64) {
            return self.cap as f64;
        }
        let b = ((ang_deg.rem_euclid(180.0) / (180.0 / self.nbins as f64)) as usize) % self.nbins;
        let d = &self.dts[b];
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (fx, fy) = (x - x0 as f64, y - y0 as f64);
        let at = |xx: usize, yy: usize| d[yy * self.w + xx] as f64;
        at(x0, y0) * (1.0 - fx) * (1.0 - fy)
            + at(x0 + 1, y0) * fx * (1.0 - fy)
            + at(x0, y0 + 1) * (1.0 - fx) * fy
            + at(x0 + 1, y0 + 1) * fx * fy
    }
}

/// Chamfer residuals of GA samples in one camera (occluded samples count 0, behind the camera cap).
fn chamfer(s: &Samples, cam: &Cam, field: &LineField, occ: &[bool], out: &mut Vec<f64>) {
    let ang: Vec<f64> =
        s.a.iter()
            .zip(&s.b)
            .map(|(a, b)| {
                let (ua, _) = cam.project(a);
                let (ub, _) = cam.project(b);
                (ub[1] - ua[1]).atan2(ub[0] - ua[0]).to_degrees()
            })
            .collect();
    for (i, p) in s.p.iter().enumerate() {
        let r = if occ[i] {
            0.0
        } else {
            let (uv, z) = cam.project(p);
            if z < 0.5 || !uv[0].is_finite() {
                field.cap as f64
            } else {
                field.sample(&uv, ang[s.seg[i]])
            }
        };
        out.push(r * s.sqw[i]);
    }
}

/// Least-squares 2D similarity dst ≈ a R src + b (Umeyama).
pub fn umeyama_2d(src: &[[f64; 2]], dst: &[[f64; 2]]) -> (f64, nalgebra::Matrix2<f64>, V2) {
    let n = src.len() as f64;
    let ms = src.iter().fold(V2::zeros(), |a, p| a + V2::new(p[0], p[1])) / n;
    let md = dst.iter().fold(V2::zeros(), |a, p| a + V2::new(p[0], p[1])) / n;
    let mut cov = nalgebra::Matrix2::zeros();
    let mut var = 0.0;
    for (s, d) in src.iter().zip(dst) {
        let (x, y) = (V2::new(s[0], s[1]) - ms, V2::new(d[0], d[1]) - md);
        cov += y * x.transpose();
        var += x.norm_squared();
    }
    cov /= n;
    var /= n;
    let svd = cov.svd(true, true);
    let (u, vt) = (svd.u.unwrap(), svd.v_t.unwrap());
    let mut s = nalgebra::Matrix2::identity();
    if u.determinant() * vt.determinant() < 0.0 {
        s[(1, 1)] = -1.0;
    }
    let r = u * s * vt;
    let a = (nalgebra::Matrix2::from_diagonal(&svd.singular_values) * s).trace() / var;
    (a, r, md - a * r * ms)
}

pub struct Alignment {
    /// m per drawing unit
    pub scale: f64,
    /// tag frame → GA metric frame: p_ga = R2 p + t (applied to cameras and tags)
    pub r2: nalgebra::Matrix2<f64>,
    pub t: V2,
    pub median_px: f64,
    pub match_frac: f64,
}

/// Fit the GA (drawing units) into the tag frame: s, θ, t (4 numbers for the whole site) by chamfer of the
/// projected GA lines in every camera, occlusion-aware, in stages of decreasing robust scale.
pub fn align_ga_to_tags(
    cams: &BTreeMap<String, Cam>,
    lines: &BTreeMap<String, Vec<Seg>>,
    model_du: &Model,
) -> Result<Alignment, String> {
    let ids: Vec<&String> = cams.keys().filter(|c| model_du.mounts.contains_key(*c)).collect();
    if ids.len() < 2 {
        return Err("GA + tags needs ≥ 2 cameras with mast marks on the GA (camera_mounts)".into());
    }
    let src: Vec<[f64; 2]> = ids.iter().map(|c| model_du.mounts[*c].xy).collect();
    let dst: Vec<[f64; 2]> = ids.iter().map(|c| [cams[*c].c[0], cams[*c].c[1]]).collect();
    let (s0, r0, t0) = umeyama_2d(&src, &dst);
    let fit = model_du.for_fit();
    let smp = sample_model_lines(&fit.lines, 0.3 / s0);
    let cids: Vec<&String> = cams.keys().collect();
    let fields: BTreeMap<&String, LineField> = cids.iter().map(|c| (*c, LineField::new(&lines[*c], cams[*c].size))).collect();
    let to_tag = |p: &V3, x: &[f64]| -> V3 {
        let (s, th) = (x[0].exp(), x[1]);
        let (c, sn) = (th.cos(), th.sin());
        V3::new(s * (c * p[0] - sn * p[1]) + x[2], s * (sn * p[0] + c * p[1]) + x[3], p[2])
    };
    let mut x = vec![s0.ln(), r0[(1, 0)].atan2(r0[(0, 0)]), t0[0], t0[1]];
    let mut occ: BTreeMap<&String, Vec<bool>> = BTreeMap::new();
    let resid = |x: &[f64], occ: &BTreeMap<&String, Vec<bool>>| -> Vec<f64> {
        let moved = Samples {
            p: smp.p.iter().map(|p| to_tag(p, x)).collect(),
            seg: smp.seg.clone(),
            a: smp.a.iter().map(|p| to_tag(p, x)).collect(),
            b: smp.b.iter().map(|p| to_tag(p, x)).collect(),
            sqw: smp.sqw.clone(),
        };
        let mut out = Vec::with_capacity(moved.p.len() * cids.len());
        for c in &cids {
            chamfer(&moved, &cams[*c], &fields[c], &occ[c], &mut out);
        }
        out
    };
    for fs in [4.0, 2.0, 1.0] {
        let fps: Vec<Footprint> = fit
            .footprints
            .iter()
            .map(|f| Footprint {
                polygon: f
                    .polygon
                    .iter()
                    .map(|q| {
                        let v = to_tag(&V3::new(q[0], q[1], 0.0), &x);
                        [v[0], v[1]]
                    })
                    .collect(),
                ..f.clone()
            })
            .collect();
        let pts: Vec<V3> = smp.p.iter().map(|p| to_tag(p, &x)).collect();
        for c in &cids {
            occ.insert(*c, occluded(&fps, &pts, &cams[*c].c));
        }
        let n = smp.p.len() * cids.len();
        let r = lm::minimize(&|xx: &[f64]| resid(xx, &occ), &x, n, &lm::Opts { f_scale: fs, max_iter: 40, tol: 1e-9 });
        x = r.x;
    }
    let r = resid(&x, &occ);
    let cap = 40.0 - 1e-3;
    let mut vis: Vec<f64> = r.iter().copied().filter(|v| *v < cap).collect();
    let match_frac = if vis.is_empty() { 0.0 } else { vis.iter().filter(|v| **v < 2.5).count() as f64 / vis.len() as f64 };
    let median_px = crate::geom::percentile(&mut vis, 50.0);
    let (s, th) = (x[0].exp(), x[1]);
    let rth = nalgebra::Matrix2::new(th.cos(), -th.sin(), th.sin(), th.cos());
    // p_tag = R_th p_ga + t  →  p_ga = R_thᵀ (p_tag − t)
    Ok(Alignment { scale: s, r2: rth.transpose(), t: -(rth.transpose() * V2::new(x[2], x[3])), median_px, match_frac })
}

/// Apply a plan rotation + translation to a camera.
pub fn transform_cam(cam: &Cam, r2: &nalgebra::Matrix2<f64>, t: &V2) -> Cam {
    let mut r3 = M3::identity();
    r3.fixed_view_mut::<2, 2>(0, 0).copy_from(r2);
    let mut c = r3 * cam.c;
    c[0] += t[0];
    c[1] += t[1];
    Cam { r: cam.r * r3.transpose(), c, ..cam.clone() }
}

pub struct Refined {
    pub cam: Cam,
    pub rms_px: f64,
    pub match_ratio: f64,
    pub n_visible: usize,
}

/// `register_camera` from a tag solution: rotation (≤ 3° in practice), position and focal refined on the
/// GA lines with priors around the tag pose (σ: 0.4 m in plan, 0.15 m in height, 5 % focal, 1° up).
pub fn refine_on_ga(cam0: &Cam, lines: &[Seg], model: &Model) -> Refined {
    let smp = sample_model_lines(&model.lines, 0.3);
    let field = LineField::new(lines, cam0.size);
    let r0 = cam0.r;
    let up0 = r0.column(2).into_owned();
    let pose = |x: &[f64]| Cam {
        r: rot_from_rotvec(&V3::new(x[0], x[1], x[2])) * r0,
        c: V3::new(x[3], x[4], x[5]),
        f: x[6].exp(),
        size: cam0.size,
    };
    let n = smp.p.len();
    let mut x = vec![0.0, 0.0, 0.0, cam0.c[0], cam0.c[1], cam0.c[2], cam0.f.ln()];
    let mut occ = occluded(&model.footprints, &smp.p, &cam0.c);
    for fs in [2.0, 3.0, 1.5, 1.0] {
        occ = occluded(&model.footprints, &smp.p, &V3::new(x[3], x[4], x[5]));
        let k = fs * (n as f64).sqrt() / 4.0;
        let f = |xx: &[f64]| -> Vec<f64> {
            let cam = pose(xx);
            let mut r = Vec::with_capacity(n + 8);
            chamfer(&smp, &cam, &field, &occ, &mut r);
            let up = cam.r.column(2);
            r.push((cam.c[0] - cam0.c[0]) / 0.4 * k);
            r.push((cam.c[1] - cam0.c[1]) / 0.4 * k);
            r.push((cam.c[2] - cam0.c[2]) / 0.15 * k);
            r.push((cam.f.ln() - cam0.f.ln()) / 0.05 * k);
            for i in 0..3 {
                r.push((up[i] - up0[i]).to_degrees() / 1.0 * k);
            }
            r
        };
        x = lm::minimize(&f, &x, n, &lm::Opts { f_scale: fs, max_iter: 40, tol: 1e-9 }).x;
    }
    let cam = pose(&x);
    let mut r = Vec::with_capacity(n);
    chamfer(&smp, &cam, &field, &occ, &mut r);
    let (mut vis, mut matched, mut sq) = (0usize, 0usize, 0.0);
    for (i, p) in smp.p.iter().enumerate() {
        let (uv, z) = cam.project(p);
        if z > 0.5 && uv[0] >= 0.0 && uv[0] < cam.size.0 as f64 && uv[1] >= 0.0 && uv[1] < cam.size.1 as f64 && !occ[i] {
            vis += 1;
            let ri = r[i] / smp.sqw[i];
            if ri < 3.0 {
                matched += 1;
                sq += ri.min(3.0).powi(2);
            }
        }
    }
    Refined {
        cam,
        rms_px: if matched > 0 { (sq / matched as f64).sqrt() } else { f64::NAN },
        match_ratio: matched as f64 / vis.max(1) as f64,
        n_visible: vis,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distance_transform_and_prism_occlusion() {
        let (w, h) = (20, 10);
        let mut m = vec![false; w * h];
        draw_line(&mut m, w, h, (2, 5), (17, 5));
        let d = edt(&m, w, h);
        assert_eq!(d[5 * w + 10], 0.0);
        assert!((d[0 * w + 10] - 5.0).abs() < 1e-6);
        assert!((d[5 * w + 19] - 2.0).abs() < 1e-6);
        let poly = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
        let c = V3::new(-5.0, 1.0, 1.0);
        assert!(segment_prism_hit(&c, &V3::new(5.0, 1.0, 1.0), &poly, 0.0, 3.0));
        assert!(!segment_prism_hit(&c, &V3::new(5.0, 1.0, 7.0), &poly, 0.0, 3.0));
        assert!(!segment_prism_hit(&c, &V3::new(5.0, 4.0, 1.0), &poly, 0.0, 3.0));
        let (a, r, b) = umeyama_2d(&[[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]], &[[1.0, 1.0], [1.0, 3.0], [-3.0, 1.0]]);
        assert!((a - 2.0).abs() < 1e-9 && (r[(1, 0)] - 1.0).abs() < 1e-9 && (b - V2::new(1.0, 1.0)).norm() < 1e-9);
    }
}
