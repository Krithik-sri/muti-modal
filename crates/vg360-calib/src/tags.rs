//! AprilTags (notebook section 17): the metric scale and the links between cameras. Each tag (tag36h11)
//! has a known edge length; tag poses are solved together with the cameras.
//!   flat    — lying on the deck (defines z = 0); pose (x, y, yaw)
//!   upright — on a handrail / bulkhead, normal horizontal; pose (x, y, z, yaw)
//! The lowest-id flat tag seen by a camera is the reference: its centre is the plan origin and its
//! right-hand edge the plan x axis.
use crate::geom::{k_matrix, rot_from_rotvec, rotvec_from_rot, Cam, Rng, M3, V2, V3};
use crate::lm;
use crate::vp::{HDir, VpCamera};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mount {
    Flat,
    Upright,
}

#[derive(Clone, Copy, Debug)]
pub struct TagMeta {
    pub size: f64,
    pub mount: Mount,
}

#[derive(Clone, Copy, Debug)]
pub struct TagPose {
    pub c: V3,
    pub yaw: f64,
}

/// Black-square corners in the tag frame: TL TR BR BL.
pub fn tag_frame_corners(size: f64) -> [V3; 4] {
    let h = size / 2.0;
    [V3::new(-h, h, 0.0), V3::new(h, h, 0.0), V3::new(h, -h, 0.0), V3::new(-h, -h, 0.0)]
}

/// Columns u (right), v (up on the printed tag), n (outward normal) in world coordinates.
pub fn tag_world_axes(mount: Mount, yaw: f64) -> M3 {
    let (u, v, n) = match mount {
        Mount::Flat => (V3::new(yaw.cos(), yaw.sin(), 0.0), V3::new(-yaw.sin(), yaw.cos(), 0.0), V3::z()),
        Mount::Upright => {
            let n = V3::new(yaw.cos(), yaw.sin(), 0.0);
            let v = V3::z();
            (v.cross(&n), v, n)
        }
    };
    M3::from_columns(&[u, v, n])
}

pub fn tag_corners_world(m: &TagMeta, p: &TagPose) -> [V3; 4] {
    let r = tag_world_axes(m.mount, p.yaw);
    tag_frame_corners(m.size).map(|q| p.c + r * q)
}

/// Detections whose shortest side is below this are dropped.
pub const MIN_TAG_SIDE_PX: f64 = 6.0;

/// Detect known tags (tag36h11) in a gray image: id → corners TL TR BR BL (tag frame, as OpenCV ArUco
/// reports them). Like the notebook, the image is upsampled 2× first (distant 25–30 px tags decode more
/// reliably) and corners are scaled back. One binarisation misses some small, foreshortened deck tags,
/// so several passes run (2× bilinear / bicubic, binarisation split 0.33 / 0.5, then native resolution);
/// per id the first pass that decodes it (hamming ≤ 1) gives its corners.
pub fn detect_tags(gray: &[u8], w: usize, h: usize, known: &BTreeMap<u32, TagMeta>) -> BTreeMap<u32, [V2; 4]> {
    use image::imageops::FilterType::{CatmullRom, Triangle};
    use kornia_apriltag::{family::TagFamilyKind, AprilTagDecoder, DecodeTagsConfig};
    use kornia_image::{Image, ImageSize};
    let img = image::GrayImage::from_raw(w as u32, h as u32, gray.to_vec()).expect("w*h bytes");
    let mut out: BTreeMap<u32, [V2; 4]> = BTreeMap::new();
    for (scale, filter, split) in
        [(2usize, Triangle, 0.33), (2, CatmullRom, 0.5), (2, CatmullRom, 0.33), (1, Triangle, 0.33), (1, Triangle, 0.5)]
    {
        let size = ImageSize { width: scale * w, height: scale * h };
        let data = if scale == 1 {
            gray.to_vec()
        } else {
            image::imageops::resize(&img, size.width as u32, size.height as u32, filter).into_raw()
        };
        let Ok(mut cfg) = DecodeTagsConfig::new(vec![TagFamilyKind::Tag36H11]) else { continue };
        cfg.downscale_factor = 1;
        cfg.threshold_split = split;
        let (Ok(im), Ok(mut dec)) = (Image::<u8, 1>::new(size, data), AprilTagDecoder::new(cfg, size)) else { continue };
        let Ok(dets) = dec.decode(&im) else { continue };
        for d in dets {
            let id = d.id as u32;
            if !known.contains_key(&id) || d.hamming > 1 || out.contains_key(&id) {
                continue;
            }
            // The decoded homography (tag frame, code rotation applied) gives the corners in the tag's own
            // order; kornia's `quad.corners` are ordered in the image instead. OpenCV ArUco
            // (DICT_APRILTAG_36h11) TL, TR, BR, BL = tag coordinates (1,1), (-1,1), (-1,-1), (1,-1).
            // kornia puts pixel centres at +0.5 (measured on the synthetic deck), OpenCV at integers.
            let s = scale as f64;
            let p = |x: f32, y: f32| {
                let q = d.quad.homography_project(x, y);
                V2::new(q.x as f64 / s - 0.5, q.y as f64 / s - 0.5)
            };
            let c = [p(1.0, 1.0), p(-1.0, 1.0), p(-1.0, -1.0), p(1.0, -1.0)];
            // below ~6 px a tag's corners are not usable; up to ~20 px they are good to 1-3 px only (the
            // notebook's sizing rule asks for >= 30 px): the adjustment down-weights those (`corner_weight`)
            if (0..4).map(|i| (c[i] - c[(i + 1) % 4]).norm()).fold(f64::INFINITY, f64::min) < MIN_TAG_SIDE_PX {
                continue;
            }
            out.insert(id, c);
        }
    }
    out
}

/// Homography from 4+ plane points (x, y) to image points (DLT, Hartley-normalised).
fn homography(src: &[[f64; 2]], dst: &[[f64; 2]]) -> Option<M3> {
    let h = vg360_vision::robust::homography_dlt(src, dst)?;
    Some(M3::from_fn(|i, j| h[i][j]))
}

/// IPPE (Collins & Bartoli 2014): the two poses of a planar square from its image. Returns
/// (R tag→camera, t) pairs; the tag frame is `tag_frame_corners` (z = 0 plane).
pub fn ippe_square(corners: &[V2; 4], size: f64, k: &M3) -> Vec<(M3, V3)> {
    let ki = k.try_inverse().unwrap();
    let obj = tag_frame_corners(size);
    let norm: Vec<[f64; 2]> = corners
        .iter()
        .map(|c| {
            let q = ki * V3::new(c[0], c[1], 1.0);
            [q[0] / q[2], q[1] / q[2]]
        })
        .collect();
    let src: Vec<[f64; 2]> = obj.iter().map(|p| [p[0], p[1]]).collect();
    let Some(hm) = homography(&src, &norm) else { return vec![] };
    let hm = hm / hm[(2, 2)];
    let v = [hm[(0, 2)], hm[(1, 2)]];
    let j = nalgebra::Matrix2::new(
        hm[(0, 0)] - hm[(2, 0)] * v[0],
        hm[(0, 1)] - hm[(2, 1)] * v[0],
        hm[(1, 0)] - hm[(2, 0)] * v[1],
        hm[(1, 1)] - hm[(2, 1)] * v[1],
    );
    // Rv rotates [0, 0, 1] onto [v, 1]
    let t = (v[0] * v[0] + v[1] * v[1] + 1.0).sqrt();
    let s = v[0].hypot(v[1]);
    let rv = if s < 1e-12 {
        M3::identity()
    } else {
        let costh = 1.0 / t;
        let sinth = (1.0 - 1.0 / (t * t)).max(0.0).sqrt();
        let kc = M3::new(0.0, 0.0, v[0], 0.0, 0.0, v[1], -v[0], -v[1], 0.0) / s;
        M3::identity() + sinth * kc + (1.0 - costh) * kc * kc
    };
    let b = nalgebra::Matrix2::new(
        rv[(0, 0)] - v[0] * rv[(2, 0)],
        rv[(0, 1)] - v[0] * rv[(2, 1)],
        rv[(1, 0)] - v[1] * rv[(2, 0)],
        rv[(1, 1)] - v[1] * rv[(2, 1)],
    );
    let Some(bi) = b.try_inverse() else { return vec![] };
    let a = bi * j;
    let aat = a * a.transpose();
    let gamma =
        (0.5 * (aat[(0, 0)] + aat[(1, 1)] + ((aat[(0, 0)] - aat[(1, 1)]).powi(2) + 4.0 * aat[(0, 1)].powi(2)).sqrt())).sqrt();
    let r22 = a / gamma;
    let hh = nalgebra::Matrix2::identity() - r22.transpose() * r22;
    let mut bv = [hh[(0, 0)].max(0.0).sqrt(), hh[(1, 1)].max(0.0).sqrt()];
    if hh[(0, 1)] < 0.0 {
        bv[1] = -bv[1];
    }
    let d = V3::new(r22[(0, 0)], r22[(1, 0)], bv[0]).cross(&V3::new(r22[(0, 1)], r22[(1, 1)], bv[1]));
    let (c, aa) = ([d[0], d[1]], d[2]);
    let r1 = rv * M3::new(r22[(0, 0)], r22[(0, 1)], c[0], r22[(1, 0)], r22[(1, 1)], c[1], bv[0], bv[1], aa);
    let r2 = rv * M3::new(r22[(0, 0)], r22[(0, 1)], -c[0], r22[(1, 0)], r22[(1, 1)], -c[1], -bv[0], -bv[1], aa);
    [r1, r2]
        .into_iter()
        .filter_map(|r| {
            // translation: least squares of [1 0 −u; 0 1 −v](R P + t) = 0
            let mut ata = M3::zeros();
            let mut atb = V3::zeros();
            for (p, q) in obj.iter().zip(&norm) {
                let x = r * p;
                for (row, coord) in [(V3::new(1.0, 0.0, -q[0]), 0), (V3::new(0.0, 1.0, -q[1]), 1)] {
                    let _ = coord;
                    ata += row * row.transpose();
                    atb -= row * row.dot(&x);
                }
            }
            let tt = ata.try_inverse()? * atb;
            (tt[2] > 0.0).then_some((r, tt))
        })
        .collect()
}

/// Of the two IPPE poses, the one whose world-up tag axis agrees with the camera's up (vanishing points).
fn pnp_tag(corners: &[V2; 4], size: f64, k: &M3, up_c: Option<&V3>, mount: Mount) -> Option<(M3, V3)> {
    let sols = ippe_square(corners, size, k);
    let score = |r: &M3, t: &V3| match up_c {
        Some(u) => r.column(if mount == Mount::Flat { 2 } else { 1 }).dot(u),
        None => {
            let e: f64 = tag_frame_corners(size)
                .iter()
                .zip(corners)
                .map(|(p, c)| {
                    let q = k * (r * p + t);
                    (q[0] / q[2] - c[0]).powi(2) + (q[1] / q[2] - c[1]).powi(2)
                })
                .sum();
            -e
        }
    };
    sols.into_iter().max_by(|a, b| score(&a.0, &a.1).total_cmp(&score(&b.0, &b.1)))
}

fn constrain_tag(mount: Mount, rwt: &M3, c: &V3) -> TagPose {
    match mount {
        Mount::Flat => TagPose { c: V3::new(c[0], c[1], 0.0), yaw: rwt[(1, 0)].atan2(rwt[(0, 0)]) },
        Mount::Upright => TagPose { c: *c, yaw: rwt[(1, 2)].atan2(rwt[(0, 2)]) },
    }
}

/// Per-camera inputs of the tag calibration (from the vanishing points).
#[derive(Clone, Debug)]
pub struct CamInfo {
    pub size: (u32, u32),
    pub f_vp: f64,
    pub up_c: Option<V3>,
    pub hdirs: Vec<HDir>,
}

impl CamInfo {
    /// Horizontal directions only, tested like the notebook on the *raw* VP direction K⁻¹ vp: the
    /// `dir` of a `VpCamera` hdir is already orthogonalised against up, so testing it would keep every
    /// oblique (e.g. sloping stair or crane) VP.
    pub fn from_vp(v: &VpCamera, size: (u32, u32)) -> CamInfo {
        let hd = v.hdirs.iter().filter(|h| h.raw_dir(&v.k).dot(&v.up).abs() < 0.5).cloned().collect();
        CamInfo { size, f_vp: v.f, up_c: Some(v.up), hdirs: hd }
    }
    fn k(&self, f: f64) -> M3 {
        k_matrix(f, self.size.0 as f64, self.size.1 as f64)
    }
}

pub type Obs = BTreeMap<String, BTreeMap<u32, [V2; 4]>>;

/// Weight of a detection's corner residuals in the adjustment: shortest side / 20 px, in [0.25, 1]
/// (small, foreshortened tags have corners good to 1-3 px rather than 0.1 px).
pub fn corner_weight(q: &[V2; 4]) -> f64 {
    let side = (0..4).map(|i| (q[i] - q[(i + 1) % 4]).norm()).fold(f64::INFINITY, f64::min);
    (side / 20.0).clamp(0.25, 1.0)
}

fn quad_area(q: &[V2; 4]) -> f64 {
    let mut a = 0.0;
    for i in 0..4 {
        let (p, n) = (q[i], q[(i + 1) % 4]);
        a += p[0] * n[1] - n[0] * p[1];
    }
    a.abs() / 2.0
}

/// How many cameras the camera/tag graph links to tag `from`, ignoring the tags in `without`.
pub fn linked_cameras(obs: &Obs, from: u32, without: &[u32]) -> usize {
    let mut tags = std::collections::BTreeSet::from([from]);
    let mut cams = std::collections::BTreeSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (cid, o) in obs {
            if !cams.contains(cid) && o.keys().any(|t| tags.contains(t)) {
                cams.insert(cid.clone());
                for t in o.keys().filter(|t| !without.contains(t)) {
                    tags.insert(*t);
                }
                changed = true;
            }
        }
    }
    cams.len()
}

/// Chain single-tag PnP through the camera/tag graph from the reference tag.
pub fn init_from_tags(
    obs: &Obs,
    meta: &BTreeMap<u32, TagMeta>,
    info: &BTreeMap<String, CamInfo>,
) -> Result<(BTreeMap<String, Cam>, BTreeMap<u32, TagPose>, u32), String> {
    let flat_seen: Vec<u32> = {
        let mut v: Vec<u32> = obs.values().flat_map(|o| o.keys().copied()).filter(|t| meta[t].mount == Mount::Flat).collect();
        v.sort();
        v.dedup();
        v
    };
    // reference: the flat tag that links the most cameras (lowest id on a tie, as in the notebook)
    let first = *flat_seen.first().ok_or("no flat tag seen by any camera: lay at least one tag on the deck")?;
    let r#ref = flat_seen.iter().copied().max_by_key(|t| (linked_cameras(obs, *t, &[]), std::cmp::Reverse(*t))).unwrap_or(first);
    let mut tags = BTreeMap::from([(r#ref, TagPose { c: V3::zeros(), yaw: 0.0 })]);
    let mut cams: BTreeMap<String, Cam> = BTreeMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (cid, o) in obs {
            if cams.contains_key(cid) {
                continue;
            }
            let Some(t) = o.keys().filter(|t| tags.contains_key(t)).max_by(|a, b| quad_area(&o[a]).total_cmp(&quad_area(&o[b])))
            else {
                continue;
            };
            let ci = &info[cid];
            let Some((rct, tct)) = pnp_tag(&o[t], meta[t].size, &ci.k(ci.f_vp), ci.up_c.as_ref(), meta[t].mount) else {
                continue;
            };
            let rwt = tag_world_axes(meta[t].mount, tags[t].yaw);
            let r = rct * rwt.transpose();
            let c = tags[t].c - r.transpose() * tct;
            cams.insert(cid.clone(), Cam { f: ci.f_vp, r, c, size: ci.size });
            changed = true;
        }
        for (cid, o) in obs {
            let Some(cam) = cams.get(cid).cloned() else { continue };
            for (t, cor) in o {
                if tags.contains_key(t) {
                    continue;
                }
                let up_c = cam.r.column(2).into_owned();
                let Some((rct, tct)) = pnp_tag(cor, meta[t].size, &cam.k(), Some(&up_c), meta[t].mount) else { continue };
                let rwt = cam.r.transpose() * rct;
                let c = cam.c + cam.r.transpose() * tct;
                tags.insert(*t, constrain_tag(meta[t].mount, &rwt, &c));
                changed = true;
            }
        }
    }
    Ok((cams, tags, r#ref))
}

#[derive(Clone, Debug)]
pub struct CamStats {
    pub rms_px: f64,
    pub n_tags: usize,
}

/// Joint bundle adjustment over camera poses + focal lengths and tag poses (minimises tag-corner
/// reprojection error, soft-L1). Priors as in the notebook: world-up from the vertical VP (σ 0.3°),
/// focal from the VPs (σ 25 % in log f), and every camera's horizontal VP directions lined up with one
/// common pair of deck axes ψ (mod 90°, σ 0.25° scaled by support). Tags in `holdout` are excluded.
pub fn bundle_adjust(
    obs: &Obs,
    meta: &BTreeMap<u32, TagMeta>,
    info: &BTreeMap<String, CamInfo>,
    cams0: &BTreeMap<String, Cam>,
    tags0: &BTreeMap<u32, TagPose>,
    r#ref: u32,
    holdout: &[u32],
) -> (BTreeMap<String, Cam>, BTreeMap<u32, TagPose>, BTreeMap<String, CamStats>, f64) {
    let (sig_up, sig_f, sig_axis) = (0.3, 0.25, 0.25);
    let cids: Vec<&String> = obs.keys().filter(|c| cams0.contains_key(*c)).collect();
    let tids: Vec<u32> = tags0.keys().copied().filter(|t| *t != r#ref && !holdout.contains(t)).collect();
    let mut off_c = BTreeMap::new();
    let mut k = 0;
    for c in &cids {
        off_c.insert((*c).clone(), k);
        k += 7;
    }
    let mut off_t = BTreeMap::new();
    for t in &tids {
        off_t.insert(*t, k);
        k += if meta[t].mount == Mount::Flat { 3 } else { 4 };
    }
    let k_psi = k;
    let n = k + 1;
    // deck yaw: support-weighted circular mean (period 90°) of the horizontal VP directions
    let (mut ss, mut cs, mut any) = (0.0, 0.0, false);
    for c in &cids {
        for hd in &info[*c].hdirs {
            let wv = cams0[*c].r.transpose() * hd.dir;
            let a = wv[1].atan2(wv[0]);
            ss += hd.support * (4.0 * a).sin();
            cs += hd.support * (4.0 * a).cos();
            any = true;
        }
    }
    let psi0 = if any { ss.atan2(cs) / 4.0 } else { 0.0 };
    let wrap45 = |d: f64| (d + 45.0).rem_euclid(90.0) - 45.0;
    let axis_dirs: BTreeMap<String, Vec<HDir>> = cids
        .iter()
        .map(|c| {
            let sel = info[*c]
                .hdirs
                .iter()
                .filter(|hd| {
                    let wv = cams0[*c].r.transpose() * hd.dir;
                    wrap45((wv[1].atan2(wv[0]) - psi0).to_degrees()).abs() < 6.0
                })
                .cloned()
                .collect();
            ((*c).clone(), sel)
        })
        .collect();
    let mut x0 = vec![0.0; n];
    for c in &cids {
        let o = off_c[*c];
        let cam = &cams0[*c];
        let rv = rotvec_from_rot(&cam.r);
        x0[o..o + 3].copy_from_slice(rv.as_slice());
        x0[o + 3..o + 6].copy_from_slice(cam.c.as_slice());
        x0[o + 6] = cam.f.ln();
    }
    for t in &tids {
        let o = off_t[t];
        let p = &tags0[t];
        if meta[t].mount == Mount::Flat {
            x0[o..o + 3].copy_from_slice(&[p.c[0], p.c[1], p.yaw]);
        } else {
            x0[o..o + 4].copy_from_slice(&[p.c[0], p.c[1], p.c[2], p.yaw]);
        }
    }
    x0[k_psi] = psi0;
    let pairs: Vec<(String, u32)> = cids
        .iter()
        .flat_map(|c| obs[*c].keys().filter(|t| tids.contains(t) || **t == r#ref).map(move |t| ((*c).clone(), *t)))
        .collect();
    let unpack = |x: &[f64]| -> (BTreeMap<String, Cam>, BTreeMap<u32, TagPose>) {
        let cams = cids
            .iter()
            .map(|c| {
                let o = off_c[*c];
                let cam = Cam {
                    r: rot_from_rotvec(&V3::new(x[o], x[o + 1], x[o + 2])),
                    c: V3::new(x[o + 3], x[o + 4], x[o + 5]),
                    f: x[o + 6].exp(),
                    size: info[*c].size,
                };
                ((*c).clone(), cam)
            })
            .collect();
        let mut tags = BTreeMap::from([(r#ref, tags0[&r#ref])]);
        for t in &tids {
            let o = off_t[t];
            let p = if meta[t].mount == Mount::Flat {
                TagPose { c: V3::new(x[o], x[o + 1], 0.0), yaw: x[o + 2] }
            } else {
                TagPose { c: V3::new(x[o], x[o + 1], x[o + 2]), yaw: x[o + 3] }
            };
            tags.insert(*t, p);
        }
        (cams, tags)
    };
    let n_robust = 8 * pairs.len();
    let resid = |x: &[f64]| -> Vec<f64> {
        let (cams, tags) = unpack(x);
        let mut r = Vec::with_capacity(n_robust + 8 * cids.len());
        for (c, t) in &pairs {
            let cam = &cams[c];
            let w = corner_weight(&obs[c][t]);
            for (p, q) in tag_corners_world(&meta[t], &tags[t]).iter().zip(&obs[c][t]) {
                let (uv, _) = cam.project(p);
                r.push(w * (uv[0] - q[0]));
                r.push(w * (uv[1] - q[1]));
            }
        }
        let psi = x[k_psi];
        for c in &cids {
            let cam = &cams[*c];
            let ci = &info[*c];
            if let Some(u) = &ci.up_c {
                for i in 0..3 {
                    r.push((cam.r[(i, 2)] - u[i]).to_degrees() / sig_up);
                }
            }
            r.push((cam.f / ci.f_vp).ln() / sig_f);
            for hd in &axis_dirs[*c] {
                let d = (cam.k().try_inverse().unwrap() * hd.vp).normalize();
                let wv = cam.r.transpose() * d;
                let a = (wv[1].atan2(wv[0]) - psi).to_degrees();
                r.push(wrap45(a) / sig_axis * (hd.support / 0.2).sqrt());
            }
        }
        r
    };
    let res = lm::minimize(&resid, &x0, n_robust, &lm::Opts { max_iter: 60, ..Default::default() });
    let (cams, tags) = unpack(&res.x);
    let mut per: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (i, (c, t)) in pairs.iter().enumerate() {
        let w = corner_weight(&obs[c][t]);
        for q in 0..4 {
            let (dx, dy) = (res.residuals[8 * i + 2 * q] / w, res.residuals[8 * i + 2 * q + 1] / w);
            per.entry(c.clone()).or_default().push(dx * dx + dy * dy);
        }
    }
    let stats = per
        .into_iter()
        .map(|(c, v)| {
            let n_tags = v.len() / 4;
            (c, CamStats { rms_px: (v.iter().sum::<f64>() / v.len() as f64).sqrt(), n_tags })
        })
        .collect();
    (cams, tags, stats, res.x[k_psi])
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Checkpoint {
    pub tag: u32,
    pub camera: String,
    pub edge_err_pct: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cross_camera_m: Option<f64>,
}

/// Held-out flat tags back-projected onto the deck by each camera: edge length vs the printed size checks
/// the scale; centres from different cameras must agree.
pub fn checkpoint_report(
    obs: &Obs,
    meta: &BTreeMap<u32, TagMeta>,
    cams: &BTreeMap<String, Cam>,
    holdout: &[u32],
) -> Vec<Checkpoint> {
    let mut rows = Vec::new();
    for &t in holdout {
        if meta[&t].mount != Mount::Flat {
            continue;
        }
        let mut centres: Vec<V3> = vec![];
        let start = rows.len();
        for (c, o) in obs {
            let (Some(cor), Some(cam)) = (o.get(&t), cams.get(c)) else { continue };
            let p: Option<Vec<V3>> = cor.iter().map(|q| cam.ground(q)).collect();
            let Some(p) = p else { continue };
            let edges: f64 = (0..4).map(|i| (p[i] - p[(i + 1) % 4]).norm()).sum::<f64>() / 4.0;
            centres.push(p.iter().sum::<V3>() / 4.0);
            rows.push(Checkpoint {
                tag: t,
                camera: c.clone(),
                edge_err_pct: 100.0 * (edges / meta[&t].size - 1.0),
                cross_camera_m: None,
            });
        }
        if centres.len() >= 2 {
            let mut spread = 0.0f64;
            for a in &centres {
                for b in &centres {
                    spread = spread.max((a.xy() - b.xy()).norm());
                }
            }
            for r in &mut rows[start..] {
                r.cross_camera_m = Some(spread);
            }
        }
    }
    rows
}

pub struct GateCfg {
    pub rms_px: f64,
    pub edge_pct: f64,
    pub cross_m: f64,
}

impl Default for GateCfg {
    fn default() -> Self {
        GateCfg { rms_px: 1.0, edge_pct: 2.0, cross_m: 0.10 }
    }
}

/// NEEDS_REVIEW reasons per camera: under-constrained, poor reprojection, a checkpoint disagrees.
pub fn tag_quality_gate(
    stats: &BTreeMap<String, CamStats>,
    cams: &BTreeMap<String, Cam>,
    rows: &[Checkpoint],
    g: &GateCfg,
) -> BTreeMap<String, Vec<String>> {
    cams.keys()
        .map(|c| {
            let s = stats.get(c).cloned().unwrap_or(CamStats { rms_px: f64::NAN, n_tags: 0 });
            let mut why = vec![];
            if s.n_tags < 2 {
                why.push(format!("only {} tag(s) in the fit", s.n_tags));
            }
            if !(s.rms_px <= g.rms_px) {
                why.push(format!("tag corner RMS {:.2} px", s.rms_px));
            }
            for r in rows.iter().filter(|r| &r.camera == c) {
                if r.edge_err_pct.abs() > g.edge_pct {
                    why.push(format!("checkpoint tag {} edge {:+.1} %", r.tag, r.edge_err_pct));
                }
                if r.cross_camera_m.unwrap_or(0.0) > g.cross_m {
                    why.push(format!("checkpoint tag {} cameras disagree by {:.0} cm", r.tag, r.cross_camera_m.unwrap() * 100.0));
                }
            }
            (c.clone(), why)
        })
        .collect()
}

/// Hold out ~25 % of the flat tags (not the reference), keeping ≥ 2 fitted tags per camera and never a tag
/// whose removal would unlink a camera from the reference.
pub fn choose_holdout(obs: &Obs, meta: &BTreeMap<u32, TagMeta>, frac: f64, seed: u64) -> Vec<u32> {
    let mut flat: Vec<u32> = obs.values().flat_map(|o| o.keys().copied()).filter(|t| meta[t].mount == Mount::Flat).collect();
    flat.sort();
    flat.dedup();
    let Some(&first) = flat.first() else { return vec![] };
    let r#ref = flat.iter().copied().max_by_key(|t| (linked_cameras(obs, *t, &[]), std::cmp::Reverse(*t))).unwrap_or(first);
    let linked = linked_cameras(obs, r#ref, &[]);
    let mut cand: Vec<u32> = flat.iter().copied().filter(|t| *t != r#ref).collect();
    Rng::new(seed).shuffle(&mut cand);
    let target = ((frac * flat.len() as f64).round() as usize).max(1);
    let mut hold = vec![];
    for t in cand {
        if hold.len() >= target {
            break;
        }
        let mut h2 = hold.clone();
        h2.push(t);
        if obs.values().filter(|o| o.contains_key(&t)).all(|o| o.keys().filter(|u| !hold.contains(*u) && **u != t).count() >= 2)
            && linked_cameras(obs, r#ref, &h2) == linked
        {
            hold.push(t);
        }
    }
    hold
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::r_from_ypr;

    #[test]
    fn oblique_vanishing_points_are_not_taken_as_deck_axes() {
        use crate::vp::{HDir, VpCamera};
        let (f, size) = (1000.0, (1280u32, 720u32));
        let k = k_matrix(f, 1280.0, 720.0);
        let up = V3::new(0.0, -1.0, 0.0); // level camera
        let hdir = |d: V3, support: f64| {
            let vp = k * d; // a finite VP of camera direction d
            let o = d - d.dot(&up) * up;
            HDir { dir: o.normalize(), vp, support }
        };
        // a deck axis, and a stair stringer sloping 60° up (raw |d·up| = 0.87)
        let deck = hdir(V3::new(0.3, 0.0, 1.0).normalize(), 0.3);
        let stair = hdir(V3::new(-0.5 * 60f64.to_radians().cos(), -60f64.to_radians().sin(), 0.5).normalize(), 0.2);
        assert!(stair.dir.dot(&up).abs() < 1e-12, "the orthogonalised direction is horizontal by construction");
        let v = VpCamera {
            k,
            f,
            f_spread: f64::NAN,
            up,
            hdirs: vec![deck, stair],
            vertical: true,
            roll_deg: 0.0,
            pitch_deg: 0.0,
            vps: vec![],
        };
        let ci = CamInfo::from_vp(&v, size);
        assert_eq!(ci.hdirs.len(), 1);
        assert!((ci.hdirs[0].support - 0.3).abs() < 1e-12);
    }

    #[test]
    fn reference_and_holdout_keep_cameras_linked() {
        let q = [V2::zeros(); 4];
        let obs: Obs = [("A", vec![2, 101, 103]), ("B", vec![3, 5, 100]), ("C", vec![3, 5, 100, 102, 105])]
            .into_iter()
            .map(|(c, t)| (c.to_string(), t.into_iter().map(|t| (t, q)).collect()))
            .collect();
        let meta: BTreeMap<u32, TagMeta> =
            [2, 3, 5, 100, 101, 102, 103, 105].into_iter().map(|t| (t, TagMeta { size: 0.5, mount: Mount::Flat })).collect();
        assert_eq!(linked_cameras(&obs, 2, &[]), 1);
        assert_eq!(linked_cameras(&obs, 3, &[]), 2);
        assert_eq!(linked_cameras(&obs, 3, &[5, 100]), 2, "3 is seen by both");
        assert_eq!(linked_cameras(&obs, 5, &[3, 100]), 2);
        assert_eq!(linked_cameras(&obs, 102, &[3, 5, 100]), 1);
        for seed in 0..20 {
            let h = choose_holdout(&obs, &meta, 0.5, seed);
            assert!(!h.contains(&3), "never the reference");
            let r = 3;
            assert_eq!(linked_cameras(&obs, r, &h), 2, "seed {seed}: holdout {h:?} unlinks a camera");
        }
    }

    #[test]
    fn ippe_recovers_a_tag_pose() {
        let k = k_matrix(1000.0, 1280.0, 720.0);
        let cam = Cam { f: 1000.0, r: r_from_ypr(0.3, 0.5, 0.02), c: V3::new(-5.0, -3.0, 8.0), size: (1280, 720) };
        let m = TagMeta { size: 0.7, mount: Mount::Flat };
        let p = TagPose { c: V3::new(2.0, 4.0, 0.0), yaw: 0.4 };
        let corners = tag_corners_world(&m, &p).map(|q| cam.project(&q).0);
        let (rct, tct) = pnp_tag(&corners, m.size, &k, Some(&cam.r.column(2).into_owned()), m.mount).unwrap();
        let rwt = tag_world_axes(m.mount, p.yaw);
        let r = rct * rwt.transpose();
        let c = p.c - r.transpose() * tct;
        assert!((r - cam.r).abs().max() < 1e-6, "{r} vs {}", cam.r);
        assert!((c - cam.c).norm() < 1e-5, "{c}");
    }
}
