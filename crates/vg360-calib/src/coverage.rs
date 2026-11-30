//! Deck coverage (notebook section 7): per camera, which 10 cm deck cells a standing person can be seen
//! on — in the image, in front of the camera, near enough to be ≥ `min_person_px` tall, and not hidden
//! behind equipment (judged 1 m above the cell, i.e. by the upper body). Then covered and multiply
//! covered shares, overlaps between cameras, blind spots, and each camera's FOV outline.
use crate::ga::{segment_prism_hit, Model};
use crate::geom::{Cam, V3};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub struct Coverage {
    pub cell: f64,
    pub origin: [f64; 2],
    pub nx: usize,
    pub ny: usize,
    pub walkable: Vec<bool>,
    pub vis: BTreeMap<String, Vec<bool>>,
    pub max_range_m: BTreeMap<String, f64>,
}

pub fn point_in_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n.wrapping_sub(1);
    for i in 0..n {
        let (a, b) = (poly[i], poly[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
        j = i;
    }
    inside
}

pub fn coverage_raster(model: &Model, cams: &BTreeMap<String, Cam>, cell: f64, min_person_px: f64) -> Coverage {
    let (person_h, margin) = (1.7, 4.0);
    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in &model.outline {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    let nx = ((x1 - x0) / cell).ceil() as usize;
    let ny = ((y1 - y0) / cell).ceil() as usize;
    let centre = |i: usize| [x0 + cell / 2.0 + (i % nx) as f64 * cell, y0 + cell / 2.0 + (i / nx) as f64 * cell];
    let walkable: Vec<bool> = (0..nx * ny)
        .map(|i| {
            let p = centre(i);
            point_in_polygon(p, &model.outline)
                && !model.footprints.iter().any(|f| f.base_m <= 0.05 && point_in_polygon(p, &f.polygon))
        })
        .collect();
    let mut vis = BTreeMap::new();
    let mut ranges = BTreeMap::new();
    for (cid, cam) in cams {
        let rmax = cam.f * person_h / min_person_px;
        let (w, h) = (cam.size.0 as f64, cam.size.1 as f64);
        let v: Vec<bool> = (0..nx * ny)
            .map(|i| {
                if !walkable[i] {
                    return false;
                }
                let p = centre(i);
                let g = V3::new(p[0], p[1], 0.0);
                let (uv, z) = cam.project(&g);
                if !(z > 0.5
                    && uv[0] >= margin
                    && uv[0] < w - margin
                    && uv[1] >= margin
                    && uv[1] < h - margin
                    && (g - cam.c).norm() <= rmax)
                {
                    return false;
                }
                let q = V3::new(p[0], p[1], 1.0);
                !model.footprints.iter().any(|f| segment_prism_hit(&cam.c, &q, &f.polygon, f.base_m, f.height_m))
            })
            .collect();
        vis.insert(cid.clone(), v);
        ranges.insert(cid.clone(), rmax);
    }
    Coverage { cell, origin: [x0, y0], nx, ny, walkable, vis, max_range_m: ranges }
}

/// Connected regions (8-connected) of a cell mask: (cells, boundary rings in plan metres — outer, holes).
pub fn regions(mask: &[bool], nx: usize, ny: usize, origin: [f64; 2], cell: f64) -> Vec<(Vec<usize>, Vec<Vec<[f64; 2]>>)> {
    let mut seen = vec![false; mask.len()];
    let mut out = vec![];
    for s in 0..mask.len() {
        if !mask[s] || seen[s] {
            continue;
        }
        let mut comp = vec![s];
        seen[s] = true;
        let mut k = 0;
        while k < comp.len() {
            let (x, y) = ((comp[k] % nx) as isize, (comp[k] / nx) as isize);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (xx, yy) = (x + dx, y + dy);
                    if xx >= 0 && yy >= 0 && (xx as usize) < nx && (yy as usize) < ny {
                        let j = yy as usize * nx + xx as usize;
                        if mask[j] && !seen[j] {
                            seen[j] = true;
                            comp.push(j);
                        }
                    }
                }
            }
            k += 1;
        }
        let rings = boundary_rings(&comp, nx, ny, origin, cell);
        out.push((comp, rings));
    }
    out
}

/// Boundary loops of a set of cells along cell edges (traced on the corner lattice, collinear points
/// dropped): the outer ring first (it holds the lowest corner), then the holes.
fn boundary_rings(cells: &[usize], nx: usize, ny: usize, origin: [f64; 2], cell: f64) -> Vec<Vec<[f64; 2]>> {
    use std::collections::{HashMap, HashSet};
    let set: HashSet<usize> = cells.iter().copied().collect();
    let inside = |x: isize, y: isize| {
        x >= 0 && y >= 0 && (x as usize) < nx && (y as usize) < ny && set.contains(&(y as usize * nx + x as usize))
    };
    // directed boundary edges with the region on one consistent side
    let mut next: HashMap<(isize, isize), Vec<(isize, isize)>> = HashMap::new();
    let mut n_edges = 0;
    for &c in cells {
        let (x, y) = ((c % nx) as isize, (c / nx) as isize);
        let mut add = |a: (isize, isize), b: (isize, isize)| {
            next.entry(a).or_default().push(b);
            n_edges += 1;
        };
        if !inside(x, y - 1) {
            add((x, y), (x + 1, y));
        }
        if !inside(x + 1, y) {
            add((x + 1, y), (x + 1, y + 1));
        }
        if !inside(x, y + 1) {
            add((x + 1, y + 1), (x, y + 1));
        }
        if !inside(x - 1, y) {
            add((x, y + 1), (x, y));
        }
    }
    let mut rings: Vec<Vec<(isize, isize)>> = vec![];
    while n_edges > 0 {
        let start = *next.iter().filter(|(_, v)| !v.is_empty()).map(|(k, _)| k).min_by_key(|(x, y)| (*y, *x)).unwrap();
        let mut ring = vec![start];
        let mut cur = start;
        let mut dir = (1isize, 0isize);
        loop {
            let outs = next.get_mut(&cur).unwrap();
            // at a pinch point take the sharpest turn towards the region so loops stay simple
            let k = (0..outs.len())
                .max_by_key(|&i| {
                    let d = (outs[i].0 - cur.0, outs[i].1 - cur.1);
                    dir.0 * d.1 - dir.1 * d.0
                })
                .unwrap();
            let nb = outs.swap_remove(k);
            n_edges -= 1;
            dir = (nb.0 - cur.0, nb.1 - cur.1);
            cur = nb;
            if cur == start {
                break;
            }
            ring.push(cur);
        }
        rings.push(ring);
    }
    rings
        .into_iter()
        .map(|ring| {
            let n = ring.len();
            (0..n)
                .filter(|&i| {
                    let (a, b, c) = (ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]);
                    (b.0 - a.0) * (c.1 - b.1) - (b.1 - a.1) * (c.0 - b.0) != 0
                })
                .map(|i| [origin[0] + ring[i].0 as f64 * cell, origin[1] + ring[i].1 as f64 * cell])
                .collect()
        })
        .collect()
}

/// GeoJSON (Multi)Polygon from polygons given as rings (outer first, then holes).
fn geojson(polys: &[Vec<Vec<[f64; 2]>>]) -> Value {
    let ring = |ring: &Vec<[f64; 2]>| {
        let mut v: Vec<Value> = ring.iter().map(|p| json!([round(p[0], 3), round(p[1], 3)])).collect();
        if let Some(f) = v.first().cloned() {
            v.push(f);
        }
        Value::Array(v)
    };
    let poly = |rs: &Vec<Vec<[f64; 2]>>| Value::Array(rs.iter().map(ring).collect());
    match polys.len() {
        0 => json!({"type": "MultiPolygon", "coordinates": []}),
        1 => json!({"type": "Polygon", "coordinates": poly(&polys[0])}),
        _ => json!({"type": "MultiPolygon", "coordinates": polys.iter().map(poly).collect::<Vec<_>>()}),
    }
}

pub fn round(v: f64, d: i32) -> f64 {
    let k = 10f64.powi(d);
    (v * k).round() / k
}

pub struct Summary {
    pub json: Value,
    pub per_camera: BTreeMap<String, Value>,
}

/// The notebook's `coverage_summary`: FOV polygons (regions ≥ 0.5 m²), overlaps (> 0.5 m²), blind spots
/// (walkable, no camera, ≥ 1 m²), covered and multiply covered shares.
pub fn coverage_summary(cov: &Coverage) -> Summary {
    let a = cov.cell * cov.cell;
    let n = cov.walkable.len();
    let count: Vec<usize> = (0..n).map(|i| cov.vis.values().filter(|v| v[i]).count()).collect();
    let ids: Vec<&String> = cov.vis.keys().collect();
    let mut overlaps = vec![];
    for i in 0..ids.len() {
        for j in i + 1..ids.len() {
            let ar = (0..n).filter(|&k| cov.vis[ids[i]][k] && cov.vis[ids[j]][k]).count() as f64 * a;
            if ar > 0.5 {
                overlaps.push(json!({"cameras": [ids[i], ids[j]], "area_m2": round(ar, 1)}));
            }
        }
    }
    let blind_mask: Vec<bool> = (0..n).map(|i| cov.walkable[i] && count[i] == 0).collect();
    let mut blind: Vec<Value> = regions(&blind_mask, cov.nx, cov.ny, cov.origin, cov.cell)
        .into_iter()
        .filter(|(c, _)| c.len() as f64 * a >= 1.0)
        .map(|(c, rings)| {
            // representative point: the region's cell nearest its centroid
            let cx = c.iter().map(|&i| (i % cov.nx) as f64).sum::<f64>() / c.len() as f64;
            let cy = c.iter().map(|&i| (i / cov.nx) as f64).sum::<f64>() / c.len() as f64;
            let best = *c.iter().min_by(|&&p, &&q| {
                let d = |i: usize| ((i % cov.nx) as f64 - cx).powi(2) + ((i / cov.nx) as f64 - cy).powi(2);
                d(p).total_cmp(&d(q))
            }).unwrap();
            let at = [cov.origin[0] + ((best % cov.nx) as f64 + 0.5) * cov.cell, cov.origin[1] + ((best / cov.nx) as f64 + 0.5) * cov.cell];
            json!({"area_m2": round(c.len() as f64 * a, 1), "at": [round(at[0], 2), round(at[1], 2)], "polygon": geojson(&[rings])})
        })
        .collect();
    blind.sort_by(|x, y| y["area_m2"].as_f64().unwrap().total_cmp(&x["area_m2"].as_f64().unwrap()));
    let walk = cov.walkable.iter().filter(|w| **w).count().max(1) as f64;
    let mut per_camera = BTreeMap::new();
    for (cid, v) in &cov.vis {
        let polys: Vec<Vec<Vec<[f64; 2]>>> = regions(v, cov.nx, cov.ny, cov.origin, cov.cell)
            .into_iter()
            .filter(|(c, _)| c.len() as f64 * a >= 0.5)
            .map(|(_, r)| r)
            .collect();
        per_camera.insert(cid.clone(), json!({
            "coverage_m2": round(v.iter().filter(|x| **x).count() as f64 * a, 1),
            "fov_polygon_plan_m": geojson(&polys),
            "max_detection_range_m": round(cov.max_range_m[cid], 1),
            "overlaps": overlaps.iter().filter(|o| o["cameras"].as_array().unwrap().iter().any(|c| c == cid.as_str())).map(|o| {
                let other = o["cameras"].as_array().unwrap().iter().find(|c| *c != cid.as_str()).cloned().unwrap_or(Value::Null);
                json!({"camera": other, "area_m2": o["area_m2"]})
            }).collect::<Vec<_>>(),
        }));
    }
    let json = json!({
        "walkable_m2": round(walk * a, 1),
        "covered_fraction": round((0..n).filter(|&i| cov.walkable[i] && count[i] > 0).count() as f64 / walk, 4),
        "multi_covered_fraction": round((0..n).filter(|&i| cov.walkable[i] && count[i] > 1).count() as f64 / walk, 4),
        "overlaps": overlaps,
        "blind_spots": blind,
    });
    Summary { json, per_camera }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rings_and_points() {
        // an L of 3 cells
        let (nx, ny) = (3, 3);
        let mut m = vec![false; 9];
        m[0] = true;
        m[1] = true;
        m[3] = true;
        let r = regions(&m, nx, ny, [0.0, 0.0], 1.0);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].1.len(), 1);
        assert_eq!(r[0].1[0].len(), 6, "{:?}", r[0].1);
        // a ring of 8 cells around a hole: outer ring + hole
        let mut m = vec![true; 9];
        m[4] = false;
        let r = regions(&m, 3, 3, [0.0, 0.0], 1.0);
        assert_eq!(r[0].1.len(), 2, "{:?}", r[0].1);
        let sq = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
        assert!(point_in_polygon([1.0, 1.0], &sq) && !point_in_polygon([3.0, 1.0], &sq));
    }
}
