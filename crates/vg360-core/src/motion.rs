//! Tile-delta motion (notebook 14d `motion_grid` / `grid_boxes`, 12 `win_moved`).

/// `mean(|gray - prev|)` per `tile x tile` cell `> thr`, row-major; gray in [0, 1], sizes multiples of `tile`.
pub fn motion_grid(prev: &[f32], cur: &[f32], w: usize, h: usize, tile: usize, thr: f64) -> Vec<bool> {
    let (nr, nc) = (h / tile, w / tile);
    let mut out = vec![false; nr * nc];
    for r in 0..nr {
        for c in 0..nc {
            let mut s = 0f64;
            for y in r * tile..(r + 1) * tile {
                for x in c * tile..(c + 1) * tile {
                    s += (cur[y * w + x] - prev[y * w + x]).abs() as f64;
                }
            }
            out[r * nc + c] = s / (tile * tile) as f64 > thr;
        }
    }
    out
}

/// Connected moved cells (4-neighbour) -> one pixel box each, in the order numpy's `nonzero` meets them.
pub fn grid_boxes(grid: &[bool], nr: usize, nc: usize, tile: usize) -> Vec<[f32; 4]> {
    let mut seen = vec![false; grid.len()];
    let mut out = Vec::new();
    for i0 in 0..grid.len() {
        if !grid[i0] || seen[i0] {
            continue;
        }
        seen[i0] = true;
        let mut st = vec![i0];
        let (mut r0, mut r1, mut c0, mut c1) = (i0 / nc, i0 / nc, i0 % nc, i0 % nc);
        while let Some(i) = st.pop() {
            let (r, c) = ((i / nc) as i64, (i % nc) as i64);
            for (dr, dc) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let (rr, cc) = (r + dr, c + dc);
                if rr >= 0 && rr < nr as i64 && cc >= 0 && cc < nc as i64 {
                    let j = rr as usize * nc + cc as usize;
                    if grid[j] && !seen[j] {
                        seen[j] = true;
                        st.push(j);
                        r0 = r0.min(rr as usize);
                        r1 = r1.max(rr as usize);
                        c0 = c0.min(cc as usize);
                        c1 = c1.max(cc as usize);
                    }
                }
            }
        }
        out.push([(c0 * tile) as f32, (r0 * tile) as f32, ((c1 + 1) * tile) as f32, ((r1 + 1) * tile) as f32]);
    }
    out
}

/// `win_moved`: window k moved if any `stride` cell inside it changed by more than `thr` (square frame).
pub fn win_moved(prev: &[f32], cur: &[f32], s: usize, tile: usize, stride: usize, thr: f64) -> Vec<bool> {
    let d = motion_grid(prev, cur, s, s, stride, thr);
    let n = s / stride;
    let st = crate::imageops::win_starts(s, tile, stride);
    let mut out = Vec::with_capacity(st.len() * st.len());
    for &y in &st {
        for &x in &st {
            let mut any = false;
            for r in y / stride..(y + tile) / stride {
                for c in x / stride..(x + tile) / stride {
                    any |= d[r * n + c];
                }
            }
            out.push(any);
        }
    }
    out
}
