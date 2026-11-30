//! Pillow-identical image operations: `Image.resize(..., BILINEAR)` (Resample.c: double-precision
//! coefficients, 22-bit fixed point, horizontal pass then vertical, uint8 between passes), and the
//! notebook's PPE crops (`crop_rgb`), overlapping fire/smoke windows (`tiles_of`) and camera tiles
//! (`canvas_tiles`). Bit-exact against PIL in `tests/golden`.

/// Packed 8-bit RGB, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn bilinear(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        1.0 - x
    } else {
        0.0
    }
}

/// (xmin, xmax(count), fixed-point coefficients) per output pixel.
fn coeffs(in_size: usize, out_size: usize) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
    let (in0, in1) = (0.0f64, in_size as f64);
    let scale = (in1 - in0) / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 1.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ksize];
    for xx in 0..out_size {
        let center = in0 + (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize; // C (int) truncates toward zero
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
        let mut k = vec![0f64; xmax];
        let mut ww = 0.0;
        for (x, kx) in k.iter_mut().enumerate() {
            let w = bilinear((x as f64 + xmin as f64 - center + 0.5) * ss);
            *kx = w;
            ww += w;
        }
        for (x, kx) in k.iter().enumerate() {
            let v = if ww != 0.0 { kx / ww } else { *kx };
            let f = v * (1u32 << PRECISION_BITS) as f64;
            kk[xx * ksize + x] = if v < 0.0 { (-0.5 + f) as i32 } else { (0.5 + f) as i32 };
        }
        bounds.push((xmin, xmax));
    }
    (ksize, bounds, kk)
}

#[inline]
fn clip8(v: i32) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

/// `Image.fromarray(img).resize((nw, nh), Image.BILINEAR)` for an RGB image.
pub fn resize_bilinear(src: &Rgb, nw: usize, nh: usize) -> Rgb {
    if src.w == nw && src.h == nh {
        return src.clone();
    }
    let mut cur = src.clone();
    if nw != src.w {
        let (ks, bounds, kk) = coeffs(src.w, nw);
        let mut out = vec![0u8; nw * src.h * 3];
        for y in 0..src.h {
            let row = &cur.data[y * src.w * 3..(y + 1) * src.w * 3];
            for (xx, &(xmin, n)) in bounds.iter().enumerate() {
                let k = &kk[xx * ks..xx * ks + n];
                for c in 0..3 {
                    let mut s: i32 = 1 << (PRECISION_BITS - 1);
                    for (x, &kx) in k.iter().enumerate() {
                        s += row[(x + xmin) * 3 + c] as i32 * kx;
                    }
                    out[(y * nw + xx) * 3 + c] = clip8(s);
                }
            }
        }
        cur = Rgb { w: nw, h: src.h, data: out };
    }
    if nh != src.h {
        let (ks, bounds, kk) = coeffs(src.h, nh);
        let w = cur.w;
        let mut out = vec![0u8; w * nh * 3];
        for (yy, &(ymin, n)) in bounds.iter().enumerate() {
            let k = &kk[yy * ks..yy * ks + n];
            for x in 0..w {
                for c in 0..3 {
                    let mut s: i32 = 1 << (PRECISION_BITS - 1);
                    for (y, &ky) in k.iter().enumerate() {
                        s += cur.data[((y + ymin) * w + x) * 3 + c] as i32 * ky;
                    }
                    out[(yy * w + x) * 3 + c] = clip8(s);
                }
            }
        }
        cur = Rgb { w, h: nh, data: out };
    }
    cur
}

/// `rgb[y1:y2, x1:x2]`
pub fn crop(src: &Rgb, x1: usize, y1: usize, x2: usize, y2: usize) -> Rgb {
    let (w, h) = (x2 - x1, y2 - y1);
    let mut data = Vec::with_capacity(w * h * 3);
    for y in y1..y2 {
        data.extend_from_slice(&src.data[(y * src.w + x1) * 3..(y * src.w + x2) * 3]);
    }
    Rgb { w, h, data }
}

/// The notebook's `crop_rgb(rgb, box, hw, pad=(2, 2, 2, 1))`: padded person crop resized to `hw` (h, w).
pub fn crop_rgb(src: &Rgb, b: &[i64; 4], hw: (usize, usize)) -> Rgb {
    let pad = [2i64, 2, 2, 1];
    let (ww, hh) = (src.w as i64, src.h as i64);
    let x1 = (b[0] - pad[0]).max(0).min(ww - 2);
    let y1 = (b[1] - pad[1]).max(0).min(hh - 2);
    let x2 = ww.min((b[2] + pad[2] + 1).max(x1 + 2));
    let y2 = hh.min((b[3] + pad[3] + 1).max(y1 + 2));
    resize_bilinear(&crop(src, x1 as usize, y1 as usize, x2 as usize, y2 as usize), hw.1, hw.0)
}

/// `range(0, extent - tile + 1, stride)`
pub fn win_starts(extent: usize, tile: usize, stride: usize) -> Vec<usize> {
    if extent < tile {
        return Vec::new();
    }
    (0..=extent - tile).step_by(stride).collect()
}

/// The notebook's `tiles_of`: one resize of the (square) frame by `out/tile`, then `out x out` windows
/// at every `stride` px, row-major. `idx` selects windows (None: all).
pub fn frame_windows(src: &Rgb, tile: usize, stride: usize, out: (usize, usize), idx: Option<&[usize]>) -> Vec<Rgb> {
    let s = src.h;
    let f = out.0 as f64 / tile as f64;
    let side = (s as f64 * f).round_ties_even() as usize;
    let big = resize_bilinear(src, side, side);
    let st = win_starts(s, tile, stride);
    let n = st.len();
    let all: Vec<usize> = (0..n * n).collect();
    idx.unwrap_or(&all)
        .iter()
        .map(|&k| {
            let y = (st[k / n] as f64 * f) as usize;
            let x = (st[k % n] as f64 * f) as usize;
            crop(&big, x, y, x + out.1, y + out.0)
        })
        .collect()
}

/// The notebook's `canvas_tiles`: a non-overlapping `tile` grid of a camera frame, each resized to `out`.
pub fn canvas_tiles(src: &Rgb, tile: usize, out: (usize, usize), idx: &[usize]) -> Vec<Rgb> {
    let nc = src.w / tile;
    let nr = src.h / tile;
    let big = resize_bilinear(src, nc * out.1, nr * out.0);
    idx.iter()
        .map(|&k| {
            let (r, c) = (k / nc, k % nc);
            crop(&big, c * out.1, r * out.0, (c + 1) * out.1, (r + 1) * out.0)
        })
        .collect()
}

/// NCHW f32 in [0, 1] (the notebook's `to_tensor`), appended to `dst`.
pub fn push_chw(img: &Rgb, dst: &mut Vec<f32>) {
    let n = img.w * img.h;
    for c in 0..3 {
        dst.extend((0..n).map(|i| img.data[i * 3 + c] as f32 / 255.0));
    }
}

/// BT.601 luma in [0, 1] — the gray picture the detector sees (the synthetic scenes are built so that
/// the colour frame's luma equals the gray frame). Same f32 operations, in the same order, as the
/// notebook's `_lum32(u8 / 255)` used for the golden end-to-end vectors.
pub fn luma(img: &Rgb) -> Vec<f32> {
    img.data
        .chunks_exact(3)
        .map(|p| 0.299f32 * (p[0] as f32 / 255.0) + 0.587f32 * (p[1] as f32 / 255.0) + 0.114f32 * (p[2] as f32 / 255.0))
        .collect()
}
