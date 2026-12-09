//! Phone possession per person, for the iogp-runtime scored-choice bridge (rule `PHONE_RA`).
//!
//! YOLOMIT wholebody28 finds hands (class 23) in the colour frame; each hand is cropped 2.5x around its centre
//! and PPC (PINTO0309/PPC, 48x48) scores `[no_possession, possession]`; a hand belongs to the person track whose
//! box holds its centre (nearest box centre first), and a person's answer is the highest possession score of
//! their hands. A person with no visible hand gets no answer: the bridge treats that as an abstention (the last
//! confident decision holds for `hold_seconds`, then `on_abstain` applies).
//!
//! Every step is a port of PPC's `demo_ppc.py`, which is how PPC's training crops were made: OpenCV's
//! `INTER_LINEAR` geometry (half-pixel centres, no antialiasing — not the Pillow resize of [`crate::imageops`]),
//! Python's round-half-even box rounding, strict `>` score and `<` IoU tests. `tools/phone_reference.py` runs
//! that reference; `crates/vg360-engine/tests/phone.rs` checks this port against it.
use crate::imageops::Rgb;
use iogp_runtime::scored::Scores;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// `bundle.json` → `phone` (optional: bundles without it run as before).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PhoneCfg {
    /// YOLOMIT wholebody28 (`.onnx`, or OpenVINO IR `.xml`), relative to the bundle
    pub hand_model: String,
    /// detector input (height, width)
    #[serde(default = "d_hand_hw")]
    pub hand_hw: (usize, usize),
    #[serde(default = "d_classes")]
    pub classes: usize,
    #[serde(default = "d_hand_class")]
    pub hand_class: usize,
    #[serde(default = "d_hand_score")]
    pub hand_score: f32,
    #[serde(default = "d_hand_iou")]
    pub hand_nms_iou: f32,
    /// PPC (`.onnx` or `.xml`), relative to the bundle
    pub ppc_model: String,
    #[serde(default = "d_ppc_hw")]
    pub ppc_hw: (usize, usize),
    #[serde(default = "d_expansion")]
    pub crop_expansion: f64,
    /// run the hand detector every `every` camera frames while persons are tracked (cost: one 640x480 pass)
    #[serde(default = "d_every")]
    pub every: u64,
    /// scored-choice config (schema vg360-scored/v1), relative to the bundle
    pub scored: String,
    /// per-rule thresholds (schema vg360-scored-thresholds/v1), relative to the bundle
    #[serde(default)]
    pub thresholds: Option<String>,
    /// the question in `scored` and its two choices
    #[serde(default = "d_question")]
    pub question: String,
    #[serde(default = "d_present")]
    pub present: String,
    #[serde(default = "d_absent")]
    pub absent: String,
    /// model id recorded with every answer (evidence), e.g. "ppc_s_48x48"
    #[serde(default)]
    pub model_id: Option<String>,
}
fn d_hand_hw() -> (usize, usize) {
    (480, 640)
}
fn d_classes() -> usize {
    28
}
fn d_hand_class() -> usize {
    23
}
fn d_hand_score() -> f32 {
    0.35
}
fn d_hand_iou() -> f32 {
    0.45
}
fn d_ppc_hw() -> (usize, usize) {
    (48, 48)
}
fn d_expansion() -> f64 {
    2.5
}
fn d_every() -> u64 {
    5
}
fn d_question() -> String {
    "phone".into()
}
fn d_present() -> String {
    "phone_in_hand".into()
}
fn d_absent() -> String {
    "no_phone".into()
}

impl PhoneCfg {
    pub fn validate(&self) -> Result<(), String> {
        let bad = |m: &str| Err(format!("bundle.json phone: {m}"));
        if self.hand_class >= self.classes {
            return bad("hand_class must be < classes");
        }
        if self.crop_expansion.is_nan() || self.crop_expansion <= 0.0 {
            return bad("crop_expansion must be > 0");
        }
        if self.every == 0 {
            return bad("every must be >= 1");
        }
        if self.hand_hw.0 == 0 || self.hand_hw.1 == 0 || self.ppc_hw.0 == 0 || self.ppc_hw.1 == 0 {
            return bad("empty model input");
        }
        if self.present == self.absent {
            return bad("present and absent must differ");
        }
        Ok(())
    }
}

/// A detected hand, frame pixels `[x1, y1, x2, y2)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hand {
    pub b: [i64; 4],
    pub score: f32,
}

/// OpenCV `cv2.resize(..., INTER_LINEAR)` geometry on an RGB `u8` image, to `dw x dh`, as `f32` 0..255
/// (row-major RGB). Float weights: within 1/255 of OpenCV's fixed-point result.
pub fn resize_linear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let tab = |s: usize, d: usize| -> Vec<(usize, usize, f32)> {
        let scale = s as f64 / d as f64;
        (0..d)
            .map(|x| {
                let f = (x as f64 + 0.5) * scale - 0.5;
                let mut i = f.floor() as i64;
                let mut w = (f - i as f64) as f32;
                if i < 0 {
                    i = 0;
                    w = 0.0;
                }
                if i >= s as i64 - 1 {
                    i = s as i64 - 1;
                    w = 0.0;
                }
                let i = i as usize;
                (i, (i + 1).min(s - 1), w)
            })
            .collect()
    };
    let (tx, ty) = (tab(sw, dw), tab(sh, dh));
    let mut out = vec![0f32; dw * dh * 3];
    for (y, &(y0, y1, wy)) in ty.iter().enumerate() {
        for (x, &(x0, x1, wx)) in tx.iter().enumerate() {
            for c in 0..3 {
                let p = |yy: usize, xx: usize| src[(yy * sw + xx) * 3 + c] as f32;
                let top = p(y0, x0) * (1.0 - wx) + p(y0, x1) * wx;
                let bot = p(y1, x0) * (1.0 - wx) + p(y1, x1) * wx;
                out[(y * dw + x) * 3 + c] = top * (1.0 - wy) + bot * wy;
            }
        }
    }
    out
}

/// Append `img` (row-major RGB, 0..255, `w x h`) as CHW `/255` (the models' input).
fn push_chw_f(img: &[f32], w: usize, h: usize, dst: &mut Vec<f32>) {
    for c in 0..3 {
        dst.extend((0..w * h).map(|i| img[i * 3 + c] / 255.0));
    }
}

/// Hand-detector input: the whole frame resized to `hw` (height, width), CHW `/255`, RGB.
pub fn frame_input(rgb: &Rgb, hw: (usize, usize)) -> Vec<f32> {
    let r = resize_linear(&rgb.data, rgb.w, rgb.h, hw.1, hw.0);
    let mut x = Vec::with_capacity(3 * hw.0 * hw.1);
    push_chw_f(&r, hw.1, hw.0, &mut x);
    x
}

fn iou(a: &[i64; 4], b: &[i64; 4]) -> f64 {
    let (ix1, iy1, ix2, iy2) = (a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3]));
    if ix2 <= ix1 || iy2 <= iy1 {
        return 0.0;
    }
    let inter = ((ix2 - ix1) * (iy2 - iy1)) as f64;
    inter / (((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])) as f64 - inter)
}

/// Decode YOLOMIT's `[1, 4 + classes, anchors]` output for frames `w x h`: anchors whose best class is the
/// hand class with a best score above `hand_score`, boxes scaled from the `hand_hw` input, then greedy NMS
/// (score order, stable; drop IoU >= `hand_nms_iou`).
pub fn decode_hands(out: &[f32], cfg: &PhoneCfg, w: usize, h: usize) -> Vec<Hand> {
    let ch = 4 + cfg.classes;
    if out.is_empty() || !out.len().is_multiple_of(ch) {
        return vec![];
    }
    let n = out.len() / ch;
    let at = |c: usize, a: usize| out[c * n + a];
    let (sx, sy) = (w as f64 / cfg.hand_hw.1 as f64, h as f64 / cfg.hand_hw.0 as f64);
    let mut hands = vec![];
    for a in 0..n {
        // np.argmax: the first maximum
        let (mut best, mut cls) = (f32::NEG_INFINITY, 0);
        for k in 0..cfg.classes {
            let v = at(4 + k, a);
            if v > best {
                best = v;
                cls = k;
            }
        }
        if best <= cfg.hand_score || cls != cfg.hand_class {
            continue;
        }
        let (cx, cy, bw, bh) = (at(0, a) as f64, at(1, a) as f64, at(2, a) as f64, at(3, a) as f64);
        let r = |v: f64| v.round_ties_even() as i64; // Python's round()
        let (wi, hi) = (w as i64, h as i64);
        let x1 = r((cx - bw / 2.0) * sx).clamp(0, wi - 1);
        let y1 = r((cy - bh / 2.0) * sy).clamp(0, hi - 1);
        let x2 = r((cx + bw / 2.0) * sx).clamp(0, wi);
        let y2 = r((cy + bh / 2.0) * sy).clamp(0, hi);
        if x2 > x1 && y2 > y1 {
            hands.push(Hand { b: [x1, y1, x2, y2], score: best });
        }
    }
    hands.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep: Vec<Hand> = vec![];
    for hd in hands {
        if keep.iter().all(|k| iou(&k.b, &hd.b) < cfg.hand_nms_iou as f64) {
            keep.push(hd);
        }
    }
    keep
}

/// The PPC crop: `b` expanded `e` times around its centre, clipped to the frame (None if empty).
pub fn expand(b: &[i64; 4], e: f64, w: usize, h: usize) -> Option<[i64; 4]> {
    let (bw, bh) = ((b[2] - b[0]) as f64, (b[3] - b[1]) as f64);
    if bw <= 0.0 || bh <= 0.0 {
        return None;
    }
    let (cx, cy) = ((b[0] + b[2]) as f64 / 2.0, (b[1] + b[3]) as f64 / 2.0);
    let (wi, hi) = (w as i64, h as i64);
    let x1 = ((cx - bw * e / 2.0).floor() as i64).clamp(0, wi);
    let y1 = ((cy - bh * e / 2.0).floor() as i64).clamp(0, hi);
    let x2 = ((cx + bw * e / 2.0).ceil() as i64).clamp(0, wi);
    let y2 = ((cy + bh * e / 2.0).ceil() as i64).clamp(0, hi);
    (x2 > x1 && y2 > y1).then_some([x1, y1, x2, y2])
}

/// PPC input for one crop box (from [`expand`]): resized to `hw`, CHW `/255`, RGB, appended to `dst`.
pub fn push_crop(rgb: &Rgb, c: &[i64; 4], hw: (usize, usize), dst: &mut Vec<f32>) {
    let (x1, y1, x2, y2) = (c[0] as usize, c[1] as usize, c[2] as usize, c[3] as usize);
    let (cw, chh) = (x2 - x1, y2 - y1);
    let mut sub = Vec::with_capacity(cw * chh * 3);
    for y in y1..y2 {
        sub.extend_from_slice(&rgb.data[(y * rgb.w + x1) * 3..(y * rgb.w + x2) * 3]);
    }
    let r = resize_linear(&sub, cw, chh, hw.1, hw.0);
    push_chw_f(&r, hw.1, hw.0, dst);
}

/// Index of the person whose box holds the hand's centre (integer centre, inclusive edges), nearest box
/// centre first, earlier person on ties.
pub fn owner(hand: &[i64; 4], persons: &[(String, [i64; 4])]) -> Option<usize> {
    let (cx, cy) = ((hand[0] + hand[2]).div_euclid(2), (hand[1] + hand[3]).div_euclid(2));
    let mut best: Option<(i64, usize)> = None;
    for (i, (_, b)) in persons.iter().enumerate() {
        if b[0] <= cx && cx <= b[2] && b[1] <= cy && cy <= b[3] {
            let (px, py) = ((b[0] + b[2]).div_euclid(2), (b[1] + b[3]).div_euclid(2));
            let d = (px - cx).pow(2) + (py - cy).pow(2);
            if best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, i));
            }
        }
    }
    best.map(|(_, i)| i)
}

/// One answer per person with at least one scored hand: the highest possession probability of their hands.
/// `probs[k]` is hand `k`'s possession probability (None: no crop).
pub fn answers(cfg: &PhoneCfg, persons: &[(String, [i64; 4])], hands: &[Hand], probs: &[Option<f32>]) -> Vec<Scores> {
    let mut best: BTreeMap<usize, f32> = BTreeMap::new();
    for (hd, p) in hands.iter().zip(probs) {
        let (Some(p), Some(i)) = (*p, owner(&hd.b, persons)) else { continue };
        if !p.is_finite() {
            continue;
        }
        let e = best.entry(i).or_insert(f32::NEG_INFINITY);
        *e = e.max(p);
    }
    best.into_iter()
        .map(|(i, p)| {
            let p = p.clamp(0.0, 1.0) as f64;
            Scores {
                track: persons[i].0.clone(),
                question: cfg.question.clone(),
                scores: [(cfg.present.clone(), p), (cfg.absent.clone(), 1.0 - p)].into(),
                model: cfg.model_id.clone(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> PhoneCfg {
        serde_json::from_value(serde_json::json!({"hand_model": "h.onnx", "ppc_model": "p.onnx", "scored": "scored.json"}))
            .unwrap()
    }

    #[test]
    fn defaults_match_ppc_demo() {
        let c = cfg();
        assert_eq!((c.hand_hw, c.classes, c.hand_class, c.ppc_hw, c.every), ((480, 640), 28, 23, (48, 48), 5));
        assert_eq!((c.hand_score, c.hand_nms_iou, c.crop_expansion), (0.35, 0.45, 2.5));
        assert_eq!((c.question.as_str(), c.present.as_str(), c.absent.as_str()), ("phone", "phone_in_hand", "no_phone"));
        c.validate().unwrap();
        assert!(PhoneCfg { every: 0, ..c.clone() }.validate().is_err());
        assert!(PhoneCfg { hand_class: 28, ..c }.validate().is_err());
    }

    /// cv2.resize(INTER_LINEAR) on a 5x4 RGB pattern (i * 37 mod 256), to 3x2 (down) and 7x6 (up): values from
    /// opencv-python-headless 4.x.
    #[test]
    fn resize_matches_opencv() {
        let (sw, sh) = (5, 4);
        let src: Vec<u8> = (0..sw * sh * 3).map(|i| ((i * 37) % 256) as u8).collect();
        let down = resize_linear(&src, sw, sh, 3, 2);
        let cv_down: [u8; 18] = [59, 96, 133, 116, 25, 62, 172, 124, 76, 145, 139, 133, 74, 111, 148, 88, 125, 119];
        for (a, b) in down.iter().zip(cv_down) {
            assert!((a - b as f32).abs() <= 1.0, "down {down:?}");
        }
        let up = resize_linear(&src, sw, sh, 7, 6);
        let cv_up_row0: [u8; 21] = [0, 37, 74, 63, 100, 137, 143, 106, 143, 222, 3, 40, 118, 82, 119, 124, 161, 89, 188, 225, 6];
        for (a, b) in up[..21].iter().zip(cv_up_row0) {
            assert!((a - b as f32).abs() <= 1.0, "up {:?}", &up[..21]);
        }
    }

    fn raw(anchors: &[([f32; 4], usize, f32)], classes: usize) -> Vec<f32> {
        let n = anchors.len();
        let mut v = vec![0f32; (4 + classes) * n];
        for (a, (b, c, s)) in anchors.iter().enumerate() {
            for k in 0..4 {
                v[k * n + a] = b[k];
            }
            v[(4 + c) * n + a] = *s;
        }
        v
    }

    #[test]
    fn decode_keeps_hands_rounds_half_even_and_nms() {
        let c = cfg();
        let out = raw(
            &[
                ([100.0, 100.0, 20.0, 20.0], 23, 0.90), // hand
                ([102.0, 101.0, 20.0, 20.0], 23, 0.80), // overlaps the first: suppressed
                ([300.0, 200.0, 10.0, 30.0], 23, 0.35), // at the threshold: dropped (strict >)
                ([400.0, 300.0, 30.0, 30.0], 0, 0.95),  // body
                ([500.0, 50.0, 12.0, 12.0], 23, 0.50),  // hand
                ([10.5, 10.5, 1.0, 1.0], 23, 0.60),     // 10.0..11.0 at scale 1: one pixel
            ],
            28,
        );
        let hs = decode_hands(&out, &c, 640, 480);
        assert_eq!(hs.iter().map(|h| h.b).collect::<Vec<_>>(), vec![[90, 90, 110, 110], [10, 10, 11, 11], [494, 44, 506, 56]]);
        // a 1280x960 frame scales boxes by 2: 1.5..2.0 -> 3..4; 1.25..1.75 -> 2.5..3.5, rounded half to even
        let out = raw(&[([1.75, 1.75, 0.5, 0.5], 23, 0.9)], 28);
        assert_eq!(decode_hands(&out, &c, 1280, 960)[0].b, [3, 3, 4, 4]);
        let out = raw(&[([1.5, 1.5, 0.5, 0.5], 23, 0.9)], 28);
        assert_eq!(decode_hands(&out, &c, 1280, 960)[0].b, [2, 2, 4, 4]);
        assert!(decode_hands(&[1.0; 31], &c, 640, 480).is_empty());
    }

    #[test]
    fn expand_and_owner() {
        // demo_ppc.crop_image_with_expansion: floor / ceil around the centre, clipped
        assert_eq!(expand(&[344, 154, 380, 180], 2.5, 548, 342), Some([317, 134, 407, 200]));
        assert_eq!(expand(&[0, 0, 4, 4], 2.5, 10, 10), Some([0, 0, 7, 7]));
        assert_eq!(expand(&[5, 5, 5, 9], 2.5, 10, 10), None);
        let persons = vec![("p0".to_string(), [0, 0, 100, 200]), ("p1".to_string(), [40, 0, 140, 200])];
        assert_eq!(owner(&[80, 90, 90, 100], &persons), Some(1)); // centre (85, 95): in both, nearer p1 (90, 100)
        assert_eq!(owner(&[60, 90, 70, 100], &persons), Some(0)); // centre (65, 95): in both, nearer p0 (50, 100)
        assert_eq!(owner(&[10, 10, 20, 20], &persons), Some(0));
        assert_eq!(owner(&[150, 10, 160, 20], &persons), None);
        assert_eq!(owner(&[70, 100, 70, 100], &persons), Some(0)); // centre (70, 100): 20 px from both, first wins
        assert_eq!(owner(&[140, 10, 140, 10], &persons), Some(1)); // on p1.s right edge: inclusive
    }

    #[test]
    fn answers_take_each_persons_best_hand() {
        let c = PhoneCfg { model_id: Some("ppc_s".into()), ..cfg() };
        let persons = vec![("t1".to_string(), [0, 0, 100, 200]), ("t2".to_string(), [200, 0, 300, 200])];
        let hands = [
            Hand { b: [10, 10, 20, 20], score: 0.9 },
            Hand { b: [30, 30, 40, 40], score: 0.9 },
            Hand { b: [210, 10, 220, 20], score: 0.9 },
            Hand { b: [500, 10, 510, 20], score: 0.9 }, // nobody's
        ];
        let a = answers(&c, &persons, &hands, &[Some(0.2), Some(0.7), None, Some(0.99)]);
        assert_eq!(a.len(), 1, "t2's only hand has no crop -> no answer (abstention)");
        assert_eq!(a[0].track, "t1");
        assert!((a[0].scores["phone_in_hand"] - 0.7).abs() < 1e-6 && (a[0].scores["no_phone"] - 0.3).abs() < 1e-6);
        assert_eq!(a[0].model.as_deref(), Some("ppc_s"));
    }
}
