//! MiniYOLOX head decode + per-class greedy NMS — the notebook's `decode()` / `nms()` / `detections()`,
//! step for step, in f32 (as torch computes them), with numpy's round-half-to-even for the integer boxes.

/// One detection on a model-size crop: integer box (clipped to `0..=img-1`), class index, score.
#[derive(Clone, Debug, PartialEq)]
pub struct Det {
    pub b: [i64; 4],
    pub cls: usize,
    pub score: f32,
    /// soft symbolic filter annotations
    pub boosted: Option<&'static str>,
    pub orphan: bool,
}

/// Raw float detection before rounding (used by the region tracker, which joins crops in frame pixels).
#[derive(Clone, Debug, PartialEq)]
pub struct RawDet {
    pub b: [f32; 4],
    pub cls: usize,
    pub score: f32,
}

#[derive(Clone, Debug)]
pub struct Head {
    pub img: usize,
    pub nc: usize,
    pub t: f32,
    pub iou_thr: f32,
    cells: Vec<(f32, f32, f32)>,
}

#[inline]
fn sig(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// numpy NMS IoU: inter / (area_a + area_b - inter + 1e-9) (areas unclamped, as in the notebook).
#[inline]
fn iou_np(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let ar = |z: &[f32; 4]| (z[2] - z[0]) * (z[3] - z[1]);
    inter / (ar(a) + ar(b) - inter + 1e-9)
}

impl Head {
    pub fn new(img: usize, nc: usize, strides: &[usize], t: f32, iou_thr: f32) -> Head {
        let mut cells = Vec::new();
        for &s in strides {
            let g = img / s;
            for y in 0..g {
                for x in 0..g {
                    cells.push((x as f32, y as f32, s as f32));
                }
            }
        }
        Head { img, nc, t, iou_thr, cells }
    }
    pub fn anchors(&self) -> usize {
        self.cells.len()
    }
    pub fn row(&self) -> usize {
        5 + self.nc
    }
    /// floats per crop in the raw head output
    pub fn per_crop(&self) -> usize {
        self.cells.len() * self.row()
    }

    /// Decoded float boxes (cx, cy, w, h -> x1, y1, x2, y2) of every anchor.
    #[inline]
    fn box_of(&self, a: usize, r: &[f32]) -> [f32; 4] {
        let (gx, gy, s) = self.cells[a];
        let cx = (gx + 0.5 + r[0].tanh() * 1.5) * s;
        let cy = (gy + 0.5 + r[1].tanh() * 1.5) * s;
        let w = r[2].clamp(-4.0, 4.0).exp() * s;
        let h = r[3].clamp(-4.0, 4.0).exp() * s;
        [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]
    }

    /// Per class (in class order): candidates above `min_score`, greedy NMS, the most confident first.
    pub fn decode_raw(&self, raw: &[f32], min_score: f32) -> Vec<RawDet> {
        let row = self.row();
        assert_eq!(raw.len(), self.per_crop(), "raw head output has the wrong length");
        let mut out = Vec::new();
        for c in 0..self.nc {
            let mut cand: Vec<([f32; 4], f32)> = Vec::new();
            for (a, r) in raw.chunks_exact(row).enumerate() {
                let sc = sig(r[4] / self.t) * sig(r[5 + c] / self.t);
                if sc > min_score {
                    cand.push((self.box_of(a, r), sc));
                }
            }
            // np.argsort(-s): stable on ties here (the notebook's quicksort may differ only on exact ties)
            let mut order: Vec<usize> = (0..cand.len()).collect();
            order.sort_by(|&i, &j| cand[j].1.total_cmp(&cand[i].1));
            let mut gone = vec![false; cand.len()];
            for (k, &i) in order.iter().enumerate() {
                if gone[i] {
                    continue;
                }
                out.push(RawDet { b: cand[i].0, cls: c, score: cand[i].1 });
                for &j in &order[k + 1..] {
                    if !gone[j] && iou_np(&cand[i].0, &cand[j].0) > self.iou_thr {
                        gone[j] = true;
                    }
                }
            }
        }
        out
    }

    /// The notebook's `detections(raw, T, min_score)`: integer boxes, `clip(round(b), 0, img-1)`.
    pub fn detections(&self, raw: &[f32], min_score: f32) -> Vec<Det> {
        let hi = (self.img - 1) as f32;
        self.decode_raw(raw, min_score)
            .into_iter()
            .map(|d| Det {
                b: d.b.map(|v| v.round_ties_even().clamp(0.0, hi) as i64),
                cls: d.cls,
                score: d.score,
                boosted: None,
                orphan: false,
            })
            .collect()
    }
}
