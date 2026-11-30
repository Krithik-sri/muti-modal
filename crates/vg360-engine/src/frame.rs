//! The 128-px frame pipeline — the notebook's `MergedPipeline` (12f), step for step:
//! gray detector -> soft symbolic filter -> PPE colour crops (vest rescue) -> overlapping fire/smoke
//! windows (motion-gated per camera) -> certified adapter + three-valued fusion -> uncertain routing.
use crate::models::Models;
use crate::ov::Result;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;
use vg360_core::adapter::Obj;
use vg360_core::bundle::Bundle;
use vg360_core::decode::{Det, Head};
use vg360_core::filter::soft_symbolic_filter;
use vg360_core::fusion::{build_merged_frame, Extras, Merged, Ppe, Uncertain};
use vg360_core::geometry::Zone;
use vg360_core::imageops::{crop_rgb, frame_windows, luma, push_chw, win_starts, Rgb};
use vg360_core::motion::win_moved;
use vg360_core::routing::{route, Decision};
use vg360_core::states::{ppe_state, softmax_t, tile_state, Tile, TileState, Tri};
use vg360_core::{obj_id, CLASS_NAMES};

#[derive(Clone, Debug, Serialize)]
pub struct ObjOut {
    pub id: String,
    pub cls: &'static str,
    #[serde(rename = "box")]
    pub b: [i64; 4],
    pub score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boosted: Option<&'static str>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub orphan: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct PpeOut {
    pub hardhat: Tri,
    pub vest: Tri,
    pub helmet_fused: Tri,
    /// crop / detector evidence behind the fused helmet state
    pub helmet_sources: BTreeMap<&'static str, String>,
    pub p_hardhat: Vec<f32>,
    pub p_vest: Vec<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub goggles: Option<Tri>,
}

#[derive(Clone, Debug, Serialize)]
pub struct FrameResult {
    pub objects: Vec<ObjOut>,
    pub ppe: BTreeMap<String, PpeOut>,
    /// "r{row}c{col}" -> window state (present / uncertain only)
    pub tiles: BTreeMap<String, Tile>,
    pub uncertain_facts: Vec<Uncertain>,
    pub rescued: Vec<String>,
    pub tiles_classified: usize,
    pub decision: Decision,
    pub timing: BTreeMap<&'static str, f64>,
}

struct TileCache {
    gray: Vec<f32>,
    probs: Vec<[f32; 3]>,
    k: u64,
}

/// Everything both pipelines share: the bundle, its rule set, the decoder and the three models.
pub struct Shared {
    pub bundle: Bundle,
    pub merged: Merged,
    pub head: Head,
    pub models: Models,
}

impl Shared {
    pub fn load(bundle: Bundle, threads: Option<usize>) -> Result<Shared> {
        let merged = bundle.merged()?;
        let d = &bundle.det;
        let head = Head::new(d.img, bundle.classes.len(), &d.strides, d.t as f32, d.nms_iou as f32);
        let models = Models::load(&bundle, threads)?;
        Ok(Shared { bundle, merged, head, models })
    }

    /// PPE logits -> calibrated states for crops of `boxes`. Heads: hardhat [no, yes, unknown], vest [...].
    pub(crate) fn ppe_states(&mut self, rgb: &Rgb, boxes: &[[i64; 4]]) -> Result<Vec<(Ppe, Vec<f32>, Vec<f32>)>> {
        if boxes.is_empty() {
            return Ok(Vec::new());
        }
        let hw = self.bundle.ppe.hw;
        let mut x = Vec::with_capacity(boxes.len() * 3 * hw.0 * hw.1);
        for b in boxes {
            push_chw(&crop_rgb(rgb, b, hw), &mut x);
        }
        let lg = self.models.ppe.infer(&x, boxes.len())?;
        let per = lg.len() / boxes.len();
        let p = &self.bundle.ppe;
        let head = |name: &str| p.heads.iter().position(|h| h == name).filter(|_| p.cal.contains_key(name));
        let (ih, iv, ig) =
            (head("hardhat").ok_or("bundle: no hardhat head")?, head("vest").ok_or("bundle: no vest head")?, head("goggles"));
        Ok((0..boxes.len())
            .map(|i| {
                let r = &lg[i * per..(i + 1) * per];
                let probs = |k: usize, name: &str| softmax_t(&r[3 * k..3 * k + 3], p.cal[name].t);
                let (ph, pv) = (probs(ih, "hardhat"), probs(iv, "vest"));
                let goggles = ig.map(|k| ppe_state(&probs(k, "goggles"), &p.cal["goggles"]));
                (Ppe { hardhat: ppe_state(&ph, &p.cal["hardhat"]), vest: ppe_state(&pv, &p.cal["vest"]), goggles }, ph, pv)
            })
            .collect())
    }

    /// Fire/smoke logits -> calibrated probabilities for the given 48x48 crops.
    pub(crate) fn tile_probs(&mut self, crops: &[Rgb]) -> Result<Vec<[f32; 3]>> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        let mut x = Vec::new();
        for c in crops {
            push_chw(c, &mut x);
        }
        let lg = self.models.fire.infer(&x, crops.len())?;
        let per = lg.len() / crops.len();
        let t = self.bundle.fire.cal.t;
        Ok((0..crops.len())
            .map(|i| {
                let p = softmax_t(&lg[i * per..i * per + 3], t);
                [p[0], p[1], p[2]]
            })
            .collect())
    }

    pub(crate) fn tile_active(&self, p: &[f32; 3]) -> bool {
        let tau = self.bundle.fire.cal.tau.values().cloned().fold(f64::INFINITY, f64::min);
        (p[1].max(p[2]) as f64) >= self.bundle.routing.tile_unc_ratio * tau
    }
}

pub struct FramePipeline {
    pub sh: Shared,
    /// site signals sent to the rules (also used for `under` a suspended load)
    pub signals: Vec<String>,
    zones: Vec<Zone>,
    cams: HashMap<String, TileCache>,
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

impl FramePipeline {
    pub fn new(sh: Shared) -> Result<FramePipeline> {
        let zones = sh.bundle.frame_zones()?;
        Ok(FramePipeline { sh, signals: Vec::new(), zones, cams: HashMap::new() })
    }

    pub fn reset(&mut self, camera: &str) {
        self.cams.remove(camera);
    }

    fn windows(&mut self, gray: &[f32], rgb: &Rgb, camera: &str, gate: bool) -> Result<(Vec<[f32; 3]>, usize)> {
        let f = &self.sh.bundle.fire;
        let s = rgb.h;
        let n = win_starts(s, f.tile, f.tile_stride).len();
        let st = if gate { self.cams.get(camera) } else { None };
        let idx: Vec<usize> = match st {
            Some(c) if c.k % self.sh.bundle.frame.tile_full_every != 0 => {
                let mv = win_moved(&c.gray, gray, s, f.tile, f.tile_stride, self.sh.bundle.frame.tile_motion_thr);
                (0..n * n).filter(|&k| mv[k] || self.sh.tile_active(&c.probs[k])).collect()
            }
            _ => (0..n * n).collect(),
        };
        let mut probs = st.map(|c| c.probs.clone()).unwrap_or_else(|| vec![[0.0; 3]; n * n]);
        let k_next = st.map(|c| c.k + 1).unwrap_or(1);
        if !idx.is_empty() {
            let crops = frame_windows(rgb, f.tile, f.tile_stride, self.sh.bundle.fire.hw, Some(&idx));
            for (k, p) in idx.iter().zip(self.sh.tile_probs(&crops)?) {
                probs[*k] = p;
            }
        }
        if gate {
            self.cams.insert(camera.to_string(), TileCache { gray: gray.to_vec(), probs: probs.clone(), k: k_next });
        }
        Ok((probs, idx.len()))
    }

    /// One frame (`rgb` must be det.img x det.img). `gate`: per-camera motion gate on the windows
    /// (None: the bundle's default).
    pub fn run(&mut self, rgb: &Rgb, camera: &str, t: f64, gate: Option<bool>) -> Result<FrameResult> {
        let img = self.sh.bundle.det.img;
        if rgb.w != img || rgb.h != img {
            return Err(format!("frame pipeline takes {img}x{img} frames, got {}x{}", rgb.w, rgb.h));
        }
        let gate = gate.unwrap_or(self.sh.bundle.frame.tile_gate);
        let mut tm = BTreeMap::new();
        let t0 = Instant::now();
        let gray = luma(rgb);
        let raw = self.sh.models.det.infer(&gray, 1)?;
        let b = &self.sh.bundle;
        let dets = self.sh.head.detections(&raw, b.det.min_score as f32);
        let f = soft_symbolic_filter(&dets, &b.det.tau, b.det.boost_ratio, b.routing.orphan_penalty as f32);
        tm.insert("detector_ms", ms(t0));
        let t1 = Instant::now();
        let (mut persons, rest) = (f.persons, f.rest);
        let cand: Vec<[i64; 4]> = persons.iter().chain(rest.iter()).map(|d| d.b).collect();
        let st = self.sh.ppe_states(rgb, &cand)?;
        let mut states: Vec<_> = st[..persons.len()].to_vec();
        for (mut d, s) in rest.into_iter().zip(st[persons.len()..].iter().cloned()) {
            if s.0.vest == Tri::Yes {
                d.boosted = Some("vest");
                persons.push(d);
                states.push(s);
            }
        }
        tm.insert("ppe_ms", ms(t1));
        let t2 = Instant::now();
        let (probs, n_tiles) = self.windows(&gray, rgb, camera, gate)?;
        let n = win_starts(rgb.h, self.sh.bundle.fire.tile, self.sh.bundle.fire.tile_stride).len();
        let b = &self.sh.bundle;
        let tiles: Vec<((usize, usize), Tile)> = probs
            .iter()
            .enumerate()
            .map(|(k, p)| ((k / n, k % n), tile_state(p, &b.fire.cal, b.routing.tile_unc_ratio)))
            .collect();
        tm.insert("tiles_ms", ms(t2));
        let t3 = Instant::now();
        let np = persons.len();
        let kept: Vec<Det> = persons.into_iter().chain(f.hardhats).chain(f.forklifts).collect();
        let objs: Vec<Obj> = kept.iter().enumerate().map(|(k, d)| Obj { id: obj_id(d.cls, k), cls: d.cls, b: d.b }).collect();
        let ppe: Vec<(String, Ppe)> = (0..np).map(|k| (objs[k].id.clone(), states[k].0.clone())).collect();
        let rescued: HashSet<String> = (0..np).filter(|&k| kept[k].boosted.is_some()).map(|k| objs[k].id.clone()).collect();
        let mut geometry = b.geometry.clone();
        geometry.zone_near = self.sh.merged.zone_near.clone();
        let fz = build_merged_frame(
            &objs,
            &ppe,
            &tiles,
            &self.zones,
            &geometry,
            &self.sh.merged,
            camera,
            t,
            &rescued,
            &Extras { signals: self.signals.clone(), ..Default::default() },
        );
        let decision = route(&fz.frame, &fz.unc, &self.sh.merged.rules, self.sh.merged.route_cap);
        tm.insert("symbolic_ms", ms(t3));
        tm.insert("total_ms", ms(t0));
        let mut ppe_out = BTreeMap::new();
        for (k, h) in fz.helmets.iter().enumerate() {
            let s = &states[k];
            ppe_out.insert(
                h.person.clone(),
                PpeOut {
                    hardhat: s.0.hardhat,
                    vest: s.0.vest,
                    helmet_fused: h.fused,
                    helmet_sources: [("crop", h.crop.as_str().to_string()), ("detector", h.detector.to_string())]
                        .into_iter()
                        .collect(),
                    p_hardhat: s.1.clone(),
                    p_vest: s.2.clone(),
                    goggles: s.0.goggles,
                },
            );
        }
        let mut rescued: Vec<String> = rescued.into_iter().collect();
        rescued.sort();
        Ok(FrameResult {
            objects: kept
                .iter()
                .zip(&objs)
                .map(|(d, o)| ObjOut {
                    id: o.id.clone(),
                    cls: CLASS_NAMES[d.cls],
                    b: d.b,
                    score: d.score,
                    boosted: d.boosted,
                    orphan: d.orphan,
                })
                .collect(),
            ppe: ppe_out,
            tiles: tiles
                .into_iter()
                .filter(|(_, v)| v.state != TileState::None)
                .map(|((r, c), v)| (format!("r{r}c{c}"), v))
                .collect(),
            uncertain_facts: fz.unc,
            rescued,
            tiles_classified: n_tiles,
            decision,
            timing: tm,
        })
    }
}
