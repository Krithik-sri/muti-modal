//! Phone possession through OpenVINO: YOLOMIT wholebody28 hands on the colour frame -> PPC on 2.5x crops ->
//! one scored-choice answer per person track ([`vg360_core::phone`] holds the model-free steps).
use crate::ov::{OvModel, Result};
use serde::Serialize;
use std::path::Path;
use vg360_core::imageops::Rgb;
use vg360_core::iogp_runtime::scored::Scores;
use vg360_core::phone::{answers, decode_hands, expand, frame_input, owner, push_crop, Hand, PhoneCfg};

pub struct PhonePipeline {
    pub cfg: PhoneCfg,
    hands: OvModel,
    ppc: OvModel,
}

/// One hand of a [`PhoneRun`]: its box, detector score, PPC crop, possession probability and owner track.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct HandOut {
    #[serde(rename = "box")]
    pub b: [i64; 4],
    pub score: f32,
    pub crop: Option<[i64; 4]>,
    pub p: Option<f32>,
    pub person: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct PhoneRun {
    pub hands: Vec<HandOut>,
    /// one per person with a scored hand (others: no answer -> abstention)
    pub answers: Vec<Scores>,
}

impl PhonePipeline {
    /// `dir`: the folder `cfg`'s model paths are relative to (the bundle).
    pub fn load(cfg: PhoneCfg, dir: &Path, threads: Option<usize>) -> Result<PhonePipeline> {
        cfg.validate()?;
        let hands = OvModel::load(dir.join(&cfg.hand_model), (3, cfg.hand_hw.0, cfg.hand_hw.1), threads)?;
        let ppc = OvModel::load(dir.join(&cfg.ppc_model), (3, cfg.ppc_hw.0, cfg.ppc_hw.1), threads)?;
        Ok(PhonePipeline { cfg, hands, ppc })
    }

    /// Hands in `rgb`, PPC on each, answers for `persons` (track id, box in `rgb` pixels).
    pub fn run(&mut self, rgb: &Rgb, persons: &[(String, [i64; 4])]) -> Result<PhoneRun> {
        let c = &self.cfg;
        let raw = self.hands.infer(&frame_input(rgb, c.hand_hw), 1)?;
        let hands: Vec<Hand> = decode_hands(&raw, c, rgb.w, rgb.h);
        let crops: Vec<Option<[i64; 4]>> = hands.iter().map(|h| expand(&h.b, c.crop_expansion, rgb.w, rgb.h)).collect();
        let mut x = Vec::new();
        for b in crops.iter().flatten() {
            push_crop(rgb, b, c.ppc_hw, &mut x);
        }
        let n = crops.iter().flatten().count();
        let out = self.ppc.infer(&x, n)?;
        if out.len() != 2 * n {
            return Err(format!("PPC returned {} values for {n} crops, expected {}", out.len(), 2 * n));
        }
        let mut it = out.chunks_exact(2).map(|p| p[1]); // [no_possession, possession]
        let probs: Vec<Option<f32>> = crops.iter().map(|b| b.and_then(|_| it.next())).collect();
        let answers = answers(c, persons, &hands, &probs);
        let hands = hands
            .iter()
            .zip(crops.iter().zip(&probs))
            .map(|(h, (crop, p))| HandOut {
                b: h.b,
                score: h.score,
                crop: *crop,
                p: *p,
                person: p.and(owner(&h.b, persons)).map(|i| persons[i].0.clone()),
            })
            .collect();
        Ok(PhoneRun { hands, answers })
    }
}
