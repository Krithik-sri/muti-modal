//! `bundle.json` (schema `vg360-bundle/v1`), written by the training notebook's export section: model
//! files, calibration, geometry, routing policy, zones and camera-pipeline parameters.
use crate::adapter::Geometry;
use crate::fusion::{DeckZone, Merged, Policy};
use crate::geometry::Zone;
use crate::states::HeadCal;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const SCHEMA: &str = "vg360-bundle/v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DetCfg {
    pub model: String,
    pub img: usize,
    pub strides: Vec<usize>,
    #[serde(rename = "T")]
    pub t: f64,
    /// Mondrian conformal thresholds per class (Person, Hardhat, Forklift)
    pub tau: [f64; 3],
    pub min_score: f64,
    pub nms_iou: f64,
    pub boost_ratio: f64,
    #[serde(default)]
    pub precision: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PpeCfg {
    pub model: String,
    /// (h, w)
    pub hw: (usize, usize),
    pub cal: BTreeMap<String, HeadCal>,
    /// output heads in order, 3 logits each ([no, yes, unknown])
    #[serde(default = "ppe_heads")]
    pub heads: Vec<String>,
}

fn ppe_heads() -> Vec<String> {
    vec!["hardhat".into(), "vest".into()]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FireCfg {
    pub model: String,
    pub hw: (usize, usize),
    pub cal: HeadCal,
    /// window side on the frame (px) and window stride (frame mode)
    pub tile: usize,
    pub tile_stride: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RoutingCfg {
    pub policy: BTreeMap<String, Policy>,
    pub route_cap: usize,
    pub orphan_penalty: f64,
    pub tile_unc_ratio: f64,
    pub rescued_existence_uncertain: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZoneSpec {
    pub id: String,
    pub noun: String,
    pub poly: Vec<(i64, i64)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrameCfg {
    pub tile_gate: bool,
    pub tile_motion_thr: f64,
    pub tile_full_every: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CameraCfg {
    pub motion_tile: usize,
    pub motion_thr: f64,
    pub full_every: u64,
    pub overlap: usize,
    pub look_every: u32,
    pub hold: u32,
    pub regions_most: usize,
    pub regions_margin: f32,
    pub regions_full_share: f32,
    pub ppe_every: u64,
    pub tile_every: u64,
    pub tile_full_every: u64,
    /// camera zones; empty: the notebook's `canvas_zones(W, H)` (a restricted area at the lower right)
    #[serde(default)]
    pub zones: Vec<ZoneSpec>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Bundle {
    pub schema: String,
    pub classes: Vec<String>,
    pub det: DetCfg,
    pub ppe: PpeCfg,
    pub fire: FireCfg,
    pub geometry: Geometry,
    pub routing: RoutingCfg,
    pub zones: Vec<ZoneSpec>,
    pub deck_zones: Vec<DeckZone>,
    pub frame: FrameCfg,
    pub camera: CameraCfg,
    /// iogp-editor `config.json` (schema iogp-alert-rules/v1), relative to the bundle
    pub config: String,
    #[serde(default)]
    pub metrics: serde_json::Value,
    /// phone possession (YOLOMIT hands -> PPC) through the scored-choice bridge; absent: no phone rule input
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phone: Option<crate::phone::PhoneCfg>,
    #[serde(skip)]
    pub dir: PathBuf,
}

impl Bundle {
    pub fn load(dir: impl AsRef<Path>) -> Result<Bundle, String> {
        let dir = dir.as_ref();
        let txt = std::fs::read_to_string(dir.join("bundle.json")).map_err(|e| format!("{}/bundle.json: {e}", dir.display()))?;
        let mut b: Bundle = serde_json::from_str(&txt).map_err(|e| format!("bundle.json: {e}"))?;
        if b.schema != SCHEMA {
            return Err(format!("bundle.json: expected schema {SCHEMA}, found {}", b.schema));
        }
        if let Some(p) = &b.phone {
            p.validate()?;
        }
        b.dir = dir.to_path_buf();
        check_cadence(&b.camera, &b.frame)?;
        Ok(b)
    }
    pub fn path(&self, rel: &str) -> PathBuf {
        self.dir.join(rel)
    }
    pub fn config_json(&self) -> Result<String, String> {
        std::fs::read_to_string(self.path(&self.config)).map_err(|e| format!("{}: {e}", self.config))
    }
    pub fn merged(&self) -> Result<Merged, String> {
        Merged::new(
            &self.config_json()?,
            self.routing.policy.clone(),
            self.deck_zones.clone(),
            self.routing.rescued_existence_uncertain,
            self.routing.route_cap,
        )
        .map_err(|e| e.to_string())
    }
    pub fn frame_zones(&self) -> Result<Vec<Zone>, String> {
        zones(&self.zones)
    }
    pub fn camera_zones(&self, w: usize, h: usize) -> Result<Vec<Zone>, String> {
        if self.camera.zones.is_empty() {
            Ok(vec![canvas_zone(w, h)])
        } else {
            zones(&self.camera.zones)
        }
    }
}

/// The camera pipeline's cadences, as the notebook's camera loop uses them: a zero divides by zero, and the
/// PPE refresh (`k % ppe_every == 3`) and tile pass (`k % tile_every == 2`) never come round for smaller
/// values, which would leave PPE stuck at its first look and fire/smoke tiles scanned only once.
pub fn check_cadence(c: &CameraCfg, frame: &FrameCfg) -> Result<(), String> {
    let rules: [(&str, u64, u64); 6] = [
        ("camera.full_every", c.full_every, 1),
        ("camera.ppe_every", c.ppe_every, 4),
        ("camera.tile_every", c.tile_every, 3),
        ("camera.tile_full_every", c.tile_full_every, 1),
        ("camera.motion_tile", c.motion_tile as u64, 1),
        ("frame.tile_full_every", frame.tile_full_every, 1),
    ];
    for (name, v, min) in rules {
        if v < min {
            return Err(format!("bundle.json: {name} = {v} must be at least {min}"));
        }
    }
    Ok(())
}

pub fn zones(z: &[ZoneSpec]) -> Result<Vec<Zone>, String> {
    z.iter().map(|z| Zone::new(&z.id, &z.noun, &z.poly)).collect()
}

/// The notebook's `canvas_zones(W, H)`.
pub fn canvas_zone(w: usize, h: usize) -> Zone {
    let (w, h) = (w as f64, h as f64);
    let (x1, y1, x2, y2) = ((0.55 * w) as i64, (0.35 * h) as i64, (0.97 * w) as i64, (0.97 * h) as i64);
    Zone::new("Deck-East", "restricted-area", &[(x1, y1), (x2, y1), (x2, y2), (x1, y2)]).expect("canvas zone")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn notebook_cfg() -> (CameraCfg, FrameCfg) {
        // the notebook's CCFG / MCFG (vg360_train_export.py)
        let c = CameraCfg {
            motion_tile: 32,
            motion_thr: 0.02,
            full_every: 10,
            overlap: 48,
            look_every: 1,
            hold: 10,
            regions_most: 10,
            regions_margin: 0.5,
            regions_full_share: 0.5,
            ppe_every: 5,
            tile_every: 5,
            tile_full_every: 25,
            zones: vec![],
        };
        (c, FrameCfg { tile_gate: true, tile_motion_thr: 0.03, tile_full_every: 10 })
    }

    #[test]
    fn cadences_that_never_come_round_are_refused() {
        let (c, f) = notebook_cfg();
        assert!(check_cadence(&c, &f).is_ok(), "the notebook's own cadences");
        for (edit, field) in [
            (Box::new(|c: &mut CameraCfg| c.full_every = 0) as Box<dyn Fn(&mut CameraCfg)>, "camera.full_every"),
            (Box::new(|c: &mut CameraCfg| c.ppe_every = 3), "camera.ppe_every"),
            (Box::new(|c: &mut CameraCfg| c.tile_every = 2), "camera.tile_every"),
            (Box::new(|c: &mut CameraCfg| c.tile_full_every = 0), "camera.tile_full_every"),
            (Box::new(|c: &mut CameraCfg| c.motion_tile = 0), "camera.motion_tile"),
        ] {
            let mut c2 = c.clone();
            edit(&mut c2);
            let e = check_cadence(&c2, &f).unwrap_err();
            assert!(e.contains(field), "{field}: {e}");
        }
        let f0 = FrameCfg { tile_full_every: 0, ..f };
        assert!(check_cadence(&c, &f0).unwrap_err().contains("frame.tile_full_every"));
    }
}
