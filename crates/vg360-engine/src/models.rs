//! The bundle's OpenVINO models: three always, plus the phone pair (hand detector, PPC) when configured.
use crate::ov::{OvModel, Result};
use crate::phone::PhonePipeline;
use vg360_core::bundle::Bundle;

pub struct Models {
    /// gray detector, 1 x img x img
    pub det: OvModel,
    /// PPE crop classifier, 3 x 96 x 48 -> hardhat[3] ++ vest[3]
    pub ppe: OvModel,
    /// fire/smoke window classifier, 3 x 48 x 48 -> [none, fire, smoke]
    pub fire: OvModel,
    /// `bundle.phone`: YOLOMIT wholebody28 (1 x 3 x 480 x 640 -> [1, 32, anchors]) and PPC (n x 3 x 48 x 48 -> n x 2)
    pub phone: Option<PhonePipeline>,
}

impl Models {
    pub fn load(b: &Bundle, threads: Option<usize>) -> Result<Models> {
        let img = b.det.img;
        Ok(Models {
            det: OvModel::load(b.path(&b.det.model), (1, img, img), threads)?,
            ppe: OvModel::load(b.path(&b.ppe.model), (3, b.ppe.hw.0, b.ppe.hw.1), threads)?,
            fire: OvModel::load(b.path(&b.fire.model), (3, b.fire.hw.0, b.fire.hw.1), threads)?,
            phone: match &b.phone {
                Some(p) => Some(PhonePipeline::load(p.clone(), &b.dir, threads)?),
                None => None,
            },
        })
    }
}
