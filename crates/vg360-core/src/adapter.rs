//! Certified symbol grounding (notebook `iogp_frame` + `frame_certificates`): detector boxes -> the
//! iogp-runtime frame (`in` / `wear` / `near` facts) plus one jitter certificate per candidate fact.
use crate::geometry::{cert_in, cert_near, cert_wear, head_of, inside_zone, near_px, IBox, Zone};
use crate::{DETECTOR_NAMES, HARDHAT, PERSON};
use iogp_runtime::reference::{Frame, Object};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Geometry {
    pub px_per_metre: f64,
    pub near_m: f64,
    pub jitter_px: i64,
    pub calib_eps_m: f64,
}

/// One grounded object: id, model class index, integer box.
#[derive(Clone, Debug, PartialEq)]
pub struct Obj {
    pub id: String,
    pub cls: usize,
    pub b: IBox,
}

/// A decision on one candidate fact, present or absent, and the box jitter (px) it survives.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Cert {
    pub rel: &'static str,
    pub s: String,
    pub o: String,
    pub holds: bool,
    pub delta: i64,
}

pub type Fact = (String, String, String);

pub fn fact(r: &str, a: &str, b: &str) -> Fact {
    (r.to_string(), a.to_string(), b.to_string())
}

/// The adapter frame (class objects, then zone objects) and its certificates.
pub fn iogp_frame(objs: &[Obj], zones: &[Zone], g: &Geometry, t: f64, camera: &str) -> (Frame, Vec<Cert>) {
    let mut objects: Vec<Object> = objs
        .iter()
        .map(|o| Object { id: o.id.clone(), class: Some(DETECTOR_NAMES[o.cls].to_string()), ..Default::default() })
        .collect();
    objects.extend(zones.iter().map(|z| Object { id: z.id.clone(), zone: Some(z.noun.clone()), ..Default::default() }));
    let mut facts = Vec::new();
    for a in objs {
        for z in zones {
            if inside_zone(&a.b, z) {
                facts.push(fact("in", &a.id, &z.id));
            }
        }
        for b in objs {
            if a.id == b.id {
                continue;
            }
            if a.cls == PERSON && b.cls == HARDHAT && head_of(&b.b, &a.b) {
                facts.push(fact("wear", &a.id, &b.id));
            }
            if a.cls == PERSON && near_px(&a.b, &b.b, g.near_m, g.px_per_metre) {
                facts.push(fact("near", &a.id, &b.id));
            }
        }
    }
    let frame = Frame { t, objects, facts, camera: Some(camera.to_string()) };
    (frame, frame_certificates(objs, zones, g))
}

pub fn frame_certificates(objs: &[Obj], zones: &[Zone], g: &Geometry) -> Vec<Cert> {
    let mut out = Vec::new();
    for a in objs {
        for z in zones {
            let (h, d2) = cert_in(&a.b, z);
            out.push(Cert { rel: "in", s: a.id.clone(), o: z.id.clone(), holds: h, delta: d2.div_euclid(2) });
        }
        for b in objs {
            if a.id == b.id {
                continue;
            }
            if a.cls == PERSON && b.cls == HARDHAT {
                let (h, d) = cert_wear(&b.b, &a.b);
                out.push(Cert { rel: "wear", s: a.id.clone(), o: b.id.clone(), holds: h, delta: d });
            }
            if a.cls == PERSON {
                let (h, d) = cert_near(&a.b, &b.b, g.near_m, g.px_per_metre, g.calib_eps_m);
                out.push(Cert { rel: "near", s: a.id.clone(), o: b.id.clone(), holds: h, delta: d });
            }
        }
    }
    out
}
