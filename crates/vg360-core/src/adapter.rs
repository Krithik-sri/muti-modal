//! Certified symbol grounding (notebook `iogp_frame` + `frame_certificates`): detector boxes -> the
//! iogp-runtime frame (`in` / `wear` / `near` facts) plus one jitter certificate per candidate fact.
use crate::deck::{cert_deck_in, cert_deck_near, inside_deck, near_deck, DeckMap};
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
    /// Calibrated camera: zones are deck polygons (mm) and `near` is measured on the deck, through this
    /// integer ground map (see [`crate::deck`]). None: image zones and `px_per_metre`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deck: Option<DeckMap>,
    /// zone noun -> metres for rules that test `near` a zone (e.g. a height-zone within 1 m): a person is
    /// near the zone when the foot is inside the zone grown by that distance ([`Zone::grown`]).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub zone_near: std::collections::BTreeMap<String, f64>,
}

impl Geometry {
    /// The zone grown by `metres` in the zone's own units (2x deck mm, or 2x pixels at `px_per_metre`).
    pub fn grow(&self, z: &Zone, metres: f64) -> Zone {
        let unit = if self.deck.is_some() { 1000.0 } else { self.px_per_metre };
        z.grown((2.0 * metres * unit).ceil() as i64)
    }
    fn inside(&self, b: &IBox, z: &Zone) -> bool {
        match &self.deck {
            Some(m) => m.foot(b).is_some_and(|p| inside_deck(p, z)),
            None => inside_zone(b, z),
        }
    }
    fn near(&self, a: &IBox, b: &IBox) -> bool {
        match &self.deck {
            Some(m) => near_deck(a, b, self.near_m, m).unwrap_or(false),
            None => near_px(a, b, self.near_m, self.px_per_metre),
        }
    }
    fn cert_in(&self, b: &IBox, z: &Zone) -> (bool, i64) {
        match &self.deck {
            Some(m) => cert_deck_in(b, z, m),
            None => {
                let (h, d2) = cert_in(b, z);
                (h, d2.div_euclid(2))
            }
        }
    }
    fn cert_near(&self, a: &IBox, b: &IBox) -> (bool, i64) {
        match &self.deck {
            Some(m) => cert_deck_near(a, b, self.near_m, self.calib_eps_m, m),
            None => cert_near(a, b, self.near_m, self.px_per_metre, self.calib_eps_m),
        }
    }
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
            if g.inside(&a.b, z) {
                facts.push(fact("in", &a.id, &z.id));
            }
            if let (PERSON, Some(&m)) = (a.cls, g.zone_near.get(&z.noun)) {
                if g.inside(&a.b, &g.grow(z, m)) {
                    facts.push(fact("near", &a.id, &z.id));
                }
            }
        }
        for b in objs {
            if a.id == b.id {
                continue;
            }
            if a.cls == PERSON && b.cls == HARDHAT && head_of(&b.b, &a.b) {
                facts.push(fact("wear", &a.id, &b.id));
            }
            if a.cls == PERSON && g.near(&a.b, &b.b) {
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
            let (h, delta) = g.cert_in(&a.b, z);
            out.push(Cert { rel: "in", s: a.id.clone(), o: z.id.clone(), holds: h, delta });
            if let (PERSON, Some(&m)) = (a.cls, g.zone_near.get(&z.noun)) {
                let (h, delta) = g.cert_in(&a.b, &g.grow(z, m));
                out.push(Cert { rel: "near", s: a.id.clone(), o: z.id.clone(), holds: h, delta });
            }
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
                let (h, d) = g.cert_near(&a.b, &b.b);
                out.push(Cert { rel: "near", s: a.id.clone(), o: b.id.clone(), holds: h, delta: d });
            }
        }
    }
    out
}
