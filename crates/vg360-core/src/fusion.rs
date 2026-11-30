//! Three-valued fusion (notebook 12f `build_merged_frame`): certified adapter facts + fused PPE facts +
//! fire/smoke tile facts, and the list of UNCERTAIN facts with their point value and routing-policy value.
use crate::adapter::{fact, iogp_frame, Fact, Geometry, Obj};
use crate::geometry::Zone;
use crate::states::{Tile, TileState, Tri};
use iogp_runtime::reference::{Frame, Object};
use iogp_runtime::{Entity, NounKind, Rule};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Policy {
    /// stay silent until certain (compliance rules)
    Hold,
    /// fail-safe alert while uncertain (hazard rules)
    Raise,
    /// keep the measured value
    Point,
}

#[derive(Clone, Debug, Serialize)]
pub struct Uncertain {
    pub f: Fact,
    pub point: bool,
    /// "geometry" | "ppe" | "tile" | "existence"
    pub kind: &'static str,
    pub policy: Option<bool>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Ppe {
    pub hardhat: Tri,
    pub vest: Tri,
    /// None when the PPE model has no goggles head (older bundles)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goggles: Option<Tri>,
}

/// Per-frame context beyond the boxes: site signals (e.g. "suspended-load") and persons in a fall pose.
#[derive(Clone, Debug, Default)]
pub struct Extras {
    pub signals: Vec<String>,
    /// person ids whose fall has been confirmed (held down after standing)
    pub fallen: HashSet<String>,
}

/// The suspended load's object id, present while the "suspended-load" signal is on.
pub const LOAD_ID: &str = "Load-1";

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct HelmetFusion {
    pub person: String,
    pub fused: Tri,
    pub crop: Tri,
    /// "certified" | "uncertain" | "none"
    pub detector: &'static str,
}

/// A zone object that is not a polygon (whole frame), e.g. `Deck-All` (exclusion-zone).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeckZone {
    pub id: String,
    pub zone: String,
}

/// The rule set and everything fusion / routing need from it.
pub struct Merged {
    pub rules: Vec<Rule>,
    pub grace_seconds: f64,
    pub cooldown_seconds: f64,
    pub policy: BTreeMap<String, Policy>,
    pub deck_zones: Vec<DeckZone>,
    pub relevant: HashSet<(String, String, String)>,
    pub rescued_existence_uncertain: bool,
    pub route_cap: usize,
    /// zone noun -> metres for rules that test `near` a zone (from the rules' `within_distance` metres)
    pub zone_near: std::collections::BTreeMap<String, f64>,
}

fn kind_name(e: &Entity) -> String {
    match &e.kind {
        NounKind::Class { detector, .. } => detector.clone(),
        _ => e.noun.clone(),
    }
}

impl Merged {
    pub fn new(
        config_json: &str,
        policy: BTreeMap<String, Policy>,
        deck_zones: Vec<DeckZone>,
        rescued: bool,
        cap: usize,
    ) -> Result<Merged, iogp_runtime::ConfigError> {
        let rs = iogp_runtime::load_config(config_json)?;
        let mut relevant = HashSet::new();
        let mut zone_near = std::collections::BTreeMap::new();
        for r in &rs.rules {
            let ent: HashMap<&str, &Entity> = r.entities.iter().map(|e| (e.var.as_str(), e)).collect();
            for c in &r.conditions {
                if let (iogp_runtime::CondKind::Spatial { relation, metres, .. }, Some(o)) = (&c.kind, ent.get(c.object.as_str()))
                {
                    if relation == "near" && matches!(o.kind, NounKind::Zone) {
                        let m: f64 = metres.unwrap_or(1.0);
                        let e = zone_near.entry(o.noun.clone()).or_insert(m);
                        *e = f64::max(*e, m);
                    }
                }
            }
        }
        for r in &rs.rules {
            let ent: HashMap<&str, &Entity> = r.entities.iter().map(|e| (e.var.as_str(), e)).collect();
            for c in &r.conditions {
                if let (Some(s), Some(o)) = (ent.get(c.subject.as_str()), ent.get(c.object.as_str())) {
                    relevant.insert((c.kind.relation().to_string(), kind_name(s), kind_name(o)));
                }
            }
        }
        Ok(Merged {
            rules: rs.rules,
            grace_seconds: rs.grace_seconds,
            cooldown_seconds: rs.cooldown_seconds,
            policy,
            deck_zones,
            relevant,
            rescued_existence_uncertain: rescued,
            route_cap: cap,
            zone_near,
        })
    }

    /// Value an UNCERTAIN fact takes under the routing policy (None: rules disagree or none applies).
    pub fn fact_policy(&self, rel: &str, subj_cls: Option<&str>) -> Option<bool> {
        let mut want = HashSet::new();
        for r in &self.rules {
            let ent: HashMap<&str, &Entity> = r.entities.iter().map(|e| (e.var.as_str(), e)).collect();
            let pol = self.policy.get(&r.id).copied().unwrap_or(Policy::Hold);
            for c in &r.conditions {
                let s = ent[c.subject.as_str()];
                if c.kind.relation() != rel || Some(kind_name(s).as_str()) != subj_cls || pol == Policy::Point {
                    continue;
                }
                let fire = !c.negated;
                want.insert(if pol == Policy::Raise { fire } else { !fire });
            }
        }
        if want.len() == 1 {
            want.into_iter().next()
        } else {
            None
        }
    }
}

fn obj_kind(o: &Object) -> Option<String> {
    o.class.clone().or_else(|| o.zone.clone())
}

pub struct Fused {
    pub frame: Frame,
    pub unc: Vec<Uncertain>,
    pub helmets: Vec<HelmetFusion>,
}

#[allow(clippy::too_many_arguments)]
pub fn build_merged_frame(
    objs: &[Obj],
    ppe: &[(String, Ppe)],
    tiles: &[((usize, usize), Tile)],
    zones: &[Zone],
    g: &Geometry,
    m: &Merged,
    camera: &str,
    t: f64,
    rescued: &HashSet<String>,
    extras: &Extras,
) -> Fused {
    let (base, certs) = iogp_frame(objs, zones, g, t, camera);
    let mut objects = base.objects.clone();
    objects.extend(m.deck_zones.iter().map(|z| Object { id: z.id.clone(), zone: Some(z.zone.clone()), ..Default::default() }));
    let kind_of: HashMap<String, Option<String>> = objects.iter().map(|o| (o.id.clone(), obj_kind(o))).collect();
    let kind = |id: &str| kind_of.get(id).cloned().flatten().unwrap_or_default();
    let mut unc: Vec<Uncertain> = certs
        .iter()
        .filter(|c| c.rel != "wear" && c.delta < g.jitter_px && m.relevant.contains(&(c.rel.to_string(), kind(&c.s), kind(&c.o))))
        .map(|c| Uncertain { f: fact(c.rel, &c.s, &c.o), point: c.holds, kind: "geometry", policy: None })
        .collect();
    let uf: HashSet<Fact> = unc.iter().map(|u| u.f.clone()).collect();
    let mut facts: Vec<Fact> = base.facts.iter().filter(|f| f.0 != "wear" && !uf.contains(*f)).cloned().collect();
    let mut helmets = Vec::new();
    for (pid, st) in ppe {
        let det: Vec<_> = certs.iter().filter(|c| c.rel == "wear" && &c.s == pid).collect();
        let det_yes: Vec<_> = det.iter().filter(|c| c.holds && c.delta >= g.jitter_px).collect();
        let det_unc = det.iter().any(|c| c.delta < g.jitter_px);
        let hh = st.hardhat;
        let helmet = if hh == Tri::Yes || (hh == Tri::Unknown && !det_yes.is_empty() && !det_unc) {
            Tri::Yes
        } else if hh == Tri::No && det_yes.is_empty() && !det_unc {
            Tri::No
        } else {
            Tri::Unknown
        };
        helmets.push(HelmetFusion {
            person: pid.clone(),
            fused: helmet,
            crop: hh,
            detector: if !det_yes.is_empty() {
                "certified"
            } else if det_unc {
                "uncertain"
            } else {
                "none"
            },
        });
        match helmet {
            Tri::Yes => {
                let hid = match det_yes.first() {
                    Some(c) => c.o.clone(),
                    None => {
                        let h = format!("hc_{pid}");
                        objects.push(Object { id: h.clone(), class: Some("hardhat".into()), ..Default::default() });
                        h
                    }
                };
                facts.push(fact("wear", pid, &hid));
            }
            Tri::Unknown => {
                let h = format!("hu_{pid}");
                objects.push(Object { id: h.clone(), class: Some("hardhat".into()), ..Default::default() });
                unc.push(Uncertain { f: fact("wear", pid, &h), point: false, kind: "ppe", policy: None });
            }
            Tri::No => {}
        }
        match st.vest {
            Tri::Yes => {
                let v = format!("vc_{pid}");
                objects.push(Object { id: v.clone(), class: Some("hi_vis_vest".into()), ..Default::default() });
                facts.push(fact("wear", pid, &v));
            }
            Tri::Unknown => {
                let v = format!("vu_{pid}");
                objects.push(Object { id: v.clone(), class: Some("hi_vis_vest".into()), ..Default::default() });
                unc.push(Uncertain { f: fact("wear", pid, &v), point: false, kind: "ppe", policy: None });
            }
            Tri::No => {}
        }
        match st.goggles {
            Some(Tri::Yes) => {
                let v = format!("gc_{pid}");
                objects.push(Object { id: v.clone(), class: Some("goggles".into()), ..Default::default() });
                facts.push(fact("wear", pid, &v));
            }
            Some(Tri::Unknown) => {
                let v = format!("gu_{pid}");
                objects.push(Object { id: v.clone(), class: Some("goggles".into()), ..Default::default() });
                unc.push(Uncertain { f: fact("wear", pid, &v), point: false, kind: "ppe", policy: None });
            }
            _ => {}
        }
    }
    // suspended load (crane load cell signal): `under` for persons in a drop zone, certified like `in`
    if extras.signals.iter().any(|s| s == "suspended-load") {
        objects.push(Object { id: LOAD_ID.into(), class: Some("suspended_load".into()), ..Default::default() });
        for z in zones.iter().filter(|z| z.noun == "drop-zone") {
            for c in certs.iter().filter(|c| c.rel == "in" && c.o == z.id && kind(&c.s) == "person") {
                let f = fact("under", &c.s, LOAD_ID);
                if c.delta < g.jitter_px {
                    unc.push(Uncertain { f, point: c.holds, kind: "geometry", policy: None });
                } else if c.holds {
                    facts.push(f);
                }
            }
        }
    }
    // a confirmed fall: the person is also a `fall_pose`, on the walkway
    for pid in objs.iter().filter(|o| o.cls == crate::PERSON && extras.fallen.contains(&o.id)).map(|o| &o.id) {
        objects.push(Object { id: pid.clone(), class: Some("fall_pose".into()), ..Default::default() });
        for z in m.deck_zones.iter().filter(|z| z.zone == "walkway") {
            facts.push(fact("in", pid, &z.id));
        }
    }
    let deck = m
        .deck_zones
        .iter()
        .find(|z| z.zone == "exclusion-zone")
        .or(m.deck_zones.first())
        .map(|z| z.id.clone())
        .unwrap_or_else(|| "Deck-All".into());
    for ((r, c), st) in tiles {
        if st.state == TileState::None {
            continue;
        }
        let oid = format!("{}_{r}_{c}", st.cls);
        objects.push(Object {
            id: oid.clone(),
            class: Some(if st.cls == "fire" { "flame" } else { "smoke" }.into()),
            ..Default::default()
        });
        let f = fact("in", &oid, &deck);
        if st.state == TileState::Present {
            facts.push(f);
        } else {
            unc.push(Uncertain { f, point: false, kind: "tile", policy: None });
        }
    }
    let cls_of: HashMap<&str, Option<String>> = objects.iter().map(|o| (o.id.as_str(), obj_kind(o))).collect();
    for u in unc.iter_mut() {
        let sc = cls_of.get(u.f.1.as_str()).cloned().flatten();
        u.policy = m.fact_policy(&u.f.0, sc.as_deref());
    }
    if !rescued.is_empty() && m.rescued_existence_uncertain {
        let moved: Vec<Fact> =
            facts.iter().filter(|f| (f.0 == "in" || f.0 == "near") && rescued.contains(&f.1)).cloned().collect();
        for f in moved {
            if let Some(i) = facts.iter().position(|x| *x == f) {
                facts.remove(i);
            }
            unc.push(Uncertain { f, point: true, kind: "existence", policy: Some(false) });
        }
        for u in unc.iter_mut() {
            if (u.f.0 == "in" || u.f.0 == "near") && rescued.contains(&u.f.1) {
                u.kind = "existence";
                u.policy = Some(false);
            }
        }
    }
    Fused { frame: Frame { t, objects, facts, camera: Some(camera.to_string()) }, unc, helmets }
}
