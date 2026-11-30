//! Crisp per-frame rule evaluation (the notebook's `iogp_eval_frame`, a mirror of iogp-runtime's
//! `reference::Engine::holds` without durations / smoothing / the alert machine) and the three-valued
//! routing step (`route`): CERTAIN if a decision is identical for every setting of the uncertain facts,
//! else DEFERRED, resolved by the rule's policy.
use crate::adapter::Fact;
use crate::fusion::Uncertain;
use iogp_runtime::reference::Frame;
use iogp_runtime::{Entity, NounKind, Rule, Scope};
use serde::Serialize;
use std::collections::{BTreeSet, HashMap, HashSet};

pub type Decided = BTreeSet<(String, String)>;

fn type_key(e: &Entity) -> String {
    match &e.kind {
        NounKind::Class { detector, .. } => format!("class:{detector}"),
        NounKind::Zone => format!("zone:{}", e.noun),
        NounKind::Signal { .. } => format!("signal:{}", e.noun),
        _ => "none".into(),
    }
}

/// Index of one frame's objects (by type, camera), reused for every fact set routing tries.
pub struct World<'a> {
    by_type: HashMap<String, Vec<&'a str>>,
    cam: HashMap<&'a str, &'a str>,
}

impl<'a> World<'a> {
    pub fn new(f: &'a Frame) -> World<'a> {
        let mut by_type: HashMap<String, Vec<&str>> = HashMap::new();
        let mut cam = HashMap::new();
        for o in &f.objects {
            if let Some(c) = &o.class {
                by_type.entry(format!("class:{c}")).or_default().push(&o.id);
            }
            if let Some(z) = &o.zone {
                by_type.entry(format!("zone:{z}")).or_default().push(&o.id);
            }
            if let Some(s) = &o.signal {
                by_type.entry(format!("signal:{s}")).or_default().push(&o.id);
            }
            if let Some(c) = o.camera.as_deref().or(f.camera.as_deref()) {
                cam.insert(o.id.as_str(), c);
            }
        }
        World { by_type, cam }
    }
    fn cands(&self, e: &Entity) -> Vec<&'a str> {
        let mut v = self.by_type.get(&type_key(e)).cloned().unwrap_or_default();
        if let Some(n) = &e.instance {
            v.retain(|x| x == n);
        }
        if let Some(c) = &e.camera {
            v.retain(|x| self.cam.get(x).is_some_and(|k| k == c));
        }
        v
    }

    /// Every (rule, subject) the rules derive from `facts`.
    pub fn eval(&self, facts: &HashSet<(&str, &str, &str)>, rules: &[Rule]) -> Decided {
        let has = |r: &str, a: &str, b: &str| facts.contains(&(r, a, b));
        let mut out = Decided::new();
        for r in rules {
            let ent: HashMap<&str, &Entity> = r.entities.iter().map(|e| (e.var.as_str(), e)).collect();
            let outer: Vec<&Entity> = r.entities.iter().filter(|e| e.scope == Scope::Outer).collect();
            let mut binds: Vec<HashMap<&str, &str>> = vec![HashMap::new()];
            for e in &outer {
                let cs = self.cands(e);
                let mut nb = Vec::with_capacity(binds.len() * cs.len());
                for b in &binds {
                    for x in &cs {
                        let mut b2 = b.clone();
                        b2.insert(e.var.as_str(), *x);
                        nb.push(b2);
                    }
                }
                binds = nb;
            }
            for b in binds {
                let ok = r.conditions.iter().all(|c| {
                    let rel = c.kind.relation();
                    let (s, o) = (ent[c.subject.as_str()], ent[c.object.as_str()]);
                    let v = match s.min_count {
                        Some(k) if k > 0 => {
                            let ob = b[c.object.as_str()];
                            self.cands(s).iter().filter(|x| has(rel, x, ob)).count() >= k as usize
                        }
                        _ if o.scope != Scope::Outer => {
                            let sb = b[c.subject.as_str()];
                            self.cands(o).iter().any(|x| has(rel, sb, x))
                        }
                        _ => has(rel, b[c.subject.as_str()], b[c.object.as_str()]),
                    };
                    v != c.negated
                });
                if ok {
                    let subj = match &r.alert.subject {
                        Some(sv) => b[sv.as_str()].to_string(),
                        None => outer
                            .iter()
                            .find(|e| matches!(e.kind, NounKind::Zone))
                            .map(|e| b[e.var.as_str()].to_string())
                            .unwrap_or_else(|| "scene".into()),
                    };
                    out.insert((r.id.clone(), subj));
                }
            }
        }
        out
    }
}

/// `iogp_eval_frame(frame, rules)`
pub fn eval_frame(f: &Frame, rules: &[Rule]) -> Decided {
    let w = World::new(f);
    w.eval(&keys(f.facts.iter()), rules)
}

fn keys<'a>(it: impl Iterator<Item = &'a Fact>) -> HashSet<(&'a str, &'a str, &'a str)> {
    it.map(|f| (f.0.as_str(), f.1.as_str(), f.2.as_str())).collect()
}

#[derive(Clone, Debug, Serialize)]
pub struct Decision {
    /// what the policy-resolved frame raises (sent on to the runtime)
    pub raised: Decided,
    /// identical for every setting of the uncertain facts
    pub certain: Decided,
    /// the point estimate (uncertain facts at their measured value)
    pub point: Decided,
    pub deferred: Decided,
    /// deferred and kept silent by a `hold` policy
    pub held: Decided,
    /// deferred and raised by a `raise` policy
    pub fail_safe: Decided,
    /// the frame (policy-resolved facts, sorted) for iogp-runtime
    #[serde(skip)]
    pub runtime_frame: Frame,
    /// true when there were more uncertain facts than `route_cap` (nothing counted as certain)
    pub capped: bool,
}

pub fn route(frame: &Frame, unc: &[Uncertain], rules: &[Rule], cap: usize) -> Decision {
    let w = World::new(frame);
    let base: BTreeSet<&Fact> = frame.facts.iter().collect();
    let ev = |extra: Vec<&Fact>| -> Decided { w.eval(&keys(base.iter().copied().chain(extra)), rules) };
    let resolved_extra: Vec<&Fact> = unc.iter().filter(|u| u.policy.unwrap_or(u.point)).map(|u| &u.f).collect();
    let point_extra: Vec<&Fact> = unc.iter().filter(|u| u.point).map(|u| &u.f).collect();
    let raised = ev(resolved_extra.clone());
    let point = ev(point_extra);
    let n = unc.len();
    let (certain, possible, capped) = if n <= cap {
        let mut certain: Option<Decided> = None;
        let mut possible = Decided::new();
        for m in 0u32..(1u32 << n) {
            let d = ev(unc.iter().enumerate().filter(|(k, _)| (m >> k) & 1 == 1).map(|(_, u)| &u.f).collect());
            possible.extend(d.iter().cloned());
            certain = Some(match certain {
                None => d,
                Some(c) => c.intersection(&d).cloned().collect(),
            });
        }
        (certain.unwrap_or_default(), possible, false)
    } else {
        (Decided::new(), raised.union(&point).cloned().collect(), true)
    };
    let deferred: Decided = possible.difference(&certain).cloned().collect();
    let held = deferred.difference(&raised).cloned().collect();
    let fail_safe = raised.intersection(&deferred).cloned().collect();
    let mut resolved: BTreeSet<Fact> = base.iter().map(|f| (*f).clone()).collect();
    resolved.extend(resolved_extra.into_iter().cloned());
    let runtime_frame = Frame { facts: resolved.into_iter().collect(), ..frame.clone() };
    Decision { raised, certain, point, deferred, held, fail_safe, runtime_frame, capped }
}
