//! Soft symbolic filter (notebook 12f): orphan hard hats are kept, flagged and down-weighted; weak persons
//! are boosted by a hard hat on their head (here) or by a hi-vis vest seen in the colour crop (pipeline).
use crate::decode::Det;
use crate::geometry::head_of;
use crate::{FORKLIFT, HARDHAT, PERSON};

pub struct Filtered {
    pub persons: Vec<Det>,
    pub hardhats: Vec<Det>,
    pub forklifts: Vec<Det>,
    /// weak persons not boosted yet (a vest in the colour crop may still rescue them)
    pub rest: Vec<Det>,
}

pub fn soft_symbolic_filter(dets: &[Det], taus: &[f64; 3], boost_ratio: f64, orphan_penalty: f32) -> Filtered {
    let s = |d: &Det| d.score as f64;
    let hardhats: Vec<Det> = dets.iter().filter(|d| d.cls == HARDHAT && s(d) >= taus[HARDHAT]).cloned().collect();
    let mut persons: Vec<Det> = dets.iter().filter(|d| d.cls == PERSON && s(d) >= taus[PERSON]).cloned().collect();
    let weak: Vec<Det> =
        dets.iter().filter(|d| d.cls == PERSON && taus[PERSON] * boost_ratio <= s(d) && s(d) < taus[PERSON]).cloned().collect();
    let mut rest = Vec::new();
    for mut p in weak {
        if hardhats.iter().any(|h| head_of(&h.b, &p.b)) {
            p.boosted = Some("hardhat");
            persons.push(p);
        } else {
            rest.push(p);
        }
    }
    let mut hardhats = hardhats;
    for h in hardhats.iter_mut() {
        if !persons.iter().any(|p| head_of(&h.b, &p.b)) {
            h.orphan = true;
            h.score *= orphan_penalty;
        }
    }
    let forklifts = dets.iter().filter(|d| d.cls == FORKLIFT && s(d) >= taus[FORKLIFT]).cloned().collect();
    Filtered { persons, hardhats, forklifts, rest }
}
