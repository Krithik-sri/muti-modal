//! Calibrated three-valued states of the colour classifiers (notebook 12d).
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// numpy `softmax_np(z / T)` in f32.
pub fn softmax_t(z: &[f32], t: f64) -> Vec<f32> {
    let t = t as f32;
    let zz: Vec<f32> = z.iter().map(|v| v / t).collect();
    let m = zz.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = zz.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeadCal {
    #[serde(rename = "T")]
    pub t: f64,
    pub tau: BTreeMap<String, f64>,
    #[serde(default)]
    pub mcc: BTreeMap<String, f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tri {
    No,
    Yes,
    Unknown,
}
impl Tri {
    pub fn as_str(&self) -> &'static str {
        match self {
            Tri::No => "no",
            Tri::Yes => "yes",
            Tri::Unknown => "unknown",
        }
    }
}

fn argmax(p: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..p.len() {
        if p[i] > p[best] {
            best = i;
        }
    }
    best
}

/// heads are `[no, yes, unknown]`
pub fn ppe_state(p: &[f32], cal: &HeadCal) -> Tri {
    if argmax(p) == 2 {
        return Tri::Unknown;
    }
    if p[0] as f64 >= cal.tau["no"] {
        return Tri::No;
    }
    if p[1] as f64 >= cal.tau["yes"] {
        return Tri::Yes;
    }
    Tri::Unknown
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TileState {
    None,
    Present,
    Uncertain,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tile {
    /// "fire" | "smoke" | "none"
    pub cls: String,
    pub state: TileState,
    pub p: f32,
}

/// heads are `[none, fire, smoke]`
pub fn tile_state(p: &[f32], cal: &HeadCal, unc_ratio: f64) -> Tile {
    let names = [(1usize, "fire"), (2, "smoke")];
    for (ci, nm) in names {
        if p[ci] as f64 >= cal.tau[nm] {
            return Tile { cls: nm.into(), state: TileState::Present, p: p[ci] };
        }
    }
    for (ci, nm) in names {
        if p[ci] as f64 >= unc_ratio * cal.tau[nm] {
            return Tile { cls: nm.into(), state: TileState::Uncertain, p: p[ci] };
        }
    }
    Tile { cls: "none".into(), state: TileState::None, p: p[1].max(p[2]) }
}
