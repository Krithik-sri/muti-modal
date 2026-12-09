//! vg360-core: the VisionGuard360 neuro-symbolic cascade's symbolic half, in Rust, with no OpenVINO.
//!
//! Every function here is a port of the training notebook (`notebooks/vg360_train_export.ipynb`),
//! step for step, and is checked against it by golden vectors (`tests/golden`, `cargo test`):
//!
//! * [`decode`] — MiniYOLOX head decode + per-class greedy NMS (`detections`).
//! * [`geometry`] — integer symbol grounding at 2x scale and jitter certificates (the Lean-checked
//!   predicates `inZone`, `headOf`, `near`, `certInB`, `certNearB`; `proofs/`).
//! * [`deck`] — integer ground homography (foot pixel -> deck mm) and its exact jitter certificates
//!   (`proofs/DeckCerts.lean`), for calibrated cameras.
//! * [`adapter`] — boxes -> iogp-runtime frame + certificates (`iogp_frame`).
//! * [`filter`] — the soft symbolic filter (orphan hard hats down-weighted, weak persons rescued).
//! * [`states`] — calibrated three-valued PPE / fire-smoke states.
//! * [`fusion`] — certified facts + fused PPE + tiles, and the UNCERTAIN facts with routing policy.
//! * [`routing`] — Kleene three-valued routing: CERTAIN / DEFERRED per (rule, subject).
//! * [`imageops`] — Pillow-identical bilinear resize, crops and windows.
//! * [`motion`] — tile-delta motion and moved boxes.
//! * [`phone`] — phone possession per person (YOLOMIT hands -> PPC crops) as scored-choice answers.
//! * [`bundle`] — the exported model bundle.
pub mod adapter;
pub mod bundle;
pub mod deck;
pub mod decode;
pub mod filter;
pub mod fusion;
pub mod geometry;
pub mod imageops;
pub mod motion;
pub mod phone;
pub mod routing;
pub mod states;

pub use iogp_runtime;

pub const PERSON: usize = 0;
pub const HARDHAT: usize = 1;
pub const FORKLIFT: usize = 2;
/// model class index -> the catalog detector name the rules use
pub const DETECTOR_NAMES: [&str; 3] = ["person", "hardhat", "forklift"];
pub const CLASS_NAMES: [&str; 3] = ["Person", "Hardhat", "Forklift"];

/// Track / object id as the notebook makes it: first letter of the class, lower case, then the index.
pub fn obj_id(cls: usize, k: usize) -> String {
    format!("{}{k}", CLASS_NAMES[cls].chars().next().unwrap().to_ascii_lowercase())
}
