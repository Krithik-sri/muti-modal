//! vg360-engine: the VG360 cascade on the CPU through OpenVINO.
//!
//! * [`frame::FramePipeline`] — one 128x128 frame: gray detector -> soft symbolic filter -> PPE colour crops
//!   -> overlapping fire/smoke windows (motion-gated per camera) -> fusion -> three-valued routing.
//! * [`camera::CameraPipeline`] — camera resolution: tile-delta regions + tamserve-boxes ByteTrack, PPE per
//!   track, staggered tiles, and a stateful iogp-runtime per camera (durations, grace, cooldown, proofs).
//!
//! OpenVINO's C library is loaded at run time (openvino crate, `runtime-linking`): put its folder on
//! `LD_LIBRARY_PATH` or set `OPENVINO_INSTALL_DIR` (the pip wheel's `openvino/libs` works).
pub mod camera;
pub mod fall;
pub mod frame;
pub mod guard;
pub mod lens;
pub mod models;
pub mod ov;
pub mod phone;

pub use camera::{deck_homography, CameraPipeline, CameraResult, CameraSite};
pub use frame::{FramePipeline, FrameResult, Shared};
pub use guard::{CompLimits, GuardCfg, GuardOut, Mode};
pub use vg360_core;
pub use vg360_core::bundle::Bundle;

/// Load a bundle directory into both pipelines (they share the PPE and fire models).
pub fn load(dir: impl AsRef<std::path::Path>, threads: Option<usize>) -> ov::Result<(FramePipeline, CameraPipeline)> {
    load_with(dir, threads, None)
}

/// As [`load`], with the bundle's iogp-editor `config.json` replaced by `config` (e.g. a newer export
/// with approvals; its zone nouns and predicates must be ones the bundle's models ground).
pub fn load_with(
    dir: impl AsRef<std::path::Path>,
    threads: Option<usize>,
    config: Option<&std::path::Path>,
) -> ov::Result<(FramePipeline, CameraPipeline)> {
    let mut b = Bundle::load(dir)?;
    if let Some(c) = config {
        // an absolute path: Bundle::path joins it as is
        b.config = std::path::absolute(c).map_err(|e| format!("{}: {e}", c.display()))?.display().to_string();
    }
    let cam = CameraPipeline::new(&b, threads)?;
    Ok((FramePipeline::new(Shared::load(b, threads)?)?, cam))
}
