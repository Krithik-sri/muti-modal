//! VG360 rig camera calibration — Rust port of `notebooks/vg360_rig_calibration` (the notebook stays the
//! reference and the place where the guard classifiers are trained with SAM and scored with MCC).
//!
//! | module | notebook section |
//! |---|---|
//! | [`geom`] | 1 geometry (K, R from yaw/pitch/roll, projection, ground homography) |
//! | [`lsd`], [`vp`] | 2 line segments (OpenCV-default LSD), temporal median; 3–4 vanishing points, camera from VPs |
//! | [`tags`] | 17 AprilTags: detection, IPPE, chained initialisation, joint bundle adjustment, checkpoints, quality gate |
//! | [`lm`] | `scipy.optimize.least_squares(loss="soft_l1")` |
//! | [`calibrate`] | `calibrate_with_tags` |
pub mod calibrate;
pub mod coverage;
pub mod ga;
pub mod geom;
pub mod guard;
pub mod lens;
pub mod lm;
pub mod lsd;
pub mod overlay;
pub mod refit;
pub mod site;
pub mod tags;
pub mod vectorise;
pub mod vp;
