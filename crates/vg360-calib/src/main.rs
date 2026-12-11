//! `vg360-calib` — rig camera calibration from snapshots, AprilTags and the GA drawing.
//!
//!     vg360-calib calibrate --ga ga_deck.json --frames DIR --out OUT
//!     vg360-calib ga-vectorise --drawing ga.png --mounts mounts.json --out ga_deck.json [--check check.png]
//!
//! DIR holds one folder per camera (named as the GA's `camera_mounts[].camera_id`) with a few gray or
//! colour snapshots each (people drop out of their temporal median). OUT receives `twin_cameras.json`
//! (every camera PROPOSED or NEEDS_REVIEW, to be confirmed by an HSE engineer in the console),
//! `overlay_<camera>.png`, `reference_<camera>.png` (the background the tamper monitor compares live
//! frames with: the RAW median, not the undistorted one), `deck_coverage.svg` and `report.json`.
//!
//! Radial lens distortion: `--lens FILE` (`{"CAM-01": {"k1": -0.2, "k2": 0}, "default": {...}}`, OpenCV
//! units) or, by default, a per-camera plumb-line estimate (`--no-lens-estimate` switches it off).
//! `vg360-calib lens --frames DIR [--out DIR] [--curve]` runs just that estimate and writes the undistorted and raw medians.
use std::path::{Path, PathBuf};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: vg360-calib calibrate --ga ga_deck.json --frames DIR --out OUT [--no-ga-refine] [--min-person-px 48] [--lens lens.json] [--no-lens-estimate]\n       vg360-calib refit --dir CURRENT --camera ID --frames DIR --ga ga.json --out OUT [--fix-focal]   (re-solve one moved camera against the permanent tags)
       vg360-calib lens --frames DIR [--out DIR] [--curve]   (plumb-line lens estimate per camera; writes undistorted_<cam>.png, raw_<cam>.png)\n       vg360-calib ga-vectorise --drawing GA.png --mounts MOUNTS.json --out GA_DECK.json [--check CHECK.png] [--no-deskew]   (GA sheet -> vg360.ga-deck/v1)";
    let run = || -> Result<(), String> {
        match args.get(1).map(String::as_str) {
            Some("calibrate") => vg360_calib::site::cli(&args[2..]),
            Some("refit") => vg360_calib::refit::cli(&args[2..]),
            Some("ga-vectorise") => vg360_calib::vectorise::cli(&args[2..]),
            Some("lens") => {
                let frames = vg360_calib::site::load_frames(Path::new(&arg(&args, "--frames").ok_or(usage)?))?;
                let out = arg(&args, "--out").map(PathBuf::from);
                if let Some(o) = &out {
                    std::fs::create_dir_all(o).map_err(|e| e.to_string())?;
                }
                for (cid, f) in &frames {
                    let refs: Vec<&[u8]> = f.frames.iter().map(|v| v.as_slice()).collect();
                    let raw = vg360_calib::vp::temporal_median(&refs);
                    let fit = vg360_calib::lens::estimate_plumb(&raw, f.w, f.h);
                    let und = vg360_calib::lens::undistort_gray(&raw, f.w, f.h, fit.kd1, 0.0);
                    // f from the vanishing points of the straightened median, to quote k1 in OpenCV units
                    let lines = vg360_calib::vp::lsd_lines(&und, f.w, f.h);
                    let vps = vg360_calib::vp::find_vanishing_points(&lines, 4, 3000, 1.5, 0.05, 0);
                    let fv = vg360_calib::vp::camera_from_vps(&vps, &lines, (f.w as u32, f.h as u32), None).f;
                    let cv = if fv.is_finite() && fv > 0.3 * f.w as f64 && fv < 4.0 * f.w as f64 {
                        let (k1, _) = vg360_calib::lens::kd_to_cv(fit.kd1, 0.0, fv, f.w, f.h);
                        format!(" · VP f {fv:.0} px -> k1 {k1:+.3} (OpenCV)")
                    } else {
                        " · no VP focal: k1 in OpenCV units needs f".to_string()
                    };
                    println!(
                        "{cid} k1_d {:+.3} (half-diagonal {:.1} px units){} score gain {:+.1} %{cv}",
                        fit.kd1,
                        vg360_calib::lens::half_diag(f.w, f.h),
                        if fit.accepted() { "" } else { " [rejected: lens none]" },
                        fit.gain() * 100.0
                    );
                    if args.iter().any(|a| a == "--curve") {
                        let c: Vec<String> = fit.curve.iter().map(|(k, s)| format!("{k:+.3}:{:.4}", s)).collect();
                        println!("    score curve (k1_d:score) {}", c.join(" "));
                    }
                    if let Some(o) = &out {
                        let save = |name: String, g: Vec<u8>| -> Result<(), String> {
                            image::GrayImage::from_raw(f.w as u32, f.h as u32, g)
                                .ok_or("size")?
                                .save(o.join(name))
                                .map_err(|e| e.to_string())
                        };
                        save(format!("undistorted_{cid}.png"), und)?;
                        save(format!("raw_{cid}.png"), raw)?;
                    }
                }
                Ok(())
            }
            _ => Err(usage.into()),
        }
    };
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2);
    }
}
