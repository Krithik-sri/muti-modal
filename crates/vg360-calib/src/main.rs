//! `vg360-calib` — rig camera calibration from snapshots, AprilTags and the GA drawing.
//!
//!     vg360-calib calibrate --ga ga_deck.json --frames DIR --out OUT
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
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use vg360_calib::calibrate::Frames;
use vg360_calib::site::{calibrate_site, twin_cameras, Options};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn load_frames(dir: &Path) -> Result<BTreeMap<String, Frames>, String> {
    let mut out = BTreeMap::new();
    let mut cams: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    cams.sort();
    for c in cams {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&c)
            .map_err(|e| e.to_string())?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "bmp"))
            })
            .collect();
        files.sort();
        if files.is_empty() {
            continue;
        }
        let mut frames = vec![];
        let (mut w, mut h) = (0, 0);
        for f in &files {
            let g = image::open(f).map_err(|e| format!("{}: {e}", f.display()))?.to_luma8();
            if frames.is_empty() {
                (w, h) = (g.width() as usize, g.height() as usize);
            } else if (g.width() as usize, g.height() as usize) != (w, h) {
                return Err(format!("{}: size differs from the camera's other snapshots", f.display()));
            }
            frames.push(g.into_raw());
        }
        let name = c.file_name().unwrap().to_string_lossy().to_string();
        out.insert(name, Frames { w, h, frames });
    }
    if out.is_empty() {
        return Err(format!("{}: no camera folders with snapshots", dir.display()));
    }
    Ok(out)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: vg360-calib calibrate --ga ga_deck.json --frames DIR --out OUT [--no-ga-refine] [--min-person-px 48] [--lens lens.json] [--no-lens-estimate]\n       vg360-calib lens --frames DIR [--out DIR] [--curve]   (plumb-line lens estimate per camera; writes undistorted_<cam>.png, raw_<cam>.png)";
    let run = || -> Result<(), String> {
        match args.get(1).map(String::as_str) {
            Some("calibrate") => {
                let ga_p = arg(&args, "--ga").ok_or(usage)?;
                let ga: serde_json::Value =
                    serde_json::from_str(&std::fs::read_to_string(&ga_p).map_err(|e| format!("{ga_p}: {e}"))?)
                        .map_err(|e| format!("{ga_p}: {e}"))?;
                let frames_dir = arg(&args, "--frames").ok_or(usage)?;
                let frames = load_frames(Path::new(&frames_dir))?;
                let mounts: Vec<&str> = ga["camera_mounts"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|m| m["camera_id"].as_str()).collect())
                    .unwrap_or_default();
                for m in mounts.iter().filter(|m| !frames.contains_key(**m)) {
                    eprintln!("warning: GA mount {m} has no frames folder in {frames_dir}");
                }
                for c in frames.keys().filter(|c| !mounts.is_empty() && !mounts.contains(&c.as_str())) {
                    eprintln!("warning: frames folder {c} has no camera_mounts entry in the GA (its mast mark is not used)");
                }
                let out = PathBuf::from(arg(&args, "--out").ok_or(usage)?);
                std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
                let mut o = Options::default();
                o.ga_refine = !args.iter().any(|a| a == "--no-ga-refine");
                if let Some(p) = arg(&args, "--min-person-px") {
                    o.min_person_px = p.parse().map_err(|_| "--min-person-px: a number")?;
                }
                o.lens.estimate = !args.iter().any(|a| a == "--no-lens-estimate");
                if let Some(p) = arg(&args, "--lens") {
                    o.lens.file =
                        vg360_calib::lens::LensOpts::parse_file(&std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}"))?)
                            .map_err(|e| format!("{p}: {e}"))?;
                }
                let t0 = std::time::Instant::now();
                let s = calibrate_site(&ga, &frames, &o)?;
                let twin = twin_cameras(&s);
                std::fs::write(out.join("twin_cameras.json"), serde_json::to_string_pretty(&twin).unwrap())
                    .map_err(|e| e.to_string())?;
                std::fs::write(out.join("report.json"), serde_json::to_string_pretty(&s.report).unwrap())
                    .map_err(|e| e.to_string())?;
                for (cid, c) in &s.cameras {
                    // the background the tamper monitor compares live (raw, distorted) frames against
                    image::GrayImage::from_raw(c.cam.size.0, c.cam.size.1, c.median_raw.clone())
                        .ok_or("median size")?
                        .save(out.join(format!("reference_{cid}.png")))
                        .map_err(|e| e.to_string())?;
                    vg360_calib::overlay::camera_overlay(&c.median, &c.cam, &c.lines, &s.model)
                        .save(out.join(format!("overlay_{cid}.png")))
                        .map_err(|e| e.to_string())?;
                    let q = &c.record["calibration"];
                    eprintln!(
                        "[{cid}] {} · f {:.1} px · {} tags, corner RMS {} px · GA line match {} · coverage {} m²{}{}",
                        q["state"].as_str().unwrap_or(""),
                        c.cam.f,
                        q["quality"]["tags_in_fit"],
                        q["quality"]["tag_corner_rms_px"],
                        q["quality"]["match_ratio"],
                        c.record["coverage"]["coverage_m2"],
                        c.lens.status(),
                        q["quality"]["review_reasons"]
                            .as_array()
                            .filter(|a| !a.is_empty())
                            .map(|a| format!(" · review: {}", a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join("; ")))
                            .unwrap_or_default()
                    );
                }
                for u in &s.unlinked {
                    eprintln!("[{}] UNLINKED · {}", u.camera, u.reason);
                }
                let title = format!("{} {}", s.model.site, s.model.deck);
                std::fs::write(out.join("deck_coverage.svg"), vg360_calib::overlay::plan_svg(&s.model, &twin, &title))
                    .map_err(|e| e.to_string())?;
                eprintln!(
                    "deck: walkable {} m², covered {:.1} %, {} blind spot(s); {:.1} s -> {}",
                    s.site["walkable_m2"],
                    s.site["covered_fraction"].as_f64().unwrap_or(0.0) * 100.0,
                    s.site["blind_spots"].as_array().map(|a| a.len()).unwrap_or(0),
                    t0.elapsed().as_secs_f64(),
                    out.display()
                );
                Ok(())
            }
            Some("lens") => {
                let frames = load_frames(Path::new(&arg(&args, "--frames").ok_or(usage)?))?;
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
