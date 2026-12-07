//! `vg360-calib` — rig camera calibration from snapshots, AprilTags and the GA drawing.
//!
//!     vg360-calib calibrate --ga ga_deck.json --frames DIR --out OUT
//!
//! DIR holds one folder per camera (named as the GA's `camera_mounts[].camera_id`) with a few gray or
//! colour snapshots each (people drop out of their temporal median). OUT receives `twin_cameras.json`
//! (every camera PROPOSED or NEEDS_REVIEW, to be confirmed by an HSE engineer in the console),
//! `overlay_<camera>.png`, `reference_<camera>.png` (the background the tamper monitor compares live
//! frames with), `deck_coverage.svg` and `report.json`.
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
    let usage = "usage: vg360-calib calibrate --ga ga_deck.json --frames DIR --out OUT [--no-ga-refine] [--min-person-px 48]";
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
                let t0 = std::time::Instant::now();
                let s = calibrate_site(&ga, &frames, &o)?;
                let twin = twin_cameras(&s);
                std::fs::write(out.join("twin_cameras.json"), serde_json::to_string_pretty(&twin).unwrap())
                    .map_err(|e| e.to_string())?;
                std::fs::write(out.join("report.json"), serde_json::to_string_pretty(&s.report).unwrap())
                    .map_err(|e| e.to_string())?;
                for (cid, c) in &s.cameras {
                    // the background the tamper monitor compares live frames against
                    image::GrayImage::from_raw(c.cam.size.0, c.cam.size.1, c.median.clone())
                        .ok_or("median size")?
                        .save(out.join(format!("reference_{cid}.png")))
                        .map_err(|e| e.to_string())?;
                    vg360_calib::overlay::camera_overlay(&c.median, &c.cam, &c.lines, &s.model)
                        .save(out.join(format!("overlay_{cid}.png")))
                        .map_err(|e| e.to_string())?;
                    let q = &c.record["calibration"];
                    eprintln!(
                        "[{cid}] {} · f {:.1} px · {} tags, corner RMS {} px · GA line match {} · coverage {} m²{}",
                        q["state"].as_str().unwrap_or(""),
                        c.cam.f,
                        q["quality"]["tags_in_fit"],
                        q["quality"]["tag_corner_rms_px"],
                        q["quality"]["match_ratio"],
                        c.record["coverage"]["coverage_m2"],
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
            _ => Err(usage.into()),
        }
    };
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2);
    }
}
