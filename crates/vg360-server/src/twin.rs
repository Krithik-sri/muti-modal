//! The Rig Twin (test_clifford's deck-plan editor, `vg360_twin: 1` JSON): cameras with their pose on the
//! deck (position, mount height, heading, tilt, field of view, resolution) and zones drawn on the plan with
//! the rules switched on for them. Applying a twin gives every configured camera that names a twin camera
//! (`twin_camera = "C5"` in site.toml) its deck model and the deck zones it watches, so `in` and `near` are
//! measured on the deck in millimetres (`vg360_core::deck`) instead of in image pixels.
use serde_json::{json, Value};
use std::collections::BTreeMap;
use vg360_engine::vg360_core::deck::deck_zone;
use vg360_engine::CameraSite;

/// Twin zone rule -> zone noun of the IOGP rules (iogp-editor's catalogue). Overridable in site.toml
/// (`[twin.zone_nouns]`).
pub fn default_nouns() -> BTreeMap<String, String> {
    [("red", "restricted-area"), ("height", "height-zone"), ("lift", "drop-zone")]
        .into_iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect()
}

pub struct Applied {
    pub sites: Vec<(String, CameraSite)>,
    pub cameras: usize,
    pub zones: usize,
    pub rules_on: usize,
    pub calibrations: Vec<(String, Value)>,
}

/// How a camera's twin zones are placed: as drawn (the twin's plan is the camera's), moved by a rigid
/// transform (θ, tx, ty) into the calibration's GA frame, or not at all (the plans do not agree).
#[derive(Clone, Copy, Debug)]
pub enum ZoneFrame {
    Twin,
    Moved([f64; 3]),
    Off,
}

/// `links`: (site camera name, twin camera id); `frames`: per site camera (missing: as drawn).
pub fn apply(
    twin: &Value,
    links: &[(String, String)],
    nouns: &BTreeMap<String, String>,
    frames: &BTreeMap<String, ZoneFrame>,
) -> Result<Applied, String> {
    let cams = vg360_geom::twin::cameras(twin)?;
    let zones = vg360_geom::twin::zones(twin);
    let mut out = Applied { sites: vec![], cameras: 0, zones: 0, rules_on: 0, calibrations: vec![] };
    out.rules_on = zones.iter().map(|z| z.rules.len()).sum();
    for (name, tid) in links {
        let Some(tc) = cams.iter().find(|c| &c.id == tid) else {
            return Err(format!("camera {name:?}: twin camera {tid:?} is not in the twin"));
        };
        if tc.lens.is_some() {
            return Err(format!("camera {name:?}: twin camera {tid:?} is a fisheye; deck grounding needs a pinhole camera"));
        }
        let mut zs = Vec::new();
        let frame = frames.get(name).copied().unwrap_or(ZoneFrame::Twin);
        for z in zones.iter().filter(|z| z.cameras.is_empty() || z.cameras.iter().any(|c| c == tid)) {
            let mv = |p: &[f64; 2]| match frame {
                ZoneFrame::Moved([th, tx, ty]) => {
                    [th.cos() * p[0] - th.sin() * p[1] + tx, th.sin() * p[0] + th.cos() * p[1] + ty]
                }
                _ => *p,
            };
            if matches!(frame, ZoneFrame::Off) {
                continue;
            }
            let poly: Vec<(i64, i64)> = z
                .polygon
                .iter()
                .map(|p| {
                    let q = mv(p);
                    ((q[0] * 1000.0).round() as i64, (q[1] * 1000.0).round() as i64)
                })
                .collect();
            for (k, noun) in z.rules.iter().filter_map(|r| nouns.get(r)).enumerate() {
                let id = if k == 0 { z.id.clone() } else { format!("{}-{noun}", z.id) };
                zs.push(deck_zone(&id, noun, &poly).map_err(|e| format!("twin zone {}: {e}", z.id))?);
            }
        }
        out.zones += zs.len();
        out.cameras += 1;
        out.calibrations.push((
            name.clone(),
            json!({"twin_camera": tid, "camera": tc.camera, "resolution": [tc.width, tc.height], "zones": zs.iter().map(|z| &z.id).collect::<Vec<_>>(),
                   "rms_px": tc.rms_px()}),
        ));
        out.sites.push((
            name.clone(),
            CameraSite { zones: zs, px_per_metre: None, camera: Some((tc.camera.clone(), (tc.width, tc.height))), lens: None },
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_rig_twin_applies_and_grounds_like_vg360_geom() {
        let twin: Value = serde_json::from_str(
            &std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden/rig_twin.json")).unwrap(),
        )
        .unwrap();
        let cams = vg360_geom::twin::cameras(&twin).unwrap();
        let pin: Vec<_> = cams.iter().filter(|c| c.lens.is_none()).collect();
        let links: Vec<(String, String)> = pin.iter().map(|c| (format!("site-{}", c.id), c.id.clone())).collect();
        let a = apply(&twin, &links, &default_nouns(), &BTreeMap::new()).unwrap();
        assert_eq!(a.cameras, pin.len());
        assert!(a.zones > 0, "the rig twin has zones with rules on");
        // the engine's integer deck map (aligned: identity compensation; 500 m reach) agrees with
        // vg360-geom's ground() to within 2 mm at 768x448 frames
        let mut checked = 0;
        for (name, site) in &a.sites {
            let (cam, (cw, ch)) = site.camera.as_ref().unwrap();
            let (sx, sy) = (768.0 / *cw as f64, 448.0 / *ch as f64);
            let m = vg360_engine::camera::deck_map(cam, sx, sy, &vg360_engine::guard::I3).unwrap();
            for (u, v) in [(384.0, 400.0), (100.0, 300.0), (700.0, 440.0), (384.0, 250.0)] {
                let g = cam.ground(u / sx, v / sy);
                let d = m.ground2((2.0 * u) as i64, (2.0 * v) as i64);
                match (g, d) {
                    (Some(g), Some((x, y))) => {
                        assert!(
                            (x as f64 / 1000.0 - g[0]).abs() < 0.002 && (y as f64 / 1000.0 - g[1]).abs() < 0.002,
                            "{name} ({u}, {v}): {x} {y} vs {g:?}"
                        );
                        checked += 1;
                    }
                    (None, None) => {}
                    other => panic!("{name} ({u}, {v}): horizon disagrees {other:?}"),
                }
            }
        }
        assert!(checked >= 10, "{checked} points checked");
    }

    /// The pinned vg360-geom parses twins strictly: each of these is an error with its reason, not a panic.
    #[test]
    fn a_bad_twin_is_an_error() {
        let twin: Value = serde_json::from_str(
            &std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden/rig_twin.json")).unwrap(),
        )
        .unwrap();
        let id = twin["cameras"][0]["id"].as_str().unwrap().to_string();
        let links = vec![("site-cam".to_string(), id)];
        for (k, bad, why) in [
            ("res", json!("0x720"), "zero side"),
            ("fov", json!(5.0), "fov"),
            ("pitch", json!(120.0), "pitch"),
            ("calibration_points", json!([{"world": [1.0], "predicted_px": [1.0, 2.0]}]), "calibration_points"),
        ] {
            let mut t = twin.clone();
            t["cameras"][0][k] = bad;
            t["cameras"][0].as_object_mut().unwrap().remove("lens");
            let e = apply(&t, &links, &default_nouns(), &BTreeMap::new()).err().unwrap_or_else(|| panic!("{k}: accepted"));
            assert!(e.contains(why), "{k}: {e}");
        }
        assert!(apply(&json!({"vg360_twin": 2}), &links, &default_nouns(), &BTreeMap::new()).is_err());
    }
}
