//! What the HSE engineer checks before confirming a calibration (notebook section 9): each camera's
//! background with its detected lines (red) and the GA drawing projected through the calibration (green),
//! and the deck plan with every camera's coverage, overlaps and blind spots (SVG).
use crate::ga::Model;
use crate::geom::{Cam, V3};
use serde_json::Value;
use std::fmt::Write;

fn put(img: &mut image::RgbImage, x: i64, y: i64, c: [u8; 3]) {
    if x >= 0 && y >= 0 && (x as u32) < img.width() && (y as u32) < img.height() {
        img.put_pixel(x as u32, y as u32, image::Rgb(c));
    }
}

fn line(img: &mut image::RgbImage, a: (f64, f64), b: (f64, f64), c: [u8; 3]) {
    let n = ((b.0 - a.0).abs().max((b.1 - a.1).abs()).ceil() as usize).clamp(1, 20_000);
    for i in 0..=n {
        let t = i as f64 / n as f64;
        put(img, (a.0 + (b.0 - a.0) * t).round() as i64, (a.1 + (b.1 - a.1) * t).round() as i64, c);
    }
}

/// Segment clipped to depth ≥ `znear` in front of the camera.
fn clip_near(p: &V3, q: &V3, cam: &Cam, znear: f64) -> Option<(V3, V3)> {
    let (z0, z1) = ((cam.r * (p - cam.c))[2], (cam.r * (q - cam.c))[2]);
    if z0 < znear && z1 < znear {
        return None;
    }
    if z0 < znear {
        return Some((p + (q - p) * ((znear - z0) / (z1 - z0)), *q));
    }
    if z1 < znear {
        return Some((*p, q + (p - q) * ((znear - z1) / (z0 - z1))));
    }
    Some((*p, *q))
}

pub fn camera_overlay(median: &[u8], cam: &Cam, lines: &[[f64; 4]], model: &Model) -> image::RgbImage {
    let (w, h) = (cam.size.0, cam.size.1);
    let mut img = image::RgbImage::from_fn(w, h, |x, y| {
        let v = median[(y * w + x) as usize];
        image::Rgb([v, v, v])
    });
    for s in lines {
        line(&mut img, (s[0], s[1]), (s[2], s[3]), [230, 40, 40]);
    }
    for (p, q) in &model.lines {
        if let Some((a, b)) = clip_near(p, q, cam, 0.5) {
            let (ua, _) = cam.project(&a);
            let (ub, _) = cam.project(&b);
            if ua.iter().chain(ub.iter()).all(|v| v.is_finite() && v.abs() < 1e5) {
                line(&mut img, (ua[0], ua[1]), (ub[0], ub[1]), [60, 220, 60]);
            }
        }
    }
    img
}

const PALETTE: [&str; 8] = ["#2f80ed", "#27ae60", "#9b51e0", "#f2994a", "#00a3b4", "#c79a00", "#e0529c", "#6d4c41"];

fn ring_path(geom: &Value, tx: &dyn Fn(f64, f64) -> (f64, f64)) -> String {
    let polys: Vec<&Value> = match geom["type"].as_str() {
        Some("Polygon") => vec![&geom["coordinates"]],
        Some("MultiPolygon") => geom["coordinates"].as_array().map(|a| a.iter().collect()).unwrap_or_default(),
        _ => vec![],
    };
    let mut d = String::new();
    for p in polys {
        for ring in p.as_array().into_iter().flatten() {
            for (i, q) in ring.as_array().into_iter().flatten().enumerate() {
                let (x, y) = tx(q[0].as_f64().unwrap_or(0.0), q[1].as_f64().unwrap_or(0.0));
                let _ = write!(d, "{}{x:.1},{y:.1} ", if i == 0 { "M" } else { "L" });
            }
            d.push_str("Z ");
        }
    }
    d
}

/// Deck plan (SVG): outline, equipment, each camera's FOV coverage and position, blind spots.
pub fn plan_svg(model: &Model, twin: &Value, title: &str) -> String {
    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in &model.outline {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    let cams = twin["cameras"].as_object().cloned().unwrap_or_default();
    for c in cams.values() {
        let p = &c["calibration"]["extrinsics"]["position_m"];
        let (x, y) = (p[0].as_f64().unwrap_or(0.0), p[1].as_f64().unwrap_or(0.0));
        x0 = x0.min(x - 1.0);
        y0 = y0.min(y - 1.0);
        x1 = x1.max(x + 1.0);
        y1 = y1.max(y + 1.0);
    }
    let (ppm, m, legend) = (18.0, 40.0, 300.0);
    let (wpx, hpx) = ((x1 - x0) * ppm + 2.0 * m, (y1 - y0) * ppm + 2.0 * m);
    let tx = move |x: f64, y: f64| (m + (x - x0) * ppm, hpx - m - (y - y0) * ppm);
    let mut s = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {:.0} {:.0}" font-family="system-ui,sans-serif" font-size="12"><defs><pattern id="blind" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="8" height="8" fill="#ef9a9a" fill-opacity="0.35"/><line x1="0" y1="0" x2="0" y2="8" stroke="#b71c1c" stroke-width="2"/></pattern></defs><rect width="100%" height="100%" fill="#f7f7f4"/>"##,
        wpx + legend,
        hpx
    );
    let poly = |pts: &[[f64; 2]]| {
        pts.iter()
            .map(|p| {
                let (x, y) = tx(p[0], p[1]);
                format!("{x:.1},{y:.1}")
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let _ = write!(s, r##"<polygon points="{}" fill="#e9e6dc" stroke="#333" stroke-width="2"/>"##, poly(&model.outline));
    for (i, (cid, c)) in cams.iter().enumerate() {
        let col = PALETTE[i % PALETTE.len()];
        let _ = write!(
            s,
            r#"<path d="{}" fill="{col}" fill-opacity="0.22" fill-rule="evenodd" stroke="{col}" stroke-width="1.2"><title>{cid} coverage</title></path>"#,
            ring_path(&c["coverage"]["fov_polygon_plan_m"], &tx)
        );
    }
    for f in &model.footprints {
        let _ = write!(
            s,
            r##"<polygon points="{}" fill="#b9b4a6" stroke="#555" stroke-width="1"><title>{} ({:.1} m)</title></polygon>"##,
            poly(&f.polygon),
            f.name,
            f.height_m
        );
    }
    for z in twin["site"]["zones"].as_array().into_iter().flatten() {
        let pts: Vec<String> = z["polygon_m"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|q| {
                let (x, y) = tx(q[0].as_f64().unwrap_or(0.0), q[1].as_f64().unwrap_or(0.0));
                format!("{x:.1},{y:.1}")
            })
            .collect();
        let _ = write!(
            s,
            r##"<polygon points="{}" fill="#fb8c00" fill-opacity="0.18" stroke="#e65100" stroke-width="2" stroke-dasharray="6 3"><title>zone {} {} ({})</title></polygon>"##,
            pts.join(" "),
            z["id"].as_str().unwrap_or(""),
            z["name"].as_str().unwrap_or(""),
            z["rules"]
        );
    }
    for b in twin["site"]["blind_spots"].as_array().into_iter().flatten() {
        let _ = write!(
            s,
            r##"<path d="{}" fill="url(#blind)" fill-rule="evenodd" stroke="#b71c1c" stroke-width="1.5"><title>blind spot {} m²</title></path>"##,
            ring_path(&b["polygon"], &tx),
            b["area_m2"]
        );
    }
    for (i, (cid, c)) in cams.iter().enumerate() {
        let col = PALETTE[i % PALETTE.len()];
        let e = &c["calibration"]["extrinsics"];
        let (x, y) = tx(e["position_m"][0].as_f64().unwrap_or(0.0), e["position_m"][1].as_f64().unwrap_or(0.0));
        let yaw = e["yaw_deg"].as_f64().unwrap_or(0.0).to_radians();
        let (dx, dy) = (yaw.cos() * 22.0, -yaw.sin() * 22.0);
        let state = c["calibration"]["state"].as_str().unwrap_or("");
        let _ = write!(
            s,
            r##"<line x1="{x:.1}" y1="{y:.1}" x2="{:.1}" y2="{:.1}" stroke="{col}" stroke-width="3"/><circle cx="{x:.1}" cy="{y:.1}" r="6" fill="{col}" stroke="#fff" stroke-width="2"/><text x="{:.1}" y="{:.1}" font-weight="700" fill="#222">{cid}</text><text x="{:.1}" y="{:.1}" fill="#555" font-size="10">{state}</text>"##,
            x + dx,
            y + dy,
            x + 9.0,
            y - 8.0,
            x + 9.0,
            y + 4.0
        );
    }
    let st = &twin["site"];
    let lx = wpx + 10.0;
    let _ = write!(s, r##"<text x="{lx}" y="30" font-size="16" font-weight="700">{}</text>"##, title);
    let lines = [
        format!("walkable {} m²", st["walkable_m2"]),
        format!("covered {:.1} %", st["covered_fraction"].as_f64().unwrap_or(0.0) * 100.0),
        format!("2+ cameras {:.1} %", st["multi_covered_fraction"].as_f64().unwrap_or(0.0) * 100.0),
        format!("{} blind spot(s)", st["blind_spots"].as_array().map(|a| a.len()).unwrap_or(0)),
    ];
    for (i, l) in lines.iter().enumerate() {
        let _ = write!(s, r#"<text x="{lx}" y="{}">{l}</text>"#, 56.0 + 18.0 * i as f64);
    }
    for (i, (cid, c)) in cams.iter().enumerate() {
        let col = PALETTE[i % PALETTE.len()];
        let y = 150.0 + 20.0 * i as f64;
        let _ = write!(
            s,
            r#"<rect x="{lx}" y="{}" width="12" height="12" fill="{col}" fill-opacity="0.5" stroke="{col}"/><text x="{}" y="{}">{cid}: {} m²</text>"#,
            y - 10.0,
            lx + 18.0,
            y,
            c["coverage"]["coverage_m2"]
        );
    }
    let y = 160.0 + 20.0 * cams.len() as f64;
    let _ = write!(
        s,
        r##"<rect x="{lx}" y="{}" width="12" height="12" fill="url(#blind)" stroke="#b71c1c"/><text x="{}" y="{}">blind spot (walkable, no camera)</text></svg>"##,
        y - 10.0,
        lx + 18.0,
        y
    );
    s
}
