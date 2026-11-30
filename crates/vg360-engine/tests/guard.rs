//! The camera guard on a knocked camera: a textured 768x448 scene, then the same scene shifted by 24 px
//! and rotated 1 degree. The guard must hold the alarm for its hold time, then report CAMERA MOVED with
//! analytics Compensated (the move is small), map points back to the reference, and recover after the
//! camera is put back. A covered lens must pause analytics.
use vg360_core::imageops::Rgb;
use vg360_engine::guard::{apply, CamGuard, GuardCfg, Mode};

fn scene(w: usize, h: usize, dx: f64, dy: f64, rot_deg: f64) -> Rgb {
    // deterministic texture: blocks, stripes and blobs (sampled through the inverse move)
    let (c, s) = (rot_deg.to_radians().cos(), rot_deg.to_radians().sin());
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    let mut data = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let (u, v) = (x as f64 - cx - dx, y as f64 - cy - dy);
            let (sx, sy) = (c * u + s * v + cx, -s * u + c * v + cy);
            let hsh = |a: i64, b: i64| ((a.wrapping_mul(73856093) ^ b.wrapping_mul(19349663)) & 0xff) as u8;
            let (bx, by) = ((sx / 23.0).floor() as i64, (sy / 17.0).floor() as i64);
            let base = hsh(bx, by);
            let ring = (((sx - 300.0).hypot(sy - 200.0) / 9.0) as i64 % 2) as u8 * 60;
            let v = base / 2 + ring + if ((sx as i64) / 41 + (sy as i64) / 29) % 3 == 0 { 50 } else { 0 };
            let i = (y * w + x) * 3;
            data[i] = v;
            data[i + 1] = v.wrapping_add(hsh(by, bx) / 4);
            data[i + 2] = 255 - v;
        }
    }
    Rgb { w, h, data }
}

#[test]
fn knocked_camera_is_compensated_then_recovers() {
    let (w, h) = (768, 448);
    let home = scene(w, h, 0.0, 0.0, 0.0);
    let knocked = scene(w, h, 24.0, -10.0, 1.0);
    let mut g = CamGuard::new("T", GuardCfg { every: 1, ref_frames: 3, ..Default::default() });
    let mut t = 0.0;
    for _ in 0..3 {
        assert!(!g.step(&home, t).reference_ready || t > 0.0);
        t += 0.2;
    }
    let o = g.step(&home, t);
    assert_eq!((o.label, o.mode), ("POSITION CORRECT", Mode::Aligned), "{o:?}");
    // knocked: the alarm waits for its hold time (3 s), analytics already compensate
    let mut seen_moved = None;
    for k in 0..25 {
        t += 0.2;
        let o = g.step(&knocked, t);
        assert_ne!(o.mode, Mode::Paused, "a small knock never pauses: {o:?}");
        if o.label == "CAMERA MOVED" && seen_moved.is_none() {
            seen_moved = Some(k);
            assert_eq!(o.mode, Mode::Compensated);
            assert!(!o.guidance.is_empty(), "the technician is told how to re-aim");
            let p = o.pose.unwrap();
            assert!((p.dx * w as f64 + 24.0).abs() < 4.0 || (p.dx * w as f64 - 24.0).abs() < 4.0, "measured shift {p:?}");
        }
    }
    let k = seen_moved.expect("CAMERA MOVED after the hold time");
    assert!(k >= 13, "raised only after ~3 s, at step {k}");
    // a reference point maps to where the knocked camera sees it, and back
    let (u, v) = apply(&g.ref_to_cur, 300.0, 200.0);
    let (x, y) = apply(&g.cur_to_ref, u, v);
    assert!((x - 300.0).abs() < 0.01 && (y - 200.0).abs() < 0.01);
    assert!((u - 300.0).hypot(v - 200.0) > 15.0, "the knock moved the point: ({u}, {v})");
    // put back: realigning, then correct after the OK hold
    let mut back = false;
    for _ in 0..20 {
        t += 0.2;
        let o = g.step(&home, t);
        back |= o.label == "POSITION CORRECT" && o.mode == Mode::Aligned;
    }
    assert!(back, "recovers after the camera is put back");
    // a covered lens pauses analytics after its hold (5 s)
    let black = Rgb { w, h, data: vec![3; w * h * 3] };
    let mut paused = false;
    for _ in 0..40 {
        t += 0.2;
        let o = g.step(&black, t);
        paused |= o.label == "CAMERA BLOCKED" && o.mode == Mode::Paused;
    }
    assert!(paused, "a blocked view pauses analytics");
}
