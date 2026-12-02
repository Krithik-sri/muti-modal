//! The camera guard on a knocked camera: a textured 768x448 scene, then the same scene shifted by 24 px
//! and rotated 1 degree. The guard must hold the alarm for its hold time, then report CAMERA MOVED with
//! analytics Compensated (the move is small), map points back to the reference, and recover after the
//! camera is put back. A covered lens must pause analytics. Then the fixes ported from test_clifford's
//! `vg360-pipeline` (tests/compensation.rs): a failed tick keeps the last good compensation, a rotated box
//! is not inflated, analytics stay suspended after Blocked / ViewLost / a stall until the guard confirms the
//! view, and `reset_reference` captures a new reference.
use vg360_core::imageops::Rgb;
use vg360_engine::guard::{apply, to_reference, CamGuard, GuardCfg, Mode, I3};
use vg360_guard::config::{BLOCKED_HOLD, LOST_HOLD, OK_HOLD};
use vg360_guard::policy::Status;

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

const W: usize = 768;
const H: usize = 448;

fn home() -> Rgb {
    scene(W, H, 0.0, 0.0, 0.0)
}

/// A guard measuring every frame, its reference captured from the home view; returns it and the next t.
fn guard_at_home(cfg: GuardCfg) -> (CamGuard, f64) {
    let mut g = CamGuard::new("T", GuardCfg { ref_frames: 3, ..cfg });
    let mut t = 0.0;
    for _ in 0..3 {
        g.step(&home(), t);
        t += 0.2;
    }
    let o = g.step(&home(), t);
    assert!(o.analytics() && o.mode == Mode::Aligned, "{o:?}");
    (g, t + 0.2)
}

fn every_frame() -> GuardCfg {
    GuardCfg { every: 1, ..Default::default() }
}

fn black() -> Rgb {
    Rgb { w: W, h: H, data: vec![3; W * H * 3] }
}

/// A textured view with nothing in common with the reference (not dark, not flat: not "blocked").
fn elsewhere() -> Rgb {
    let mut x = 0x2545_f491_4f6c_dd1du64;
    let mut data = vec![0u8; W * H * 3];
    for y in 0..H {
        for xx in 0..W {
            if xx % 7 == 0 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
            }
            let v = ((x >> ((y % 8) * 8)) & 0xff) as u8;
            let i = (y * W + xx) * 3;
            data[i..i + 3].copy_from_slice(&[v, v / 2 + 40, 255 - v]);
        }
    }
    Rgb { w: W, h: H, data }
}

#[test]
fn a_failed_tick_keeps_the_last_good_compensation() {
    let (mut g, mut t) = guard_at_home(every_frame());
    let knocked = scene(W, H, 24.0, -10.0, 1.0);
    let mut good = None;
    for _ in 0..6 {
        let o = g.step(&knocked, t);
        t += 0.2;
        if o.mode == Mode::Compensated {
            good = Some((g.ref_to_cur, g.cur_to_ref));
        }
    }
    let good = good.expect("never compensated");
    assert!(good.1[0][2].abs() > 1.0, "a real compensation matrix: {:?}", good.1);
    // the lens goes dark: the tick fails, analytics are suspended at once, the matrices are NOT reset
    let o = g.step(&black(), t);
    assert_eq!(o.suspended, Some("lens blocked"));
    assert!(!o.analytics());
    assert_eq!(o.mode, Mode::Compensated, "still inside the hold time");
    assert_eq!((g.ref_to_cur, g.cur_to_ref), good);
    // still dark past the hold time: Paused, still the last good matrices
    let mut o = o;
    for _ in 0..((BLOCKED_HOLD / 0.5) as usize + 2) {
        t += 0.5;
        o = g.step(&black(), t);
    }
    assert_eq!((o.status, o.mode), (Status::Blocked, Mode::Paused), "{o:?}");
    assert_eq!((g.ref_to_cur, g.cur_to_ref), good);
}

#[test]
fn rotated_box_is_not_inflated_when_mapped_to_reference() {
    let (mut g, mut t) = guard_at_home(every_frame());
    let rotated = scene(W, H, 0.0, 0.0, 3.0);
    for _ in 0..6 {
        g.step(&rotated, t);
        t += 0.2;
    }
    assert_eq!(g.mode(), Mode::Compensated);
    // a pure 3 deg rotation gives 200 cos 3 + 80 sin 3 = 203.9 px; the fit on this synthetic texture also has
    // a small perspective term (~0.15 % scale far from the origin), so the box sits near the image origin
    let b = to_reference(&g.cur_to_ref, [60.0, 20.0, 140.0, 220.0]);
    let (bw, bh) = (b[2] - b[0], b[3] - b[1]);
    eprintln!("rotated 3 deg: 80x200 box maps to {bw:.1}x{bh:.1}");
    assert!((bw - 80.0).abs() < 1e-6, "width kept: {bw}");
    assert!((bh - 200.0).abs() <= 4.0, "height inflated by more than 2 %: {bh}");
    // the feet go where the reference view has them
    let (fx, fy) = apply(&g.cur_to_ref, 100.0, 220.0);
    assert!(((b[0] + b[2]) / 2.0 - fx).abs() < 1e-9 && (b[3] - fy).abs() < 4.0);
    // the old corner hull was inflated
    let cs = [(60.0, 20.0), (140.0, 20.0), (140.0, 220.0), (60.0, 220.0)].map(|(x, y)| apply(&g.cur_to_ref, x, y));
    let hull_w = cs.iter().map(|p| p.0).fold(f64::MIN, f64::max) - cs.iter().map(|p| p.0).fold(f64::MAX, f64::min);
    assert!(hull_w > 85.0, "the corner hull widens a rotated box: {hull_w}");
}

/// Feeds `view` every 0.5 s from `t` while the view is not yet confirmed, asserting no analytics run in that
/// time; returns the time analytics resumed.
fn analytics_resume_only_when_confirmed(g: &mut CamGuard, mut t: f64, view: &Rgb) -> f64 {
    let t0 = t;
    let first = g.step(view, t);
    assert_eq!(first.suspended, Some("view not yet confirmed"), "{first:?}");
    assert!(!first.analytics(), "a single good fix proves nothing: {first:?}");
    loop {
        t += 0.5;
        let o = g.step(view, t);
        if o.analytics() {
            assert!(matches!(o.status, Status::Ok | Status::Moved), "{o:?}");
            assert!(t - t0 >= OK_HOLD, "resumed after {} s", t - t0);
            return t;
        }
        assert_ne!(o.status, Status::Ok, "an OK status always runs analytics: {o:?}");
        assert!(t - t0 < OK_HOLD + 5.0, "never resumed: {o:?}");
    }
}

#[test]
fn analytics_are_suspended_after_blocked_until_the_guard_confirms_the_view() {
    let (mut g, mut t) = guard_at_home(every_frame());
    while g.status() != Status::Blocked {
        let o = g.step(&black(), t);
        assert_eq!(o.suspended, Some("lens blocked"));
        assert!(!o.analytics());
        t += 0.5;
        assert!(t < 20.0, "never Blocked");
    }
    assert_eq!(g.mode(), Mode::Paused);
    let t = analytics_resume_only_when_confirmed(&mut g, t, &home());
    let o = g.step(&home(), t + 0.5);
    assert_eq!((o.status, o.mode, o.suspended), (Status::Ok, Mode::Aligned, None));
}

#[test]
fn analytics_are_suspended_after_view_lost_until_the_guard_confirms_the_view() {
    let (mut g, mut t) = guard_at_home(every_frame());
    let away = elsewhere();
    let t_lost = t;
    while g.status() != Status::ViewLost {
        let o = g.step(&away, t);
        assert_eq!(o.suspended, Some("view not recognised"), "{o:?}");
        assert!(!o.analytics());
        t += 1.0;
        assert!(t - t_lost < LOST_HOLD + 5.0, "never ViewLost");
    }
    assert_eq!(g.mode(), Mode::Paused);
    analytics_resume_only_when_confirmed(&mut g, t, &home());
}

#[test]
fn stream_stalled_is_immediate() {
    let (mut g, t) = guard_at_home(every_frame());
    g.stream_stalled(t + 12.0);
    // at once: no hold time
    assert_eq!((g.status(), g.mode(), g.suspended()), (Status::ViewLost, Mode::Paused, Some("stream stalled")));
    // frames resume: measured at once, but analytics wait for the guard to confirm the view
    analytics_resume_only_when_confirmed(&mut g, t + 12.5, &home());
}

#[test]
fn stream_stalled_measures_the_next_frame_even_between_ticks() {
    let (mut g, t) = guard_at_home(GuardCfg { every: 5, ..Default::default() });
    g.step(&home(), t); // the next tick is frames away
    g.stream_stalled(t + 12.0);
    let o = g.step(&home(), t + 12.5);
    assert_eq!(o.suspended, Some("view not yet confirmed"), "the first frame after a stall is measured: {o:?}");
    assert_eq!(o.status, Status::Realigning);
}

#[test]
fn reset_reference_recaptures() {
    let dir = std::env::temp_dir().join(format!("vg360-engine-guard-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let png = dir.join("reference").join("T.png");
    let (mut g, mut t) = guard_at_home(GuardCfg { state_dir: Some(dir.clone()), ..every_frame() });
    assert!(png.exists(), "the reference is saved");
    // a restart reloads it
    assert!(CamGuard::new("T", GuardCfg { state_dir: Some(dir.clone()), ..every_frame() }).reference_ready());
    let knocked = scene(W, H, 24.0, -10.0, 1.0);
    for _ in 0..4 {
        g.step(&knocked, t);
        t += 0.2;
    }
    assert_eq!(g.mode(), Mode::Compensated);
    g.reset_reference();
    assert!(!png.exists(), "the saved reference is deleted");
    assert!(!g.reference_ready());
    assert_eq!((g.mode(), g.status(), g.suspended()), (Mode::Aligned, Status::Ok, None));
    assert_eq!((g.ref_to_cur, g.cur_to_ref), (I3, I3));
    // the next frames are the new reference: the knocked view
    for _ in 0..3 {
        let o = g.step(&knocked, t);
        assert_eq!((o.label, o.mode, o.reference_ready), ("CAPTURING REFERENCE", Mode::Aligned, false));
        t += 0.2;
    }
    assert!(g.reference_ready() && png.exists(), "captured and saved again");
    let o = g.step(&knocked, t);
    assert_eq!((o.label, o.mode, o.suspended), ("POSITION CORRECT", Mode::Aligned, None), "{o:?}");
    assert!(o.pose.is_some_and(|p| p.dx.abs() < 0.008), "{o:?}");
    // and the old home view now reads as moved
    let o = g.step(&home(), t + 0.2);
    assert_eq!(o.mode, Mode::Compensated, "{o:?}");
    let _ = std::fs::remove_dir_all(&dir);
}
