//! Person-down detection for calibrated cameras, from test_clifford's `vg360-scene` (notebook §7):
//! each person box is fitted on the deck with the 3-D pose hypotheses (19 body cuboids, rotor tilt) of
//! `vg360_scene::scene::box_geometry`, giving the head height above the deck and the body tilt. A track is
//! *down* when its head is below 0.8 m and it is tilted more than 60 degrees; a fall is confirmed when it
//! stays down for 1 s after having stood (head above 1.2 m within the last 4 s), and is released after it
//! stands again for 3 measurements within 1 s. Thresholds are vg360-scene's `FallCfg`.
use std::collections::HashMap;
use vg360_scene::scene::FallCfg;

#[derive(Default)]
struct State {
    /// (t, head_z, tilt, down)
    hist: Vec<(f64, f64, f64, bool)>,
    latched: bool,
}

#[derive(Default)]
pub struct Falls {
    pub cfg: FallCfg,
    tracks: HashMap<String, State>,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Pose {
    pub head_z: f64,
    pub tilt: f64,
    pub down: bool,
    pub fallen: bool,
}

impl Falls {
    /// One measurement of a track; returns its pose and whether its fall is confirmed.
    pub fn step(&mut self, id: &str, t: f64, head_z: f64, tilt: f64) -> Pose {
        let cfg = self.cfg;
        let down = head_z < cfg.fall_head_z && tilt > cfg.fall_tilt_deg;
        let f = self.tracks.entry(id.to_string()).or_default();
        f.hist.push((t, head_z, tilt, down));
        f.hist.retain(|h| t - h.0 <= 6.0);
        let stood = f.hist.iter().any(|h| t - h.0 <= 3.0 + cfg.fall_sustain_s && h.1 > cfg.stand_head_z);
        let mut down_for = 0.0;
        for h in f.hist.iter().rev() {
            if !h.3 {
                break;
            }
            down_for = t - h.0;
        }
        if down && down_for >= cfg.fall_sustain_s && stood && !f.latched {
            f.latched = true;
        }
        if f.latched && f.hist.iter().filter(|h| t - h.0 <= 1.0 && h.1 > cfg.stand_head_z).count() >= 3 {
            f.latched = false;
        }
        Pose { head_z, tilt, down, fallen: f.latched }
    }

    /// Forget tracks that are gone.
    pub fn retain(&mut self, live: &dyn Fn(&str) -> bool) {
        self.tracks.retain(|k, _| live(k));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_fall_is_confirmed_after_standing_then_released() {
        let mut f = Falls::default();
        let mut t = 0.0;
        for _ in 0..10 {
            assert!(!f.step("p1", t, 1.7, 2.0).fallen);
            t += 0.2;
        }
        let mut confirmed = None;
        for k in 0..10 {
            if f.step("p1", t, 0.4, 80.0).fallen && confirmed.is_none() {
                confirmed = Some(k);
            }
            t += 0.2;
        }
        assert!(confirmed.is_some_and(|k| k >= 5), "confirmed after >= 1 s down: {confirmed:?}");
        let mut released = false;
        for _ in 0..5 {
            released |= !f.step("p1", t, 1.7, 2.0).fallen;
            t += 0.2;
        }
        assert!(released);
        // lying from the start (never seen standing) is not a fall
        let mut g = Falls::default();
        assert!((0..20).all(|k| !g.step("p2", k as f64 * 0.2, 0.3, 85.0).fallen));
    }
}
