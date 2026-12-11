//! Per-camera calibration health: one verdict (OK / AUTO_CORRECTING / NEEDS_ASSISTANCE) with a reason, a
//! plain-words detail and the next step, derived from the stream, the engine's guard and the calibration.
//! Pure: no I/O.

use serde::Serialize;
use vg360_calib::guard::CalState;

/// The engine's guard status strings (`vg360_guard::policy::Status`, serialized by variant name).
pub const ST_MOVED: &str = "Moved";
pub const ST_BLOCKED: &str = "Blocked";
pub const ST_VIEW_LOST: &str = "ViewLost";
pub const ST_REALIGNING: &str = "Realigning";
/// The engine's guard mode strings (`vg360_engine::guard::Mode`).
pub const MODE_COMPENSATED: &str = "Compensated";
pub const MODE_PAUSED: &str = "Paused";
/// `GuardOut.suspended` when the stream stalled.
pub const SUSPENDED_STALLED: &str = "stream stalled";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Health {
    Ok,
    AutoCorrecting,
    NeedsAssistance,
}

impl Health {
    pub fn label(self) -> &'static str {
        match self {
            Health::Ok => "OK",
            Health::AutoCorrecting => "AUTO_CORRECTING",
            Health::NeedsAssistance => "NEEDS_ASSISTANCE",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Reason {
    StreamDown,
    Blocked,
    ViewLost,
    MovedTooFar,
    NeedsReview,
    NotConfirmed,
    NotWatched,
    Degraded,
    TooFewTags,
    GateFailed,
    CaptureFailed,
    RefitReady,
}

impl Reason {
    pub fn label(self) -> &'static str {
        match self {
            Reason::StreamDown => "STREAM_DOWN",
            Reason::Blocked => "BLOCKED",
            Reason::ViewLost => "VIEW_LOST",
            Reason::MovedTooFar => "MOVED_TOO_FAR",
            Reason::NeedsReview => "NEEDS_REVIEW",
            Reason::NotConfirmed => "NOT_CONFIRMED",
            Reason::NotWatched => "NOT_WATCHED",
            Reason::Degraded => "DEGRADED",
            Reason::TooFewTags => "TOO_FEW_TAGS",
            Reason::GateFailed => "GATE_FAILED",
            Reason::CaptureFailed => "CAPTURE_FAILED",
            Reason::RefitReady => "REFIT_READY",
        }
    }
}

/// The parts of the engine's guard output the verdict needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuardView {
    pub status: String,
    pub mode: String,
    pub suspended: Option<String>,
    pub reference_ready: bool,
}

impl GuardView {
    /// Parse the engine's guard JSON; None if it is null or not an object.
    pub fn from_json(g: &serde_json::Value) -> Option<GuardView> {
        let o = g.as_object()?;
        let s = |k: &str| o.get(k).and_then(|v| v.as_str());
        Some(GuardView {
            status: s("status")?.to_string(),
            mode: s("mode")?.to_string(),
            suspended: s("suspended").map(str::to_string),
            reference_ready: o.get("reference_ready").and_then(|v| v.as_bool()).unwrap_or(false),
        })
    }
}

/// The calibration side: lifecycle, review and tamper-monitor state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalView {
    pub state: CalState,
    pub pending: bool,
    pub confirmed: bool,
    pub needs_review: bool,
    pub unmonitored: Option<String>,
    pub alarm: bool,
    pub alarm_class: Option<String>,
}

/// Why a calibration run failed for a camera.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunFailKind {
    /// the snapshots could not be taken
    Capture,
    /// too few / unlinked / poorly reprojected AprilTags
    Tags,
    /// another quality-gate failure (checkpoints, missing output)
    Gate,
}

/// Classify a failed or needs-review run outcome by its reasons (the strings of vg360-calib's tag
/// linking and `tag_quality_gate`, and the server's `capture: ...` failures).
pub fn classify(_result_failed: bool, reasons: &[String]) -> RunFailKind {
    if reasons.iter().any(|r| r.starts_with("capture:")) {
        return RunFailKind::Capture;
    }
    // "checkpoint tag N ..." is a gate check on a held-out tag, not a shortage of tags
    let tags = |r: &String| r.contains("tag") && !r.starts_with("checkpoint tag");
    if reasons.iter().any(tags) {
        RunFailKind::Tags
    } else {
        RunFailKind::Gate
    }
}

/// The calibration runs as they matter to one camera.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunView {
    /// a run is capturing / calibrating: e.g. "capturing 3/9" or "calibrating"
    pub active: Option<String>,
    /// the newest finished run failed or needs review for this camera, and no later ok run or
    /// engineer confirmation has cleared it: (kind, run id, reasons)
    pub last_failed: Option<(RunFailKind, String, Vec<String>)>,
    /// that failed run was a re-fit of this camera
    pub failed_refit: bool,
    /// a finished re-fit is staged for this camera and could be promoted: (run id, summary of its delta)
    pub staged_refit: Option<(String, String)>,
    /// the run in progress is a re-fit of this camera
    pub active_refit: bool,
}

#[derive(Clone, Debug)]
pub struct Inputs {
    pub stream_error: Option<String>,
    pub has_frame: bool,
    pub guard: Option<GuardView>,
    pub cal: Option<CalView>,
    pub run: Option<RunView>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Status {
    pub health: Health,
    pub reason: Option<Reason>,
    pub detail: String,
    pub next_step: String,
}

impl Status {
    /// Same health and reason (the detail text may differ).
    pub fn same_state(&self, o: &Status) -> bool {
        self.health == o.health && self.reason == o.reason
    }
}

fn assist(reason: Reason, detail: &str, next: &str) -> Status {
    Status { health: Health::NeedsAssistance, reason: Some(reason), detail: detail.into(), next_step: next.into() }
}

fn correcting(detail: &str) -> Status {
    Status {
        health: Health::AutoCorrecting,
        reason: None,
        detail: detail.into(),
        next_step: "none: correcting automatically".into(),
    }
}

/// The verdict for one camera; the first matching rule wins.
pub fn derive(i: &Inputs) -> Status {
    let g = i.guard.as_ref();
    let c = i.cal.as_ref();
    let stalled = g.is_some_and(|g| g.suspended.as_deref() == Some(SUSPENDED_STALLED));
    if i.stream_error.is_some() || stalled {
        let d = i.stream_error.as_deref().unwrap_or(SUSPENDED_STALLED);
        return assist(Reason::StreamDown, d, "check the camera's power, network and RTSP address");
    }
    let alarm_is = |class: &str| c.is_some_and(|c| c.alarm && c.alarm_class.as_deref() == Some(class));
    if g.is_some_and(|g| g.status == ST_BLOCKED) || alarm_is("OCCLUDED") {
        return assist(Reason::Blocked, "the lens is blocked or covered", "remove what covers the lens, or clean it");
    }
    if g.is_some_and(|g| g.status == ST_VIEW_LOST) || alarm_is("VIEW_LOST") {
        return assist(
            Reason::ViewLost,
            "the camera no longer sees the calibrated view",
            "check the camera still points at the deck; if it was moved on purpose, recalibrate",
        );
    }
    let paused_moved = g.is_some_and(|g| g.mode == MODE_PAUSED && g.status == ST_MOVED);
    // A never-confirmed camera is INVALID in the lifecycle too (and an invalidation clears the confirmation),
    // so INVALID alone reads as "moved" only while confirmed or while the tamper monitor sees the shift;
    // otherwise rule 6 (not confirmed) explains it.
    let moved = c.is_some_and(|c| {
        c.state == CalState::Invalid && (c.confirmed || (c.alarm && c.alarm_class.as_deref() == Some("SHIFTED")))
    });
    if moved || paused_moved {
        let d = if moved { "calibration INVALID: the camera moved" } else { "camera moved beyond automatic correction" };
        let run = i.run.as_ref();
        if let Some(a) = run.filter(|r| r.active_refit).and_then(|r| r.active.as_deref()) {
            return correcting(&format!("camera moved: re-fitting against the permanent tags ({a})"));
        }
        if let Some((id, summary)) = run.and_then(|r| r.staged_refit.as_ref()) {
            return assist(
                Reason::MovedTooFar,
                &format!("{d}; re-fit run {id} ready: {summary}"),
                &format!("check run {id}'s overlay on the Calibration page, then propose it; a second engineer confirms"),
            );
        }
        if let Some((_, id, reasons)) = run.filter(|r| r.failed_refit).and_then(|r| r.last_failed.as_ref()) {
            let mut why = reasons.join("; ");
            if why.chars().count() > 300 {
                why = why.chars().take(300).collect::<String>() + "...";
            }
            return assist(
                Reason::MovedTooFar,
                &format!("{d}; re-fit run {id} failed: {why}"),
                "make sure the permanent tags are visible, then Re-fit, or re-run Calibrate now",
            );
        }
        return assist(Reason::MovedTooFar, d, "re-run vg360-calib, then propose and confirm the new calibration");
    }
    if c.is_some_and(|c| c.needs_review) {
        return assist(
            Reason::NeedsReview,
            "the calibration report needs an engineer's review",
            "review the calibration report; fix the capture and re-run vg360-calib",
        );
    }
    if let Some(c) = c.filter(|c| !c.confirmed) {
        let d = if c.pending {
            "proposed, awaiting an engineer's confirmation"
        } else if c.state == CalState::Invalid {
            "calibration not confirmed, or invalidated since its last confirmation"
        } else {
            "calibration not confirmed by an engineer"
        };
        return assist(Reason::NotConfirmed, d, "an engineer proposes and a second engineer confirms on the Calibration page");
    }
    if let Some(why) = c.and_then(|c| c.unmonitored.as_deref()) {
        return assist(
            Reason::NotWatched,
            &format!("tamper monitoring is off: {why}"),
            "provide the tamper reference image and reload",
        );
    }
    if c.is_some_and(|c| c.state == CalState::Degraded) {
        return assist(
            Reason::Degraded,
            "calibration quality is degraded",
            "check the view (blur or occlusion), then re-propose and confirm",
        );
    }
    if let Some((kind, id, reasons)) = i.run.as_ref().and_then(|r| r.last_failed.as_ref()) {
        let mut why = reasons.join("; ");
        if why.chars().count() > 300 {
            why = why.chars().take(300).collect::<String>() + "...";
        }
        let detail = format!("calibration run {id}: {why}");
        return match kind {
            RunFailKind::Capture => assist(
                Reason::CaptureFailed,
                &detail,
                "check the camera is reachable at full resolution (RTSP/ONVIF), then run Calibrate now",
            ),
            RunFailKind::Tags => assist(
                Reason::TooFewTags,
                &detail,
                "make sure the permanent tags are visible, clean and lit, then run Calibrate now",
            ),
            RunFailKind::Gate => assist(
                Reason::GateFailed,
                &detail,
                "check the calibration report (quality gate), fix the cause, then run Calibrate now",
            ),
        };
    }
    if let Some((id, summary)) = i.run.as_ref().and_then(|r| r.staged_refit.as_ref()) {
        return assist(
            Reason::RefitReady,
            &format!("re-fit run {id} ready: {summary}"),
            &format!("check run {id}'s overlay on the Calibration page, then propose it; a second engineer confirms"),
        );
    }
    if let Some(a) = i.run.as_ref().and_then(|r| r.active.as_deref()) {
        return correcting(&format!("calibration run: {a}"));
    }
    if !i.has_frame {
        return correcting("starting: waiting for the first frame");
    }
    if let Some(g) = g {
        if !g.reference_ready {
            return correcting("capturing the guard reference");
        }
        if g.mode == MODE_COMPENSATED {
            return correcting("small move corrected automatically");
        }
        if (g.status == ST_MOVED || g.status == ST_REALIGNING) && g.mode != MODE_PAUSED {
            return correcting("realigning");
        }
        if g.mode == MODE_PAUSED {
            // never OK while the engine's analytics are off
            return correcting("analytics paused while the guard re-checks the view");
        }
    }
    Status { health: Health::Ok, reason: None, detail: String::new(), next_step: String::new() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn gv(status: &str, mode: &str) -> GuardView {
        GuardView { status: status.into(), mode: mode.into(), suspended: None, reference_ready: true }
    }
    fn cv() -> CalView {
        CalView {
            state: CalState::Ok,
            pending: false,
            confirmed: true,
            needs_review: false,
            unmonitored: None,
            alarm: false,
            alarm_class: None,
        }
    }
    fn base() -> Inputs {
        Inputs { stream_error: None, has_frame: true, guard: Some(gv("Ok", "Aligned")), cal: Some(cv()), run: None }
    }
    fn check(name: &str, i: Inputs, h: Health, r: Option<Reason>) {
        let s = derive(&i);
        assert_eq!((s.health, s.reason), (h, r), "{name}: {s:?}");
        if h != Health::NeedsAssistance {
            assert!(s.next_step.is_empty() || h == Health::AutoCorrecting, "{name}");
        } else {
            assert!(!s.next_step.is_empty() && !s.detail.is_empty(), "{name}");
        }
    }

    #[test]
    fn rules_in_order() {
        use Health::*;
        let na = NeedsAssistance;
        let mut i = base();
        i.stream_error = Some("connection refused".into());
        check("1 stream error", i, na, Some(Reason::StreamDown));
        let mut i = base();
        i.guard.as_mut().unwrap().suspended = Some("stream stalled".into());
        let s = derive(&i);
        assert_eq!(s.detail, "stream stalled");
        check("1 stalled", i, na, Some(Reason::StreamDown));
        let mut i = base();
        i.guard = Some(gv("Blocked", "Paused"));
        check("2 blocked", i, na, Some(Reason::Blocked));
        let mut i = base();
        let c = i.cal.as_mut().unwrap();
        c.alarm = true;
        c.alarm_class = Some("OCCLUDED".into());
        check("2 occluded alarm", i, na, Some(Reason::Blocked));
        let mut i = base();
        i.guard = Some(gv("ViewLost", "Paused"));
        check("3 view lost", i, na, Some(Reason::ViewLost));
        let mut i = base();
        let c = i.cal.as_mut().unwrap();
        c.alarm = true;
        c.alarm_class = Some("VIEW_LOST".into());
        check("3 view lost alarm", i, na, Some(Reason::ViewLost));
        let mut i = base();
        i.cal.as_mut().unwrap().state = CalState::Invalid;
        check("4 invalid", i, na, Some(Reason::MovedTooFar));
        let mut i = base();
        let c = i.cal.as_mut().unwrap();
        (c.state, c.confirmed, c.alarm, c.alarm_class) = (CalState::Invalid, false, true, Some("SHIFTED".into()));
        check("4 invalidated, still shifted", i, na, Some(Reason::MovedTooFar));
        let mut i = base();
        let c = i.cal.as_mut().unwrap();
        (c.state, c.confirmed) = (CalState::Invalid, false);
        check("6 never confirmed (INVALID by default)", i, na, Some(Reason::NotConfirmed));
        let mut i = base();
        i.guard = Some(gv("Moved", "Paused"));
        check("4 moved paused", i, na, Some(Reason::MovedTooFar));
        let mut i = base();
        i.cal.as_mut().unwrap().needs_review = true;
        check("5 review", i, na, Some(Reason::NeedsReview));
        let mut i = base();
        i.cal.as_mut().unwrap().confirmed = false;
        check("6 not confirmed", i, na, Some(Reason::NotConfirmed));
        let mut i = base();
        let c = i.cal.as_mut().unwrap();
        c.confirmed = false;
        c.pending = true;
        assert!(derive(&i).detail.contains("awaiting"));
        let mut i = base();
        i.cal.as_mut().unwrap().unmonitored = Some("no tamper reference".into());
        let s = derive(&i);
        assert!(s.detail.contains("no tamper reference"));
        check("7 not watched", i, na, Some(Reason::NotWatched));
        let mut i = base();
        i.cal.as_mut().unwrap().state = CalState::Degraded;
        check("8 degraded", i, na, Some(Reason::Degraded));
        let mut i = base();
        i.has_frame = false;
        check("9 no frame", i, AutoCorrecting, None);
        let mut i = base();
        i.guard.as_mut().unwrap().reference_ready = false;
        check("9 no reference", i, AutoCorrecting, None);
        let mut i = base();
        i.guard = Some(gv("Ok", "Compensated"));
        check("9 compensated", i, AutoCorrecting, None);
        let mut i = base();
        i.guard = Some(gv("Realigning", "Aligned"));
        check("9 realigning", i, AutoCorrecting, None);
        let mut i = base();
        i.guard = Some(gv("Moved", "Compensated"));
        check("9 moved compensated", i, AutoCorrecting, None);
        check("10 ok", base(), Ok, None);
    }

    #[test]
    fn precedence() {
        let na = Health::NeedsAssistance;
        let mut i = base();
        i.stream_error = Some("down".into());
        i.cal.as_mut().unwrap().state = CalState::Invalid;
        check("stream beats invalid", i, na, Some(Reason::StreamDown));
        let mut i = base();
        i.guard = Some(gv("Blocked", "Paused"));
        i.cal.as_mut().unwrap().state = CalState::Invalid;
        check("blocked beats invalid", i, na, Some(Reason::Blocked));
        let mut i = base();
        i.guard = Some(gv("Ok", "Compensated"));
        i.cal.as_mut().unwrap().state = CalState::Invalid;
        check("invalid beats compensated", i, na, Some(Reason::MovedTooFar));
        let mut i = base();
        i.cal = None;
        i.guard = Some(gv("Ok", "Compensated"));
        check("no cal, compensated", i, Health::AutoCorrecting, None);
        let mut i = base();
        i.guard = Some(gv("Ok", "Paused"));
        check("paused is never ok", i, Health::AutoCorrecting, None);
    }

    fn failed(kind: RunFailKind) -> Option<RunView> {
        Some(RunView { last_failed: Some((kind, "20260101T000000Z".into(), vec!["why".into()])), ..Default::default() })
    }

    #[test]
    fn run_rules() {
        let na = Health::NeedsAssistance;
        for (k, r, step) in [
            (RunFailKind::Capture, Reason::CaptureFailed, "full resolution"),
            (RunFailKind::Tags, Reason::TooFewTags, "permanent tags"),
            (RunFailKind::Gate, Reason::GateFailed, "quality gate"),
        ] {
            let mut i = base();
            i.run = failed(k);
            let s = derive(&i);
            assert!(s.detail.starts_with("calibration run 20260101T000000Z: why") && s.next_step.contains(step), "{s:?}");
            check("failed run", i, na, Some(r));
        }
        let (a, b, c) = (Reason::CaptureFailed.label(), Reason::TooFewTags.label(), Reason::GateFailed.label());
        assert_eq!((a, b, c), ("CAPTURE_FAILED", "TOO_FEW_TAGS", "GATE_FAILED"));
        // stream down beats a failed run; not confirmed beats it; it beats a compensated guard
        let mut i = base();
        (i.stream_error, i.run) = (Some("down".into()), failed(RunFailKind::Tags));
        check("stream beats run", i, na, Some(Reason::StreamDown));
        let mut i = base();
        (i.cal.as_mut().unwrap().confirmed, i.run) = (false, failed(RunFailKind::Tags));
        check("not confirmed beats run", i, na, Some(Reason::NotConfirmed));
        let mut i = base();
        i.cal.as_mut().unwrap().state = CalState::Degraded;
        i.run = failed(RunFailKind::Tags);
        check("degraded beats run", i, na, Some(Reason::Degraded));
        let mut i = base();
        (i.guard, i.run) = (Some(gv("Ok", "Compensated")), failed(RunFailKind::Gate));
        check("run beats compensated", i, na, Some(Reason::GateFailed));
        // an active run: auto-correcting, with its progress
        let mut i = base();
        i.run = Some(RunView { active: Some("capturing 3/9".into()), ..Default::default() });
        let s = derive(&i);
        assert_eq!(s.detail, "calibration run: capturing 3/9");
        check("active run", i, Health::AutoCorrecting, None);
        // a long reason list is cut
        let mut i = base();
        i.run = Some(RunView { last_failed: Some((RunFailKind::Gate, "r".into(), vec!["x".repeat(500)])), ..Default::default() });
        assert!(derive(&i).detail.chars().count() < 340);
    }

    const SUMMARY: &str = "moved 4.1 cm, 0.62 deg, focal +0.1 %, deck p90 5.0 cm";
    fn refit_view(active: Option<&str>, staged: bool, failed: bool) -> Option<RunView> {
        Some(RunView {
            active: active.map(String::from),
            active_refit: active.is_some(),
            staged_refit: staged.then(|| ("R1".to_string(), SUMMARY.to_string())),
            last_failed: failed.then(|| (RunFailKind::Tags, "R0".to_string(), vec!["no tags".to_string()])),
            failed_refit: failed,
        })
    }

    #[test]
    fn refit_rules() {
        let na = Health::NeedsAssistance;
        let moved = |i: &mut Inputs| i.cal.as_mut().unwrap().state = CalState::Invalid;
        // moved + active re-fit: auto-correcting
        let mut i = base();
        moved(&mut i);
        i.run = refit_view(Some("capturing 3/9"), false, false);
        let s = derive(&i);
        assert_eq!(s.detail, "camera moved: re-fitting against the permanent tags (capturing 3/9)");
        check("moved, active refit", i, Health::AutoCorrecting, None);
        // moved + staged: MOVED_TOO_FAR naming the run
        let mut i = base();
        moved(&mut i);
        i.run = refit_view(None, true, false);
        let s = derive(&i);
        assert!(s.detail.contains("re-fit run R1 ready: moved 4.1 cm") && s.next_step.contains("run R1's overlay"), "{s:?}");
        check("moved, staged", i, na, Some(Reason::MovedTooFar));
        // moved + failed re-fit
        let mut i = base();
        moved(&mut i);
        i.run = refit_view(None, false, true);
        let s = derive(&i);
        assert!(s.detail.contains("re-fit run R0 failed: no tags") && s.next_step.contains("Re-fit"), "{s:?}");
        check("moved, failed refit", i, na, Some(Reason::MovedTooFar));
        // moved, a failed non-refit run: unchanged text
        let mut i = base();
        moved(&mut i);
        i.run = failed(RunFailKind::Tags);
        assert!(derive(&i).next_step.contains("re-run vg360-calib"));
        // not moved + staged: REFIT_READY
        let mut i = base();
        i.run = refit_view(None, true, false);
        let s = derive(&i);
        assert!(s.detail.starts_with("re-fit run R1 ready"));
        check("staged only", i, na, Some(Reason::RefitReady));
        assert_eq!(Reason::RefitReady.label(), "REFIT_READY");
        // order: stream beats everything; a failed run and not-confirmed beat it; it beats compensated
        let mut i = base();
        moved(&mut i);
        (i.stream_error, i.run) = (Some("down".into()), refit_view(None, true, false));
        check("stream beats refit", i, na, Some(Reason::StreamDown));
        let mut i = base();
        i.run = refit_view(None, true, true);
        check("failed run beats refit ready", i, na, Some(Reason::TooFewTags));
        let mut i = base();
        (i.guard, i.run) = (Some(gv("Ok", "Compensated")), refit_view(None, true, false));
        check("refit ready beats compensated", i, na, Some(Reason::RefitReady));
    }

    #[test]
    fn classify_real_reasons() {
        let c = |r: &[&str]| classify(false, &r.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        use RunFailKind::*;
        // server: calib.rs take_captured_at / fail_camera
        assert_eq!(c(&["capture: no frames within 60 s (stream)"]), Capture);
        assert_eq!(c(&["capture: onvif: http: connection refused"]), Capture);
        // vg360-calib calibrate.rs (unlinked cameras) and tags.rs tag_quality_gate
        assert_eq!(c(&["no tags detected in 9 frame(s)"]), Tags);
        // calib.rs outcomes_from: an unlinked camera's reason from the run's report.json
        assert_eq!(c(&["not calibrated: no tags detected in 9 frame(s)"]), Tags);
        assert_eq!(c(&["tags [3] detected but none link to the reference tag 1"]), Tags);
        assert_eq!(c(&["all its tags [3, 4] were held out as checkpoints"]), Tags);
        assert_eq!(c(&["only 1 tag(s) in the fit"]), Tags);
        assert_eq!(c(&["tag corner RMS 3.20 px"]), Tags);
        assert_eq!(c(&["checkpoint tag 7 edge +9.0 %", "tag corner RMS 3.20 px"]), Tags);
        // gate failures that are not about the number or quality of tags
        assert_eq!(c(&["checkpoint tag 7 edge +9.0 %"]), Gate);
        assert_eq!(c(&["checkpoint tag 7 cameras disagree by 85 cm"]), Gate);
        assert_eq!(c(&["not in the calibration output"]), Gate);
        assert_eq!(c(&[]), Gate);
    }

    #[test]
    fn guard_json() {
        let g = json!({
            "label": "POSITION CORRECT", "status": "Ok", "mode": "Compensated", "suspended": "stream stalled",
            "pose": null, "smoothed_pose": null, "inliers": 40, "ref_box": null, "guidance": [],
            "reference_ready": true
        });
        let v = GuardView::from_json(&g).unwrap();
        assert_eq!(
            v,
            GuardView {
                status: "Ok".into(),
                mode: "Compensated".into(),
                suspended: Some("stream stalled".into()),
                reference_ready: true
            }
        );
        let g = json!({"status": "Moved", "mode": "Paused", "suspended": null, "reference_ready": false});
        let v = GuardView::from_json(&g).unwrap();
        assert_eq!((v.suspended, v.reference_ready), (None, false));
        assert!(GuardView::from_json(&serde_json::Value::Null).is_none());
    }

    #[test]
    fn status_serde() {
        let mut i = base();
        i.stream_error = Some("down".into());
        let v = serde_json::to_value(derive(&i)).unwrap();
        assert_eq!(v["health"], "NEEDS_ASSISTANCE");
        assert_eq!(v["reason"], "STREAM_DOWN");
        assert_eq!(v["detail"], "down");
        let ok = serde_json::to_value(derive(&base())).unwrap();
        assert_eq!(ok["health"], "OK");
        assert!(ok["reason"].is_null());
        assert_eq!(Health::AutoCorrecting.label(), "AUTO_CORRECTING");
        assert_eq!(Reason::MovedTooFar.label(), "MOVED_TOO_FAR");
        assert!(derive(&base()).same_state(&derive(&base())));
    }
}
