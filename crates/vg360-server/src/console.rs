//! The operator console: server-rendered pages in test_clifford's console design (`static/app.css`), live
//! updates through `static/live.js` (server-sent events), the Rig Twin editor (`static/twin/index.html`).
//!
//! | page | what it is for |
//! |---|---|
//! | `/` Overview | camera cards (latest frame, guard state, tracks, alerts), guard alarms, alert feed |
//! | `/live` Live | every camera's latest frame with tracks, zones, PPE, fire/smoke tiles; live alerts; site signals |
//! | `/rules` Rules & evidence | the IOGP rules, their approval + MCC gate (armed / shadow and why), routing policy, incidents with snapshots and proofs, vesdb |
//! | `/twin` Site twin | Rig Twin editor: cameras and zones on the deck plan, *Apply to site* |
//! | `/calibration` Calibration | vg360-calib calibrations: overlays, quality, lifecycle (PROPOSED → confirm), tamper checks, deck coverage |
//! | `/settings` Settings | cameras, grounding (image / deck), guard limits, endpoints |
use crate::auth::{Identity, Role};
use crate::App;
use serde_json::Value;
use std::fmt::Write;

pub fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn guard_tone(status: &str) -> &'static str {
    match status {
        "Ok" => "ok",
        "Realigning" => "warn",
        _ => "bad",
    }
}

fn health_tone(h: crate::health::Health) -> &'static str {
    match h {
        crate::health::Health::Ok => "ok",
        crate::health::Health::AutoCorrecting => "warn",
        crate::health::Health::NeedsAssistance => "bad",
    }
}

/// The calibration-health pill: `LABEL` or `LABEL · REASON`; `health.js` / `live.js` update it by `data-health-pill`.
fn health_pill(s: &crate::health::Status) -> String {
    let reason = s.reason.map(|r| format!(" · {}", r.label())).unwrap_or_default();
    format!(r#"<span class="pill {}" data-health-pill>{}{}</span>"#, health_tone(s.health), s.health.label(), reason)
}

/// Per-camera health markup: the pill, and for NEEDS_ASSISTANCE the detail and the next step. The wrapper carries
/// `data-health-cam` (and `data-health-notes`, so the script may add or remove the note).
fn health_block(cam: &str, s: &crate::health::Status) -> String {
    let note = if s.health == crate::health::Health::NeedsAssistance {
        format!(r#"<div class="note" data-health-note>{} Next step: {}</div>"#, esc(&s.detail), esc(&s.next_step))
    } else {
        String::new()
    };
    format!(r#"<div class="healthbox" data-health-cam="{}" data-health-notes>{}{}</div>"#, esc(cam), health_pill(s), note)
}

/// Compact per-camera pill for card lists (no note).
fn health_chip(cam: &str, s: Option<&crate::health::Status>) -> String {
    match s {
        Some(s) => format!(r#"<span data-health-cam="{}">{}</span>"#, esc(cam), health_pill(s)),
        None => String::new(),
    }
}

/// The overview banner: hidden when no camera needs manual assistance.
fn health_banner(map: &std::collections::BTreeMap<String, crate::health::Status>) -> String {
    let names: Vec<&str> =
        map.iter().filter(|(_, s)| s.health == crate::health::Health::NeedsAssistance).map(|(n, _)| n.as_str()).collect();
    let n = names.len();
    let hidden = if n == 0 { " hidden" } else { "" };
    let text =
        if n == 1 { "1 camera needs manual assistance".to_string() } else { format!("{n} cameras need manual assistance") };
    format!(
        r#"<a class="banner bad" href="/calibration" data-health-banner{hidden}><strong data-health-count>{}</strong> <span data-health-names>{}</span> <span class="go">Open calibration →</span></a>"#,
        text,
        esc(&names.join(", "))
    )
}

fn shell(app: &App, who: &Identity, active: &str, body: &str) -> String {
    let live = app.live.is_running();
    let alarms = app
        .live
        .cams
        .read()
        .unwrap()
        .values()
        .filter(|c| c.summary.as_ref().is_some_and(|s| s["status"].as_str().is_some_and(|x| x != "Ok")))
        .count();
    let nav = [
        ("/", "Overview"),
        ("/live", if live { "Live ●" } else { "Live" }),
        ("/rules", "Rules & evidence"),
        ("/twin", "Site twin"),
        ("/calibration", "Calibration"),
        ("/settings", "Settings"),
    ];
    let mut n = String::new();
    for (href, label) in nav {
        let on = if href == active { " on" } else { "" };
        let _ = write!(n, r#"<a href="{href}" class="nav{on}">{label}</a>"#);
    }
    let site = esc(&crate::lk(&app.site).name);
    let roles = who.roles.iter().map(|r| format!("{r:?}").to_lowercase()).collect::<Vec<_>>().join(", ");
    let user = if app.security.auth.enabled() {
        format!(
            r#"<form class="user" method="post" action="/logout"><span>{} <small>{}</small></span><button type="submit">Sign out</button></form>"#,
            esc(&who.name),
            esc(&roles)
        )
    } else {
        String::new()
    };
    let off = if app.security.auth.enabled() {
        ""
    } else {
        r#"<div class="banner bad">Authentication is off: anyone who can reach this port is an administrator. Lab use only.</div>"#
    };
    let alarm = if alarms > 0 { format!(r#"<span class="pill bad">{alarms} guard alarm</span>"#) } else { String::new() };
    format!(
        r#"<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>VisionGuard360 · {site}</title><link rel="stylesheet" href="/app.css"></head><body>
<header class="top"><div class="brand"><span class="mark">VG</span>VisionGuard360<small>neuro-symbolic CPU analytics</small></div>
<nav>{n}</nav><div class="site"><span class="dot live"></span>{site} {alarm}</div>{user}</header>
{off}<main>{body}</main>
<footer>Rust · OpenVINO CPU · gray detector + colour PPE / fire-smoke cascade · certified grounding · three-valued routing · iogp-runtime</footer>
</body></html>"#
    )
}

fn alert_li(a: &Value) -> String {
    let incident = a["incident"].as_str().unwrap_or("");
    let snap = if !incident.is_empty() {
        format!(
            r#"<span class="snap"><a href="/api/evidence/{0}/snapshot.jpg" target="_blank">snapshot</a> <code>{1}</code></span>"#,
            esc(incident),
            esc(&a["snapshot_sha256"].as_str().unwrap_or("").chars().take(10).collect::<String>())
        )
    } else {
        String::new()
    };
    format!(
        r#"<li class="{cls}"><span class="t">{t:.1}s</span><span class="chip r">{rule}</span><span class="who">{cam} {track} — {kind} {alert}</span><span class="pill {tone}">{lbl}</span>{snap}</li>"#,
        cls = if a["armed"] == true { "armed" } else { "shadow" },
        t = a["t"].as_f64().unwrap_or(0.0),
        rule = esc(a["rule"].as_str().unwrap_or("")),
        cam = esc(a["camera"].as_str().unwrap_or("")),
        track = esc(a["track"].as_str().unwrap_or("")),
        kind = esc(a["kind"].as_str().unwrap_or("")),
        alert = esc(a["alert"].as_str().unwrap_or("")),
        tone = if a["armed"] == true { "bad" } else { "warn" },
        lbl = if a["armed"] == true { "armed" } else { "shadow" },
    )
}

pub fn overview(app: &App, who: &Identity) -> String {
    let snap = app.live.snapshot();
    let cams = snap["cameras"].as_array().cloned().unwrap_or_default();
    let alerts = snap["alerts"].as_array().cloned().unwrap_or_default();
    let alarms: Vec<&Value> = cams.iter().filter(|c| c["latest"]["status"].as_str().is_some_and(|s| s != "Ok")).collect();
    let paused = cams.iter().filter(|c| c["latest"]["mode"] == "Paused").count();
    let hmap = crate::lk(&app.health).clone();
    let mut b = String::new();
    b.push_str(&health_banner(&hmap));
    if !cams.is_empty() {
        let _ = write!(
            b,
            r#"<a class="banner live" href="/live"><strong>● {} live stream(s)</strong> — {} alert(s) since start. <span class="go">Open live console →</span></a>"#,
            cams.len(),
            alerts.len()
        );
    }
    let ev = app.evidence.vesdb.clone().unwrap_or_else(|| "local snapshots only (vesdb not configured)".into());
    let _ = write!(
        b,
        r#"<section class="kpis">
<div class="kpi"><b>{}</b><span>cameras</span><em>{} with a deck calibration</em></div>
<div class="kpi{}"><b>{}</b><span>camera-guard alarms</span><em>{} paused</em></div>
<div class="kpi"><b>{}</b><span>alerts since start</span><em>snapshots + SHA-256</em></div>
<div class="kpi"><b>{}/{}</b><span>IOGP rules armed</span><em>gate: {} · evidence: {}</em></div></section>"#,
        cams.len(),
        crate::lk(&app.site).cameras.iter().filter(|c| c.calibrated).count(),
        if alarms.is_empty() { "" } else { " bad" },
        alarms.len(),
        paused,
        alerts.len(),
        app.gate.rows.iter().filter(|r| r.armed).count(),
        app.gate.rows.len(),
        app.gate.mode.label(),
        esc(&ev)
    );
    if let Some(c) = alarms.first() {
        let l = &c["latest"];
        let _ = write!(
            b,
            r#"<a class="banner bad" href="/live"><strong>{} · {}</strong> — {} {}</a>"#,
            esc(c["id"].as_str().unwrap_or("")),
            esc(l["guard_label"].as_str().unwrap_or("")),
            if l["mode"] == "Compensated" {
                "analytics continue through shift compensation; please re-aim the camera."
            } else {
                "analytics paused on this camera (the view is not the calibrated one)."
            },
            esc(&l["guidance"]
                .as_array()
                .map(|g| g.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(" · "))
                .unwrap_or_default())
        );
    }
    b.push_str(r#"<div class="cols"><section class="grid">"#);
    for c in &cams {
        let id = c["id"].as_str().unwrap_or("");
        let l = &c["latest"];
        let st = l["status"].as_str().unwrap_or("Ok");
        let mut per_rule: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        for a in l["alerts"].as_array().into_iter().flatten() {
            *per_rule.entry(a["rule"].as_str().unwrap_or("").to_string()).or_default() += 1;
        }
        let rules: Vec<String> = per_rule.iter().map(|(r, n)| format!(r#"<span class="chip">{} × {n}</span>"#, esc(r))).collect();
        let _ = write!(
            b,
            r#"<a class="card cam{alarm}" href="/live"><div class="thumb"><img src="/api/live/{eid}/frame.jpg" alt="{eid}" loading="lazy">
<span class="pill {tone}">{label}</span>{mode}</div>
<div class="meta"><div><strong>{eid}</strong> {src} {hchip}</div><div class="sub">{fps:.1} fps · {ms:.0} ms/frame · {n} tracked</div>
<div class="chips">{rules}</div></div></a>"#,
            alarm = if st != "Ok" { " alarm" } else { "" },
            hchip = health_chip(id, hmap.get(id)),
            eid = esc(id),
            tone = guard_tone(st),
            label = esc(l["guard_label"].as_str().unwrap_or("NO GUARD")),
            mode = l["mode"].as_str().map(|m| format!(r#"<span class="lens">{}</span>"#, esc(m))).unwrap_or_default(),
            src = esc(c["source"].as_str().unwrap_or("")),
            fps = c["fps"].as_f64().unwrap_or(0.0),
            ms = l["ms"].as_f64().unwrap_or(0.0),
            n = l["tracks_n"].as_u64().unwrap_or(0),
            rules = rules.join(""),
        );
    }
    if cams.is_empty() {
        b.push_str(r#"<section class="card"><p class="note">No cameras yet: run <code>vg360-server run --config site.toml</code>, or push frames to <code>/v1/chat/completions</code>.</p></section>"#);
    }
    b.push_str(r#"</section><aside class="card feed"><h3>Alert feed <small>latest 12 · snapshot SHA-256</small></h3><ol>"#);
    for a in alerts.iter().rev().take(12) {
        b.push_str(&alert_li(a));
    }
    b.push_str(r#"</ol><a class="more" href="/rules">All evidence →</a></aside></div>"#);
    b.push_str(r#"<script src="/health.js" defer></script>"#);
    shell(app, who, "/", &b)
}

pub fn live(app: &App, who: &Identity) -> String {
    let op = who.can(Role::Operator);
    let guard = crate::lk(&app.site).guard;
    let snap = app.live.snapshot();
    let sig = crate::rd(&app.live.signals).clone();
    let hmap = crate::lk(&app.health).clone();
    let mut b = String::from(r#"<h1>Live analytics <span class="pill" id="live-state">connecting…</span></h1>"#);
    let cams = snap["cameras"].as_array().cloned().unwrap_or_default();
    if cams.is_empty() {
        b.push_str(r#"<section class="card"><p class="note">No camera streams are running. Start <code>vg360-server run --config site.toml</code> with cameras, or push frames to <code>/v1/chat/completions</code>.</p></section>"#);
    }
    b.push_str(r#"<div class="cols wide"><section class="livegrid">"#);
    for c in &cams {
        let id = esc(c["id"].as_str().unwrap_or(""));
        let (w, h) = (c["w"].as_u64().unwrap_or(768), c["h"].as_u64().unwrap_or(448));
        let _ = write!(
            b,
            r#"<figure class="card frame live" data-cam="{id}"><div class="stage">
<img class="lv" alt="{id}" src="/api/live/{id}/frame.jpg" style="aspect-ratio: {w} / {h}">
<svg class="ov" viewBox="0 0 {w} {h}" preserveAspectRatio="none"></svg><span class="pill livebadge">LIVE</span></div>
<figcaption class="caption"><strong>{id}</strong> {src} · <span class="stat">starting…</span>
{reref}{hblock}</figcaption></figure>"#,
            hblock = hmap
                .get(c["id"].as_str().unwrap_or(""))
                .map(|s| health_block(c["id"].as_str().unwrap_or(""), s))
                .unwrap_or_else(|| { format!(r#"<div class="healthbox" data-health-cam="{id}" data-health-notes></div>"#) }),
            src = esc(c["source"].as_str().unwrap_or("")),
            reref = if op && guard {
                format!(
                    r#"<form method="post" action="/api/cameras/{id}/reference" style="display:inline"><button title="after re-aiming the camera">re-capture guard reference</button></form>"#
                )
            } else {
                String::new()
            },
        );
    }
    let chk = |b: bool| if b { " checked" } else { "" };
    let dis = if op { "" } else { " disabled title=\"operators set site signals\"" };
    let _ = write!(
        b,
        r#"</section><aside class="stack"><section class="card"><h3>Site signals <small>from the rig control system — sent to the rules as signal objects</small></h3>
<form id="signals" class="sig"><label><input type="checkbox" name="suspended_load"{}{dis}> suspended load (crane)</label>
<label><input type="checkbox" name="pipe-handling"{}{dis}> pipe handling</label></form></section>
<section class="card feed"><h3>Live alerts <small>raised by iogp-runtime · snapshot SHA-256</small></h3><ol id="live-alerts"></ol></section>
</aside></div><script src="/live.js"></script>"#,
        chk(sig.suspended_load),
        chk(sig.active.iter().any(|a| a == "pipe-handling"))
    );
    shell(app, who, "/live", &b)
}

pub fn rules(app: &App, who: &Identity) -> String {
    let rules = crate::lk(&app.engine).rules_table();
    let g = &app.gate;
    let mut b = format!(
        r#"<h1>Rules &amp; evidence</h1><section class="card"><h3>IOGP rules <small>gate: {mode} · rules from iogp-editor (config SHA-256 <code>{sha}</code>) · MCC {val}</small></h3>
<p class="note">A rule <b>sounds</b> only when it is <b>armed</b>: approved in iogp-editor by someone other than its author, with the approved text unchanged, and validated with an MCC at or above the floor of its severity (critical P1 0.85, high P2 0.75, otherwise P3 0.60). Other rules run in <b>shadow</b>: evaluated and recorded as evidence, never sounded. The policy says what an uncertain decision does.</p>
<table><tr><th>rule</th><th>LSR / alert</th><th>severity</th><th>approval</th><th>MCC <small>(floor)</small></th><th>tp fp fn tn</th><th>gate</th><th>policy</th><th>text</th></tr>"#,
        mode = g.mode.label(),
        sha = esc(&g.config_sha256.chars().take(12).collect::<String>()),
        val = esc(g
            .validated_on
            .as_deref()
            .map(|v| format!("validated on {v}"))
            .as_deref()
            .unwrap_or("not validated (no validation.json)"))
    );
    for r in rules {
        let row = g.row(&r.0);
        let appr = match row {
            Some(x) if x.approved => format!(
                "v{} by {}{}<br><small>author {}</small>",
                x.version.unwrap_or(0),
                esc(x.approved_by.as_deref().unwrap_or("")),
                x.approved_at.as_deref().map(|a| format!(" · {}", esc(a))).unwrap_or_default(),
                esc(x.author.as_deref().unwrap_or("?"))
            ),
            Some(x) if x.approved_by.is_some() => {
                format!("<span class=\"pill warn\">void</span> {}", esc(x.approved_by.as_deref().unwrap_or("")))
            }
            _ => "<span class=\"pill warn\">draft</span>".into(),
        };
        let (mcc, cm, sev, armed, reason) = match row {
            Some(x) => (
                format!(
                    "{} <small>({} {:.2})</small>",
                    x.mcc.map(|m| format!("{m:.3}")).unwrap_or_else(|| "—".into()),
                    x.tier,
                    x.floor
                ),
                x.cm.map(|c| format!("{} {} {} {}", c[0], c[1], c[2], c[3])).unwrap_or_else(|| "—".into()),
                x.severity.clone().unwrap_or_else(|| "—".into()),
                x.armed,
                x.reason.clone(),
            ),
            None => ("—".into(), "—".into(), "—".into(), false, "not in the gate".into()),
        };
        let _ = write!(
            b,
            "<tr><td><code>{}</code></td><td>{}<br><small>{}</small></td><td>{}</td><td>{}</td><td>{}</td><td><code>{}</code></td><td><span class=\"pill {}\">{}</span><br><small>{}</small></td><td><span class=\"pill {}\">{}</span></td><td>{}</td></tr>",
            esc(&r.0),
            esc(&r.1),
            esc(&r.2),
            esc(&sev),
            appr,
            mcc,
            cm,
            if armed { "bad" } else { "warn" },
            if armed { "armed" } else { "shadow" },
            if armed { String::new() } else { esc(&reason) },
            if r.3 == "raise" {
                "bad"
            } else if r.3 == "hold" {
                "warn"
            } else {
                "ok"
            },
            esc(&r.3),
            esc(&r.4)
        );
    }
    b.push_str("</table></section>");
    let ev = &app.evidence;
    let _ = write!(
        b,
        r#"<section class="card"><h3>Evidence <small>{}</small></h3><p class="note">Every raised alert keeps a JPEG snapshot of its frame under <code>{}</code>; its SHA-256 is in the alert{}.</p><table><tr><th>incident</th><th>rule</th><th>camera / subject</th><th>proof</th><th>snapshot</th></tr>"#,
        esc(ev.vesdb.as_deref().unwrap_or("vesdb not configured")),
        esc(&ev.dir.display().to_string()),
        if ev.vesdb.is_some() { " and in the vesdb incident (hazard-detected + alert-raised)" } else { "" }
    );
    for e in crate::lk(&ev.log).iter().rev().take(100) {
        let proof: Vec<String> =
            e["alert"]["proof"].as_array().into_iter().flatten().filter_map(|p| p.as_str()).map(esc).collect();
        let id = e["incident"].as_str().unwrap_or("");
        let _ = write!(
            b,
            r#"<tr><td><code>{}</code></td><td>{}</td><td>{} / {}</td><td><p class="proof">{}</p></td><td><a href="/api/evidence/{}/snapshot.jpg" target="_blank">jpg</a> <code>{}</code></td></tr>"#,
            esc(id),
            esc(e["alert"]["rule"].as_str().unwrap_or("")),
            esc(e["hazard"]["camera"].as_str().unwrap_or("")),
            esc(e["hazard"]["subject"].as_str().unwrap_or("")),
            proof.join("<br>"),
            esc(id),
            esc(&e["hazard"]["frame_sha256"].as_str().unwrap_or("").chars().take(12).collect::<String>())
        );
    }
    b.push_str("</table></section>");
    shell(app, who, "/rules", &b)
}

pub fn twin(app: &App, who: &Identity) -> String {
    let s = crate::lk(&app.site);
    let applied = s.twin_applied_at.clone().unwrap_or_else(|| "no twin applied yet".into());
    let b = format!(
        r#"<h1>Site twin <small>{}</small></h1><p class="note">Cameras with <code>twin_camera</code> in site.toml take their deck model and the zones they watch from the applied twin: <code>in</code> and <code>near</code> are then measured on the deck (mm), with exact jitter certificates. Twin zone rules map to zone nouns: {}.</p>
<section class="card embed tall"><iframe src="/twin/index.html" title="VG360 Rig Twin" loading="lazy"></iframe></section>"#,
        esc(&applied),
        esc(&s.nouns.iter().map(|(a, b)| format!("{a} → {b}")).collect::<Vec<_>>().join(", "))
    );
    drop(s);
    shell(app, who, "/twin", &b)
}

pub fn settings(app: &App, who: &Identity) -> String {
    let s = crate::lk(&app.site);
    let mut b = String::from(
        r#"<h1>Settings</h1><section class="card"><h3>Cameras <small>stream addresses without credentials</small></h3><table><tr><th>camera</th><th>source</th><th>grounding</th><th>zones</th><th>guard</th></tr>"#,
    );
    for c in &s.cameras {
        let _ = write!(
            b,
            "<tr><td><strong>{}</strong></td><td><code>{}</code></td><td>{}</td><td>{}</td><td>{}</td></tr>",
            esc(&c.name),
            esc(&c.source),
            if c.calibrated {
                format!("deck (twin camera <code>{}</code>)", esc(c.twin_camera.as_deref().unwrap_or("")))
            } else {
                format!("image, {} px/m", c.px_per_metre.map(|p| format!("{p}")).unwrap_or_else(|| "bundle".into()))
            },
            c.zones,
            if s.guard { "on" } else { "off" }
        );
    }
    if s.cameras.is_empty() {
        for id in crate::rd(&app.live.cams).keys() {
            let _ = write!(
                b,
                "<tr><td><strong>{}</strong></td><td>frames pushed to <code>/v1/chat/completions</code></td><td>image, bundle px/m</td><td>bundle</td><td>off</td></tr>",
                esc(id)
            );
        }
    }
    let _ = write!(
        b,
        r#"</table></section><section class="card"><h3>Camera guard</h3><p class="note">{}</p></section>
<section class="card"><h3>Access</h3><p class="note">{}</p><p class="note">Signed in as <b>{}</b>. Viewers see pages and live video; operators also set site signals and re-capture guard references; engineers also apply a Rig Twin; admins do everything. API keys (<code>Authorization: Bearer …</code>) reach <code>/v1</code>. Every change is audited{}.</p></section>
<section class="card"><h3>Endpoints</h3><dl>
<dt><code>POST /v1/chat/completions</code></dt><dd>OpenAI-compatible: a frame as image_url, result as JSON</dd>
<dt><code>GET /v1/models</code> · <code>GET /v1/cameras</code></dt><dd>model id · cameras with health, alerts, timing</dd>
<dt><code>GET /api/live</code> · <code>GET /api/live/events</code></dt><dd>live state · server-sent events (hello, frame, alert, signals)</dd>
<dt><code>GET /api/live/&lt;camera&gt;/frame.jpg</code> · <code>GET /api/evidence/&lt;incident&gt;/snapshot.jpg</code></dt><dd>latest frame · alert snapshot</dd>
<dt><code>POST /api/signals</code> · <code>POST /api/cameras/&lt;camera&gt;/reference</code></dt><dd>site signals · re-capture the guard reference</dd>
<dt><code>GET|POST /api/twin</code></dt><dd>the applied Rig Twin</dd></dl></section>"#,
        esc(&s.guard_text),
        esc(&app.security.describe()),
        esc(&who.name),
        if app.evidence.vesdb.is_some() { " in the evidence log (vesdb)" } else { " in the server log" }
    );
    drop(s);
    shell(app, who, "/settings", &b)
}

pub fn calibration(app: &App, who: &Identity) -> String {
    let Some(cal) = app.calib.as_ref() else {
        let b = r#"<h1>Calibration</h1><section class="card"><p class="note">No <code>[calibration]</code> on this site. Calibrate the cameras with <code>vg360-calib calibrate --ga ga_deck.json --frames DIR --out calib</code> (snapshots + AprilTags + the GA drawing), then add <code>[calibration] dir = "calib"</code> and <code>calibration = "&lt;id&gt;"</code> to each <code>[[camera]]</code> in site.toml.</p></section>"#;
        return shell(app, who, "/calibration", b);
    };
    let eng = who.can(Role::Engineer);
    let st = crate::lk(&cal.site).clone();
    let ga_skipped = crate::lk(&cal.report)["ga_skipped"].as_str().map(str::to_string);
    let mut b = format!(
        r#"<h1>Calibration <small>{} {}</small></h1>
<p class="note">Each camera was calibrated by <code>vg360-calib</code> from its snapshots, the AprilTags (metric scale, links between cameras) and the GA drawing. A calibration is <b>PROPOSED</b> until an engineer checks its overlay and <b>confirms</b> it; until then, and whenever the camera has moved (<b>INVALID</b>), the camera's geometric alerts (zones, distances) are recorded but not sounded. Only a new proposal followed by a confirmation clears INVALID (Lean <code>only_confirm_clears_invalid</code>). <b>Propose again</b> re-reads the camera's record, reference and overlay from vg360-calib's output; a confirmation must be by another engineer, is refused if those files changed since the proposal, for a calibration that needs review, or for a camera the tamper monitor does not watch, and re-captures the camera guard's reference at the confirmed pose. Tamper monitor: {}.</p>"#,
        esc(st["site"].as_str().unwrap_or("")),
        esc(st["deck"].as_str().unwrap_or("")),
        esc(&cal.model_label),
    );
    // in-app calibration runs (Calibrate now)
    if let Some(ga) = cal.runs.ga.as_ref() {
        let run = crate::lk(&cal.run).clone();
        let busy = run.as_ref().is_some_and(|r| r.phase == "capturing" || r.phase == "calibrating");
        let _ = write!(
            b,
            r#"<section class="card"><h3>Calibration run <small>GA drawing: {}</small></h3>"#,
            esc(&ga.display().to_string())
        );
        match &run {
            Some(r) => {
                let cap: Vec<String> = r.captured.iter().map(|(n, k)| format!("{} {k}/{}", esc(n), cal.runs.snapshots)).collect();
                let tone = match r.phase.as_str() {
                    "done" => "ok",
                    "failed" => "bad",
                    _ => "warn",
                };
                let _ = write!(
                    b,
                    r#"<p><span class="pill {tone}">{}</span> started by {} at {}{} · snapshots: {}</p><p class="note">{}</p>"#,
                    esc(&r.phase),
                    esc(&r.started_by),
                    esc(&r.started_at),
                    r.finished_at.as_ref().map(|f| format!(", finished {}", esc(f))).unwrap_or_default(),
                    cap.join(", "),
                    esc(&r.message).replace(" | ", "<br>")
                );
            }
            None => b.push_str(r#"<p class="note">No calibration run yet.</p>"#),
        }
        if eng {
            if busy {
                if run.as_ref().is_some_and(|r| r.phase == "capturing") {
                    b.push_str(r#"<form method="post" action="/api/calibration/run/cancel" style="display:inline"><button>Cancel</button></form>"#);
                }
                b.push_str(r#"<script>setTimeout(() => location.reload(), 3000)</script>"#);
            } else {
                let _ = write!(
                    b,
                    r#"<form method="post" action="/api/calibration/run/start" style="display:inline"><button title="lay out the AprilTags first; keep the cameras still">Calibrate now</button></form> <span class="note">takes {} snapshots per camera from its own stream, {} s apart, then calibrates all cameras together in the background; the results replace the current ones (kept in history/) and are proposed by you: another engineer confirms</span>"#,
                    cal.runs.snapshots, cal.runs.snapshot_every_s
                );
            }
        }
        b.push_str("</section>");
    }
    if cal.runs.ga.is_some() {
        let now = crate::now();
        let schedule = match cal.runs.auto_h() {
            None => "Automatic runs: off".to_string(),
            Some(h) => match cal.next_auto_run(now) {
                Some(t) if t > now => format!("Automatic runs: every {h} h; next in ~{} min", ((t - now) / 60.0).ceil()),
                _ => format!("Automatic runs: every {h} h; next one is due now"),
            },
        };
        let runs: Vec<crate::calib::Run> = cal.runs().into_iter().take(10).collect();
        b.push_str(&runs_card(&runs, eng, &schedule, cal.link_ids(), &|id, f| cal.run_file(id, f).is_some()));
    }
    if !st.is_null() {
        let _ = write!(
            b,
            r#"<section class="kpis"><div class="kpi"><b>{:.1} %</b><span>deck covered</span><em>{} m² walkable</em></div><div class="kpi"><b>{:.1} %</b><span>seen by 2+ cameras</span><em>overlaps</em></div><div class="kpi"><b>{}</b><span>blind spots</span><em>largest {} m²</em></div></section>"#,
            st["covered_fraction"].as_f64().unwrap_or(0.0) * 100.0,
            st["walkable_m2"],
            st["multi_covered_fraction"].as_f64().unwrap_or(0.0) * 100.0,
            st["blind_spots"].as_array().map(|a| a.len()).unwrap_or(0),
            st["blind_spots"][0]["area_m2"]
        );
    }
    // plan frame of the zones on calibrated cameras
    {
        let nz = st["zones"].as_array().map(|z| z.len()).unwrap_or(0);
        let ta = crate::lk(&cal.twin_align).clone();
        let mut x = String::new();
        if nz > 0 {
            let _ = write!(
                x,
                r#"<p><span class="pill ok">GA zones</span> {nz} zone(s) drawn on the GA drawing are used on the calibrated cameras: same plan frame as the calibration by construction.</p>"#
            );
        }
        if !ta.is_null() {
            let tone = if ta["ok"] == true { "ok" } else { "bad" };
            let _ = write!(
                x,
                r#"<p><span class="pill {tone}">Rig Twin {}</span> {}{}</p>"#,
                if ta["ok"] == true { "aligned" } else { "NOT aligned" },
                esc(ta["note"].as_str().unwrap_or("")),
                if nz > 0 { " (GA zones take precedence on calibrated cameras)" } else { "" }
            );
        }
        if !x.is_empty() {
            let _ = write!(b, r#"<section class="card"><h3>Zones and plan frame</h3>{x}</section>"#);
        }
    }
    for (name, (id, why)) in crate::lk(&cal.uncalibrated).iter() {
        let _ = write!(
            b,
            r#"<section class="card"><h3>{} <small>calibration {}</small> <span class="pill warn">NOT CALIBRATED</span></h3><p class="note">{}. Its geometric alerts are recorded but not sounded.</p></section>"#,
            esc(name),
            esc(id),
            esc(why)
        );
    }
    if let Some(why) = ga_skipped {
        let _ = write!(b, r#"<div class="banner warn">vg360-calib: {}</div>"#, esc(&why));
    }
    let hmap = crate::lk(&app.health).clone();
    b.push_str(&health_banner(&hmap));
    for (name, c) in cal.cams().iter() {
        let hblock = hmap
            .get(name.as_str())
            .map(|s| health_block(name, s))
            .unwrap_or_else(|| format!(r#"<div class="healthbox" data-health-cam="{}" data-health-notes></div>"#, esc(name)));
        let q = &c.record["calibration"]["quality"];
        let lc = c.p.lifecycle;
        let state = lc.map(|l| l.state.label()).unwrap_or("INVALID");
        let review = c.record["calibration"]["state"] == "NEEDS_REVIEW";
        let pending = !review && lc.is_some_and(|l| l.pending);
        let label = if review {
            ("bad", "NEEDS REVIEW".to_string())
        } else if c.unmonitored.is_some() {
            ("bad", "NOT WATCHED · no tamper reference".to_string())
        } else if state == "INVALID" && !pending {
            ("bad", "INVALID".into())
        } else if c.p.confirmed_by.is_some() && state != "INVALID" {
            (if state == "OK" { "ok" } else { "warn" }, format!("CONFIRMED · {state}"))
        } else {
            ("warn", if pending { "PROPOSED · awaiting confirmation".into() } else { state.to_string() })
        };
        let reasons: Vec<String> =
            q["review_reasons"].as_array().into_iter().flatten().filter_map(|r| r.as_str()).map(esc).collect();
        let cps: Vec<String> = q["checkpoints"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|r| {
                format!(
                    "tag {} edge {:+.2} %{}",
                    r["tag"],
                    r["edge_err_pct"].as_f64().unwrap_or(0.0),
                    r["cross_camera_m"]
                        .as_f64()
                        .map(|m| format!(", cameras agree within {:.1} cm", m * 100.0))
                        .unwrap_or_default()
                )
            })
            .collect();
        let last = c
            .last
            .as_ref()
            .map(|l| {
                let k = &l["check"];
                let lens = &k["lens"];
                let lens_txt = if lens.is_null() {
                    String::new()
                } else {
                    let st = lens["status"].as_str().unwrap_or("");
                    let tone = match st {
                        "OK" => "ok",
                        "DEGRADED" => "bad",
                        _ => "warn",
                    };
                    format!(
                        r#"<br>lens <span class="pill {tone}">{}</span> sharpness {} · contrast {} of the reference (median of {} checks){}"#,
                        esc(st),
                        lens["sharpness"],
                        lens["contrast"],
                        lens["samples"],
                        match st {
                            "DEGRADED" => " — clean the lens or housing window, then propose and confirm the calibration again",
                            "WARN" => " — schedule a lens clean",
                            _ => "",
                        }
                    )
                };
                format!(
                    "{} · deck shift {} m · rotation {}° · {} consecutive{}{}",
                    esc(k["class"].as_str().unwrap_or("")),
                    k["deck_shift_p90_m"],
                    k["rotation_deg"],
                    k["consecutive"],
                    if k["alarm"] == true {
                        format!(" · <b>ALARM {}</b>", esc(k["alarm_class"].as_str().unwrap_or("")))
                    } else {
                        String::new()
                    },
                    lens_txt
                )
            })
            .unwrap_or_else(|| match &c.unmonitored {
                Some(why) => format!("<b>not watched</b>: {}", esc(why)),
                None => "no check yet".into(),
            });
        let buttons = if eng {
            let mut x = String::new();
            // Confirm only for a pending proposal of a record that does not need review, on a watched camera
            if pending && c.unmonitored.is_none() {
                let _ = write!(
                    x,
                    r#"<form method="post" action="/api/calibration/{0}/confirm" style="display:inline"><button title="I checked the overlay: green GA lines lie on the deck lines">Confirm calibration</button></form> "#,
                    esc(name)
                );
            }
            if !review {
                let _ = write!(
                    x,
                    r#"<form method="post" action="/api/calibration/{0}/propose" style="display:inline"><button title="re-reads vg360-calib's output: after re-running it, or after the camera was put back">Propose again</button></form>"#,
                    esc(name)
                );
            }
            if cal.runs.ga.is_some() {
                let tip = "re-fit this camera against the permanent tags: snapshots from its stream, then its calibration is proposed by you; another engineer confirms";
                if cal.run_active() {
                    x.push_str(r#" <button disabled title="a calibration run is in progress">Re-fit (run in progress)</button>"#);
                } else {
                    let _ = write!(
                        x,
                        r#" <form method="post" action="/api/calibration/{0}/refit" style="display:inline"><button title="{1}">Re-fit</button></form>"#,
                        esc(name),
                        tip
                    );
                }
            }
            x
        } else {
            String::new()
        };
        let _ = write!(
            b,
            r#"<section class="card"><h3>{name} <small>calibration {id} · {method}</small> <span class="pill {tone}">{label}</span></h3>{hblock}
<div class="calgrid"><a href="/api/calibration/files/overlay_{id}.png" target="_blank"><img src="/api/calibration/files/overlay_{id}.png" alt="overlay {id}" loading="lazy"></a>
<dl><dt>focal</dt><dd>{f} px (vanishing points {vpf} px)</dd><dt>position</dt><dd>{pos} m · yaw {yaw}° · pitch {pitch}°</dd>
<dt>tags</dt><dd>{nt} in the fit · corner RMS {rms} px</dd><dt>GA lines</dt><dd>{gam} matched · line RMS {grms} px · {refined}</dd>
<dt>checkpoints</dt><dd>{cps}</dd><dt>coverage</dt><dd>{cov} m² · detection range {rng} m</dd>
<dt>review</dt><dd>{rev}</dd><dt>proposed</dt><dd>{pby} {pat}</dd><dt>confirmed</dt><dd>{cby} {cat}</dd><dt>tamper check</dt><dd>{last}</dd></dl></div>
<p class="note">Red: lines detected in the camera's background; green: the GA drawing projected through this calibration. Confirm only if the green lines lie on the deck's real lines.</p>{buttons}</section>"#,
            name = esc(name),
            hblock = hblock,
            id = esc(&c.id),
            method = esc(c.record["calibration"]["method"].as_str().unwrap_or("")),
            tone = label.0,
            label = esc(&label.1),
            f = c.record["calibration"]["intrinsics"]["f_px"],
            vpf = q["vp_focal_px"],
            pos = c.record["calibration"]["extrinsics"]["position_m"],
            yaw = c.record["calibration"]["extrinsics"]["yaw_deg"],
            pitch = c.record["calibration"]["extrinsics"]["pitch_down_deg"],
            nt = q["tags_in_fit"],
            rms = q["tag_corner_rms_px"],
            gam = q["match_ratio"],
            grms = q["rms_px"],
            refined = if q["ga_refined"] == true { "camera refined on the GA" } else { "tag solution kept" },
            cps = if cps.is_empty() { "none".into() } else { cps.join("; ") },
            cov = c.record["coverage"]["coverage_m2"],
            rng = c.record["coverage"]["max_detection_range_m"],
            rev = if reasons.is_empty() { "none".into() } else { reasons.join("; ") },
            pby = esc(c.p.proposed_by.as_deref().unwrap_or("—")),
            pat = esc(c.p.proposed_at.as_deref().unwrap_or("")),
            cby = esc(c.p.confirmed_by.as_deref().unwrap_or("—")),
            cat = esc(c.p.confirmed_at.as_deref().unwrap_or("")),
        );
    }
    if cal.file("ga_check.png").is_some() {
        b.push_str(r#"<section class="card embed"><h3>GA drawing, vectorised <small>outline blue, equipment green, stairs orange, mast marks red: check them against the sheet</small></h3><a href="/api/calibration/files/ga_check.png" target="_blank"><img class="plan" src="/api/calibration/files/ga_check.png" alt="vectorised GA drawing"></a></section>"#);
    }
    if !st.is_null() {
        let _ = write!(
            b,
            r#"<section class="card embed"><h3>Deck coverage <small>FOV of each camera, blind spots (walkable deck no camera sees a standing person on)</small></h3><img class="plan" src="/api/calibration/files/deck_coverage.svg" alt="deck coverage"></section>"#
        );
    }
    b.push_str(r#"<script src="/health.js" defer></script>"#);
    shell(app, who, "/calibration", &b)
}

/// A re-fit outcome's delta and motion source: " 4.1 cm · 0.62° · f +0.1 % · deck p90 5.0 cm · motion from tags".
fn refit_line(refit: &serde_json::Value) -> String {
    let d = &refit["delta"];
    let f = |k: &str| d[k].as_f64().unwrap_or(f64::NAN);
    let mut s = format!(
        " <small>{:.1} cm · {:.2}° · f {:+.1} % · deck p90 {:.1} cm",
        f("position_m") * 100.0,
        f("rotation_deg"),
        f("focal_pct"),
        f("deck_shift_p90_m") * 100.0
    );
    if let Some(m) = refit["motion_from"].as_str() {
        let _ = write!(s, " · motion from {}", esc(m));
    }
    s.push_str("</small>");
    s
}

/// The "Calibration runs" card: the newest runs with per-camera outcomes. `has_file(run id, file)` says
/// whether a run's file exists (overlay links); `links` maps site cameras to calibration ids.
pub fn runs_card(
    runs: &[crate::calib::Run],
    can_engineer: bool,
    schedule: &str,
    links: &[(String, String)],
    has_file: &dyn Fn(&str, &str) -> bool,
) -> String {
    use crate::calib::OutcomeResult;
    let mut b = format!(r#"<section class="card"><h3>Calibration runs</h3><p class="note">{}</p>"#, esc(schedule));
    if runs.is_empty() {
        b.push_str(r#"<p class="note">No runs yet.</p></section>"#);
        return b;
    }
    b.push_str("<table><tr><th>run</th><th>kind</th><th>phase</th><th>started</th><th>cameras</th><th></th></tr>");
    for r in runs {
        let mut cams = String::new();
        for (name, o) in &r.outcomes {
            let (tone, word) = match o.result {
                OutcomeResult::Ok => ("ok", "ok"),
                OutcomeResult::NeedsReview => ("warn", "needs review"),
                OutcomeResult::Failed => ("bad", "failed"),
            };
            let src = r.sources.get(name).map(|s| format!(" <small>{}</small>", esc(s))).unwrap_or_default();
            let overlay = links
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, cid)| format!("overlay_{cid}.png"))
                .filter(|f| has_file(&r.id, f))
                .map(|f| {
                    format!(r#" <a href="/api/calibration/runs/{}/files/{}" target="_blank">overlay</a>"#, esc(&r.id), esc(&f))
                })
                .unwrap_or_default();
            let refit = o.refit.as_ref().map(refit_line).unwrap_or_default();
            let _ = write!(
                cams,
                r#"<div>{} <span class="pill {tone}" title="{}">{word}</span>{src}{overlay}{refit}</div>"#,
                esc(name),
                esc(&o.reasons.join("; "))
            );
        }
        if r.outcomes.is_empty() {
            // a run in progress: the cameras it covers
            for c in &r.cameras {
                let _ = write!(cams, "<div>{}</div>", esc(c));
            }
        }
        let kind = match r.kind {
            crate::calib::RunKind::Manual => "manual",
            crate::calib::RunKind::Scheduled => "scheduled",
            crate::calib::RunKind::Refit => "re-fit",
        };
        let why = match (&r.trigger, r.auto) {
            (Some(t), true) => format!(" <small>(auto: {})</small>", esc(t)),
            (Some(t), false) => format!(" <small>({})</small>", esc(t)),
            _ => String::new(),
        };
        let mut act = String::new();
        if let Some(by) = &r.promoted_by {
            let _ = write!(act, "proposed by {}", esc(by));
        } else if can_engineer
            && r.phase == "done"
            && r.finished_at.is_some()
            && r.outcomes.values().any(|o| o.result == OutcomeResult::Ok)
        {
            let _ = write!(
                act,
                r#"<form method="post" action="/api/calibration/runs/{}/propose" style="display:inline"><button title="make this run's results the current ones, proposed by you: another engineer confirms">Propose this run</button></form>"#,
                esc(&r.id)
            );
        }
        let _ = write!(
            b,
            "<tr><td><code>{}</code></td><td>{kind}{why}</td><td>{}</td><td>{}</td><td>{cams}</td><td>{act}</td></tr>",
            esc(&r.id),
            esc(&r.phase),
            esc(&r.started_at)
        );
    }
    b.push_str("</table></section>");
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::health::{Health, Reason, Status};

    fn st(health: Health, reason: Option<Reason>, detail: &str) -> Status {
        Status { health, reason, detail: detail.into(), next_step: "Restore the camera feed".into() }
    }

    fn fixture_run(id: &str, phase: &str, results: &[(&str, crate::calib::OutcomeResult, &str)]) -> crate::calib::Run {
        use crate::calib::{Outcome, Run, RunKind};
        Run {
            started_by: "ana".into(),
            started_at: "2026-01-01T00:00:00Z".into(),
            phase: phase.into(),
            captured: Default::default(),
            message: String::new(),
            finished_at: (phase == "done").then(|| "2026-01-01T00:05:00Z".into()),
            id: id.into(),
            kind: RunKind::Scheduled,
            sources: results.iter().map(|(n, ..)| (n.to_string(), "onvif".to_string())).collect(),
            outcomes: results
                .iter()
                .map(|(n, r, why)| {
                    (n.to_string(), Outcome { result: *r, reasons: vec![why.to_string()], record_sha256: None, refit: None })
                })
                .collect(),
            manifest_sha256: None,
            promoted_by: None,
            promoted_at: None,
            kept: vec![],
            cameras: vec![],
            trigger: None,
            base_twin_sha256: None,
            auto: false,
        }
    }

    #[test]
    fn runs_card_pills_escaping_and_propose_button() {
        use crate::calib::OutcomeResult::*;
        let mut promoted = fixture_run("R3", "done", &[("c1", Ok, "")]);
        promoted.promoted_by = Some("bo".into());
        let runs = vec![
            fixture_run("R1", "done", &[("c1", Ok, ""), ("c2", NeedsReview, "tags <b>few</b>"), ("c3", Failed, "no frames")]),
            fixture_run("R2", "done", &[("c1", Failed, "x")]),
            promoted,
            fixture_run("R4", "capturing", &[("c1", Ok, "")]),
        ];
        let links = vec![("c1".to_string(), "CAL-1".to_string())];
        let has = |id: &str, f: &str| id == "R1" && f == "overlay_CAL-1.png";
        let eng = runs_card(&runs, true, "Automatic runs: every 24 h; next in ~5 min", &links, &has);
        assert!(eng.contains("Automatic runs: every 24 h; next in ~5 min"), "{eng}");
        assert!(
            eng.contains(r#"class="pill ok""#) && eng.contains(r#"class="pill warn" title="tags &lt;b&gt;few&lt;/b&gt;""#),
            "{eng}"
        );
        assert!(eng.contains(r#"class="pill bad""#) && !eng.contains("<b>few</b>"), "{eng}");
        assert!(eng.contains("/api/calibration/runs/R1/files/overlay_CAL-1.png"), "{eng}");
        assert!(eng.contains("/api/calibration/runs/R1/propose"), "{eng}");
        assert!(!eng.contains("/runs/R2/propose") && !eng.contains("/runs/R3/propose") && !eng.contains("/runs/R4/propose"));
        assert!(eng.contains("proposed by bo"));
        let view = runs_card(&runs, false, "Automatic runs: off", &links, &has);
        assert!(!view.contains("Propose this run") && view.contains("Automatic runs: off"));
        assert!(runs_card(&[], true, "x", &links, &has).contains("No runs yet"));
    }

    #[test]
    fn runs_card_shows_a_refit_with_its_delta_and_trigger() {
        use crate::calib::OutcomeResult::*;
        let mut r = fixture_run("RF", "done", &[("c1", Ok, "")]);
        r.kind = crate::calib::RunKind::Refit;
        r.cameras = vec!["c1".into()];
        r.trigger = Some("drift: median 3.1 px <x>".into());
        r.auto = true;
        r.outcomes.get_mut("c1").unwrap().refit = Some(serde_json::json!({
            "delta": {"position_m": 0.041, "rotation_deg": 0.62, "focal_pct": 0.1, "deck_shift_p90_m": 0.05},
            "rms_px": 0.4, "tags_used": [1, 2], "motion_from": "tags"
        }));
        let h = runs_card(&[r.clone()], true, "x", &[], &|_, _| false);
        assert!(h.contains("re-fit") && h.contains("auto: drift: median 3.1 px &lt;x&gt;"), "{h}");
        assert!(h.contains("4.1 cm · 0.62° · f +0.1 % · deck p90 5.0 cm · motion from tags"), "{h}");
        assert!(h.contains("/api/calibration/runs/RF/propose"), "{h}");
        r.auto = false;
        r.trigger = Some("engineer".into());
        assert!(runs_card(&[r], true, "x", &[], &|_, _| false).contains("<small>(engineer)</small>"));
    }

    #[test]
    fn needs_assistance_block_shows_reason_and_next_step() {
        let s = st(Health::NeedsAssistance, Some(Reason::StreamDown), "no frames");
        let h = health_block("cam-1", &s);
        assert!(h.contains(r#"class="pill bad""#), "{h}");
        assert!(h.contains("STREAM_DOWN") && h.contains("Next step: Restore the camera feed"), "{h}");
        assert!(h.contains(r#"data-health-cam="cam-1""#));
    }

    #[test]
    fn detail_is_escaped() {
        let h = health_block("c", &st(Health::NeedsAssistance, Some(Reason::Blocked), "<b>x"));
        assert!(h.contains("&lt;b&gt;x") && !h.contains("<b>x"), "{h}");
    }

    #[test]
    fn ok_has_no_note() {
        let h = health_block("c", &st(Health::Ok, None, ""));
        assert!(h.contains(r#"class="pill ok""#) && !h.contains("data-health-note>"), "{h}");
        assert!(health_pill(&st(Health::AutoCorrecting, None, "")).contains("pill warn"));
    }

    #[test]
    fn banner_counts_and_hides() {
        let mut m = std::collections::BTreeMap::new();
        m.insert("a".to_string(), st(Health::Ok, None, ""));
        assert!(health_banner(&m).contains(" hidden"));
        m.insert("b".to_string(), st(Health::NeedsAssistance, Some(Reason::ViewLost), "x"));
        m.insert("c".to_string(), st(Health::NeedsAssistance, Some(Reason::Blocked), "x"));
        let h = health_banner(&m);
        assert!(h.contains("2 cameras need manual assistance") && !h.contains(" hidden"), "{h}");
        assert!(h.contains("b, c"));
    }
}
