# muti-modal — VisionGuard360 neuro-symbolic CCTV cascade (Rust inference, Python training)

Oil-rig CCTV safety on the CPU: hard hat, hi-vis vest, goggles, fire, smoke, restricted area (intrusion /
red zone), forklift line of fire, working at height (edges), suspended loads, falls. Training stays in one
Python notebook; everything that runs on site is Rust, behind an operator console with logins, roles and TLS,
and a rule gate that sounds only approved, MCC-validated rules.

**User guide** ([docs/user-guide](docs/user-guide/README.md), with screenshots):
[operators](docs/user-guide/operator.md) ·
[rules, approvals and the MCC gate](docs/user-guide/rules-and-approval.md) ·
[camera calibration](docs/user-guide/calibration.md) · [administrators](docs/user-guide/administrator.md) ·
[Raspberry Pi 5](docs/user-guide/raspberry-pi.md) · [API](docs/user-guide/api.md) ·
[troubleshooting](docs/user-guide/troubleshooting.md)

![Operator console: overview](docs/user-guide/img/03-overview.jpg)

```
notebooks/vg360_train_export.ipynb   train (SAM) -> calibrate (MCC) -> Lean-check -> OpenVINO IR -> bundle/ + golden/
        │  bundle/: detector_gray_*.xml/.bin, ppe_*.xml/.bin, fire_*.xml/.bin, bundle.json, config.json, proofs/, golden/
        ▼
crates/vg360-core     no model runtime: decode/NMS, Lean-mirrored geometry + jitter certificates, adapter,
                      soft symbolic filter, three-valued fusion, Kleene routing, Pillow-identical image ops, motion
crates/vg360-engine   OpenVINO (openvino crate, runtime-linking): FramePipeline (128 px) and CameraPipeline
                      (tile-delta regions + tamserve-boxes ByteTrack, PPE per track, staggered tiles, iogp-runtime)
crates/vg360-calib    rig camera calibration (Rust port of notebooks/vg360_rig_calibration): LSD, vanishing points,
                      AprilTag bundle adjustment, GA alignment, coverage, twin camera records, calibration guard
crates/vg360-server   OpenAI-compatible GET /v1/models, POST /v1/chat/completions; operator console (logins,
                      roles, TLS, rule gate, live view, evidence); cameras over GStreamer/ONVIF; one-shot CLI
```

## The pipeline

1. **Gray detector** (MiniYOLOX, 128×128, strides 8/16/32: person / hardhat / forklift). Decode
   `cx = (gx + 0.5 + 1.5·tanh r0)·s`, `w = exp(clamp(r2, ±4))·s`, score `σ(obj/T)·σ(cls/T)`, per-class
   greedy NMS (IoU > 0.5), boxes `clip(round_half_even(b), 0, 127)`.
2. **Soft symbolic filter**: thresholds `τ_c` from Mondrian split conformal; a weak person
   (`0.5·τ ≤ s < τ`) is rescued by a hard hat on its head or a vest in its colour crop; orphan hard hats are
   kept at half score.
3. **Colour classifiers**: PPE crop 3×96×48 → hard hat / vest / goggles ∈ {no, yes, unknown} (goggles are unknown
   when the head is not visible); fire/smoke windows
   3×48×48 (32-px windows at stride 16 on a 128 frame, a 32-px grid at camera resolution) → {none, fire, smoke}.
   Temperature-scaled, thresholds at the middle of the max-MCC plateau.
4. **Certified grounding** (integer arithmetic at 2× scale, the Lean definitions): `in` zone (foot point in a
   convex polygon), `wear` (hard hat over the head band), `near` (≤ 4 m at 10 px/m; near a zone = inside the zone
   grown by the rule's distance, `Zone::grown`, proved to contain that neighbourhood in `proofs/DeckCerts.lean`). Every candidate fact
   carries a certificate: the box jitter it survives (and ±0.25 m of calibration error for `near`).
5. **Three-valued fusion**: helmet = crop ⊕ certified HeadOf (conflict or occlusion → unknown); facts with a
   certificate below 2 px, unknown PPE, uncertain tiles, and the in/near facts of rescued persons are UNCERTAIN.
6. **Routing** (Kleene): a (rule, subject) decision is CERTAIN when every completion of the ≤ 8 uncertain facts
   gives the same answer, else DEFERRED and resolved by the rule's policy: `hold` (HELMET_RA, VEST_RA: silent
   until certain: HELMET_RA, VEST_RA, GOGGLES_RA) or `raise` (fail-safe: NEAR_FORKLIFT, FIRE_DECK, SMOKE_DECK,
   EDGE, LIFT, FALL). `proofs/MergedRouting.lean`
   proves a certain value equals the Boolean outcome under every completion.
7. **iogp-runtime** ([test1_logpeditor](https://github.com/dhaneshkk/test1_logpeditor)), one engine per camera,
   applies `min_seconds`, grace and cooldown to the policy-resolved frame and returns alerts with proofs.
8. **Phone possession** (optional, `bundle.json` `phone`): every `every` frames while persons are tracked,
   YOLOMIT wholebody28 finds hands (class 23) on the colour frame and PPC
   ([PINTO0309/PPC](https://github.com/PINTO0309/PPC), 48×48) scores each 2.5× hand crop
   `[no_possession, possession]`. Each hand goes to the person track whose box holds its centre; a person's
   answer is their best hand's possession probability. The answers go through iogp-runtime's
   **scored-choice bridge**, which turns them into `hold` facts for `PHONE_RA` with a per-rule threshold.
   A person with no visible hand gets no answer, an abstention: the last confident answer holds for
   `hold_seconds` (1.5 s: the detector runs once a second at 5 fps), then it is dropped (`suppress`), so
   a hidden hand never raises. The preprocessing is PPC's own (OpenCV `INTER_LINEAR`, the 2.5× crop):
   `tools/phone_reference.py` runs PPC's Python pipeline, and `crates/vg360-engine/tests/phone.rs` checks
   the Rust port against it (same hand boxes, possession within 0.02). Cost: one 640×480 YOLOMIT pass
   (about 18 ms on the CPU this was measured on) per `every` frames, and about 0.5 ms per hand for PPC.

**Site rules** (in the notebook's `EXTRA_RULES`, so in `config.json`):

| rule | when | severity |
|---|---|---|
| `GOGGLES_RA` | in a restricted area without goggles for 3 s | high (hold) |
| `EDGE` | near (≤ 1 m of) a `height-zone` — the twin's *height* zones | critical |
| `LIFT` | under a suspended load for 3 s: in a `drop-zone` (the twin's *lift* zones) while the crane signal `suspended_load` is on | critical |
| `FALL` | a fallen person in a walkway for 2 s | high |
| `PHONE_RA` | in a restricted area holding a phone for 3 s (PPC answers through the scored-choice bridge) | medium |

**Fall model** (test_clifford's `vg360-scene`): on deck-calibrated cameras each person's box goes through
`box_geometry` with the camera model → head height and body tilt. *Down* is head < 0.8 m and tilt > 60°; a
fall is confirmed after 1 s down when the same track stood (head > 1.2 m) within the last 4 s (lying down from
a crouch is not a fall), and released after 3 standing measurements. A confirmed fall adds a `fall_pose` object
in the walkway zones it lies in. EDGE, LIFT and FALL need a deck and site signals, which the synthetic notebook
data cannot score, so they have no MCC and run in shadow until a site validates them (see *Rule gate*).

At camera resolution (e.g. 768×448) the detector runs only on 128-px crops at native resolution inside
squares around what moved (32-px tile delta) and what is tracked, with a whole-frame pass every 10 frames
(tamserve-boxes `regions` + ByteTrack/Kalman). PPE is cached per track and refreshed every 5 frames off the
full-pass frames; fire/smoke tiles run once a second on moved, active and a round-robin share of tiles.

## Train and export (Colab)

Open `notebooks/vg360_train_export.ipynb` in Colab (one cell) and run it. Section 12i writes
`/content/vg360_merged/bundle/` and `vg360_bundle.zip`. Flags (environment variables):

| variable | default | effect |
|---|---|---|
| `NS_QUICK=1` | 0 | smoke test (small data, few epochs) |
| `VG360_RUN_CAMERA=0` | 1 | skip section 14 (camera-resolution evaluation through the Python/Rust C-ABI harness) |
| `VG360_RUN_GEN=0` | 1 | skip section 15 (generalization vs one 6-class YOLOX, 3 seeds) |
| `VG360_PHONE=0` | 1 | leave the phone path out of the bundle (otherwise 12i downloads YOLOMIT + PPC from PPC's releases, SHA-256 pinned) |
| `NS_MODELS=ltn_alert` | all four | train only these detector variants (the bundle exports `ltn_alert`) |
| `NS_CFG='{"epochs": 12, "n_train": 900}'` | — | override any `CFG` entry (JSON), e.g. a mid-size run between QUICK and full |

All training uses SAM; every model is evaluated by MCC; the notebook checks the Lean files with the Lean 4
kernel (no Mathlib). The notebook source is `notebooks/vg360_train_export.py`;
`python tools/mknb.py notebooks/vg360_train_export.py notebooks/vg360_train_export.ipynb` rebuilds the `.ipynb`.

## Build and run (Rust)

Requires Rust ≥ 1.98 (tamserve-boxes pins iogp-runtime `eaf4b262`, which declares 1.98; its code builds on
1.97 with `--ignore-rust-version`) and OpenVINO's C library at run time:

```bash
pip install openvino                      # or an OpenVINO archive
export LD_LIBRARY_PATH=$(python -c "import openvino, os; print(os.path.join(os.path.dirname(openvino.__file__), 'libs'))")
cargo build --release
./target/release/vg360-server user add --users users.json --name ana --role admin      # asks for a password
./target/release/vg360-server user key --users users.json --name ingest                 # prints an API key once
./target/release/vg360-server serve --bundle bundle/ --users users.json --tls-self-signed --addr 0.0.0.0:8443 --threads 4
./target/release/vg360-server frame --bundle bundle/ picture.png --camera RIG7-CAM03
```

```bash
curl -s --cacert state/tls/cert.pem https://localhost:8443/v1/chat/completions \
  -H "Authorization: Bearer $VG360_KEY" -H 'Content-Type: application/json' -d @- <<EOF
{"model": "vg360", "camera": "RIG7-CAM03", "t": 12.4,
 "messages": [{"role": "user", "content": [
   {"type": "text", "text": "Check IOGP rules"},
   {"type": "image_url", "image_url": {"url": "data:image/png;base64,$(base64 -w0 frame.png)"}}]}]}
EOF
```

The assistant message's `content` is a JSON string: `mode` (`frame` or `stream`), `alerts`
(`certain` / `deferred_fail_safe`), `held` (`deferred_hold`), objects or tracks, PPE with fused helmet and its
sources, tiles, uncertain facts, `runtime_events` from iogp-runtime, and per-stage timing. Pictures whose sides
(rounded down to multiples of 32) both exceed 128 go through the camera pipeline; others are resized to 128.
Send each camera's frames in time order with `t` in seconds: the runtime is stateful per camera.

### Phone possession: threshold and validation

The synthetic notebook frames have no phones, so `PHONE_RA` ships unvalidated and runs in shadow, like the
deck rules. A site scores it on its own footage. Collect the camera pipeline's per-person answers (`phone`
and `scored` in each result) on labelled clips, one line each:

```
{"group": "CAM-03/2026-12-08/clip-012", "rule": "PHONE_RA", "scores": {"phone_in_hand": 0.83, "no_phone": 0.17}, "alert": true}
```

then

```
vg360-server tune-scored --bundle bundle/ --labels review.jsonl --write --validation validation.json
```

This splits the clips by `group` (never by line: consecutive frames of a clip are nearly the same picture),
tunes the threshold for MCC on the training groups with the runtime's own decision rule, and reports the
MCC and confusion matrix on the held-out groups (`--holdout 0.3`, `--seed`). `--write` saves
`scored_thresholds.json` and points `bundle.json` `phone.thresholds` at it. `--validation` records the
**held-out** MCC for the gate. Arming still needs four-eyes approval under the default gate.

## Cameras

`vg360-server run --config site.toml` reads the cameras itself, through tamserve-boxes' camera sources
(GStreamer, reconnects with backoff, stall detection, ONVIF stream lookup, passwords kept out of URLs and
logs) with `colour = true`, so the PPE and fire/smoke classifiers get colour frames and the tracker gets
their luma. Each camera's newest frame goes through the camera pipeline `fps` times a second; alerts from
the per-camera iogp-runtime are logged, appended to `[alerts] jsonl`, and shown with each camera's health
on `GET /v1/cameras`. The OpenAI-compatible API keeps working alongside.

```toml
bundle = "bundle"
threads = 4
fps = 5.0
[http]
addr = "0.0.0.0:8443"
users = "users.json"          # see Access
tls_self_signed = true
[decode]                      # tamserve-boxes' [decode]
width = 768                   # sides must be multiples of 32
height = 448
[alerts]
jsonl = "/var/lib/vg360/alerts.jsonl"

[[camera]]
name = "RIG7-CAM03"
url = "rtsp://10.0.0.21:554/Streaming/Channels/102"   # or: onvif = "10.0.0.21"  (stream defaults to "colour")
user = "viewer"
password_file = "/etc/vg360/secrets/cam03"            # mode 600, or password_env = "CAM03_PASSWORD"
px_per_metre = 14.0                                   # this camera's floor scale for `near` (default: the bundle's)
[[camera.zone]]                                       # this camera's zones, in its (scaled) frame pixels
id = "Deck-East"
noun = "restricted-area"
poly = [[420, 160], [745, 160], [745, 434], [420, 434]]
```

`tamserve-boxes onvif --user viewer --password-file …` lists the cameras on the network and their streams.
`url` may also be a video file path, which replays a recording as a camera (how the user guide's
screenshots were made, with `tools/demo_frames.py` footage).
Building with cameras needs GStreamer's development files (`libgstreamer1.0-dev
libgstreamer-plugins-base1.0-dev`) and, at run time, its decoders (`gstreamer1.0-plugins-good/-bad`,
`gstreamer1.0-libav`); `--no-default-features` builds the server without them (`serve` / `frame` only).
Cameras are processed one after another on one thread; for many cameras, batch them per round.

## Operator console

![Live page](docs/user-guide/img/04-live.jpg)

`vg360-server` serves the operator console from test_clifford (its design, `static/app.css`, and its
live script, `static/live.js`, extended for fire/smoke tiles, forklifts and fused PPE):

| page | what it is for |
|---|---|
| `/` Overview | camera cards (latest frame, guard state, tracks, alerts per rule), guard alarm banner with re-aim guidance, alert feed |
| `/live` Live | every camera's latest frame with tracks, zones, PPE, fire/smoke tiles and deck positions; live alerts with snapshots; site signals |
| `/login` Sign in | user name and password; *Sign out* in the header ends the session |
| `/rules` Rules & evidence | the IOGP rules, their gate (approval, MCC vs floor, armed / shadow and why) and routing policy; incidents with proof lines and snapshot SHA-256; vesdb status |
| `/twin` Site twin | the Rig Twin editor (cameras and zones on the deck plan), *Apply to site* |
| `/settings` Settings | cameras and their grounding (image or deck), guard limits, endpoints |

Live updates are server-sent events on `/api/live/events` (`hello`, `frame` ≤ 4 Hz per camera, `alert`,
`signals`); `/api/live/<camera>/frame.jpg` is the latest frame. `POST /api/signals
{"suspended_load": true, "active": ["pipe-handling"]}` sends site signals from the rig control system to the
rules as signal objects.

## Access: logins, roles, TLS

The console and the API need a login unless authentication is explicitly turned off (`--no-auth` /
`[http] auth = "off"`, lab use only; the console then shows a red banner).

* **Users** — `vg360-server user add|key|list|remove --users users.json`. The file (mode 600, refused
  otherwise) holds argon2id password hashes (passwords ≥ 12 characters) and SHA-256 hashes of API keys; no
  secret is stored in clear. `VG360_PASSWORD` gives the password without a prompt.
* **Roles** — `viewer` (pages, live video, snapshots) < `operator` (+ site signals, re-capture guard
  references) < `engineer` (+ apply a Rig Twin) < `admin`. `api` keys reach `/v1` with
  `Authorization: Bearer <key>`; signed-in operators may also push frames to `/v1/chat/completions`.
* **Sessions** — a random 256-bit token in an `HttpOnly; SameSite=Strict` cookie (`Secure` over TLS), 12 h;
  *Sign out* ends it. A cookie-made change must come with this server's `Origin` (or `Referer`), so other sites
  cannot drive the console. A failed login waits 1 s; 5 in a row lock that user for a minute.
* **Audit** — logins, failed logins and every state change (signals, references, twin) are written with the
  user's name to the server log and, with vesdb, the evidence log (`console-action`).
* **TLS** — `tls_cert` + `tls_key` (PEM), or `tls_self_signed = true`, which makes a certificate once in
  `<state>/tls` (`tls_names` adds DNS names / IPs). rustls with the *ring* provider; HSTS is sent over TLS.
  Responses carry `nosniff`, `SAMEORIGIN` framing and a `frame-ancestors 'self'` policy.

```toml
[http]
addr = "0.0.0.0:8443"
users = "users.json"
tls_self_signed = true
tls_names = ["rig7-vg360.local", "10.0.0.5"]
```

## Rule gate: approval + MCC

Ported from test_clifford's rule pipeline: a rule **sounds** only when it is **armed**; every other rule runs
in **shadow** (evaluated, timed by iogp-runtime, recorded as evidence with `armed: false`, never sounded).
`/rules` shows each rule's approval, MCC against its floor, confusion matrix and the reason it is in shadow;
the overview shows armed / total; the gate is written to the evidence log at start (`rule-gate`).

* **Approved** in iogp-editor: the export's `version` has `approved_by` ≠ `author` (four eyes) and its
  `text_sha256` is the SHA-256 of the rule's text now — an edit after approval voids it.
* **Validated**: an MCC at or above the floor of its severity — critical **P1 0.85**, high **P2 0.75**,
  otherwise **P3 0.60** — from `validation.json`. The notebook writes one into the bundle (per rule MCC and
  `[tp, fp, fn, tn]` of the merged system on its held-out test); a site can replace it with scores from its
  own labelled footage.

```toml
[rules]
gate = "approval+mcc"            # or "mcc" (no sign-off yet), "off" (lab: every rule armed)
config = "rules/config.json"     # iogp-editor export with approvals (default: the bundle's config.json)
validation = "site_validation.json"   # default: <bundle>/validation.json
```

`serve` takes the same as `--gate`, `--rules-config` and `--validation`. `[alerts] shadow = [...]` still
forces rules into shadow whatever the gate says.

## Camera guard

With `[guard]` (on by default in `run`), each camera is watched by test_clifford's camera guard (pure-Rust
features + robust homography, no OpenCV). The first frames become the reference, saved to
`<state>/reference/<camera>.png`; `POST /api/cameras/<camera>/reference` (or the button on `/live`)
re-captures it after a camera is re-aimed.

* **Aligned** — analytics as drawn.
* **Compensated** — a small knock (default ≤ 8 % shift, 5°, 6 % zoom, ≥ 60 matched points): image zones are
  carried through the measured homography and the deck map through its inverse, so rules keep working while
  the alarm (CAMERA MOVED, with "move view RIGHT 3.1 %"-style guidance) asks for the camera to be put back.
* **Paused** — a larger move, or a blocked / lost view (after their hold times): no detections and no rules on
  that camera until it is aligned again.

A stream that gives no frame for 10 s (or three frame periods, if longer) is **stalled**: its guard reports
VIEW LOST at once, analytics stay paused until the guard confirms the view again, and a `stream-stalled`
event goes to the evidence log.

On a camera calibrated with `vg360-calib` (below), the guard and the calibration tamper monitor are two
separate checks. The guard compensates a small knock so that detections and image zones keep working. The
tamper monitor measures the same knock in metres on the deck: if it moves the deck mapping by more than
`tol_m` (default 10 cm), the calibration is INVALID and the camera's geometric alerts are muted until it is
recalibrated, proposed and confirmed, even while the guard shows **Compensated**.

```toml
[guard]
every = 5          # measure once a second at 5 fps
ref_frames = 5
max_shift = 0.08   # compensation limits
```

## Evidence

Every raised alert keeps a JPEG snapshot of its frame under `<state>/evidence/<incident>.jpg` with its SHA-256
in the alert (`/api/evidence/<incident>/snapshot.jpg`). With vesdb ([test1_vesdb](https://github.com/dhaneshkk/test1_vesdb),
through test_clifford's `vg360-evidence`) the incident is also written as `hazard-detected` + `alert-raised` in one
never-repeated write, with the deployment's provenance (rule set and model SHA-256), calibration changes and
camera-guard changes. Writes go through their own thread; with a spool file they survive vesdb being down.

```toml
[evidence]
url = "http://vesdb.local:3000"
rig = "desert-rig-7"
spool = "state/vesdb.spool"
# tokens: VG360_VESDB_WRITE_TOKEN, VG360_VESDB_AUDIT_TOKEN (environment, never this file)

[alerts]
shadow = ["SMOKE_DECK"]   # forced to shadow: recorded but not sounded (armed = false), whatever the rule gate says
```

Without `[evidence]` the server still reads `VG360_VESDB_URL` / `VG360_VESDB_WRITE_TOKEN` / `VG360_RIG` /
`VG360_VESDB_SPOOL`; without either, snapshots stay local.

## Deck geometry and the Rig Twin

A camera with `twin_camera = "C5"` takes its pose (position, mount height, heading, tilt, field of view,
resolution) and the zones it watches from the applied Rig Twin (`twin = "rig_twin.json"` in site.toml, or
*Apply to site* on `/twin`, saved to `<state>/twin.json`). Its `in` and `near` facts are then measured on the
deck in millimetres instead of image pixels, so "within 4 m of a forklift" means 4 m anywhere in the frame.

The ground map is an **integer** homography (`vg360_core::deck`): the foot pixel at 2× scale goes to deck
millimetres by floor division with ~50-bit coefficients built from the camera model (it agrees with
`vg360_geom::camera::Camera::ground` to within 2 mm on the rig twin). Certificates stay exact: the decision
for a box jittered by t px is fixed if it holds at the four corners of the jitter box, because a
linear-fractional map takes its extremes at the corners and floor division keeps that order.
`proofs/DeckCerts.lean` proves this (kernel + core `grind`/`omega`, no Mathlib), together with the half-plane
and distance bounds used for `in` and `near`. Twin zone rules map to zone nouns (`red` → restricted-area,
`height` → height-zone, `lift` → drop-zone; `[twin_zone_nouns]` to change). A compensated camera composes the
deck map with the guard's inverse homography, so its feet still land on the right deck spots.

## Camera calibration (`vg360-calib`)

`notebooks/vg360_rig_calibration.ipynb` (single cell) is the reference calibration pipeline and the place
where its tamper classifier is trained with SAM and scored by MCC. `crates/vg360-calib` ports the runtime
parts to Rust:

```bash
vg360-server calibrate --ga ga_deck.json --frames snapshots/ --out calib/   # twin_cameras.json, overlays, coverage
```

The same pipeline runs inside the server: with `[calibration] ga = "ga_deck.json"`, an engineer presses
**Calibrate now** on the console's Calibration page; the server takes snapshots from the live cameras,
calibrates in a background thread, keeps the previous results in `history/`, and hot-reloads the new ones
as proposals by that engineer (another engineer confirms). A run survives a server restart.

- `vg360-server ga-vectorise --drawing ga.png --mounts mounts.json --out ga_deck.json` turns a scanned or
  exported GA sheet into the GA JSON (the notebook's vectoriser, ported); the console can also take the
  sheet directly (`ga = "ga.png"`, `ga_mounts = …`).
- Zones drawn on the GA are in the calibration's plan frame by construction; Rig Twin zones on calibrated
  cameras are fitted to it from the mast positions and refused when they do not agree (`twin_tol_m`).
- Tag detection is hardened for H.264 streams (multi-pass corner median, edge-line refinement, contrast
  normalisation), and the guard watches slow lens degradation (sharpness and contrast against the
  reference over 10 minutes: WARN / DEGRADED).

The run covers the temporal median, LSD lines, vanishing points (focal length, up, deck axes), AprilTag
detection, IPPE and a joint bundle adjustment with VP priors, held-out tag checkpoints and a quality gate.
It then aligns the GA drawing (scale from the tags) and refines each camera on the GA lines. It finishes
with coverage, blind spots and overlaps, `vg360.twin-cameras/v1` records, overlays and a deck SVG.

With `[calibration] dir = "calib"` and `calibration = "<id>"` per camera, `vg360-server` does three things:

- it uses the measured camera models;
- it runs each calibration through the Lean-proved lifecycle in `proofs/Calibration.lean`: PROPOSED, then
  an engineer confirms on the **Calibration** page, and INVALID when the camera moves, until a new proposal
  is confirmed;
- it watches every calibrated camera with the tamper monitor (5-class features, metric deck shift from the
  measured rotation, k-consecutive debounce). A deck shift above `tol_m` is INVALID whatever the
  classifier says, and a lost view (VIEW_LOST: darkness, fog, a grey or frozen stream) is INVALID too.
  The monitor checks only frames the server reads from the camera's own stream, on the server's clock.

A calibrated camera's geometric alerts, from rules with a zone or a distance, sound only while its
calibration is confirmed and valid and the camera is watched by the tamper monitor. A camera without
`reference_<id>.png` is logged as not watched (shown on the Calibration page and `GET /api/calibration`)
and its calibration cannot be confirmed. A confirmation is also refused for a NEEDS_REVIEW calibration, by
the engineer who proposed it, or when the record, overlay or reference changed on disk since the proposal.
**Propose again** re-reads the camera's record, reference and overlay from `dir`, so a re-run of
`vg360-calib` is picked up without a restart. Confirming a calibration (or proposing a changed one)
re-captures the camera guard's reference at the new pose, so the guard does not keep compensating against
the view from before the camera moved. `[calibration] dir` and `tamper_model` are relative to site.toml. See [docs/user-guide/calibration.md](docs/user-guide/calibration.md)
for what is ported and what stays in the notebook (LINEA, the GA drawing vectoriser, the floor plan from
the CCTV alone, as-built comparison).

Parity:

- `cargo test -p vg360-calib` covers geometry conventions against the engine's camera, LSD, VPs, IPPE,
  soft-L1 LM, coverage rings, and the lifecycle against every Lean theorem, exhaustively.
- `python tools/calib_synthetic.py DIR && VG360_CALIB_DATA=DIR cargo test -p vg360-calib --test synthetic`
  calibrates the notebook's own synthetic deck and requires a deck error p90 below 25 cm per camera. The
  initialisation and bundle adjustment on the notebook's own observations agree with scipy's solution to
  within 3 cm.

## Parity tests

* `cargo test -p vg360-core` replays `tests/golden/*.json`: geometry and certificates, decode + NMS + soft
  filter, calibrated states, fusion + routing (300 scenes, every decision set), Pillow bilinear resize / crops /
  windows (byte-exact), motion. The vectors are made by the notebook's own functions, pulled out of
  `notebooks/vg360_train_export.py` by name: `python tools/golden.py`.
* `VG360_BUNDLE=bundle cargo test -p vg360-engine -- --nocapture` replays `bundle/golden/e2e.json`: the
  notebook's `MergedPipeline` on exported test frames, through the Rust pipeline and the same OpenVINO IR.

## Layout

```
Cargo.toml                    workspace (vg360-core, vg360-engine, vg360-server)
crates/vg360-core/src         adapter bundle decode filter fusion geometry imageops motion routing states
crates/vg360-engine/src       ov (OpenVINO model) models frame (FramePipeline) camera (CameraPipeline)
crates/vg360-server/src       main.rs (axum server + CLI), site.rs (cameras), live.rs, console.rs, evidence.rs, twin.rs,
                              gate.rs (approval + MCC), auth.rs (users, roles, sessions, keys), access.rs (HTTP layer, TLS)
crates/vg360-server/static    console assets from test_clifford (app.css, live.js, twin/index.html)
notebooks/                    vg360_train_export.py (cell source) and .ipynb; vg360_rig_calibration.py / .ipynb
proofs/                       NSYolox.lean (NS detector), MergedRouting.lean (routing soundness), DeckCerts.lean
                              (deck certificates), Calibration.lean (calibration lifecycle, VP focal identity,
                              coverage partition, tamper debounce);
                              the per-run certificate files are exported into bundle/proofs/
tests/golden/                 core parity vectors
tools/                        golden.py, mknb.py, export_section.py (section 12i of the notebook),
                              demo_frames.py (synthetic rig footage from the notebook's scene generator),
                              calib_synthetic.py (the calibration notebook's synthetic deck for vg360-calib tests)
docs/user-guide/              operator, rules/approval, administrator, API and troubleshooting guides + screenshots
```
