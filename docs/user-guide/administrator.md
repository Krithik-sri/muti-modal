# Administrator guide

This guide covers installing and running `vg360-server` on a site: cameras, accounts, TLS, rules, the Rig
Twin and the evidence log.

- [What runs where](#what-runs-where)
- [Install](#install)
- [The site file](#the-site-file)
- [Cameras](#cameras)
- [Users, roles and API keys](#users-roles-and-api-keys)
- [TLS](#tls)
- [Rules and the gate](#rules-and-the-gate)
- [Rig Twin and deck calibration](#rig-twin-and-deck-calibration) (and [Camera calibration](calibration.md))
- [Camera guard](#camera-guard)
- [Evidence and audit](#evidence-and-audit)
- [The state folder](#the-state-folder)
- [Settings page](#settings-page)
- [Checklist before go-live](#checklist-before-go-live)

## What runs where

- **Training** happens in the Colab notebook (`notebooks/vg360_train_export.ipynb`), which exports a
  **bundle**: OpenVINO models, `bundle.json`, the iogp-editor `config.json`, `validation.json` (per-rule MCC)
  and proofs.
- **On site**, one `vg360-server` process reads the cameras (GStreamer), runs the analytics on the CPU,
  serves the console and the OpenAI-compatible API, and writes evidence.

```
cameras (RTSP / ONVIF) ──► vg360-server run --config site.toml ──► console  https://host:8443/
                                  │                               API      /v1/chat/completions
                                  └─► state/ (evidence, references, twin, tls)  ─► vesdb (optional)
```

## Install

```bash
# build (Rust ≥ 1.98, GStreamer development files for the cameras)
sudo apt-get install -y libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
     gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav
cargo build --release
# OpenVINO's C library at run time
pip install openvino
export LD_LIBRARY_PATH=$(python -c "import openvino, os; print(os.path.join(os.path.dirname(openvino.__file__), 'libs'))")
```

On a Raspberry Pi 5 (ARM64), follow [Running on a Raspberry Pi 5](raspberry-pi.md) instead: hardware,
sizing, OpenVINO for ARM64 and a systemd service.

Unzip the notebook's `vg360_bundle.zip` next to the site file, for example as `/opt/vg360/bundle/`.

## The site file

`site.toml` holds the whole site. Paths are relative to the file.

```toml
name = "Desert Rig 7"
bundle = "bundle"
threads = 4                 # OpenVINO threads
fps = 5.0                   # frames per camera per second through the analytics
state_dir = "state"         # default: "state" next to this file
twin = "rig_twin.json"      # a Rig Twin export applied at start (one applied in the console wins)

[http]
addr = "0.0.0.0:8443"
users = "users.json"        # logins and API keys; required unless auth = "off"
tls_self_signed = true      # or tls_cert = "cert.pem" + tls_key = "key.pem"
tls_names = ["rig7-vg360.local", "10.0.0.5"]

[rules]
gate = "approval+mcc"
config = "rules/config.json"          # iogp-editor export with approvals (default: the bundle's)
validation = "rules/validation.json"  # per-rule MCC (default: <bundle>/validation.json)

[decode]
width = 768                 # the camera pipeline wants sides that are multiples of 32
height = 448

[alerts]
jsonl = "/var/lib/vg360/alerts.jsonl"
shadow = []                 # rules forced to shadow, whatever the gate says

[guard]                     # on by default
every = 5

[evidence]                  # optional: vesdb
url = "http://vesdb.local:3000"
rig = "desert-rig-7"
spool = "state/vesdb.spool"

[[camera]]
name = "RIG7-CAM03"
url = "rtsp://10.0.0.21:554/Streaming/Channels/102"
user = "viewer"
password_file = "/etc/vg360/secrets/cam03"
px_per_metre = 14.0
[[camera.zone]]
id = "Deck-East"
noun = "restricted-area"
poly = [[420, 120], [760, 120], [760, 440], [420, 440]]

[[camera]]
name = "RIG7-CAM05"
onvif = "10.0.0.22"
user = "viewer"
password_env = "CAM05_PASSWORD"
twin_camera = "C5"          # deck model and zones from the Rig Twin
```

Start it with `vg360-server run --config site.toml`. At start it prints the rule gate ("2 of 9 armed …"),
the access mode and the address. Unknown keys are refused, so a typo stops the server instead of being
ignored.

## Cameras

- `url = "rtsp://…"`, or `onvif = "host"` to look the stream up over ONVIF (`stream = "colour"` by
  default: the PPE and fire/smoke classifiers need colour). A file path also works, which is useful for
  replaying recordings.
- Credentials: `user` plus `password_file` (mode 600; the server refuses a file others can read), or
  `password_env`. Passwords never appear in URLs, logs or the console. **Settings** shows only the host.
- `capture = "auto"` (default), `"onvif"`, `"rtsp"` or `"stream"`: where a calibration run takes its full-resolution
  stills from. `auto` falls back from ONVIF to RTSP to the live frames; see [Capture sources](calibration.md#capture-sources).
- `onvif_snapshot = "http://10.0.0.21:2020/onvif/device_service"`: the ONVIF device service for snapshots, for a camera given
  by `url`. It must be `http://` or `https://`, with no credentials in it (put them in `user` and `password_file`). It defaults to
  the `onvif` host of the camera. `capture = "onvif"` needs one of the two.
- Zones: either `[[camera.zone]]` polygons in the camera's frame pixels (after scaling to `[decode]`
  width/height), with `px_per_metre` for distances; or `twin_camera` to take a deck model and zones from
  the Rig Twin. Not both.
- Zone nouns used by the rules: `restricted-area`, `exclusion-zone`, `walkway`, `height-zone`, `drop-zone`.

Sources reconnect with backoff, and a stalled stream is detected and restarted.
`tamserve-boxes onvif --user viewer --password-file …` lists cameras and their streams.

## Users, roles and API keys

Accounts live in the users file. It holds argon2id password hashes and SHA-256 hashes of API keys, never a
password or key in clear, and it must be mode 600.

```bash
vg360-server user add    --users users.json --name ana  --role admin       # asks for the password (≥ 12 chars)
vg360-server user add    --users users.json --name omar --role engineer
vg360-server user add    --users users.json --name vic  --role viewer
vg360-server user key    --users users.json --name ingest                  # prints a new API key ONCE
vg360-server user list   --users users.json
vg360-server user remove --users users.json --name vic
```

`VG360_PASSWORD=… vg360-server user add …` sets the password without a prompt, for provisioning scripts.
Running `add` again for an existing name replaces the password and roles. Restart the server after
changing the file.

| role | pages + live | site signals, guard reference, push frames | apply Rig Twin | `/v1` API |
|---|---|---|---|---|
| viewer | ✓ | | | read (GET) |
| operator | ✓ | ✓ | | ✓ |
| engineer | ✓ | ✓ | ✓ (+ propose / confirm calibrations) | ✓ |
| admin | ✓ | ✓ | ✓ | ✓ |
| api key | | | | ✓ |

How sessions and requests are protected:

- **Sessions**: a random 256-bit token in an `HttpOnly; SameSite=Strict` cookie (`Secure` over TLS), valid
  for 12 hours. Sessions are kept in memory, so a restart signs everybody out.
- **Cross-site protection**: a change made with a session cookie must carry this server's `Origin`
  (or `Referer`). Requests with an API key are exempt.
- **Brute force**: a failed sign-in waits 1 s; five failures in a row lock that user for 60 s.
- **Headers**: `nosniff`, `X-Frame-Options: SAMEORIGIN`, `frame-ancestors 'self'`, `Referrer-Policy:
  same-origin`, and HSTS over TLS.

`[http] auth = "off"` (or `serve --no-auth`) disables logins: every request is an administrator and the
console shows a red banner. Use it only on an isolated test bench.

## TLS

- `tls_cert` + `tls_key`: PEM files from your CA.
- `tls_self_signed = true`: the server makes a certificate once, in `<state>/tls/cert.pem` and `key.pem`
  (key mode 600), for `localhost` plus `tls_names`. Hand out its fingerprint so users can check it:
  `openssl x509 -in state/tls/cert.pem -noout -fingerprint -sha256`.

TLS uses rustls with the *ring* provider. Without either setting the server speaks plain HTTP; put it
behind a TLS proxy in that case.

## Rules and the gate

See [Rules, approvals and the MCC gate](rules-and-approval.md) for the meaning. As an administrator you:

1. Put the approved iogp-editor export where `[rules] config` points. Its zone nouns and predicates must be
   ones the bundle's models ground (person, hard hat, vest, goggles, forklift, fire, smoke, the zone nouns
   above, suspended load, fallen person); a rule about anything else never fires.
2. Put the site's validation scores where `[rules] validation` points, or leave it out to use the bundle's
   `validation.json`.
3. Restart, then check **Rules & evidence** and the start-up line `rule gate (approval + MCC): N of M armed`.

`[alerts] shadow = ["SMOKE_DECK"]` forces a rule to shadow, for example during hot work with a permit.

## Rig Twin and deck calibration

![Site twin](img/07-site-twin.png)

**Site twin** embeds the Rig Twin editor: rig components, cameras (position, mount height, heading, tilt,
field of view) and zones on the deck plan, with the expected alert load. An **engineer** presses **Apply to
site**. Every camera with `twin_camera = "Cn"` then takes:

- its **deck model**: foot points map to deck millimetres through an exact integer homography, so `near`
  and `in` are measured on the deck with certified margins;
- its **zones**: twin zone rules map to zone nouns (`red` → restricted-area, `height` → height-zone,
  `lift` → drop-zone; change this with `[twin_zone_nouns]`).

Cameras calibrated in the console (**Calibrate now** on the Calibration page, with `[calibration] ga` set)
or offline with `vg360-calib calibrate` / `vg360-server calibrate` (see [Camera calibration](calibration.md))
use their measured camera model in place of the twin's, under the calibration lifecycle. `[calibration]
dir`, `ga` and `tamper_model` are relative to site.toml, like the other paths. The applied twin is saved to `<state>/twin.json` and re-applied at the next start. Each calibration change is
written to the evidence log. FALL needs a deck-calibrated camera, because head height and tilt come from
the camera model.

In-app calibration runs take their settings from `[calibration]`: `ga` (the GA drawing, required; a sheet image also
needs `ga_mounts`), `snapshots` (default 9, at least 3), `snapshot_every_s` (default 2.0, more than 0), `auto_every_h`
(scheduled runs; absent or `0` is off, otherwise at least 0.01, and it needs `ga`) and `auto_quiet_s` (default 300, 0 or
more: no scheduled run in the first seconds after start). A value out of range stops the server at start. See
[Automatic calibration runs](calibration.md#automatic-calibration-runs).

Re-fits of one moved camera (see [Re-fit a moved camera](calibration.md#re-fit-a-moved-camera)) take these settings:

- `auto_refit` (default `true`): the tamper monitor, the camera guard and the drift check may start a re-fit, staged
  for an engineer. `false` turns all three off, drift checks included; the **Re-fit** button still works.
- `refit_cooldown_s` (default `900`, 0 or more): seconds between two triggered re-fits of one camera.
- `refit_after_compensated_s` (default `300`, more than 0): how long the camera guard may compensate without a break
  before a re-fit starts.
- `drift_check_every_h` (default `6.0`; `0` is off, otherwise at least `0.01`): hours between drift checks of the
  permanent tags. The first check comes after `auto_quiet_s`.
- `drift_px` (default `2.0`, more than 0): a drift check whose median tag-corner offset is over this many pixels
  starts a re-fit.

A value out of range stops the server at start. Offline, `vg360-calib refit --dir … --camera … --frames … --ga … --out …`
re-fits one camera (usage in [Re-fit a moved camera](calibration.md#re-fit-a-moved-camera)).

## Camera guard

Enabled by default. Each camera's first frames become its reference (`<state>/reference/<camera>.png`);
the view is then measured every `every` frames.

```toml
[guard]
enabled = true
every = 5           # once a second at 5 fps
ref_frames = 5
max_shift = 0.08    # compensation limits: 8 % shift,
max_rot_deg = 5.0   # 5 degrees,
max_scale = 0.06    # 6 % zoom,
min_inliers = 60    # with at least 60 matched points
```

Within the limits, a moved camera is **Compensated**: zones follow the measured shift, and the operator is
asked to re-aim it. Beyond them, or when the view is blocked or lost, the camera is **Paused** with no
analytics. Operators re-capture a reference only after a deliberate, approved re-aim (see the
[Operator guide](operator.md#camera-guard-alarms-when-a-camera-is-moved)). A stream with no frame for 10 s
is reported as VIEW LOST at once and its analytics pause (`stream-stalled` in the evidence log).

On a camera calibrated with `vg360-calib`, a compensated knock can still make its calibration INVALID: the
calibration guard measures the move in metres on the deck, and above `tol_m` it mutes the camera's
geometric alerts until a new calibration is proposed and confirmed (see
[Camera calibration](calibration.md#the-calibration-guard)). Confirming a calibration re-captures the
camera's guard reference at the confirmed pose.

## Evidence and audit

- Every raised alert keeps a JPEG snapshot under `<state>/evidence/`, with its SHA-256 in the alert.
- `[alerts] jsonl` appends every runtime event (raised and cleared, with proofs) to a file for your SIEM.
- With `[evidence]` (vesdb), each incident is written as `hazard-detected` + `alert-raised`. Also written:
  the deployment's provenance (rule-set and model SHA-256), the rule gate at start, calibration and
  camera-guard changes, and **console actions**: sign-ins, failed sign-ins, signal changes, reference
  re-captures and twin applications, each with the user's name. Writes go through a spool file when vesdb
  is down. Tokens come from the environment (`VG360_VESDB_WRITE_TOKEN`, `VG360_VESDB_AUDIT_TOKEN`), never
  from the file.
- Without vesdb, console actions are written to the server log as `audit: <user> <action> -> <status>`.
- **`<state_dir>/evidence/events.jsonl`** is written whether or not vesdb is configured. It holds every camera
  event (for example `camera-offline`, `calibration-changed`, `calibration-health-changed`,
  `manual-assistance-required`) and every incident, one JSON object per line:
  `{"t_unix": 1765280400.12, "camera": "RIG7-CAM03", "type": "calibration-health-changed", "data": {...}}`.
  `t_unix` is seconds since the Unix epoch. The file is append-only: the server never truncates or rotates it,
  so rotate it externally (for example with `logrotate`) if it grows too large.

Calibration runs write these events too, for the site (camera `site`):

- `calibration-run-started`: the run as it starts, manual or scheduled.
- `calibration-run-finished`: the run's id, kind, manifest SHA-256 and each camera's outcome.
- `calibration-run-promoted`: the run's id, who promoted it and the cameras that kept their calibration (`kept`). When the
  promotion comes from **Propose this run**, it also lists the cameras that `changed`.
- `calibration-run-failed`: the run's id and the error.
- `calibration-run-cancelled`: who cancelled a capture.

Each camera whose calibration a promotion changes also gets `calibration-proposed`.

A re-fit writes `calibration-refit-triggered` on its camera: the trigger, the detail (for example the alarm class,
or the guard's compensated seconds), and either the run it started or the error that refused it. A drift check
writes `calibration-drift-check`: the number of tags seen, the median and largest offset in pixels, or
`inconclusive` when fewer than 2 known tags were in view.

## The state folder

```
state/
  evidence/       alert snapshots (JPEG) and events.jsonl (every camera event and incident, one JSON line each)
  reference/      camera-guard reference pictures
  tls/            self-signed certificate and key
  twin.json       the Rig Twin applied in the console
  calibration.json  calibration lifecycle per camera (proposed / confirmed by, INVALID after a move)
  vesdb.spool     evidence waiting for vesdb (if configured)
```

Back it up with the users file and the rules files.

## Settings page

![Settings](img/08-settings.png)

Shows the cameras (source host only, grounding, zones, guard), the guard limits in force, the access mode
(login, TLS certificate), your own account and the endpoints.

## Checklist before go-live

- [ ] `users.json` has named accounts, one per person, at least two admins, mode 600
- [ ] TLS on: a CA certificate, or a self-signed one with its fingerprint given to users
- [ ] every camera shows **POSITION CORRECT** on the Overview, and its reference picture is the approved view
- [ ] zones drawn or applied from the Rig Twin, and checked on **Live** with a person walking them
- [ ] the iogp-editor export is approved (four eyes); the site validation file has MCC for each rule you
      intend to arm; **Rules & evidence** shows the armed rules you expect
- [ ] vesdb configured and receiving (`rule-gate` and `provenance` events at start)
- [ ] `[alerts] jsonl` or vesdb wired to the control-room alarm system for **armed** alerts only
