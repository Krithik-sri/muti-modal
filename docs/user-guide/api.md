# API guide

`vg360-server` exposes the cascade as an **OpenAI-compatible** chat-completions endpoint: you send a frame
as an `image_url`, and the assistant message's content is the analysis as a JSON string. Any OpenAI client
library works.

## Access

Every request needs a credential:

- **API key** (machines): `Authorization: Bearer vg360_…`. An administrator creates it with
  `vg360-server user key --users users.json --name <client>`; it is shown once.
- **Session cookie** (browser): a signed-in operator may push frames; a viewer may only read.

| endpoint | method | needs |
|---|---|---|
| `/v1/chat/completions` | POST | API key, or operator and above |
| `/v1/models`, `/v1/cameras` | GET | API key, or viewer and above |
| `/api/live`, `/api/live/events`, `/api/live/<camera>/frame.jpg`, `/api/evidence/<incident>/snapshot.jpg` | GET | viewer and above (session) |
| `/api/health` | GET | viewer and above (session): each camera's calibration-health verdict |
| `/api/signals`, `/api/cameras/<camera>/reference` | POST | operator and above (session) |
| `/api/twin` | GET / POST | viewer / engineer (session) |
| `/api/calibration` | GET | viewer and above (session): per calibrated camera its lifecycle, whether the tamper monitor watches it, the last check, and the run's `ga_skipped` |
| `/api/calibration/<camera>/propose`, `/api/calibration/<camera>/confirm`, `/api/calibration/<camera>/refit` | POST | engineer (session) |
| `/api/calibration/runs`, `/api/calibration/runs/<id>` | GET | viewer and above (session): the staged runs, newest first; one run with its manifest |
| `/api/calibration/runs/<id>/files/<name>` | GET | viewer and above (session): a file of a run (png, json or svg) |
| `/api/calibration/runs/<id>/propose`, `/api/calibration/run/start`, `/api/calibration/run/cancel` | POST | engineer (session) |

`POST /api/twin` answers `400` with `{"ok": false, "error": "..."}` for a twin that does not parse (for
example a zero-sided `res`, a `fov` or `pitch` out of range, bad `calibration_points`) or does not fit the
site's cameras. Calibration actions that are refused (four eyes, NEEDS_REVIEW, a camera not watched, files
changed since the proposal) answer `409` with the reason.

Without a credential the API answers `401`, and with too low a role `403`, in OpenAI's error format:
`{"error": {"message": "...", "type": "authentication_error" | "permission_error"}}`.

## Send a frame

```bash
curl -s --cacert state/tls/cert.pem https://rig7-vg360.local:8443/v1/chat/completions \
  -H "Authorization: Bearer $VG360_KEY" -H 'Content-Type: application/json' -d @- <<EOF
{"model": "vg360", "camera": "RIG7-CAM09", "t": 12.4,
 "messages": [{"role": "user", "content": [
   {"type": "text", "text": "Check IOGP rules"},
   {"type": "image_url", "image_url": {"url": "data:image/png;base64,$(base64 -w0 frame.png)"}}]}]}
EOF
```

```python
import base64, json
from openai import OpenAI

client = OpenAI(base_url="https://rig7-vg360.local:8443/v1", api_key=VG360_KEY)   # httpx verify= your cert
png = base64.b64encode(open("frame.png", "rb").read()).decode()
r = client.chat.completions.create(
    model="vg360",
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "Check IOGP rules"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}}]}],
    extra_body={"camera": "RIG7-CAM09", "t": 12.4})
result = json.loads(r.choices[0].message.content)
for e in result["runtime_events"]:
    print(e["kind"], e["rule"], e["subject"], e["proof"])
```

- `camera` (default `CAM-SYN`) and `t` (seconds; default: now) are extra body fields. Send each camera's
  frames **in time order**: timing (`for at least 3 seconds`), grace and cooldown are kept per camera.
- Pictures whose sides, rounded down to multiples of 32, both exceed the detector input (128 px) go through
  the **camera pipeline** (tracks, regions, staggered tiles). Smaller pictures are resized to 128 px and go
  through the **frame pipeline**.
- `stream: true` is refused, because each frame is one completion. The body limit is 32 MB.

Frames pushed this way also appear on the console: the Live and Overview pages, alerts, evidence
snapshots. Their alerts go through the same [rule gate](rules-and-approval.md) as camera alerts.
`tools/demo_frames.py --push` is a small working client.

## The result

`choices[0].message.content` is a JSON object:

| field | what |
|---|---|
| `mode` | `stream` (camera pipeline) or `frame` |
| `alerts` | decisions this frame: `{rule, subject, status}` with status `certain` or `deferred_fail_safe` |
| `held` | decisions held back by a `hold` policy (`deferred_hold`) |
| `runtime_events` | what iogp-runtime **raised** or **cleared** this frame, after timing, with `proof` lines, `severity`, `alert` |
| `tracks` / objects | boxes, classes, track ids, zones, deck position in metres when calibrated |
| PPE | per person: hard hat (fused from the crop and the detected hard hat), vest, goggles, each `yes` / `no` / `unknown` |
| tiles | fire/smoke tile states |
| `guard` | camera-guard state (on `run` cameras) |
| `timing` | per-stage milliseconds |

An alert from `runtime_events` sounds only if its rule is armed. The console and the evidence record carry
`armed: true/false`, and `GET /v1/cameras` shows each camera's health and latest alerts.

## Live feed

`GET /api/live/events` is a server-sent-events stream (session cookie) with these events:

- `hello`: the full state;
- `frame`: per camera, at most 4 Hz;
- `alert`: with `armed`, the incident id and the snapshot SHA-256;
- `signals`.

Each camera in `GET /api/live` (under `cameras`) and the payload of its `frame` event carry a `health` field:
the camera's calibration-health verdict (see [Calibration health](calibration.md#calibration-health)), or null
until the first verdict. The `frame` event payload is `{"fps", "latest", "health"}`.

## Calibration health

`GET /api/health` (session, viewer and above) returns every camera's verdict, keyed by camera name. A camera
with no verdict yet is absent.

```json
{
  "cameras": {
    "RIG7-CAM03": {"health": "OK", "reason": null, "detail": "", "next_step": ""},
    "RIG7-CAM05": {
      "health": "NEEDS_ASSISTANCE",
      "reason": "MOVED_TOO_FAR",
      "detail": "calibration INVALID: the camera moved",
      "next_step": "re-run vg360-calib, then propose and confirm the new calibration"
    }
  }
}
```

- `health`: `OK`, `AUTO_CORRECTING` or `NEEDS_ASSISTANCE`.
- `reason`: one of `STREAM_DOWN`, `BLOCKED`, `VIEW_LOST`, `MOVED_TOO_FAR`, `NEEDS_REVIEW`, `NOT_CONFIRMED`,
  `NOT_WATCHED`, `DEGRADED`, `TOO_FEW_TAGS`, `GATE_FAILED`, `CAPTURE_FAILED`, `REFIT_READY`, or null. Its meanings are in the [Calibration health](calibration.md#calibration-health) table.
- `detail` and `next_step`: plain-words text for the console; empty for `OK`.

`GET /v1/cameras` (API key, or viewer and above) lists each camera's `status` and its `calibration_health` with the
same shape as one entry of `/api/health`.

## Calibration runs

A run is the staged result of **Calibrate now** or of the schedule (see [Automatic calibration runs](calibration.md#automatic-calibration-runs)).

- `GET /api/calibration/runs` returns `{"runs": [...]}`, newest first.
- `GET /api/calibration/runs/<id>` returns `{"run": {...}, "manifest": {...}}`. The manifest maps each file of the run to its SHA-256. An unknown run answers `404`.
- `GET /api/calibration/runs/<id>/files/<name>` returns one file: a top-level file (`overlay_CAM-01.png`, `twin_cameras.json`, `report.json`, `deck_coverage.svg`) or a still, `snapshots/<camera>/frame_00.png`. The content type follows the extension. Any other name answers `404`.
- `POST /api/calibration/runs/<id>/propose` promotes a finished run: its results become the current ones, PROPOSED by the caller. It redirects to `/calibration` on success. It answers `409` with the reason when the run is unknown, its files changed on disk, or no camera calibrated ok.
- `POST /api/calibration/run/start` starts **Calibrate now**, and `POST /api/calibration/run/cancel` cancels the capture in progress. Both answer `409` with the reason when refused (for example a run already in progress, or no `ga`).

A run's `phase` is `capturing`, `calibrating`, `done`, `failed` or `cancelled`. `kind` is `manual`, `scheduled` or
`refit` (see [Re-fit a camera](#re-fit-a-camera)). Each outcome's `result` is `ok`, `needs_review` or `failed`.

Every run also has `cameras` (the site cameras it covers: empty for a manual or scheduled run, which covers all of them,
and one camera for a re-fit), `trigger` (what started it: `null` for a manual or scheduled run; for a re-fit `engineer`,
`tamper: SHIFTED`, `guard: compensated for 312 s` or `drift: median 3.1 px`), `auto` (`true` when a trigger started it:
such a run is staged and never promoted by itself) and `base_twin_sha256` (the SHA-256 of `twin_cameras.json` when a
re-fit started; promotion is refused with `409` once that file has changed). A re-fit's outcome carries `refit`:

```json
"RIG7-CAM02": {
  "result": "ok", "reasons": [], "record_sha256": "a41e…",
  "refit": {
    "delta": {"position_m": 0.041, "rotation_deg": 0.62, "focal_pct": 0.1, "deck_shift_p90_m": 0.05},
    "rms_px": 0.4, "tags_used": [1, 2, 3], "motion_from": "reference"
  }
}
```

`delta` is the measured move: position in metres, rotation in degrees, focal length in percent, and the deck shift at
the 90th percentile in metres. `motion_from` is `reference` when the move was measured against the reference image, or
`tags` when the reference was not usable and the pose came from the tags alone.

## Re-fit a camera

`POST /api/calibration/<camera>/refit` re-fits one camera against the permanent AprilTags (see
[Re-fit a moved camera](calibration.md#re-fit-a-moved-camera)). It needs the engineer role (session), and is the API
form of the **Re-fit** button: the run is promoted at once and proposed by the caller, and another engineer confirms.
It answers:

- `303` (redirect to `/calibration`) when the re-fit started;
- `409` when a calibration run is already in progress (capturing or calibrating);
- `404` when the camera has no calibration link (`calibration = "<id>"` in `site.toml`) or is not calibrated yet
  (run **Calibrate now** first);
- `400` for any other refusal, such as no `[calibration] ga` on the site.

A manual re-fit that needs review is adopted anyway, with its outcome `needs_review`, and its camera then shows NEEDS
REVIEW. Triggered re-fits start by themselves (see [Re-fit a moved camera](calibration.md#re-fit-a-moved-camera)); they are
staged, and an engineer proposes one with `POST /api/calibration/runs/<id>/propose`.

The site writes these evidence events (camera in the `camera` field, see [Evidence and audit](administrator.md#evidence-and-audit)):

- `calibration-refit-triggered`: a trigger asked for a re-fit. `{"camera", "trigger", "detail", "started": true, "run"}`
  when it started, or `{"camera", "trigger", "detail", "started": false, "error"}` when it was refused (only a new refusal
  is written, not every frame that repeats it);
- `calibration-drift-check`: one drift check of the permanent tags. `{"camera", "n_tags", "median_px", "max_px",
  "inconclusive": false}` when it measured them; `{"camera", "n_tags": null, "median_px": null, "max_px": null,
  "inconclusive": true}` when fewer than 2 known tags were in view; `{"camera", "inconclusive": true, "error"}` when the check failed.

```json
{
  "id": "20261210T010203Z",
  "kind": "scheduled",
  "phase": "done",
  "started_by": "scheduler",
  "started_at": "2026-12-10T01:02:03Z",
  "finished_at": "2026-12-10T01:04:41Z",
  "message": "staged as run 20261210T010203Z: not adopted until it is promoted",
  "captured": {"RIG7-CAM01": 9, "RIG7-CAM03": 9},
  "sources": {"RIG7-CAM01": "onvif 2560×1440", "RIG7-CAM03": "rtsp 2560×1440 (onvif: snapshot not supported)"},
  "outcomes": {
    "RIG7-CAM01": {"result": "ok", "reasons": [], "record_sha256": "3f2a…"},
    "RIG7-CAM03": {"result": "failed", "reasons": ["capture: no frames within 78 s (rtsp: …)"], "record_sha256": null}
  },
  "manifest_sha256": "9c1e…",
  "promoted_by": null,
  "promoted_at": null,
  "kept": []
}
```

`promoted_by` and `promoted_at` are set once the run is promoted, and `kept` lists the cameras that kept their
calibration because they failed in the run.
