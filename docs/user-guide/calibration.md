# Camera calibration

Rules that use the deck need every camera calibrated. That covers distances ("within 4 m of a forklift",
"within 1 m of an edge"), drop zones under a crane and falls. `vg360-calib` is the Rust port of the
rig-calibration notebook (`notebooks/vg360_rig_calibration.ipynb`), built into `vg360-server`. It
calibrates the cameras from a few snapshots, AprilTags and the GA drawing: an engineer presses
**Calibrate now** on the console's Calibration page, or runs `vg360-server calibrate` offline. The console then puts each calibration through a lifecycle: an
engineer must confirm it before it is trusted, and it becomes invalid when the camera moves.

- [What you need](#what-you-need)
- [From a GA sheet to the GA JSON](#from-a-ga-sheet-to-the-ga-json)
- [Run the calibration](#run-the-calibration)
  - [In the console](#in-the-console)
  - [Offline](#offline)
- [Capture sources](#capture-sources)
- [Automatic calibration runs](#automatic-calibration-runs)
- [What comes out](#what-comes-out)
- [Use it on the site](#use-it-on-the-site)
- [Confirm in the console](#confirm-in-the-console)
- [Zones and the plan frame](#zones-and-the-plan-frame)
- [The calibration guard](#the-calibration-guard)
  - [Lens health](#lens-health)
- [Re-fit a moved camera](#re-fit-a-moved-camera)
- [Calibration health](#calibration-health)
- [What is and is not ported](#what-is-and-is-not-ported)

## What you need

- **Snapshots**: about 9 gray or colour frames per camera, a few seconds apart. In the console they are
  taken from the live cameras; offline, put them in one folder per camera, named after the camera's
  `camera_id` in the GA JSON. People and vehicles drop out of the temporal median.
- **AprilTags** (family tag36h11, matte rigid print) of known edge length:
  - size each tag so it is **≥ 30 px across** in the image, for example about 0.45 m at 10 m or 0.75 m at
    20 m for an 880 px lens;
  - at least one tag must lie **flat** on the deck, because it defines the deck plane and the plan origin;
  - cameras that overlap should share **≥ 2** tags, and every camera must be linked to the others through
    shared tags (a camera that shares none is left **not calibrated**, and the run says which);
  - upright tags on handrails or equipment faces also link the cameras.
- **The GA JSON** (`vg360.ga-deck/v1`): deck outline, deck lines, equipment footprints with heights,
  camera mast marks (`camera_mounts[].mast_du`, image size), and the `apriltags` list (`id`, `size_m`,
  `mount: flat | upright`), and optionally `zones` (see [Zones](#zones-and-the-plan-frame)). Units are
  the drawing's own: the scale comes from the tags. It can be made from the GA sheet itself (next
  section); the notebook writes an example (`ga_deck_input.json`), and `python tools/calib_synthetic.py
  DIR` writes one with synthetic frames.

## From a GA sheet to the GA JSON

The GA drawing usually arrives as a PDF or a scan. `vg360-server ga-vectorise` (the Rust port of the
notebook's vectoriser, `vectorize_ga` + `ga_json_from_drawing`) turns the sheet into the GA JSON:

```bash
vg360-server ga-vectorise --drawing ga.png --mounts mounts.json --out ga_deck.json --check ga_check.png
```

- `ga.png`: the sheet as an image (export a PDF page to PNG at about 200 dpi first).
- `mounts.json`: what the sheet does not show:

  ```json
  {"site": "RIG-07", "deck": "MAIN-DECK",
   "camera_mounts": [{"camera_id": "CAM-01", "mast_px": [35.4, 535.7], "image_size": [1280, 720]}],
   "apriltags": [{"id": 2, "size_m": 0.6, "mount": "flat"}],
   "zones": [{"id": "RED-1", "rules": ["red"], "polygon_px": [[320, 470], [590, 320], [600, 350], [335, 495]]},
             {"id": "LIFT-1", "rules": ["lift"], "center_px": [380, 320], "r_px": 60}]}
  ```

  `mast_px` is each camera's mast marked on the sheet, in sheet pixels (any image viewer shows them);
  zones are optional and drawn in sheet pixels too.
- `ga_check.png`: the sheet with what was found drawn on it. Check it before calibrating.

The steps follow the notebook: deskew from the dominant direction of long LSD segments; ink by Otsu
threshold, specks removed; the deck outline from the biggest ink component, moved onto its line's centre;
equipment from the enclosed paper regions inside the deck, grown onto their outline's centre; stairs from
blocks with at least 6 evenly spaced treads. Footprints get a default height of 2.5 m
(`height_source: default`): edit the JSON where you know better.

![Vectorised GA sheet](img/16-ga-vectorised.jpg)

*The notebook's scanned GA sheet (1.2° skew, blur, noise, JPEG): outline in blue, equipment in green,
mast marks in red. The pipe rack is drawn across the HPU skid, so both come out in pieces.*

On that sheet (`python tools/calib_synthetic.py DIR --drawing`, then `cargo test -p vg360-calib --test
drawing`): deskew 1.20° (true 1.2°), deck outline IoU 0.99, the five equipment boxes at IoU 0.89–0.99.
Calibrating the synthetic frames with the vectorised GA (masts clicked with about 0.6 m error) recovers
the GA scale to 0.01 % and places every camera within 10 cm of its true position. The notebook's own
classic path (without its LINEAE network) fails on that sheet.

In the console, `ga` may be the sheet itself: with `ga = "ga.png"` and `ga_mounts = "mounts.json"` the
sheet is vectorised at each run; `ga_deck_vectorised.json` and `ga_check.png` are written next to the
results, and the check image is shown on the Calibration page.

## Run the calibration

### In the console

With `[calibration] ga = "ga_deck.json"` in `site.toml` (see [Use it on the site](#use-it-on-the-site)),
lay out the tags, keep the cameras still, and press **Calibrate now** on the **Calibration** page
(engineers and admins). The server then:

1. takes `snapshots` full-resolution stills (default 9) of every camera with `calibration = "<id>"`,
   `snapshot_every_s` apart (default 2 s), from the sources described in [Capture sources](#capture-sources).
   The page shows the count per camera and refreshes itself; **Cancel** stops it;
2. scales the snapshots back to each camera's native size from the GA (`camera_mounts[].image_size`) if the
   decoder resizes the stream (`[decode]`);
3. calibrates all cameras together in a background thread (lens estimate included). Detection keeps
   running. The results and snapshots are first staged in `<dir>/runs/<id>/`; `<dir>` is not touched yet;
4. promotes the run (a manual run is promoted at once, see [Automatic calibration runs](#automatic-calibration-runs)):
   the previous results move to `<dir>/history/<time>/`, the new results are written and adopted. Each camera
   whose record, reference or overlay changed is **PROPOSED by the engineer who pressed Calibrate now**, so
   another engineer must confirm it; its guard reference is re-captured. A camera the run could not place (no
   tag linked it to the others) is dropped from calibration: it shows **NOT CALIBRATED** and its geometric
   alerts are recorded but not sounded.

The **Calibration runs** card on the Calibration page lists the newest ten runs: when each started, whether it
was manual or scheduled, each camera's outcome (ok, needs review or failed, with the reasons) and its overlay
where there is one.

Before the first run, the cameras show NOT CALIBRATED. (Without `ga`, the server expects vg360-calib's
output in `dir`, and a missing `twin_cameras.json` or record is an error at start, as before.)

If the run fails as a whole (for example no camera is linked to another through a shared tag), the current
calibration stays as it was and the snapshots are kept in `<dir>/runs/<id>/snapshots/` so the run can be
repeated offline. A camera that failed on its own keeps its calibration when the run is promoted.

A run survives a restart of the server: the run (`<dir>/run.json`) and each snapshot as it is taken
(`<dir>/pending/<camera>/`) are on disk. After a restart the page says "resumed after a restart", the
snapshots already taken are kept, and the run takes the rest and calibrates; a run that was calibrating
starts its calibration again.

![A calibration run in the console](img/14-calibration-run.jpg)

*A run from the console. CAM-01 shared no tag with the other two cameras in this run, so it stays
"not calibrated"; CAM-02 and CAM-03 are proposed and await confirmation.*

### Offline

```bash
vg360-server calibrate --ga ga_deck.json --frames snapshots/ --out calib/
# the same as: vg360-calib calibrate ...   (options: --no-ga-refine, --min-person-px 48, --lens lens.json, --no-lens-estimate)
```

```
[CAM-01] PROPOSED · f 879.8 px · 3 tags, corner RMS 0.085 px · GA line match 0.681 · coverage 310.2 m²
[CAM-02] PROPOSED · f 1040.5 px · 4 tags, corner RMS 0.195 px · GA line match 0.737 · coverage 291.8 m²
[CAM-03] PROPOSED · f 757.3 px · 7 tags, corner RMS 0.633 px · GA line match 0.821 · coverage 263.0 m²
deck: walkable 756.3 m², covered 61.7 %, 5 blind spot(s); 6.4 s -> calib/
```

Per camera, the run goes through these steps:

1. **Temporal median** of the snapshots, then **lens straightening** (see [Lens distortion](#lens-distortion)).
2. **Line segments** with LSD, using OpenCV's defaults, and duplicates merged.
3. **Vanishing points** by sequential RANSAC. They give the focal length (Lean `focal_from_orthogonal_vps`),
   the world-up direction, and the deck-axis directions.
4. **AprilTag detection**, in several passes (2×, 3× and native resolution, two binarisation splits, and a
   locally contrast-normalised copy for compressed CCTV). The corners are the median over every pass
   that decodes the tag, averaged with a sub-pixel fit of the tag's four border edges. On the synthetic
   deck re-encoded with H.264 at CRF 35, this halves the 90th-percentile corner error (0.50 → 0.27 px,
   mean 0.20 → 0.14 px) and recovers one more small tag.

For the whole site:

5. **Hold out** about 25 % of the flat tags as checkpoints, never a tag that links a camera to the others.
6. **Chain** single-tag poses (IPPE) from the reference tag: the flat tag that links the most cameras.
7. **Joint bundle adjustment** of all camera poses, focal lengths and tag poses: soft-L1 Levenberg–Marquardt
   with the vanishing-point priors.
8. **Align the GA drawing**: scale, rotation and translation for the whole site, fitted by orientation-aware
   chamfer of the projected GA lines in every camera, with occlusion by equipment.
9. **Refine each camera** on the GA lines. The refinement is kept only if the camera still agrees with its
   tags.
10. **Coverage**: deck cells where a standing person is at least 48 px tall and not hidden behind equipment,
    then blind spots and overlaps.

A camera is **NEEDS_REVIEW** in any of these cases: fewer than 2 tags in the fit, tag-corner RMS above
1 px, a checkpoint tag's edge off by more than 2 %, or two cameras placing a checkpoint more than 10 cm
apart.

On the notebook's synthetic deck (36 × 24 m, three cameras, known poses), the deck error of every camera is
below the notebook's success threshold of 25 cm at the 90th percentile. In the run above it was 3–8 cm at
the median and 7–23 cm at p90. The GA scale was recovered to within 0.2 %.

## Capture sources

The stills for a run come from each camera itself, at its native resolution, not from the server's own decoded
frames (768 × 448 by default), where the AprilTags are too small. Each camera's `capture` setting in `site.toml`
picks the source (see the [Administrator guide](administrator.md#cameras)):

| `capture` | source |
|---|---|
| `auto` (default) | ONVIF snapshot; if there is none, a full-size RTSP grab; if that fails too, the server's live frames |
| `onvif` | ONVIF snapshots only; the camera fails in the run with the reason |
| `rtsp` | a separate, short-lived full-size RTSP stream only |
| `stream` | the server's live frames, upscaled to full size (less detail) |

With `auto`, each source that fails is skipped and the reason is noted; `onvif` and `rtsp` never fall back. The
runs card shows the source each camera used.

- **ONVIF snapshot**: the camera's ONVIF device service (`onvif_snapshot`, or the `onvif` host) gives the
  snapshot address of its largest profile, and the JPEG is fetched from it with the camera's `user` and
  password (Digest or Basic). Snapshots are optional, and many cameras do not offer them. The TP-Link Tapo
  C320WS answers `GetSnapshotUri` with `ActionNotSupported`, so `auto` uses its RTSP stream instead.
- **RTSP**: the camera's stream is opened at its full size for the length of the capture.
- **Size**: the stills are taken at the size the GA sheet gives the camera (`camera_mounts[].image_size`), else
  the live frame size, else `[decode]`. A still of another size is resized, and the run says so.
- **Deadline**: each camera must deliver all its snapshots within `snapshots × snapshot_every_s + 60 s` of the
  run's start. A camera that does not is failed (`capture: no frames within …`), and the run calibrates the
  others. If no camera delivers, the run ends as failed.

The ONVIF client only reads: it sends `GetCapabilities`, `GetProfiles` and `GetSnapshotUri`, and the HTTP GET of
the snapshot. It never sends PTZ, imaging, relay, reboot or `Set*` requests.

## Automatic calibration runs

A run can also start on a schedule, without anyone at the console. The settings are in `[calibration]` of
`site.toml` (see the [Administrator guide](administrator.md#rig-twin-and-deck-calibration)):

- `auto_every_h`: start a run every this many hours. Absent or `0` means off; otherwise at least `0.01`. It needs
  `ga`, and does nothing without it.
- `auto_quiet_s`: no scheduled run in the first this many seconds after the server starts. Default `300`; `0` for none.

The scheduler checks every 30 seconds. It never starts a run while another is capturing or calibrating, and the
next run is due the given number of hours after the start of the last one (manual or scheduled). The Calibration
page shows when the next run is due.

**Staged runs.** A scheduled run calibrates into its own folder and waits there. It never replaces the confirmed
calibration by itself. An engineer presses **Propose this run** on the run in the runs card
(`POST /api/calibration/runs/<id>/propose`). That promotes the run: its results become the current ones, PROPOSED
by that engineer, and another engineer confirms them as usual. The button appears on a finished run that has at
least one camera calibrated ok and is not promoted yet. A manual run (**Calibrate now**) is promoted at once, so
its cameras are proposed as soon as it finishes.

Promotion checks the run's `manifest.json` first. If a file of the run changed on disk, the promotion is refused
with `409`, and the run is left as it is.

**Folder layout.** Each run is kept in `<dir>/runs/<id>/`. The id is the start time in UTC, for example
`20261210T010203Z` (with `-2`, `-3`… when two runs start in the same second):

```
calib/runs/20261210T010203Z/
  snapshots/CAM-01/frame_00.png    the full-resolution stills, per camera
  twin_cameras.json, report.json   vg360-calib's results
  deck_coverage.svg
  overlay_CAM-01.png, reference_CAM-01.png
  run.json                         the run: phase, outcomes, promotion
  manifest.json                    SHA-256 of every other file in the folder
```

**A failed camera keeps its calibration.** When a run is promoted, a camera whose outcome is `failed` (its stills
or its calibration failed) keeps its current record, overlay and reference. The run's `kept` list names those
cameras, and the evidence log records them in `calibration-run-promoted`. A camera that needs review is adopted
too, but it cannot be proposed or confirmed until its tags are fixed (see [Confirm in the console](#confirm-in-the-console)).

**Retention.** Finished runs are kept: the newest 20, every promoted run, and every run started in the last 24
hours. Older runs are deleted when a run finishes.

## What comes out

| file | what |
|---|---|
| `twin_cameras.json` | `vg360.twin-cameras/v1`: per camera its intrinsics, extrinsics, the plan↔image homographies, quality (tags, RMS, checkpoints, GA match, review reasons), coverage (FOV polygon, range, overlaps) and a guard reference; site coverage (walkable area, covered shares, blind spots) |
| `overlay_<camera>.png` | the camera's background (the straightened median when a lens is used): detected lines in **red**, the GA drawing projected through the calibration in **green** |
| `reference_<camera>.png` | the background the tamper monitor compares live frames against. Always the **raw** median, never the straightened one, because live frames are raw |
| `deck_coverage.svg` | the deck plan: each camera's coverage, equipment, blind spots (hatched) |
| `report.json` | per-camera `lens` (coefficients, source, plumb-line score curve), reference tag, held-out tags, `unlinked_cameras` (`{camera, reason}` per camera left out), checkpoints, GA scale and alignment, tag poses |

`twin_cameras.json` also carries the run's `report`. Its `ga_skipped` is set when the GA drawing could not
be used (fewer than 2 calibrated cameras carry a GA mast mark): the plan frame then comes from the tags
alone, the reason is added to every camera's review reasons, and the Calibration page shows it in a banner.

![Overlay of a calibrated camera](img/10-calibration-overlay.jpg)

*Green GA lines on the red detected lines: the calibration fits.*

![Deck coverage](img/11-deck-coverage.png)

## Lens distortion

Wide-angle CCTV lenses bend straight edges (barrel distortion). A pinhole calibration of such a camera gets
a biased focal length and can lose the tag chain between cameras. `vg360-calib` therefore straightens the
temporal median first and runs everything else (lines, vanishing points, tags, adjustment, GA alignment,
coverage, overlay) on the straightened image, so the pinhole maths is unchanged.

The model is OpenCV's radial one, `x_d = x_u (1 + k1 r² + k2 r⁴)`, with `r` the radius normalised by the focal
length about the image centre. Where the coefficients come from, per camera:

1. **A lens file**, `--lens lens.json`: `{"CAM-01": {"k1": -0.21, "k2": 0.0}, "default": {"k1": -0.15}}`.
   The camera's own entry wins, then `"default"`. The coefficients are OpenCV's, so they apply to the focal
   length found by the calibration.
2. **The plumb-line estimate** (default). The straight edges of the deck, equipment and tile joints are
   traced on the raw median and fitted by lines for each candidate k1 (a coarse grid from -0.6 to +0.1 in
   half-diagonal units, then a golden-section refinement). The k1 under which the most edge fragments fall
   on common straight lines wins. It is **accepted only if its score beats k1 = 0 by at least 10 %**;
   otherwise the camera is treated as pinhole. On the undistorted synthetic deck the gain is 0-2 %, on
   barrel-distorted ones 14-30 %. Only k1 is estimated. `--no-lens-estimate` turns it off.
3. **Nothing**: pinhole, as before.

The coefficient is converted to OpenCV units with the final focal length. The status line shows it,
`... · lens k1 -0.152 (plumb-line)`, and `twin_cameras.json` records it in the intrinsics:

```json
"intrinsics": {"f_px": 877.3, "cx": 640.0, "cy": 360.0,
               "distortion": {"model": "radial", "k1": -0.152, "k2": 0.0, "source": "plumb-line"}}
```

`source` is `file` or `plumb-line`. With no lens the field stays the string `"none"`. `report.json` has a
`lens` object per camera with the coefficients, the source and the plumb-line score curve.

Things to know:

* `reference_<camera>.png` is the **raw** median, because the tamper monitor compares raw live frames with it.
  `overlay_<camera>.png` is drawn on the straightened median, so its lines are straight by construction.
* The intrinsics describe the **straightened** image: a pixel from the camera must be undistorted with
  the recorded k1/k2 before the homographies or the pinhole model are applied to it.
* `vg360-server` reads `intrinsics.distortion` (`"none"`, absent, or the `radial` object; any other model is
  refused when the calibration is loaded) and undistorts each detection box (feet, width, head row) before
  the deck lookup, after the tamper guard's compensation. The deck map itself stays a homography.
* The tamper guard's rotation reading (`deck_shift_from_homography`) still treats raw pixels as pinhole
  pixels. It is accurate for small shifts near the image centre and degrades toward the edges of a strongly
  distorted lens.
* A radial model folds back on itself at `1 + 3 k1 r² = 0`. If that radius is inside the frame (for example
  k1 = -0.3 with a 760 px focal length at 1280 × 720) the corners cannot be straightened, and the plumb-line
  estimate may be rejected. Pass the coefficient with `--lens` in that case.
* Tags that the straightened median loses (resampling blurs small ones) are looked for on the raw median
  and their corners are moved through the lens.

To look at a camera's lens before calibrating, run the estimate on its own:

```bash
vg360-calib lens --frames snapshots/ --out lens_check/ [--curve]
```

```
CAM-01 k1_d -0.173 (half-diagonal 734.3 px units) score gain +23.8 % · VP f 880 px -> k1 -0.249 (OpenCV)
```

`k1_d` is in half-diagonal units (no focal length is known yet); the vanishing-point focal length of the
straightened median converts it to OpenCV's k1. It writes `raw_<camera>.png` and `undistorted_<camera>.png`
so you can check that the deck edges are straight. `--curve` also prints the score curve.

## Use it on the site

```toml
[calibration]
dir = "calib"                          # calibration results (vg360-calib's output, or written by Calibrate now); relative to site.toml
ga = "ga_deck.json"                    # the GA drawing: enables Calibrate now in the console
snapshots = 9                          # frames per camera for Calibrate now (≥ 3)
snapshot_every_s = 2.0                 # seconds between them
auto_every_h = 24.0                    # optional: scheduled runs every 24 h (absent or 0: off; needs ga)
auto_quiet_s = 300.0                   # no scheduled run in the first 300 s after start
auto_refit = true                      # re-fit a camera when a trigger fires (staged for an engineer)
refit_cooldown_s = 900.0               # at least 15 min between triggered re-fits of one camera
refit_after_compensated_s = 300.0      # a camera compensated for longer than this triggers a re-fit
drift_check_every_h = 6.0              # drift check of the permanent tags (0: off)
drift_px = 2.0                         # a drift median above this many px triggers a re-fit
# ga = "ga.png"; ga_mounts = "mounts.json"   # or the GA sheet itself, vectorised at each run
twin_tol_m = 1.0                       # Rig Twin vs calibration: largest mast mismatch for using twin zones
tamper_model = "calib/tamper_model.json"   # optional: the notebook's SAM-trained tamper classifier
every_s = 1.0                          # tamper check interval per camera
tol_m = 0.10                           # deck shift that invalidates a calibration

[[camera]]
name = "RIG7-CAM01"
url = "rtsp://…"
calibration = "CAM-01"                 # this camera's id in twin_cameras.json
capture = "auto"                      # calibration stills: auto, onvif, rtsp or stream (see Capture sources)
twin_camera = "C1"                     # optional: deck zones from the Rig Twin (same plan frame as the GA)
```

The calibrated camera model replaces the Rig Twin's for deck grounding and the fall model. Zones still
come from the Rig Twin, which must use the GA drawing's plan frame.

Every calibrated camera needs its `reference_<id>.png`. Without it (or if it cannot be read) the server logs
a warning, the camera is **not watched** by the tamper monitor (the Calibration page says so, and
`GET /api/calibration` gives `"monitored": false` with the reason), its geometric alerts stay muted, and its
calibration cannot be confirmed.

## Confirm in the console

**Calibration** (in the console's top bar) shows the latest calibration run and the **Calibrate now**
button, then lists every camera (those without a calibration as **NOT CALIBRATED**): its overlay, focal length,
position, tags and RMS, GA match, checkpoints, coverage, who proposed and who confirmed it, and the latest
tamper check. Under them is the deck coverage plan.

![Calibration page](img/12-calibration-page.jpg)

The lifecycle follows the Lean model in `proofs/Calibration.lean`:

- A new `twin_cameras.json` is **proposed** automatically: by the engineer who ran **Calibrate now**, or by
  `vg360-calib` when the file was written offline and picked up at start-up. Its geometric alerts, from
  rules with a zone or a distance, are recorded but **not sounded** until an engineer confirms it.
- An **engineer** opens the overlay, checks that the green GA lines lie on the deck's real lines, and presses
  **Confirm calibration**. The confirmer cannot be the person who proposed it (four eyes). The
  confirmation, with the SHA-256 of the record, the overlay and the reference, goes to the evidence log.
  These are the hashes taken when the calibration was proposed: if `twin_cameras.json`, the overlay or the
  reference changed on disk since then, the confirmation is refused, so propose again.
- Confirming re-captures the camera guard's reference from the next frames (`reference-reset` in the
  evidence log), and gives the engine the calibrated camera model again. The guard then measures moves from
  the confirmed pose, not from the view it had before the camera was knocked and recalibrated.
- A confirmation is refused for a camera the tamper monitor does not watch (no reference image) and for a
  calibration that needs review.
- If the camera moves (see below), the calibration becomes **INVALID**: its geometric alerts are suppressed
  again (Lean `no_zone_alert_when_invalid`), and a pending proposal is voided
  (`invalid_observation_voids_proposal`). Only a new proposal followed by a confirmation clears it
  (`only_confirm_clears_invalid`). Press **Calibrate now** again (or put the camera back), then press
  **Propose again** and have another engineer confirm.
- **Propose again** re-reads the camera's record, camera model, reference image and overlay from
  `[calibration] dir` (no restart needed after a re-run of `vg360-calib`). If the calibration changed, its
  earlier confirmation no longer counts, the engine gets the new camera model, and the guard reference is
  re-captured.
- Cameras with **NEEDS REVIEW** cannot be proposed or confirmed, and are never pending, even if an earlier
  calibration of the camera was proposed: re-run the calibration with more or bigger tags.

## Zones and the plan frame

A calibrated camera lives in the GA drawing's plan frame. Its deck zones must be in that frame too, or
"in the red zone" is tested against the wrong part of the deck. Two ways keep them right:

- **Zones on the GA drawing** (recommended). Add `zones` to the GA JSON, in drawing units
  (`polygon: [[x, y], …]` or `center` + `r`), or in sheet pixels in the mounts file of `ga-vectorise`.
  `rules` names the twin rules (`red` → restricted-area, `height` → height-zone, `lift` → drop-zone) or
  `noun` names a zone noun directly; `cameras` (GA camera ids) limits a zone to some cameras. The
  calibration writes them to `twin_cameras.json` in metres, and the calibrated cameras use them. They are
  in the calibration's frame by construction; the deck coverage plan draws them (dashed orange). On a
  calibrated camera, GA zones take precedence over the Rig Twin's.
- **Rig Twin zones, checked**. When cameras are both in the Rig Twin (`twin_camera`) and calibrated, the
  server fits the twin's plan to the calibration (rotation and shift, from the twin's mast positions and
  the calibrated camera positions) every time either changes. If the masts agree within `twin_tol_m`
  (default 1 m) the twin's zones are moved into the GA frame; if they do not, the twin's zones are **not
  used** on those cameras, and the page and the evidence log (`twin-calibration-alignment`) say so. With
  one such camera only the identity is checked; with two, the fit cannot detect a mirrored plan, so three
  or more are better.

![Zones and plan frame](img/15-zones-plan-frame.jpg)

*GA zones in use; the Rig Twin of a different rig is refused because its masts are 1.6 m off after the
best fit.*

## The calibration guard

Every `every_s` of server time, each calibrated camera's frame is compared with its reference. Only frames
the server reads from the camera's own stream are checked; frames posted to `/v1/chat/completions` under a
site camera's name are analysed but do not feed the tamper monitor, and a request's `t` never sets its
clock.

1. A **5-class tamper classifier** (OK, SHIFTED, OCCLUDED, DEFOCUSED, VIEW_LOST) runs on 7 features:
   matched and inlier points, inlier ratio, corner displacement, sharpness ratio, flat-area change and
   brightness change. Without `tamper_model` it uses the notebook's rule baseline.
2. Whenever a homography to the reference is found, the **metric test** runs, whatever the class. The
   measured homography is read as a camera rotation, and its effect on the deck mapping is measured: a
   90th-percentile shift above `tol_m` is SHIFTED (zone rules invalid), even if the classifier said
   OCCLUDED or DEFOCUSED (a camera knocked upward sees more sky and often looks like that). Below `tol_m`,
   OK and SHIFTED are decided by the pixel shift (SHIFTED_MINOR, logged only, or OK); OCCLUDED, DEFOCUSED
   and VIEW_LOST stay as classified. SHIFTED without a homography is VIEW_LOST.
3. A **k-consecutive debounce** (Lean `count`: bursts shorter than k never alarm, k sustained checks always
   do) turns the class into an observation for the lifecycle. SHIFTED and VIEW_LOST give INVALID;
   OCCLUDED and DEFOCUSED give DEGRADED (alerts continue, flagged).

So a calibration becomes INVALID not only when the camera moves but also when its view is lost: darkness,
dense fog, a lens covered completely, or a grey or frozen stream. It stays INVALID after the view comes
back; an engineer proposes and confirms it again.

State changes are written to the evidence log (`calibration-guard-state-changed`).

**Camera guard and calibration.** The camera guard (see the [Administrator guide](administrator.md#camera-guard))
and this calibration guard both notice a knocked camera, with different consequences. The camera guard
**compensates** a small knock: detections continue and image zones follow the measured shift. The
calibration guard measures the knock in metres on the deck: above `tol_m` (10 cm by default; a knock of
under one degree can be enough at range) the calibration is **INVALID** and geometric alerts (zones,
distances) are muted, even though the camera guard shows **Compensated** and other alerts continue.
A stalled stream (no frame for 10 s) makes the camera guard report VIEW LOST at once (`stream-stalled` in
the evidence log).

![A knocked camera](img/13-calibration-invalid.jpg)

*A camera knocked by 0.8°: the measured rotation (0.81°) moves its deck mapping by 0.51 m at the 90th
percentile, more than `tol_m`. After 3 consecutive checks the calibration is INVALID, and a confirmation is
refused until a new calibration is proposed.*

### Lens health

The tamper classes catch sudden changes. A lens that slowly gets dirty, salted or fogged never trips
them, so each check also records the frame's sharpness and RMS contrast relative to the calibration
reference (frames classed as tampered are left out). Over the last 600 checks (10 minutes at
`every_s = 1`), the median of each is compared with the reference: below 0.75 the lens is **WARN**
(schedule a clean), below 0.55 it is **DEGRADED**. DEGRADED is a DEGRADED observation for the lifecycle:
zone alerts still sound and a pending proposal is kept (Lean `lens_degraded_keeps_zone_alerts`,
`lens_degraded_keeps_pending`), but the camera stays flagged until the lens is cleaned and the
calibration is proposed and confirmed again (`lens_degraded_is_sticky`). The median ignores passing people and vehicles, and
RMS contrast does not change with the camera's gain or the light level. The first 60 checks are
LEARNING. Changes are written to the evidence log (`lens-health-changed`).

![Lens health](img/17-lens-health.jpg)

The thresholds come from synthetic tests (a veil that halves the contrast, a 4-pass box blur), not from
site footage: check them against your cameras' night and rain behaviour before relying on WARN.

> **Tamper classifier MCC.** The notebook trains its classifier with SAM and scores it by MCC on ORB
> features. The Rust runtime computes the same 7 features, but the point matcher is the camera guard's
> pure-Rust one, so the geometric features are on the same scale without being identical. Re-score the
> MCC on footage from your site before relying on the classifier's DEGRADED classes. The deck-shift path to
> INVALID does not depend on the classifier: the metric test runs on every check with a homography and
> overrides any class. VIEW_LOST, the other path to INVALID, does come from the classifier (or from a
> SHIFTED class with no homography).

## Re-fit a moved camera

When one camera is knocked, a full calibration run is more than it needs: the deck, the permanent AprilTags and
the other cameras are still right. A **re-fit** re-solves that one camera only. It takes a few snapshots of the
camera and solves its pose and focal length against the tags, with each tag's pose held at the value of the current
calibration. The tags are fixed, so the plan frame, the scale and every other camera stay as they were. The lens is
kept from the camera's record. No vanishing points, no other camera and no GA refinement are used.

The move is measured against the old reference image, not against the tags alone. A camera that was GA-refined
may carry a correction that the tags do not give, so the re-fit measures how far the view moved between the
reference and the new frames, and applies only that motion to the record. A GA-refined camera that did not move
therefore reports about 0 cm and 0°. If the reference image is missing, the pose comes from the tags alone; for a
GA-refined camera the run then notes it as a review reason.

**What comes out.** A re-fit is a staged run, like any other (see [Automatic calibration runs](#automatic-calibration-runs)).
Its folder holds a complete result set: the current results with only that camera's record, overlay and reference
replaced. Nothing in `<dir>` changes until the run is promoted, and promoting it re-proposes that camera alone. Each
re-fit reports its measured move, which the runs card and the camera's health note show:

- the position change (cm) and the rotation (°);
- the focal length change (%);
- the **deck shift**: the 90th percentile of how far the deck point seen at a pixel moves, in cm.

The same numbers are in the record (`calibration.refit`) and in `report.json` (`refit`).

**Quality gate.** A re-fit uses the calibration gate: the tag-corner RMS must stay at or under 1 px, and each flat
tag left out in turn (when 3 or more tags are in view) must be predicted from the others to within 2 % of its edge
and 10 cm of its place. A re-fit
that fails the gate is **NEEDS REVIEW**, with reasons such as:

- `only N tag(s) in the fit`
- `tag corner RMS 1.40 px`
- `checkpoint tag 3 edge +2.6 %`
- `checkpoint tag 3 off by 14 cm`

A camera with fewer than 2 known tags in view does not get a result at all. The run fails for that camera with
`re-fit: only N known tag(s) visible [...] (M detected)`, and the current calibration stays as it was.

**Triggers.** With `auto_refit = true` (the default), a re-fit starts by itself when:

- the tamper monitor raises a **SHIFTED** alarm on the camera;
- the camera guard has been **Compensated** without a break for longer than `refit_after_compensated_s`;
- a drift check finds the permanent tags shifted: every `drift_check_every_h` hours the known tags in a live
  frame are compared with where the calibration puts them, and a median offset above `drift_px` pixels starts a
  re-fit. The check starts after `auto_quiet_s` and is inconclusive when fewer than 2 known tags are in view.

No triggered re-fit starts while a run is capturing or calibrating, while a re-fit of that camera is already
waiting, or within `refit_cooldown_s` of the last triggered re-fit of that camera. A camera that is not calibrated
is never re-fitted by a trigger. Set `auto_refit = false` to turn all triggers off, drift checks included. The
**Re-fit** button still works.

**Triggered re-fits are only staged.** Nothing applies them by itself. An engineer finds the run in the **Calibration
runs** card, where it is listed as a re-fit with its trigger (for example `(auto: tamper: SHIFTED)`) and its measured
move. **Propose this run** appears when the camera came out ok; another engineer then confirms, as usual. A re-fit that
needs review has no proposal button: re-fit the camera again, or run **Calibrate now**. Applying small re-fits
automatically is planned for a later release.

**The Re-fit button.** Each calibrated camera on the **Calibration** page has a **Re-fit** button (it is shown only
when `[calibration] ga` is set, and disabled while a run is in progress). It starts the re-fit at once, as a run that
is promoted at once and proposed by the engineer who pressed it. Another engineer confirms it. A re-fit that needs
review is adopted anyway, so the camera shows NEEDS REVIEW until its tags are fixed.

**A staged re-fit goes stale.** A re-fit is staged against the calibration that is current when it starts. If
`twin_cameras.json` changes before it is proposed (another run is promoted, a camera is proposed again, another
camera is re-fitted), the re-fit is refused with `the calibration changed since re-fit <id> was staged: re-fit again`.
A stale re-fit is no longer offered, and a new one may start.

**Health.** A re-fit shows in the camera's health verdict (see [Calibration health](#calibration-health)):

- the camera is moved and a re-fit is running: `AUTO_CORRECTING`, with the run's progress;
- the camera is moved and a re-fit is staged: `NEEDS_ASSISTANCE` with `MOVED_TOO_FAR`, naming the run and its
  measured move;
- the camera is moved and its re-fit failed: `MOVED_TOO_FAR`, with the run's reasons;
- the camera is not moved and a re-fit is staged: `REFIT_READY`, which asks for an engineer's decision and is not a fault.

**Offline.** `vg360-calib refit` re-fits one camera from the files of a calibration folder:

```bash
vg360-calib refit --dir calib/ --camera CAM-02 --frames snapshots/CAM-02/ --ga ga_deck.json --out calib-refit/
# add --fix-focal to keep the focal length of the record (six parameters)
```

`--dir` is the current calibration (its `twin_cameras.json` and `reference_CAM-02.png`), `--frames` holds that
camera's stills, and `--out` receives a complete result set. Review it (the overlay, the printed move and any
review reasons), copy it into `calib/`, then press **Propose again** on the camera.

## Calibration health

Each camera has one health verdict, shown as a pill on the Overview, Calibration and Live pages. It combines
the stream, the camera guard and the calibration, so it answers one question: can this camera be trusted
right now, and if not, what should be done?

| state | meaning |
|---|---|
| `OK` | the camera is calibrated, confirmed and in position |
| `AUTO_CORRECTING` | the system is correcting on its own (waiting for the first frame, capturing the guard reference, a small move being compensated, realigning, analytics paused while the guard re-checks the view, a calibration run that is capturing or calibrating, or a re-fit of a moved camera that is running). No action needed |
| `NEEDS_ASSISTANCE` | a person must act. The pill shows the reason, and the console shows the detail and the next step |

The rules are checked in the order below, and the first match wins. A camera that is not calibrated is judged
on its stream and guard alone.

| # | reason | triggered when | next step |
|---|---|---|---|
| 1 | `STREAM_DOWN` | the stream has an error, or no frame for 10 s | check the camera's power, network and RTSP address |
| 2 | `BLOCKED` | the lens is blocked or covered (guard Blocked, or an OCCLUDED alarm) | remove what covers the lens, or clean it |
| 3 | `VIEW_LOST` | the camera no longer sees the calibrated view (guard ViewLost, or a VIEW_LOST alarm) | check the camera still points at the deck; if it was moved on purpose, recalibrate |
| 4 | `MOVED_TOO_FAR` | the calibration is INVALID because the camera moved (while confirmed, or with a SHIFTED alarm), or the camera moved beyond automatic correction and is paused. A moved camera with a re-fit running is `AUTO_CORRECTING`; with a staged or failed re-fit, the detail names its run | re-run `vg360-calib` (or re-fit the camera), then propose and confirm the new calibration; for a staged re-fit, check its overlay and propose it |
| 5 | `NEEDS_REVIEW` | the calibration report needs an engineer's review | review the calibration report; fix the capture and re-run `vg360-calib` |
| 6 | `NOT_CONFIRMED` | the calibration is proposed but not yet confirmed, was invalidated since its last confirmation, or was never confirmed | an engineer proposes and a second engineer confirms on the Calibration page |
| 7 | `NOT_WATCHED` | tamper monitoring is off (no tamper reference) | provide the tamper reference image and reload |
| 8 | `DEGRADED` | the calibration quality is degraded (blur or occlusion) | check the view, then re-propose and confirm |
| 9 | `TOO_FEW_TAGS` | the newest calibration run with an outcome for the camera was short of AprilTags: too few seen, or no tag linked the camera to the others (the run's reasons name a tag) | make sure the permanent tags are visible, clean and lit, then press **Calibrate now** |
| 10 | `GATE_FAILED` | the same run failed the calibration quality gate for another reason, such as a checkpoint tag off by too much or a missing output | check the calibration report (quality gate), fix the cause, then press **Calibrate now** |
| 11 | `CAPTURE_FAILED` | the full-resolution stills of the camera could not be taken (the run's reasons start with `capture:`) | check the camera is reachable at full resolution (RTSP or ONVIF), then press **Calibrate now** |
| 12 | `REFIT_READY` | a re-fit of the camera is staged and waiting for an engineer (nothing is wrong with the camera) | check the run's overlay on the **Calibration** page, then propose it; another engineer confirms. If it is not wanted, leave it: it stays staged (no triggered re-fit of that camera starts meanwhile) and drops out once the calibration changes |

Rules 9 to 11 read the newest finished run that has a failed or needs-review outcome for the camera. They
stop applying once an engineer confirms a calibration after that run finished. The detail reads
`calibration run <id>: <reasons>` (cut to 300 characters). A failed re-fit counts too, so a re-fit that
failed on a poor fit reads `TOO_FEW_TAGS` (its reason mentions a tag), and one that failed the checkpoints
reads `GATE_FAILED`.

Rule 12 is checked after them: a staged re-fit is reported only when nothing above it applies, so an
unconfirmed or failed calibration is explained first.

`AUTO_CORRECTING` carries no reason and no next step (`none: correcting automatically`); its detail says what is
happening, for example `calibration run: capturing 3/9`. `OK` is shown only when the analytics run as calibrated.

A calibration that is INVALID always outranks the engine's automatic compensation. A small knock that the
camera guard compensates (`AUTO_CORRECTING`) still shows `MOVED_TOO_FAR` when the calibration is INVALID.

The verdict is recalculated on every frame and at least every 0.5 s, so a change shows up without a page reload.
The console polls it every 5 s.

A camera that has never been confirmed shows `NOT_CONFIRMED`. Its calibration is INVALID by default, so the
state is not a fault of the camera, only the missing confirmation.

Each change is written to the evidence log (`<state>/evidence/events.jsonl`, see the
[Administrator guide](administrator.md#evidence-and-audit)):

- `calibration-health-changed`: written when the state or the reason changes (not when only the detail text
  changes). Fields: `from` and `from_reason` (the previous state and reason, or null), `to` and `reason`
  (the new ones), `detail` and `next_step`.
- `manual-assistance-required`: written when a camera enters `NEEDS_ASSISTANCE`, or its reason changes while it
  stays there. Fields: `reason`, `detail` and `next_step`.

The calibration lifecycle itself is unchanged. Health only reports it. Only an engineer's confirmation clears
an INVALID calibration.

## What is and is not ported

| in Rust (`vg360-calib`) | still notebook-only |
|---|---|
| temporal median, LSD, vanishing points, focal / up / deck axes | LINEA / LINEAE neural line detector (Rust uses LSD) |
| AprilTag detection (pure-Rust tag36h11), IPPE, chained initialisation, joint bundle adjustment, held-out checkpoints, quality gate | PDF reading (export the sheet to PNG first) |
| GA drawing vectoriser (classic path: LSD deskew, ink topology, outline, equipment, stairs) and GA JSON | the vectoriser's LINEAE line tiles (structure lines for display only) |
| GA alignment to the tags, per-camera GA refinement | floor plan from the CCTV alone (orthomosaic, plane sweep, equipment heights) |
| coverage, blind spots, overlaps, FOV polygons, twin camera records, overlays, deck SVG | as-built point-cloud / photo comparison, tape-survey mode, Monte-Carlo validation |
| calibration lifecycle (Lean model), tamper features + classifier, metric deck shift, debounce | training the tamper classifier (SAM) and its MCC report |

Without camera mast marks in the GA JSON, the plan frame is the reference tag's, turned to the deck axes,
and the deck is taken as the box around the cameras' ground footprints.
