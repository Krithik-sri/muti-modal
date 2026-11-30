# muti-modal — VisionGuard360 neuro-symbolic CCTV cascade (Rust inference, Python training)

Oil-rig CCTV safety on the CPU: hard hat, hi-vis vest, fire, smoke, restricted area (intrusion / red
zone), forklift line of fire. Training stays in one Python notebook; everything that runs on site is Rust.

```
notebooks/vg360_train_export.ipynb   train (SAM) -> calibrate (MCC) -> Lean-check -> OpenVINO IR -> bundle/ + golden/
        │  bundle/: detector_gray_*.xml/.bin, ppe_*.xml/.bin, fire_*.xml/.bin, bundle.json, config.json, proofs/, golden/
        ▼
crates/vg360-core     no model runtime: decode/NMS, Lean-mirrored geometry + jitter certificates, adapter,
                      soft symbolic filter, three-valued fusion, Kleene routing, Pillow-identical image ops, motion
crates/vg360-engine   OpenVINO (openvino crate, runtime-linking): FramePipeline (128 px) and CameraPipeline
                      (tile-delta regions + tamserve-boxes ByteTrack, PPE per track, staggered tiles, iogp-runtime)
crates/vg360-server   OpenAI-compatible GET /v1/models, POST /v1/chat/completions; one-shot CLI
```

## The pipeline

1. **Gray detector** (MiniYOLOX, 128×128, strides 8/16/32: person / hardhat / forklift). Decode
   `cx = (gx + 0.5 + 1.5·tanh r0)·s`, `w = exp(clamp(r2, ±4))·s`, score `σ(obj/T)·σ(cls/T)`, per-class
   greedy NMS (IoU > 0.5), boxes `clip(round_half_even(b), 0, 127)`.
2. **Soft symbolic filter**: thresholds `τ_c` from Mondrian split conformal; a weak person
   (`0.5·τ ≤ s < τ`) is rescued by a hard hat on its head or a vest in its colour crop; orphan hard hats are
   kept at half score.
3. **Colour classifiers**: PPE crop 3×96×48 → hard hat / vest ∈ {no, yes, unknown}; fire/smoke windows
   3×48×48 (32-px windows at stride 16 on a 128 frame, a 32-px grid at camera resolution) → {none, fire, smoke}.
   Temperature-scaled, thresholds at the middle of the max-MCC plateau.
4. **Certified grounding** (integer arithmetic at 2× scale, the Lean definitions): `in` zone (foot point in a
   convex polygon), `wear` (hard hat over the head band), `near` (≤ 4 m at 10 px/m). Every candidate fact
   carries a certificate: the box jitter it survives (and ±0.25 m of calibration error for `near`).
5. **Three-valued fusion**: helmet = crop ⊕ certified HeadOf (conflict or occlusion → unknown); facts with a
   certificate below 2 px, unknown PPE, uncertain tiles, and the in/near facts of rescued persons are UNCERTAIN.
6. **Routing** (Kleene): a (rule, subject) decision is CERTAIN when every completion of the ≤ 8 uncertain facts
   gives the same answer, else DEFERRED and resolved by the rule's policy: `hold` (HELMET_RA, VEST_RA: silent
   until certain) or `raise` (NEAR_FORKLIFT, FIRE_DECK, SMOKE_DECK: fail-safe). `proofs/MergedRouting.lean`
   proves a certain value equals the Boolean outcome under every completion.
7. **iogp-runtime** ([test1_logpeditor](https://github.com/dhaneshkk/test1_logpeditor)), one engine per camera,
   applies `min_seconds`, grace and cooldown to the policy-resolved frame and returns alerts with proofs.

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
./target/release/vg360-server serve --bundle bundle/ --addr 0.0.0.0:8000 --threads 4
./target/release/vg360-server frame --bundle bundle/ picture.png --camera RIG7-CAM03
```

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d @- <<EOF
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
addr = "0.0.0.0:8000"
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
Building with cameras needs GStreamer's development files (`libgstreamer1.0-dev
libgstreamer-plugins-base1.0-dev`) and, at run time, its decoders (`gstreamer1.0-plugins-good/-bad`,
`gstreamer1.0-libav`); `--no-default-features` builds the server without them (`serve` / `frame` only).
Cameras are processed one after another on one thread; for many cameras, batch them per round.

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
crates/vg360-server/src       main.rs (axum server + CLI)
notebooks/                    vg360_train_export.py (cell source) and .ipynb
proofs/                       NSYolox.lean (NS detector), MergedRouting.lean (routing soundness);
                              the per-run certificate files are exported into bundle/proofs/
tests/golden/                 core parity vectors
tools/                        golden.py, mknb.py, export_section.py (section 12i of the notebook)
```
