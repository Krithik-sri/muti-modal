# VisionGuard360 console: user guide

This guide covers the VisionGuard360 operator console (`vg360-server`) and who does what with it:

| guide | for | what it covers |
|---|---|---|
| [Operator guide](operator.md) | control-room operators, HSE officers | signing in, the Overview, Live and Rules & evidence pages, what to do when an alert or a camera-guard alarm comes in, site signals |
| [Rules, approvals and the MCC gate](rules-and-approval.md) | HSE engineers, rule authors and approvers | why a rule is *armed* or in *shadow*, four-eyes approval in iogp-editor, validation with MCC, the site rules (PPE, fire/smoke, line of fire, edge, lift, fall) |
| [Camera calibration](calibration.md) | site engineers | calibrating cameras from snapshots, AprilTags and the GA drawing with `vg360-calib`, confirming calibrations, the calibration guard |
| [Administrator guide](administrator.md) | site IT / system engineers | installing, `site.toml`, cameras, users and roles, API keys, TLS, the Rig Twin and deck calibration, the camera guard, evidence and audit |
| [Raspberry Pi 5](raspberry-pi.md) | site IT / system engineers | hardware spec, where a Pi may go on a rig, camera settings, sizing (`cameras × fps` against measured `ms`), install, systemd service, checks |
| [API guide](api.md) | integrators | the OpenAI-compatible `POST /v1/chat/completions`, API keys, the result format, the live and evidence endpoints |
| [Troubleshooting](troubleshooting.md) | everyone | sign-in problems, `403`s, cameras that pause, rules that never sound |

![Overview page](img/03-overview.jpg)

## Roles at a glance

Each role can do everything the roles before it can.

| role | can |
|---|---|
| `viewer` | see every page, live video, alerts, evidence snapshots |
| `operator` | + set site signals (crane load, pipe handling), re-capture a camera's guard reference, push frames to the API |
| `engineer` | + apply a Rig Twin (deck model and zones) to the site, propose and confirm camera calibrations |
| `admin` | everything |
| `api` (keys only) | the `/v1` API: send frames, read models and camera health |

## About the screenshots

The screenshots come from a running `vg360-server run` site. The footage is **synthetic**:

- **The CCTV cameras** play videos rendered by the training notebook's own scene generator
  (`tools/demo_frames.py`).
- **The calibration cameras** play videos of the calibration notebook's synthetic deck
  (`tools/calib_synthetic.py`). CAM-02 is knocked by 0.8° halfway through.

The models come from the training notebook's quick smoke-test run, so they are deliberately under-trained.
This explains:

- the many smoke detections;
- tracks labelled as hard hats;
- the low MCC values on the Rules page, which are that run's real held-out MCC.

The approvals on the Rules page are **demo values**, there to show armed, draft and void rules. On a real
site, rules are approved in iogp-editor and their MCC is scored on footage from that site.

To regenerate the screenshots:

```bash
python tools/demo_frames.py /tmp/demo/cam03 --seed 6 --frames 300     # then ffmpeg -framerate 5 -i frame_%03d.png cam03.mp4
vg360-server run --config site.toml                                   # cameras with url = "/path/cam03.mp4"
```
