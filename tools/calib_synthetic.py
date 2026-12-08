"""Synthetic rig deck for the Rust calibration tests, made by the calibration notebook's OWN renderer
(`synthetic_inputs()` in notebooks/vg360_rig_calibration.py: a 36 x 24 m drilling deck, 6 cameras with
known poses, flat and upright AprilTags, people walking through).

    python tools/calib_synthetic.py OUT_DIR [--ba] [--k1 K]  # OUT_DIR/<camera>/frame_*.png, ga_deck.json, truth.json
    VG360_CALIB_DATA=OUT_DIR cargo test -p vg360-calib --test synthetic -- --nocapture

--ba also runs the notebook's own `calibrate_with_tags` (OpenCV LSD + ArUco, scipy least_squares) on the
frames and writes its tag observations, VP priors and bundle-adjustment result to notebook_ba.json, which
the Rust test feeds to its own initialisation + adjustment.

--k1 K bends the rendered frames with barrel distortion x_d = x_u (1 + K r^2), r the undistorted radius
normalised by each camera's TRUE f about the image centre (OpenCV's k1), and records K in truth.json.
"""
import json, os, sys, types
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = open(os.path.join(ROOT, "notebooks", "vg360_rig_calibration.py")).read()
K1 = 0.0
if "--k1" in sys.argv:
    i = sys.argv.index("--k1"); K1 = float(sys.argv[i + 1]); del sys.argv[i:i + 2]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = os.path.abspath(args[0] if args else "calib_synthetic")
os.makedirs(OUT, exist_ok=True)

# the notebook without its run block (and without the pip-install step: needs numpy, opencv, shapely, scipy)
src = SRC.replace("\nRESULT = main()", "\n").replace("\n_setup()\n", "\n")
ns = {"__name__": "vg360_calib_nb"}
exec(compile(src, "vg360_rig_calibration.py", "exec"), ns)
ns["CFG"].update(out_dir=OUT, scale_source="apriltag", run_lean=False)
import cv2

def barrel(g, f, k1):
    """Distort a rendered frame: each distorted pixel looks up its undistorted source (fixed-point inverse)."""
    h, w = g.shape[:2]
    xd, yd = np.meshgrid((np.arange(w) - w / 2) / f, (np.arange(h) - h / 2) / f)
    xu, yu = xd.copy(), yd.copy()
    for _ in range(40):
        s = 1 + k1 * (xu * xu + yu * yu)
        xu, yu = xd / s, yd / s
    return cv2.remap(g, (xu * f + w / 2).astype(np.float32), (yu * f + h / 2).astype(np.float32),
                     cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)

if K1:
    # bend the clean render, then add the sensor noise (the lens comes before the sensor); one resampling only
    _render = ns["render_frame"]
    def render_distorted(scene, K, R, C, size=(1280, 720), rng=None, people=0, gain=1.0, noise=4.0, tex=None, tags=None):
        rng = rng or np.random.default_rng()
        g = _render(scene, K, R, C, size=size, rng=rng, people=people, gain=gain, noise=0.0, tex=tex, tags=tags)
        g = barrel(g, float(K[0, 0]), K1).astype(np.float32)
        return np.clip(g + rng.normal(0, noise, g.shape), 0, 255).astype(np.uint8)
    ns["render_frame"] = render_distorted
    # the notebook's far tags are 4-10 px: the camera chain hangs on one such tag, and one resampling of the
    # frame is enough to lose it, which would make the lens test about tag luck. Tags are 1.5x larger here.
    _tags = ns["synthetic_tags"]
    ns["synthetic_tags"] = lambda *a, **k: [dict(t, size=t["size"] * 1.5) for t in _tags(*a, **k)]
ga, frames, truth = ns["synthetic_inputs"]()

for cid, imgs in frames.items():
    d = os.path.join(OUT, cid); os.makedirs(d, exist_ok=True)
    for i, g in enumerate(imgs):
        cv2.imwrite(os.path.join(d, f"frame_{i:02d}.png"), g)
J = ns["to_jsonable"]
json.dump(J(ga), open(os.path.join(OUT, "ga_deck.json"), "w"), indent=1)
cams = {cid: dict(f=float(c["f"]), R=np.asarray(c["R"]).tolist(), C=np.asarray(c["C"]).tolist()) for cid, c in truth["cams"].items()}
tags = [dict(id=int(t["id"]), size=float(t["size"]), mount=t["mount"], c=np.asarray(t["c"]).tolist(), yaw=float(t["yaw"])) for t in truth["tags"]]
json.dump(dict(cameras=cams, tags=tags, k1=K1), open(os.path.join(OUT, "truth.json"), "w"), indent=1)
print(f"{len(frames)} cameras x {len(next(iter(frames.values())))} frames, {len(tags)} tags -> {OUT}")

if "--ba" in sys.argv:
    cap = {}
    orig = ns["bundle_adjust"]
    def ba(obs, tags_meta, cam_info, cams0, tags0, ref, holdout=(), **kw):
        cap.update(obs={c: {str(t): np.asarray(v).tolist() for t, v in o.items()} for c, o in obs.items()},
                   info={c: dict(f_vp=i["f_vp"], up_c=None if i["up_c"] is None else np.asarray(i["up_c"]).tolist(),
                                 hdirs=[dict(vp=np.asarray(h["vp"]).tolist(), dir=np.asarray(h["dir"]).tolist(), support=h["support"]) for h in i["hdirs"]])
                         for c, i in cam_info.items()},
                   ref=ref, holdout=list(holdout),
                   cams0={c: dict(f=v["f"], R=np.asarray(v["R"]).tolist(), C=np.asarray(v["C"]).tolist()) for c, v in cams0.items()})
        return orig(obs, tags_meta, cam_info, cams0, tags0, ref, holdout=holdout, **kw)
    ns["bundle_adjust"] = ba
    det = ns["LineDetector"](backend="lsd")
    cal = ns["calibrate_with_tags"](frames, ns["ga_tags_meta"](ga), det, rng=np.random.default_rng(7))
    cap["result"] = {c: dict(f=cam["f"], R=np.asarray(cam["R"]).tolist(), C=np.asarray(cam["C"]).tolist()) for c, cam in cal["cams"].items()}
    json.dump(cap, open(os.path.join(OUT, "notebook_ba.json"), "w"))
    print("notebook bundle adjustment ->", os.path.join(OUT, "notebook_ba.json"))
