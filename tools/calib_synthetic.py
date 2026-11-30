"""Synthetic rig deck for the Rust calibration tests, made by the calibration notebook's OWN renderer
(`synthetic_inputs()` in notebooks/vg360_rig_calibration.py: a 36 x 24 m drilling deck, 6 cameras with
known poses, flat and upright AprilTags, people walking through).

    python tools/calib_synthetic.py OUT_DIR [--ba]  # OUT_DIR/<camera>/frame_*.png, ga_deck.json, truth.json
    VG360_CALIB_DATA=OUT_DIR cargo test -p vg360-calib --test synthetic -- --nocapture

--ba also runs the notebook's own `calibrate_with_tags` (OpenCV LSD + ArUco, scipy least_squares) on the
frames and writes its tag observations, VP priors and bundle-adjustment result to notebook_ba.json, which
the Rust test feeds to its own initialisation + adjustment.
"""
import json, os, sys, types
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = open(os.path.join(ROOT, "notebooks", "vg360_rig_calibration.py")).read()
args = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = os.path.abspath(args[0] if args else "calib_synthetic")
os.makedirs(OUT, exist_ok=True)

# the notebook without its run block (and without the pip-install step: needs numpy, opencv, shapely, scipy)
src = SRC.replace("\nRESULT = main()", "\n").replace("\n_setup()\n", "\n")
ns = {"__name__": "vg360_calib_nb"}
exec(compile(src, "vg360_rig_calibration.py", "exec"), ns)
ns["CFG"].update(out_dir=OUT, scale_source="apriltag", run_lean=False)
ga, frames, truth = ns["synthetic_inputs"]()
import cv2
for cid, imgs in frames.items():
    d = os.path.join(OUT, cid); os.makedirs(d, exist_ok=True)
    for i, g in enumerate(imgs):
        cv2.imwrite(os.path.join(d, f"frame_{i:02d}.png"), g)
J = ns["to_jsonable"]
json.dump(J(ga), open(os.path.join(OUT, "ga_deck.json"), "w"), indent=1)
cams = {cid: dict(f=float(c["f"]), R=np.asarray(c["R"]).tolist(), C=np.asarray(c["C"]).tolist()) for cid, c in truth["cams"].items()}
tags = [dict(id=int(t["id"]), size=float(t["size"]), mount=t["mount"], c=np.asarray(t["c"]).tolist(), yaw=float(t["yaw"])) for t in truth["tags"]]
json.dump(dict(cameras=cams, tags=tags), open(os.path.join(OUT, "truth.json"), "w"), indent=1)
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
