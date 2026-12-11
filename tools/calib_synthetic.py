"""Synthetic rig deck for the Rust calibration tests, made by the calibration notebook's OWN renderer
(`synthetic_inputs()` in notebooks/vg360_rig_calibration.py: a 36 x 24 m drilling deck, 6 cameras with
known poses, flat and upright AprilTags, people walking through).

    python tools/calib_synthetic.py OUT_DIR [--ba] [--k1 K] [--drawing]  # OUT_DIR/<camera>/frame_*.png, ga_deck.json, truth.json
    VG360_CALIB_DATA=OUT_DIR cargo test -p vg360-calib --test synthetic -- --nocapture

--drawing also renders the deck as a scanned GA sheet (the notebook's `render_ga_drawing`: 1.2 deg skew,
blur, noise, JPEG) to ga_drawing.png, with ga_drawing_truth.json: the mast marks as clicked on the sheet
(0.6 m click error, as in the notebook), the world -> sheet pixel affine, the true outline and equipment
in sheet pixels, and the notebook's own vectorisation of the sheet (OpenCV LSD fallback). The Rust
vectoriser (`vg360-server ga-vectorise`) is tested against them (`--test drawing`).

--ba also runs the notebook's own `calibrate_with_tags` (OpenCV LSD + ArUco, scipy least_squares) on the
frames and writes its tag observations, VP priors and bundle-adjustment result to notebook_ba.json, which
the Rust test feeds to its own initialisation + adjustment.

--k1 K bends the rendered frames with barrel distortion x_d = x_u (1 + K r^2), r the undistorted radius
normalised by each camera's TRUE f about the image centre (OpenCV's k1), and records K in truth.json.

--move CAM:dyaw,dpitch,droll,dx,dy,dz (degrees, metres) also renders that camera again after it was bumped,
with the same render_frame call, seeds, texture and tags as the base frames, to OUT_moved/<CAM>/frame_NN.png
(a sibling directory, so OUT keeps only camera folders) and records `moved` in truth.json: {camera, f, R, C,
delta, frames_dir}. Convention: the rotation is applied camera-side, R_moved = Rd @ R with R the world ->
camera matrix (camera axes x right, y down, z forward) and Rd = Rz(droll) @ Rx(dpitch) @ Ry(dyaw), i.e.
dyaw pans about the camera's down axis, dpitch tilts about its right axis, droll turns about the optical
axis; the position moves in world axes, C_moved = C + [dx, dy, dz]. Works together with --k1.
"""
import json, os, sys, types
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = open(os.path.join(ROOT, "notebooks", "vg360_rig_calibration.py")).read()
K1 = 0.0
if "--k1" in sys.argv:
    i = sys.argv.index("--k1"); K1 = float(sys.argv[i + 1]); del sys.argv[i:i + 2]
MOVE = None
if "--move" in sys.argv:
    i = sys.argv.index("--move"); spec = sys.argv[i + 1]; del sys.argv[i:i + 2]
    _cam, _vals = spec.split(":")
    MOVE = (_cam, [float(v) for v in _vals.split(",")])
    assert len(MOVE[1]) == 6, "--move CAM:dyaw,dpitch,droll,dx,dy,dz"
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
tj = dict(cameras=cams, tags=tags, k1=K1)
if MOVE:
    mid, (dyaw, dpitch, droll, dx, dy, dz) = MOVE
    c = truth["cams"][mid]
    a, b, g = np.radians([dyaw, dpitch, droll])
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    Rz = np.array([[np.cos(g), -np.sin(g), 0], [np.sin(g), np.cos(g), 0], [0, 0, 1]])
    Rm = Rz @ Rx @ Ry @ np.asarray(c["R"])
    Cm = np.asarray(c["C"], float) + np.array([dx, dy, dz])
    K = ns["K_matrix"](c["f"], 1280, 720)
    tex, tg = truth["tex"], truth["tags"]
    mdir = OUT.rstrip("/\\") + "_moved"
    d = os.path.join(mdir, mid); os.makedirs(d, exist_ok=True)
    for i in range(ns["CFG"]["n_frames"]):
        g_ = ns["render_frame"](truth["scene"], K, Rm, Cm, rng=np.random.default_rng(100 + i), people=10,
                                gain=float(np.random.default_rng(i).uniform(0.85, 1.15)), tex=tex, tags=tg)
        cv2.imwrite(os.path.join(d, f"frame_{i:02d}.png"), g_)
    tj["moved"] = dict(camera=mid, f=float(c["f"]), R=Rm.tolist(), C=Cm.tolist(), delta=MOVE[1], frames_dir=mdir)
    print(f"moved {mid} by {MOVE[1]} -> {mdir}")
json.dump(tj, open(os.path.join(OUT, "truth.json"), "w"), indent=1)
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

if "--drawing" in sys.argv:
    img, w2px = ns["render_ga_drawing"](truth["scene"])
    cv2.imwrite(os.path.join(OUT, "ga_drawing.png"), img)
    P = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    Q = np.asarray(w2px(P), float)
    A = np.c_[Q[1] - Q[0], Q[2] - Q[0], Q[0]]                     # px = A @ [x, y, 1]
    sc = truth["scene"]
    L, W = sc["L"], sc["W"]
    outline = np.asarray(w2px(np.array([[0, 0], [L, 0], [L, W], [0, W]], float))).tolist()
    boxes = [dict(name=b[5], height_m=float(b[4]),
                  px=np.asarray(w2px(np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], float))).tolist())
             for b in sc["boxes"]]
    mrng = np.random.default_rng(11)
    mount_px = {cid: np.asarray(w2px(np.asarray(c["C"])[None, :2] + mrng.normal(0, 0.6, (1, 2))))[0].tolist()
                for cid, c in truth["cams"].items()}
    sizes = {cid: (1280, 720) for cid in truth["cams"]}
    try:   # the notebook's own path without LINEAE (OpenCV LSD); it can trip over degenerate holes
        nb_ga, _ = ns["ga_json_from_drawing"](img, {k: np.asarray(v) for k, v in mount_px.items()}, ga["apriltags"],
                                              ga["site"], ga["deck"], sizes, det=None)
    except Exception as e:
        nb_ga = dict(error=f"{type(e).__name__}: {e}", footprints=[], outline=[])
    json.dump(dict(px_from_world=A.tolist(), outline_px=outline, boxes_px=boxes, mount_px=mount_px,
                   image_sizes={k: list(v) for k, v in sizes.items()}, apriltags=J(ga["apriltags"]),
                   site=ga["site"], deck=ga["deck"], notebook_ga=J(nb_ga)),
              open(os.path.join(OUT, "ga_drawing_truth.json"), "w"), indent=1)
    print(f"GA drawing {img.shape[1]}x{img.shape[0]} -> ga_drawing.png; notebook vectoriser: "
          f"{len(nb_ga['footprints'])} footprints, outline {len(nb_ga['outline'])} corners")
