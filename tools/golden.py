"""Golden vectors for `cargo test -p vg360-core`, made with the notebook's OWN functions.

The reference functions are not copied: they are pulled out of `notebooks/vg360_train_export.py` (the
notebook's single cell) by name with `ast`, and run on seeded random inputs. A change to the notebook's
semantics therefore shows up as a Rust test failure after `python tools/golden.py`.

    python tools/golden.py            # writes tests/golden/*.json (needs numpy, torch, pillow)
"""
import ast, json, math, os, sys
import numpy as np, torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = open(os.path.join(ROOT, "notebooks", "vg360_train_export.py")).read()
OUT = os.path.join(ROOT, "tests", "golden")
FUNCS = {"c2", "foot2", "make_zone", "inside_zone", "head_of", "near_px", "_slack_cert", "cert_in", "cert_wear",
         "cert_near", "iogp_frame", "frame_certificates", "_type_key", "iogp_eval_frame", "fact_policy", "crop_rgb",
         "win_starts", "tiles_of", "win_moved", "softmax_np", "ppe_state", "tile_state", "soft_symbolic_filter",
         "build_merged_frame", "route", "canvas_zones", "motion_grid", "grid_boxes", "canvas_tiles", "grids", "decode",
         "nms", "detections", "_rb", "_rule"}
ASSIGNS = {"DEMO_CONFIG", "_W", "_RA", "_DECK", "EXTRA_RULES", "_ids", "MERGED_CFG", "MERGED_RULES", "RELEVANT", "DECK_ONLY_RULES",
           "IOGP_CFG", "IOGP_RULES"}

def extract():
    ns = dict(np=np, torch=torch, Image=Image, math=math, json=json, os=os, IOGP_CONFIG=None, DEV="cpu",
              CFG=dict(img=128, classes=["Person", "Hardhat", "Forklift"], strides=[8, 16, 32], tile=32, tile_stride=16,
                       boost_ratio=0.5),
              C=3, P_=0, H_=1, F_=2, NO=0, YES=1, UNK=2, PX_PER_METRE=10.0, NEAR_M=4.0, JITTER_PX=2, CALIB_EPS_M=0.25,
              DETECTOR_OF_CLS={0: "person", 1: "hardhat", 2: "forklift"},
              DECK_ZONES=[dict(id="Deck-All", zone="exclusion-zone"), dict(id="Deck", zone="walkway")],
              MCFG=dict(ppe_hw=(96, 48), tile_hw=(48, 48), tile_unc_ratio=0.5, orphan_penalty=0.5, route_cap=8,
                        rescued_existence_uncertain=True, tile_motion_thr=0.03,
                        policy={"HELMET_RA": "hold", "VEST_RA": "hold", "GOGGLES_RA": "hold", "NEAR_FORKLIFT": "raise",
                                "FIRE_DECK": "raise", "SMOKE_DECK": "raise", "EDGE": "raise", "LIFT": "raise", "FALL": "raise"}),
              CCFG=dict(motion_tile=32, motion_thr=0.02))
    tree = ast.parse(SRC)
    for node in tree.body:
        keep = (isinstance(node, ast.FunctionDef) and node.name in FUNCS) or \
               (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ASSIGNS for t in node.targets)) or \
               (isinstance(node, (ast.For, ast.Expr)) and "EXTRA_RULES.append" in ast.unparse(node))
        if keep:
            exec(compile(ast.Module([node], []), "notebook", "exec"), ns)
            if isinstance(node, ast.FunctionDef) and node.name == "make_zone":
                ns["SITE_ZONES"] = [ns["make_zone"]("Deck-East", "restricted-area", [(64, 48), (127, 48), (127, 127), (64, 127)])]
            if isinstance(node, ast.FunctionDef) and node.name == "grids":
                ns["GRID"] = ns["grids"]().to("cpu")
    missing = (FUNCS | ASSIGNS) - set(ns)
    assert not missing, f"not found in the notebook: {missing}"
    ns["CAL_FIRE"] = {"scene": {"T": 1.3, "tau": {"fire": 0.55, "smoke": 0.6}}}
    return ns

def hexs(a): return np.ascontiguousarray(a, np.uint8).tobytes().hex()
def jl(x):
    if isinstance(x, dict): return {str(k): jl(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)): return [jl(v) for v in x]
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, np.ndarray): return jl(x.tolist())
    return x

def rbox(rng, S=128, wmin=6, wmax=24, hmin=6, hmax=50):
    w, h = int(rng.integers(wmin, wmax)), int(rng.integers(hmin, hmax)); x, y = int(rng.integers(0, S - w)), int(rng.integers(0, S - h))
    return (x, y, x + w, y + h)

def main():
    ns = extract(); rng = np.random.default_rng(2026); os.makedirs(OUT, exist_ok=True)
    json.dump(ns["MERGED_CFG"], open(os.path.join(OUT, "config.json"), "w"), indent=1)
    # ---- geometry + certificates ----
    zones = [dict(id="Z1", noun="restricted-area", poly=[(64, 48), (127, 48), (127, 127), (64, 127)]),
             dict(id="Z2", noun="height-zone", poly=[(10, 100), (40, 20), (90, 30), (110, 110)])]
    geo = []
    for _ in range(400):
        a, b = rbox(rng), rbox(rng)
        h = (b[0], b[1], b[0] + int(rng.integers(3, 12)), b[1] + int(rng.integers(3, 10)))
        if rng.random() < 0.5:                       # a hard hat near the person's head band
            cx = int(rng.integers(a[0] - 3, a[2] + 3)); cy = int(rng.integers(a[1] - 6, a[1] + 8))
            h = (cx - 4, cy - 3, cx + 4, cy + 3)
        z = [ns["make_zone"](q["id"], q["noun"], q["poly"]) for q in zones]
        geo.append(dict(a=a, b=b, h=h, inside=[ns["inside_zone"](a, q) for q in z],
                        cert_in=[list(ns["cert_in"](a, q)[:2]) for q in z], head_of=ns["head_of"](h, a),
                        cert_wear=list(ns["cert_wear"](h, a)), near=ns["near_px"](a, b, 4.0),
                        cert_near=list(ns["cert_near"](a, b, 4.0)[:2])))
    json.dump(jl(dict(zones=zones, cases=geo)), open(os.path.join(OUT, "geometry.json"), "w"))
    # ---- decode + NMS + soft filter ----
    dec = []
    for k in range(14):
        raw = rng.normal(0, 1, (ns["GRID"].shape[0], 8)).astype(np.float32)
        raw[:, 4] -= 4.0; hot = rng.choice(raw.shape[0], 24, replace=False); raw[hot, 4] += 7; raw[hot, 5 + rng.integers(0, 3, 24)] += 4
        raw = (np.round(raw * 256) / 256).astype(np.float32)     # exact, short in JSON
        T = float(rng.uniform(0.7, 2.0)); ms = 0.05
        dets = ns["detections"](torch.from_numpy(raw), T, ms)
        taus = {0: float(rng.uniform(0.3, 0.6)), 1: float(rng.uniform(0.3, 0.6)), 2: float(rng.uniform(0.3, 0.6))}
        P, H, Fk, rest = ns["soft_symbolic_filter"]([dict(d) for d in dets], taus)
        pack = lambda L: [dict(box=list(d["box"]), cls=d["cls"], score=d["score"], boosted=d.get("boosted"), orphan=bool(d.get("orphan"))) for d in L]
        dec.append(dict(raw=raw.ravel().tolist(), T=T, min_score=ms, taus=[taus[0], taus[1], taus[2]], dets=pack(dets),
                        persons=pack(P), hardhats=pack(H), forklifts=pack(Fk), rest=pack(rest)))
    json.dump(jl(dec), open(os.path.join(OUT, "decode.json"), "w"))
    # ---- states ----
    cal = {"T": 1.4, "tau": {"no": 0.55, "yes": 0.6}}; st = []
    for _ in range(300):
        z = rng.normal(0, 2, 3).astype(np.float32); p = ns["softmax_np"](z / cal["T"])
        zt = rng.normal(0, 2, 3).astype(np.float32); pt = ns["softmax_np"](zt / ns["CAL_FIRE"]["scene"]["T"])
        st.append(dict(z=z.tolist(), p=p.tolist(), ppe=ns["ppe_state"](p, cal, ["no", "yes", "unknown"]),
                       zt=zt.tolist(), pt=pt.tolist(), tile=ns["tile_state"](pt)))
    json.dump(jl(dict(cal=cal, cal_fire=ns["CAL_FIRE"]["scene"], unc_ratio=0.5, cases=st)), open(os.path.join(OUT, "states.json"), "w"))
    # ---- fusion + routing ----
    fr = []
    for k in range(300):
        objs = []; n_p = int(rng.integers(1, 4))
        for i in range(n_p):
            b = rbox(rng, wmin=8, wmax=16, hmin=24, hmax=44)
            if rng.random() < 0.3: b = (b[0] + 60 - b[0] % 4, b[1], b[2] + 60 - b[0] % 4, b[3]) if b[2] + 60 < 128 else b
            objs.append((f"p{i}", 0, b))
        for i in range(int(rng.integers(0, 3))):
            p = objs[int(rng.integers(0, n_p))][2]; cx = (p[0] + p[2]) // 2 + int(rng.integers(-3, 4)); cy = p[1] + int(rng.integers(-3, 5))
            objs.append((f"h{len(objs)}", 1, (max(0, cx - 4), max(0, cy - 3), cx + 4, cy + 3)))
        for i in range(int(rng.integers(0, 2))):
            objs.append((f"f{len(objs)}", 2, rbox(rng, wmin=24, wmax=40, hmin=16, hmax=28)))
        tri = ["no", "yes", "unknown"]
        ppe = {o[0]: dict(hardhat=tri[int(rng.integers(0, 3))], vest=tri[int(rng.integers(0, 3))], goggles=tri[int(rng.integers(0, 3))])
               for o in objs if o[1] == 0}
        tiles = {}
        for r in range(7):
            for c in range(7):
                u = rng.random()
                tiles[(r, c)] = (dict(cls="fire", state="present", p=0.9) if u < 0.01 else dict(cls="smoke", state="uncertain", p=0.4)
                                 if u < 0.03 else dict(cls="none", state="none", p=0.0))
        rescued = tuple(o[0] for o in objs if o[1] == 0 and rng.random() < 0.15)
        frame, unc = ns["build_merged_frame"](objs, {i: dict(v) for i, v in ppe.items()}, tiles, "CAM-G", 0.0, rescued)
        dec_ = ns["route"](frame, unc, ns["MERGED_RULES"])
        fr.append(dict(objs=[[i, c, list(b)] for i, c, b in objs], ppe=ppe,
                       tiles=[[r, c, v["cls"], v["state"], v["p"]] for (r, c), v in tiles.items()], rescued=list(rescued),
                       objects=frame["objects"], facts=frame["facts"],
                       unc=[dict(f=list(u["f"]), point=u["point"], kind=u["kind"], policy=u["policy"]) for u in unc],
                       decision={k2: sorted(list(x) for x in dec_[k2]) for k2 in ("raised", "certain", "point", "deferred", "held", "fail_safe")},
                       runtime_facts=dec_["runtime_frame"]["facts"]))
    json.dump(jl(fr), open(os.path.join(OUT, "fusion.json"), "w"))
    # ---- image ops (PIL bilinear) ----
    im = []
    for (w, h, nw, nh) in ((37, 23, 48, 96), (128, 128, 192, 192), (61, 17, 13, 40), (200, 90, 96, 48), (9, 11, 48, 48)):
        a = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        im.append(dict(op="resize", w=w, h=h, nw=nw, nh=nh, src=hexs(a), out=hexs(np.asarray(Image.fromarray(a).resize((nw, nh), Image.BILINEAR)))))
    for _ in range(4):
        a = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8); b = rbox(rng, wmin=2, wmax=30, hmin=2, hmax=60)
        if rng.random() < 0.5: b = (120, 100, 127, 127)
        im.append(dict(op="crop_rgb", w=128, h=128, box=list(b), src=hexs(a), out=hexs(ns["crop_rgb"](a.astype(np.float32) / 255, b, (96, 48)))))
    a = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8); idx = [0, 3, 8, 24, 48]
    im.append(dict(op="tiles_of", w=128, h=128, idx=idx, src=hexs(a), out=[hexs(t) for t in ns["tiles_of"](a.astype(np.float32) / 255, idx)]))
    a = rng.integers(0, 256, (96, 160, 3), dtype=np.uint8); idx = [0, 4, 7, 14]
    im.append(dict(op="canvas_tiles", w=160, h=96, idx=idx, src=hexs(a), out=[hexs(t) for t in ns["canvas_tiles"](a.astype(np.float32) / 255, idx)]))
    json.dump(im, open(os.path.join(OUT, "imageops.json"), "w"))
    # ---- motion ----
    mo = []
    for _ in range(3):
        u0 = rng.integers(0, 256, (128, 192)).astype(np.uint8); u1 = u0.copy()
        for _ in range(int(rng.integers(0, 5))):
            y, x = int(rng.integers(0, 110)), int(rng.integers(0, 170)); u1[y:y + 20, x:x + 24] = int(rng.integers(0, 256))
        g0, g1 = (u0 / 255).astype(np.float32), (u1 / 255).astype(np.float32)   # Rust: (v as f64 / 255.0) as f32
        grid = ns["motion_grid"](g0, g1)
        mv = ns["win_moved"](g1[:128, :128].copy(), g0[:128, :128].copy())
        mo.append(dict(w=192, h=128, prev=hexs(u0), cur=hexs(u1), grid=grid.ravel().tolist(),
                       boxes=ns["grid_boxes"](grid), win_moved=mv.tolist()))
    json.dump(jl(mo), open(os.path.join(OUT, "motion.json"), "w"))
    print("golden vectors ->", OUT, sorted(os.listdir(OUT)))

if __name__ == "__main__":
    main()
