"""Reference for the phone-possession path (vg360-core::phone, vg360-engine phone models).

A line-for-line port of PINTO0309/PPC `demo_ppc.py`: YOLOMIT wholebody28 (BGR -> resize to 640x480 with
cv2.INTER_LINEAR -> RGB -> /255 -> CHW), class-23 hands above the score threshold with greedy NMS, a 2.5x
centre-expanded crop, PPC 48x48 (RGB, cv2.INTER_LINEAR, /255) -> [no_possession, possession]; each hand goes to
the body (class 0) whose box holds its centre, nearest body centre first.

    python tools/phone_reference.py --models DIR --out DIR IMAGE [IMAGE ...]

DIR holds yolomit_t_wholebody28_1x3x480x640.onnx and ppc_s_48x48.onnx (PPC's releases). For every image it
writes NAME.rgb (raw RGB, row-major) and NAME.json (width, height, the bodies used as person tracks, the
hand boxes, their possession probabilities and the per-person answer). Point VG360_PHONE_DIR at --out and run
`cargo test -p vg360-engine --test phone` to check the Rust port against it.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

HAND, BODY = 23, 0
SCORE, IOU, EXPANSION = 0.35, 0.45, 2.5


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    return inter / float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def nms(boxes):
    cand = sorted(boxes, key=lambda b: b["score"], reverse=True)
    keep = []
    while cand:
        cur = cand.pop(0)
        keep.append(cur)
        cand = [b for b in cand if iou(cur["box"], b["box"]) < IOU]
    return keep


def decode(raw, w, h, iw=640, ih=480):
    p = raw[0].T  # [6300, 32]
    sx, sy = w / float(iw), h / float(ih)
    out = {HAND: [], BODY: []}
    cls = np.argmax(p[:, 4:], axis=1)
    best = np.max(p[:, 4:], axis=1)
    for i in np.where(best > SCORE)[0]:
        c = int(cls[i])
        if c not in out:
            continue
        cx, cy, bw, bh = (float(v) for v in p[i, :4])
        x1 = int(round((cx - bw / 2.0) * sx)); y1 = int(round((cy - bh / 2.0) * sy))
        x2 = int(round((cx + bw / 2.0) * sx)); y2 = int(round((cy + bh / 2.0) * sy))
        x1 = max(0, min(x1, w - 1)); y1 = max(0, min(y1, h - 1)); x2 = max(0, min(x2, w)); y2 = max(0, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            continue
        out[c].append({"box": [x1, y1, x2, y2], "score": float(best[i])})
    return nms(out[HAND]), nms(out[BODY])


def expand(b, w, h):
    bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
    cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    x1 = int(math.floor(cx - bw * EXPANSION / 2.0)); y1 = int(math.floor(cy - bh * EXPANSION / 2.0))
    x2 = int(math.ceil(cx + bw * EXPANSION / 2.0)); y2 = int(math.ceil(cy + bh * EXPANSION / 2.0))
    x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
    return None if x2 <= x1 or y2 <= y1 else [x1, y1, x2, y2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("images", nargs="+")
    a = ap.parse_args()
    core = ov.Core()
    det = core.compile_model(core.read_model(str(Path(a.models) / "yolomit_t_wholebody28_1x3x480x640.onnx")), "CPU")
    ppc = core.compile_model(core.read_model(str(Path(a.models) / "ppc_s_48x48.onnx")), "CPU")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in a.images:
        bgr = cv2.imread(path)
        h, w = bgr.shape[:2]
        x = cv2.cvtColor(cv2.resize(bgr, (640, 480), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        raw = det(np.ascontiguousarray((x.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]))[0]
        hands, bodies = decode(raw, w, h)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for hd in hands:
            e = expand(hd["box"], w, h)
            hd["crop"] = e
            if e is None:
                hd["p"] = None
                continue
            crop = cv2.resize(rgb[e[1]:e[3], e[0]:e[2]], (48, 48), interpolation=cv2.INTER_LINEAR)
            hd["p"] = float(ppc(np.ascontiguousarray((crop.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]))[0][0][1])
        persons = [{"id": f"p{i}", "box": b["box"]} for i, b in enumerate(bodies)]
        best = {}
        for hd in hands:
            if hd["p"] is None:
                continue
            cx, cy = (hd["box"][0] + hd["box"][2]) // 2, (hd["box"][1] + hd["box"][3]) // 2
            cand = [pp for pp in persons if pp["box"][0] <= cx <= pp["box"][2] and pp["box"][1] <= cy <= pp["box"][3]]
            if not cand:
                hd["person"] = None
                continue
            pp = min(cand, key=lambda q: ((q["box"][0] + q["box"][2]) // 2 - cx) ** 2 + ((q["box"][1] + q["box"][3]) // 2 - cy) ** 2)
            hd["person"] = pp["id"]
            best[pp["id"]] = max(best.get(pp["id"], -1.0), hd["p"])
        name = Path(path).stem
        (out / f"{name}.rgb").write_bytes(np.ascontiguousarray(rgb).tobytes())
        (out / f"{name}.json").write_text(json.dumps(
            {"width": w, "height": h, "persons": persons, "hands": hands, "answers": best}, indent=1))
        print(f"{name}: {w}x{h}, {len(bodies)} bodies, {len(hands)} hands, answers {best}")


if __name__ == "__main__":
    main()
