"""Synthetic rig-camera footage for demos and the user guide's screenshots, made by the notebook's OWN
scene generator (`make_sequence` / `render_seq_frame`, pulled out of the notebook by name like golden.py).

    python tools/demo_frames.py OUT_DIR [--seed N] [--frames 40]     # writes OUT_DIR/frame_000.png ...
    python tools/demo_frames.py --push https://host:8443 --key KEY --camera RIG7-CAM03 OUT_DIR [--insecure]

`--push` sends the frames, in order at 5 fps of stream time, to the server's OpenAI-compatible
`/v1/chat/completions` (one image_url per request), so the console fills with live frames and alerts.
"""
import argparse, ast, base64, glob, io, json, math, os, ssl, sys, urllib.request
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = open(os.path.join(ROOT, "notebooks", "vg360_train_export.py")).read()
FUNCS = {"_disk", "_pick", "_draw_person", "make_sequence", "render_seq_frame"}
ASSIGNS = {"HUE", "CFG", "CCFG"}

def extract():
    ns = dict(np=np, Image=Image, math=math, os=os, QUICK=False)
    for node in ast.parse(SRC).body:
        if (isinstance(node, ast.FunctionDef) and node.name in FUNCS) or \
           (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ASSIGNS for t in node.targets)):
            exec(compile(ast.Module([node], []), "notebook", "exec"), ns)
    missing = (FUNCS | ASSIGNS) - set(ns)
    assert not missing, f"not found in the notebook: {missing}"
    return ns

def render(out, seed, frames):
    ns = extract(); os.makedirs(out, exist_ok=True)
    sq = ns["make_sequence"](seed)
    for t in range(frames):
        _, rgb, _ = ns["render_seq_frame"](sq, t)
        Image.fromarray((rgb * 255 + 0.5).astype(np.uint8)).save(os.path.join(out, f"frame_{t:03d}.png"))
    kinds = [a["kind"] for a in sq["agents"]]
    print(f"seed {seed}: {kinds.count('person')} persons, {kinds.count('forklift')} forklifts, fire {sq['fire']}, smoke {sq['smoke']}")

def push(out, url, key, camera, insecure, fps=5.0):
    ctx = ssl._create_unverified_context() if insecure else None
    for i, p in enumerate(sorted(glob.glob(os.path.join(out, "frame_*.png")))):
        b64 = base64.b64encode(open(p, "rb").read()).decode()
        body = {"model": "vg360", "camera": camera, "t": i / fps, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Check IOGP rules"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}]}
        req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        res = json.loads(json.load(urllib.request.urlopen(req, context=ctx))["choices"][0]["message"]["content"])
        ev = [f"{e['kind']} {e['rule']} {e['subject']}" for e in res.get("runtime_events") or []]
        print(f"{camera} t={i / fps:4.1f}s tracks={len(res.get('tracks', []))} alerts={len(res.get('alerts', []))} {ev}")

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out"); a.add_argument("--seed", type=int, default=7); a.add_argument("--frames", type=int, default=40)
    a.add_argument("--push"); a.add_argument("--key", default=os.environ.get("VG360_KEY", ""))
    a.add_argument("--camera", default="RIG7-CAM03"); a.add_argument("--insecure", action="store_true")
    o = a.parse_args()
    if o.push:
        push(o.out, o.push, o.key, o.camera, o.insecure)
    else:
        render(o.out, o.seed, o.frames)
