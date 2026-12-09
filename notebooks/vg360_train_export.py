# ============================================================================
# VG360 Merged Neuro-Symbolic Pipeline — TRAINING + EXPORT notebook (single-cell Colab)
#   gray detector -> soft symbolic filter -> certified adapter -> colour-crop PPE / colour-tile
#   fire-smoke cascade -> three-valued fusion -> uncertain routing -> iogp-runtime alerts
#
#   System 1 : YOLOX-Nano-style anchor-free detector on the GRAY stream (person / hardhat / forklift)
#              + two tiny colour classifiers on the matching COLOUR frame:
#                PPE crop (3x96x48): hardhat, vest  -> {no, yes, unknown}
#                tile (3x48x48, 4x4 grid of 32 px) : {none, fire, smoke}
#   Bridge   : integer-pixel symbol grounding with jitter certificates (Lean-checked) -> facts
#   Fusion   : helmet = crop classifier (+) certified HeadOf from the detector; conflicts and
#              occlusion -> UNKNOWN; a hi-vis vest in the crop boosts a weak person (vest => person)
#   Routing  : Kleene 3-valued rule evaluation; certain decisions go straight to the runtime,
#              uncertain ones follow the rule policy (hold = silent for PPE, raise = fail-safe for hazards)
#   System 2 : iogp-runtime (dhaneshkk/test1_logpeditor) from config.json + VEST_RA, FIRE_DECK, SMOKE_DECK
#   Training : SAM everywhere (+ Logic Tensor Network ablation for the detector)
#   Calib.   : detector: temperature + Mondrian split conformal; classifiers: clamped temperature +
#              MCC-optimal thresholds (middle of the max-MCC plateau)
#   Deploy   : OpenVINO IR (FP32 + NNCF INT8, precision chosen per model by measured MCC/agreement and speed)
#   Metric   : MCC only
#   Proofs   : Lean 4 kernel only (NS proofs, adapter + relation certificates, routing soundness)
#   Serving  : Rust (dhaneshkk/muti-modal: vg360-core / vg360-engine / vg360-server), OpenAI-compatible
#              POST /v1/chat/completions. This notebook exports bundle/ (OpenVINO IR + bundle.json +
#              config.json) and bundle/golden/ (parity vectors the Rust tests replay)
# ============================================================================
import os, sys, io, json, math, time, base64, subprocess, threading, asyncio, shutil
import numpy as np

QUICK = os.environ.get("NS_QUICK", "0") == "1"          # smoke-test mode
RUN_CAMERA = os.environ.get("VG360_RUN_CAMERA", "1") == "1"   # section 14: camera-resolution cascade eval
RUN_GEN = os.environ.get("VG360_RUN_GEN", "1") == "1"         # section 15: generalization vs one YOLOX (3 seeds, slow)
PHONE = os.environ.get("VG360_PHONE", "1") == "1"             # 12i: bundle the phone-possession path (YOLOMIT hands + PPC)
def _pip(*pk):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pk], check=False)
try:
    import torch, fastapi, uvicorn, PIL  # noqa
except ImportError:
    _pip("torch", "fastapi", "uvicorn", "pillow", "pydantic")
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

SEED = 7
torch.manual_seed(SEED); np.random.seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(max(1, os.cpu_count() or 1))
OUT = "/content/vg360_merged" if os.path.isdir("/content") else os.path.abspath("vg360_merged_out")
os.makedirs(OUT, exist_ok=True)

CFG = dict(
    img=128, classes=["Person", "Hardhat", "Forklift"], strides=[8, 16, 32],
    n_train=300 if QUICK else 2400, n_cal=200 if QUICK else 600, n_test=200 if QUICK else 600,
    epochs=3 if QUICK else 30, batch=32, lr=2e-3, wd=5e-4, sam_rho=0.05,
    logic_lambda=1.0, logic_warmup=1 if QUICK else 4, logic_topk=16,
    ltn_k=24, ltn_hid=32, ltn_lambda=1.0, ltn_p_forall=2, ltn_p_exists=(2.0, 6.0), ltn_eps=1e-4,
    zone=(64, 48, 127, 127),          # restricted zone (x1,y1,x2,y2), integer px
    near_px=40, iou_num=1, iou_den=2, # Overlaps: IoU > 1/2  (integer cross-multiplied)
    alpha=1/30, N_CAL_FORMAL_BOUND=29,   # 29 = 1/alpha - 1 : smallest valid n (Lean: sccp_bound_tight)
    tau_floor=0.15, boost_ratio=0.5,
    models=os.environ.get("NS_MODELS", "plain,luk,ltn,ltn_alert").split(","),
    cusum_k=0.5, cusum_h=5.0, jitter_px=2, calib_eps_m=0.25, ibp_delta=2.0,
    tile=32, p_fire=0.25, p_smoke=0.25, p_occ_head=0.12, p_occ_torso=0.12, p_pipes=0.6,
    photo_aug=True, p_scale_copy=0.35, scale_aug=(0.55, 0.9),   # detector: photometric aug + shrunk scene copies
    p_distract=0.6,     # training distractors: scaffold poles, yellow railings, orange barrels (negatives)
    tile_stride=16,     # fire/smoke windows: 32 px at stride 16 (overlapping) on 128-px frames
    port=8000, install_lean=os.path.isdir("/content"), lean_toolchain="leanprover/lean4:v4.31.0",
)
CFG.update(json.loads(os.environ.get("NS_CFG", "{}")))   # overrides, e.g. NS_CFG='{"epochs": 12, "n_train": 900}'
C = len(CFG["classes"]); P_, H_, F_ = 0, 1, 2

def sanitize(o):
    """numpy/torch scalars & arrays -> plain JSON types (mandatory before json.dumps)."""
    if isinstance(o, dict):  return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [sanitize(v) for v in o]
    if isinstance(o, torch.Tensor): return sanitize(o.detach().cpu().numpy())
    if isinstance(o, np.ndarray): return sanitize(o.tolist())
    if isinstance(o, (np.integer,)):  return int(o)
    if isinstance(o, (np.floating,)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, float): return None if not math.isfinite(o) else o
    if isinstance(o, (np.bool_,)): return bool(o)
    return o

# ----------------------------------------------------------------------------
# 1. Synthetic oil-rig scenes: GRAY stream (detector) + matching COLOUR stream (crops/tiles)
#    Gray rendering is unchanged from the NS notebook (same values, same hard negatives:
#    orphan reflectors, dim persons). The colour frame carries hue only: its luminance equals
#    the gray frame, exactly like the Y plane of the camera's NV12 stream.
#    Added: hi-vis vest vs shirt (hard negative: red coveralls), partial occlusion of the
#    head or torso by pipework (-> 'unknown' PPE), flame and smoke patches inside 32-px tiles.
#    The true PPE attributes are kept even when occluded, so ground-truth alerts use reality,
#    not what is visible.
# ----------------------------------------------------------------------------
HUE = dict(bg=[(0.85, 1.0, 1.08), (0.78, 0.97, 1.18), (1.08, 1.0, 0.86)],
           skin=[(1.0, 0.78, 0.62), (0.95, 0.68, 0.5), (0.8, 0.55, 0.42)],
           vest=[(1.0, 0.45, 0.05), (0.78, 1.0, 0.1), (1.0, 0.8, 0.0)],
           shirt=[(0.25, 0.32, 0.85), (0.6, 0.6, 0.62), (0.25, 0.55, 0.3), (0.85, 0.22, 0.18)],
           trousers=(0.3, 0.35, 0.55), hat=[(1.0, 0.9, 0.1), (1.0, 1.0, 1.0), (1.0, 0.55, 0.1)],
           reflector=[(1.0, 0.85, 0.1), (1.0, 0.5, 0.05), (1.0, 1.0, 0.9)],
           forklift=(1.0, 0.82, 0.1), steel=(0.92, 1.0, 1.08), neutral=(1.0, 1.0, 1.0),
           goggles=[(0.35, 0.9, 1.25), (1.1, 0.95, 0.35), (0.6, 0.6, 0.65)])   # lens tint: clear-blue, amber, smoke

def _disk(img, cx, cy, rx, ry, val, top_only=False, hue=None, col=None):
    H, W = img.shape
    y0, y1 = max(0, int(cy - ry)), min(H, int(cy + ry) + 1)
    x0, x1 = max(0, int(cx - rx)), min(W, int(cx + rx) + 1)
    if y0 >= y1 or x0 >= x1: return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = ((xx - cx) / max(rx, 1e-3)) ** 2 + ((yy - cy) / max(ry, 1e-3)) ** 2 <= 1
    if top_only: m &= yy <= cy
    img[y0:y1, x0:x1][m] = val
    if hue is not None: hue[y0:y1, x0:x1][m] = col

def _pick(rng, xs): return xs[int(rng.integers(len(xs)))]

def render_scene(rng, S=128):
    yy, xx = np.mgrid[0:S, 0:S]
    img = 0.33 + 0.06 * np.sin(xx / rng.uniform(5, 14) + rng.uniform(0, 6)) \
               + 0.05 * (yy / S) + rng.normal(0, 0.03, (S, S))
    hue = np.empty((S, S, 3), np.float32); hue[:] = _pick(rng, HUE["bg"]); hue += rng.normal(0, 0.03, (S, S, 3))
    for _ in range(rng.integers(1, 4)):                        # deck grating lines
        r = rng.integers(0, S); img[r:r + 1, :] += 0.12
    if rng.random() < CFG["p_distract"]:                      # rig clutter as hard negatives (never labelled)
        for _ in range(rng.integers(0, 3)):                    # galvanised scaffold poles (vertical, bright)
            x = int(rng.integers(2, S - 4)); y0 = int(rng.integers(0, S // 2)); y1 = int(rng.integers(y0 + 30, S + 1))
            img[y0:y1, x:x + 3] = 0.78 + rng.normal(0, 0.02, (y1 - y0, 3)); hue[y0:y1, x:x + 3] = (0.85, 0.88, 0.9)
        for _ in range(rng.integers(0, 3)):                    # orange safety barrels (hi-vis colour, not a person / not fire)
            x = int(rng.integers(2, S - 12)); y = int(rng.integers(10, S - 16))
            img[y:y + 14, x:x + 10] = 0.6 + rng.normal(0, 0.02, (14, 10)); hue[y:y + 14, x:x + 10] = (0.95, 0.45, 0.08)
        if rng.random() < 0.5:                                 # yellow handrail
            y = int(rng.integers(20, S - 10)); img[y:y + 2, :] = 0.7; hue[y:y + 2, :] = (0.95, 0.85, 0.1)
    for _ in range(rng.integers(1, 3) if rng.random() < CFG["p_pipes"] else 0):   # standalone pipework: hard negative
        L = int(rng.integers(30, 110)); th = int(rng.integers(8, 14))            # (without it the detector learns
        x0 = int(rng.integers(0, S - L)); y0 = int(rng.integers(4, S - th - 4))  #  "pipe band => occluded person")
        img[y0:y0 + th, x0:x0 + L] = 0.22 + rng.normal(0, 0.015, (th, L)); hue[y0:y0 + th, x0:x0 + L] = HUE["steel"]
    boxes, occ, persons, forklifts = [], [], [], []
    T = CFG["tile"]; nT = S // T
    fire_m = np.zeros((S, S), bool); smoke_a = np.zeros((S, S), np.float32)
    def free(b):
        for o in occ:
            ix = min(b[2], o[2]) - max(b[0], o[0]); iy = min(b[3], o[3]) - max(b[1], o[1])
            if ix > 2 and iy > 2: return False
        return True
    if rng.random() < CFG["p_fire"]:                           # flame inside one tile
        r, c = rng.integers(nT), rng.integers(nT); x0, y0 = c * T, r * T
        cx = x0 + int(rng.integers(9, T - 9)); base = y0 + int(rng.integers(T - 6, T - 1)); hgt = int(rng.integers(12, 24))
        for yv in range(max(y0, base - hgt), base):
            tt = (base - yv) / hgt; half = int((1 - tt) * rng.integers(4, 8) + rng.integers(0, 2))
            xs = slice(max(x0, cx - half), min(x0 + T, cx + half + 1))
            img[yv, xs] = 0.72 + 0.24 * tt + rng.normal(0, 0.03, xs.stop - xs.start)
            hue[yv, xs] = (1.0, 0.25 + 0.6 * tt, 0.05 + 0.15 * tt); fire_m[yv, xs] = True
        ys, xs_ = np.where(fire_m)
        if len(ys): occ.append((int(xs_.min()), int(ys.min()), int(xs_.max()) + 1, int(ys.max()) + 1))
    if rng.random() < CFG["p_smoke"]:                          # translucent, desaturating plume inside one tile
        r, c = rng.integers(nT), rng.integers(nT); x0, y0 = c * T, r * T
        if not fire_m[y0:y0 + T, x0:x0 + T].any():
            ty, tx = np.mgrid[0:T, 0:T]; cxs = rng.uniform(8, T - 8); slope = rng.uniform(-0.3, 0.3)
            plume = np.exp(-((tx - cxs - (T - ty) * slope) ** 2) / (2 * (3 + (T - ty) * 0.25) ** 2))
            noise = np.asarray(Image.fromarray(rng.uniform(0, 255, (4, 4)).astype(np.uint8)).resize((T, T), Image.BILINEAR), np.float32) / 255
            a = np.clip(plume * (0.5 + noise) * rng.uniform(0.7, 1.0), 0, 0.85).astype(np.float32); v = rng.uniform(0.55, 0.7)
            reg = (slice(y0, y0 + T), slice(x0, x0 + T))
            img[reg] = img[reg] * (1 - a) + a * v; hue[reg] = hue[reg] * (1 - a[..., None]) + a[..., None] * 1.0
            smoke_a[reg] = a; ys, xs_ = np.where(a > 0.2)
            if len(ys): occ.append((x0 + int(xs_.min()), y0 + int(ys.min()), x0 + int(xs_.max()) + 1, y0 + int(ys.max()) + 1))
    if rng.random() < 0.5:   # forklift
        for _ in range(20):
            w, h = rng.integers(30, 42), rng.integers(20, 28)
            x, y = rng.integers(0, S - w), rng.integers(10, S - h)
            b = (int(x), int(y), int(x + w), int(y + h))
            if free(b):
                img[y:y + h, x:x + w] = 0.14 + rng.normal(0, 0.02, (h, w)); hue[y:y + h, x:x + w] = HUE["forklift"]
                img[y:y + h, x + w - 4:x + w - 2] = 0.78; hue[y:y + h, x + w - 4:x + w - 2] = HUE["steel"]     # mast
                _disk(img, x + 6, y + h, 4, 4, 0.05, hue=hue, col=HUE["neutral"]); _disk(img, x + w - 8, y + h, 4, 4, 0.05, hue=hue, col=HUE["neutral"])
                boxes.append((*b, F_)); occ.append(b); forklifts.append(b); break
    for _ in range(rng.integers(1, 4)):  # persons
        for _ in range(30):
            w, h = rng.integers(10, 17), rng.integers(28, 44)
            x, y = rng.integers(1, S - w - 1), rng.integers(8, S - h)
            b = (int(x), int(y), int(x + w), int(y + h))
            if not free(b): continue
            dim = rng.random() < 0.3
            body = 0.44 if dim else 0.64
            hd = int(w * 0.8); cx = x + w / 2; vest = bool(rng.random() < 0.5)
            torso_end = y + hd + int((h - hd) * 0.55)
            img[y + hd:y + h, x:x + w] = body + rng.normal(0, 0.02, (h - hd, w))
            hue[y + hd:torso_end, x:x + w] = _pick(rng, HUE["vest"] if vest else HUE["shirt"])
            hue[torso_end:y + h, x:x + w] = HUE["trousers"]
            if vest:                                            # reflective stripes
                for sy in (y + hd + (torso_end - y - hd) // 3, y + hd + 2 * (torso_end - y - hd) // 3):
                    img[sy, x:x + w] += 0.1; hue[sy, x:x + w] = HUE["neutral"]
            img[y + h - 2:y + h, x:x + w] = body - 0.1
            _disk(img, cx, y + hd / 2, w * 0.36, hd / 2, body + 0.06, hue=hue, col=_pick(rng, HUE["skin"]))
            gog = bool(rng.random() < 0.5)                      # safety goggles: a dark lens band across the eyes
            if gog:
                ey = int(y + hd * 0.45); gx0, gx1 = int(cx - w * 0.34), int(math.ceil(cx + w * 0.34))
                img[ey:ey + 2, gx0:gx1] = 0.2; hue[ey:ey + 2, gx0:gx1] = _pick(rng, HUE["goggles"])
            hat = bool(rng.random() < 0.55); hb = None
            if hat:      # hardhat on head
                r = w * 0.42
                _disk(img, cx, y + r * 0.8, r, r * 0.8, 0.96, top_only=True, hue=hue, col=_pick(rng, HUE["hat"]))
                hb = (int(cx - r), max(0, int(y) - 1), int(math.ceil(cx + r)), int(y + r * 0.8) + 1)
            occ_head = bool(rng.random() < CFG["p_occ_head"]); occ_torso = (not occ_head) and bool(rng.random() < CFG["p_occ_torso"])
            band = (max(0, y - 2), y + hd) if occ_head else ((y + hd + 1, torso_end) if occ_torso else None)
            if band:                                            # pipework in front of the worker
                xs = slice(max(0, x - 3), min(S, x + w + 3))
                img[band[0]:band[1], xs] = 0.22 + rng.normal(0, 0.015, (band[1] - band[0], xs.stop - xs.start)); hue[band[0]:band[1], xs] = HUE["steel"]
            boxes.append((*b, P_)); occ.append(b)
            if hat and not occ_head: boxes.append((*hb, H_))  # detector GT = visible boxes only
            persons.append(dict(box=b, hardhat=hat, vest=vest, goggles=gog, head_occ=occ_head, torso_occ=occ_torso, dim=bool(dim), hat_box=hb,
                                torso_box=(int(x), int(y + hd), int(x + w), int(torso_end))))
            break
    for _ in range(rng.integers(0, 3) if rng.random() < 0.6 else 0):  # orphan reflectors
        for _ in range(20):
            r = rng.uniform(4.5, 7); cx, cy = rng.uniform(r + 1, S - r - 1), rng.uniform(r + 1, S - r - 1)
            b = (int(cx - r), int(cy - r), int(cx + r) + 1, int(cy + r) + 1)
            if free(b):
                _disk(img, cx, cy + r * 0.4, r, r * 0.8, 0.96, top_only=True, hue=hue, col=_pick(rng, HUE["reflector"])); occ.append(b); break
    tiles = np.zeros((nT, nT), np.int64)
    for r in range(nT):
        for c in range(nT):
            reg = (slice(r * T, (r + 1) * T), slice(c * T, (c + 1) * T))
            tiles[r, c] = 1 if fire_m[reg].sum() >= 12 else (2 if (smoke_a[reg] > 0.25).sum() >= 30 else 0)
    img = np.clip(img, 0, 1).astype(np.float32)
    L = 0.299 * hue[..., 0] + 0.587 * hue[..., 1] + 0.114 * hue[..., 2]
    rgb = np.clip(img[..., None] * hue / np.maximum(L, 1e-3)[..., None], 0, 1).astype(np.float32)
    bb = lambda m: (lambda ys, xs: (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(ys) else None)(*np.where(m))
    return img, np.array(boxes, dtype=np.int64).reshape(-1, 5), dict(rgb=rgb, persons=persons, forklifts=forklifts, tiles=tiles,
                                                                      fire_box=bb(fire_m), smoke_box=bb(smoke_a > 0.25),
                                                                      fire_mask=fire_m, smoke_mask=smoke_a > 0.25)

XTRA = {}   # id(gray frame) -> colour frame + true attributes (kept beside the NS (img, boxes) tuples)
def make_split(n, seed):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        img, boxes, extra = render_scene(rng, CFG["img"]); XTRA[id(img)] = extra; out.append((img, boxes))
    return out

# ----------------------------------------------------------------------------
# 2. Perception: YOLOX-Nano-style detector (gray, 1-channel input)
# ----------------------------------------------------------------------------
def CBS(ci, co, k=3, s=1):
    return nn.Sequential(nn.Conv2d(ci, co, k, s, k // 2, bias=False), nn.BatchNorm2d(co), nn.SiLU())
class DW(nn.Module):  # depthwise-separable block (Nano style)
    def __init__(self, ci, co, s=1):
        super().__init__()
        self.dw = nn.Sequential(nn.Conv2d(ci, ci, 3, s, 1, groups=ci, bias=False), nn.BatchNorm2d(ci), nn.SiLU())
        self.pw = CBS(ci, co, 1)
    def forward(self, x): return self.pw(self.dw(x))
class MiniYOLOX(nn.Module):
    def __init__(self, nc=C, w=(16, 32, 64, 96)):
        super().__init__()
        self.stem = CBS(1, w[0], 3, 2)                                  # /2
        self.s4 = nn.Sequential(DW(w[0], w[1], 2), DW(w[1], w[1]))       # /4
        self.s8 = nn.Sequential(DW(w[1], w[2], 2), DW(w[2], w[2]))       # /8
        self.s16 = nn.Sequential(DW(w[2], w[3], 2), DW(w[3], w[3]))      # /16
        self.s32 = nn.Sequential(DW(w[3], w[3], 2), DW(w[3], w[3]))      # /32
        hc = 48
        self.lat = nn.ModuleList([CBS(w[2], hc, 1), CBS(w[3], hc, 1), CBS(w[3], hc, 1)])
        self.td = nn.ModuleList([DW(hc, hc), DW(hc, hc)])               # top-down
        self.bu = nn.ModuleList([DW(hc, hc, 2), DW(hc, hc, 2)])         # bottom-up (PAFPN)
        self.fuse = nn.ModuleList([DW(hc, hc), DW(hc, hc)])
        self.heads = nn.ModuleList()
        for _ in CFG["strides"]:
            self.heads.append(nn.ModuleDict(dict(
                stem=CBS(hc, hc, 1), cls=nn.Sequential(DW(hc, hc), nn.Conv2d(hc, nc, 1)),
                reg=nn.Sequential(DW(hc, hc)), reg_out=nn.Conv2d(hc, 4, 1), obj_out=nn.Conv2d(hc, 1, 1))))
        for h in self.heads:
            nn.init.constant_(h["cls"][-1].bias, -4.0); nn.init.constant_(h["obj_out"].bias, -4.0)
    def forward(self, x, return_feats=False):
        c8 = self.s8(self.s4(self.stem(x))); c16 = self.s16(c8); c32 = self.s32(c16)
        p32 = self.lat[2](c32)
        p16 = self.td[0](self.lat[1](c16) + F.interpolate(p32, scale_factor=2))
        p8 = self.td[1](self.lat[0](c8) + F.interpolate(p16, scale_factor=2))
        n16 = self.fuse[0](p16 + self.bu[0](p8)); n32 = self.fuse[1](p32 + self.bu[1](n16))
        outs, feats = [], [p8, n16, n32]          # feats = PAFPN embeddings (strides 8/16/32)
        for f, h in zip(feats, self.heads):
            t = h["stem"](f); r = h["reg"](t)
            o = torch.cat([h["reg_out"](r), h["obj_out"](r), h["cls"](t)], 1)  # 4+1+C raw logits
            outs.append(o.flatten(2))
        out = torch.cat(outs, 2).permute(0, 2, 1)  # (B, N, 5+C)
        return (out, p8) if return_feats else out

def grids(S=CFG["img"]):
    g = []
    for s in CFG["strides"]:
        n = S // s; yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        g.append(torch.stack([xx.flatten(), yy.flatten(), torch.full((n * n,), s)], 1))
    return torch.cat(g, 0).float()
GRID = grids().to(DEV)
LEVEL_OF = torch.cat([torch.full(((CFG["img"] // s) ** 2,), i) for i, s in enumerate(CFG["strides"])]).to(DEV)

def decode(raw):
    s = GRID[:, 2]
    cx = (GRID[:, 0] + 0.5 + torch.tanh(raw[..., 0]) * 1.5) * s
    cy = (GRID[:, 1] + 0.5 + torch.tanh(raw[..., 1]) * 1.5) * s
    w = torch.exp(raw[..., 2].clamp(-4, 4)) * s; h = torch.exp(raw[..., 3].clamp(-4, 4)) * s
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)

def assign(boxes):
    """Center-sampling, scale-aware label assignment (simplified SimOTA)."""
    N = GRID.shape[0]; g = GRID.cpu().numpy()
    pos = np.zeros(N, bool); cls_t = np.zeros(N, np.int64); box_t = np.zeros((N, 4), np.float32)
    area = np.full(N, np.inf)
    ctr = (g[:, :2] + 0.5) * g[:, 2:3]; lv = LEVEL_OF.cpu().numpy()
    for x1, y1, x2, y2, c in boxes:
        side = max(x2 - x1, y2 - y1); L = 0 if side < 24 else (1 if side < 56 else 2)
        s = CFG["strides"][L]; gx, gy = (x1 + x2) / 2, (y1 + y2) / 2
        m = (lv == L) & (np.abs(ctr[:, 0] - gx) < max(1.25 * s, (x2 - x1) / 2)) & \
            (np.abs(ctr[:, 1] - gy) < max(1.25 * s, (y2 - y1) / 2)) & \
            (np.abs(ctr[:, 0] - gx) < 2.5 * s) & (np.abs(ctr[:, 1] - gy) < 2.5 * s)
        if not m.any():
            d = np.where(lv == L, (ctr[:, 0] - gx) ** 2 + (ctr[:, 1] - gy) ** 2, np.inf); m[np.argmin(d)] = True
        a = (x2 - x1) * (y2 - y1); m &= a < area
        pos[m] = True; cls_t[m] = c; box_t[m] = (x1, y1, x2, y2); area[m] = a
    return pos, cls_t, box_t

def to_batch(items):
    imgs = torch.from_numpy(np.stack([i for i, _ in items]))[:, None]
    tg = [assign(b) for _, b in items]
    G = max(1, max(len(b) for _, b in items))
    gt = np.full((len(items), G, 5), -1, np.float32)
    for i, (_, b) in enumerate(items): gt[i, :len(b)] = b
    return (imgs, torch.from_numpy(np.stack([t[0] for t in tg])),
            torch.from_numpy(np.stack([t[1] for t in tg])), torch.from_numpy(np.stack([t[2] for t in tg])),
            torch.from_numpy(gt), alert_labels_of(items))

def giou(a, b):
    ix1, iy1 = torch.max(a[..., 0], b[..., 0]), torch.max(a[..., 1], b[..., 1])
    ix2, iy2 = torch.min(a[..., 2], b[..., 2]), torch.min(a[..., 3], b[..., 3])
    inter = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)
    aa = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]); ab = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    union = aa + ab - inter + 1e-7; iou = inter / union
    cw = torch.max(a[..., 2], b[..., 2]) - torch.min(a[..., 0], b[..., 0])
    ch = torch.max(a[..., 3], b[..., 3]) - torch.min(a[..., 1], b[..., 1])
    return iou - (cw * ch - union) / (cw * ch + 1e-7)

# ----------------------------------------------------------------------------
# 3. Differentiable logic (Lukasiewicz):  forall h. Hardhat(h) -> exists p. Person(p) & HeadOf(h,p)
#    I_L(a,b) = min(1, 1-a+b);  loss = 1 - I_L = relu(a - b)   (Lean: impl_loss_zero_iff)
# ----------------------------------------------------------------------------
def soft_headof(hb, pb, k=2.0):
    hx, hy = (hb[..., 0] + hb[..., 2]) / 2, (hb[..., 1] + hb[..., 3]) / 2
    ph = pb[..., 3] - pb[..., 1]
    return (torch.sigmoid((hx - pb[..., 0]) / k) * torch.sigmoid((pb[..., 2] - hx) / k) *
            torch.sigmoid((hy - (pb[..., 1] - ph / 6)) / k) * torch.sigmoid(((pb[..., 1] + ph / 3) - hy) / k))

def logic_loss(raw, boxes):
    obj = torch.sigmoid(raw[..., 4]); cls = torch.sigmoid(raw[..., 5:])
    sh, sp = obj * cls[..., H_], obj * cls[..., P_]
    k = CFG["logic_topk"]
    th, ih = sh.topk(k, 1); tp, ip = sp.topk(2 * k, 1)
    hb = torch.gather(boxes, 1, ih[..., None].expand(-1, -1, 4))
    pb = torch.gather(boxes, 1, ip[..., None].expand(-1, -1, 4))
    geo = soft_headof(hb[:, :, None, :], pb[:, None, :, :])                 # (B,k,2k)
    support = (tp[:, None, :] * geo).max(-1).values                         # exists = max
    return F.relu(th - support.detach()).mean()                              # teacher: rule

def det_loss(raw, pos, cls_t, box_t):
    pos = pos.to(DEV); npos = pos.sum().clamp(min=1).float()
    pb = decode(raw)
    l_obj = F.binary_cross_entropy_with_logits(raw[..., 4], pos.float(), reduction="sum") / npos
    l_cls = F.binary_cross_entropy_with_logits(raw[..., 5:][pos], F.one_hot(cls_t.to(DEV)[pos], C).float(),
                                               reduction="sum") / npos
    l_reg = (1 - giou(pb[pos], box_t.to(DEV)[pos])).sum() / npos
    return l_obj + l_cls + 5.0 * l_reg, pb

# ----------------------------------------------------------------------------
# 3b. Logic Tensor Network (Badreddine et al., AIJ 2022) — stable product real logic
#     Domain     : x ranges over the top-K detector candidates of a frame
#     Unary preds: Person(x), Hardhat(x), Forklift(x) := detector scores (grounding = YOLOX)
#     Binary pred: HeadOf(h,p) := MLP(pair geometry ⊕ PAFPN emb(h) ⊕ PAFPN emb(p))   (learned)
#     Connectives: ¬a = 1-a ; a∧b = ab ; a→b = 1-a+ab (Reichenbach)       (Lean: reich_*)
#     ∃ = pMean (p annealed 2→6) ; ∀ = pMeanError (p=2) ; SatAgg = ∀ over axioms
#     KB:
#       A1  ∀h. Hardhat(h) → ∃p. Person(p) ∧ HeadOf(h,p)
#       A2  ∀x. ¬(Person(x) ∧ Hardhat(x))       A3  ∀x. ¬(Person(x) ∧ Forklift(x))
#       A4  ∀x. ¬(Hardhat(x) ∧ Forklift(x))     A5  ∀h,p. HeadOf(h,p) → Above(h,p)
#       A6  ∀(h,p)∈GT⁺. HeadOf(h,p)             A7  ∀(h,p)∈GT⁻. ¬HeadOf(h,p)  (labelled facts)
#     loss_LTN = 1 - SatAgg(KB)
# ----------------------------------------------------------------------------
EPS = CFG["ltn_eps"]
def Not(a): return 1 - a
def And(a, b): return a * b
def Implies(a, b): return 1 - a + a * b
def _wmean(x, dim, mask):
    if mask is None: return x.mean(dim)
    m = mask.float(); return (x * m).sum(dim) / m.sum(dim).clamp(min=1)
def Exists(a, dim, p, mask=None):            # pMean, stable: a <- (1-eps)a + eps
    a = (1 - EPS) * a + EPS; return _wmean(a ** p, dim, mask) ** (1 / p)
def Forall(a, dim=None, p=2, mask=None):     # pMeanError, stable: a <- (1-eps)a
    a = (1 - EPS) * a
    if dim is None:
        a, dim, mask = a.flatten(), 0, (None if mask is None else mask.flatten())
    return 1 - _wmean((1 - a) ** p, dim, mask) ** (1 / p)

def head_of_t(hb, pb):
    """Tensor mirror of the integer head_of() used by Datalog (and by Lean)."""
    hx2, hy2 = hb[..., 0] + hb[..., 2], hb[..., 1] + hb[..., 3]; ph = pb[..., 3] - pb[..., 1]
    return ((2 * pb[..., 0] <= hx2) & (hx2 <= 2 * pb[..., 2]) &
            (6 * hy2 >= 12 * pb[..., 1] - 2 * ph) & (6 * hy2 <= 12 * pb[..., 1] + 4 * ph))

class LTN(nn.Module):
    def __init__(self, fd=48, hid=CFG["ltn_hid"]):
        super().__init__()
        self.headof = nn.Sequential(nn.Linear(8 + 2 * fd, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(),
                                    nn.Linear(hid, 1))          # ReLU: exact integer semantics after quantization
    @staticmethod
    def embed(feat, boxes):                       # bilinear sample of PAFPN (stride 8) at box centres
        S = CFG["img"]
        c = torch.stack([(boxes[..., 0] + boxes[..., 2]) / S - 1, (boxes[..., 1] + boxes[..., 3]) / S - 1], -1)
        return F.grid_sample(feat, c[:, :, None, :], align_corners=False)[..., 0].permute(0, 2, 1)
    @staticmethod
    def geom(hb, pb):                             # linear in the 8 box coords (= G_INT·c / 192, section 3c)
        sh = torch.broadcast_shapes(hb.shape[:-1], pb.shape[:-1])
        c = torch.cat([hb.expand(*sh, 4), pb.expand(*sh, 4)], -1)
        return c @ G_T.to(c.device).T
    def HeadOf(self, feat, hb, pb):               # hb (B,K,4), pb (B,M,4) -> truth (B,K,M)
        K, M = hb.shape[1], pb.shape[1]
        eh, ep = self.embed(feat, hb), self.embed(feat, pb)
        x = torch.cat([self.geom(hb[:, :, None], pb[:, None]), eh[:, :, None].expand(-1, -1, M, -1),
                       ep[:, None].expand(-1, K, -1, -1)], -1)
        return torch.sigmoid(self.headof(x)).squeeze(-1)

def ltn_axioms(ltn, raw, feat, pboxes, gt, p_exists, full=True):
    """dict axiom -> satisfaction in [0,1], each ∀-aggregated over the batch."""
    k = CFG["ltn_k"]; pf = CFG["ltn_p_forall"]; sat = {}
    if full:
        sc = torch.sigmoid(raw[..., 4:5]) * torch.sigmoid(raw[..., 5:])            # (B,N,C)
        idx = sc.max(-1).values.topk(k, 1).indices
        cand = torch.gather(sc, 1, idx[..., None].expand(-1, -1, C))              # (B,k,C)
        cb = torch.gather(pboxes, 1, idx[..., None].expand(-1, -1, 4)).detach()   # geometry: no grad
        P, Hh, Fk = cand[..., P_], cand[..., H_], cand[..., F_]
        R = ltn.HeadOf(feat, cb, cb) * (1 - torch.eye(k, device=raw.device))      # no self-pairs
        sat["A1_hardhat_on_person"] = Forall(Implies(Hh, Exists(And(P[:, None, :], R), 2, p_exists)), p=pf)
        sat["A2_excl_person_hardhat"] = Forall(Not(And(P, Hh)), p=pf)
        sat["A3_excl_person_forklift"] = Forall(Not(And(P, Fk)), p=pf)
        sat["A4_excl_hardhat_forklift"] = Forall(Not(And(Hh, Fk)), p=pf)
        cy = (cb[..., 1] + cb[..., 3]) / 2
        above_soft = torch.sigmoid((cy[:, None, :] - cy[:, :, None]) / 2)          # Above(h,p)
        sat["A5_headof_implies_above"] = Forall(Implies(R, above_soft), p=pf)
    gb, gc = gt[..., :4].to(raw.device).clamp(min=0), gt[..., 4].to(raw.device)
    Rg = ltn.HeadOf(feat, gb, gb)                                                  # (B,G,G)
    pair = (gc[:, :, None] == H_) & (gc[:, None, :] == P_)
    lab = head_of_t(gb[:, :, None], gb[:, None, :]) & pair
    if lab.any(): sat["A6_headof_pos"] = Forall(Rg, mask=lab, p=pf)
    if (pair & ~lab).any(): sat["A7_headof_neg"] = Forall(Not(Rg), mask=pair & ~lab, p=pf)
    return sat

def sat_agg(sat):   # no groundable axiom in this batch -> vacuously satisfied (zero logic loss)
    return Forall(torch.stack(list(sat.values())), p=CFG["ltn_p_forall"]) if sat else torch.ones((), device=DEV)

# ----------------------------------------------------------------------------
# 3c. Certifiable relation head — integer semantics shared with Lean (IntNet namespace)
#     geometry  : x_geo = G_INT · [h0,h1,h2,h3,p0,p1,p2,p3]   (exact, = 192 · float features)
#     embedding : x_emb = round(192 · bilinear(PAFPN stride-8, box centre))
#     network   : a = max(W·x + b, 0) // 256 (×2) ;  z = w·a + b ;  HeadOf ⇔ z ≥ 0
#     The trained float head is quantized once; the INTEGER net is what runs and what Lean checks.
# ----------------------------------------------------------------------------
from fractions import Fraction as _Fr
GEO_SCALE, Q_D = 192, 256
_GEO = [  # rows over (h0,h1,h2,h3,p0,p1,p2,p3); each feature = row · coords / 32 px
    [_Fr(1, 2), 0, _Fr(1, 2), 0, -1, 0, 0, 0],                       # hcx - px1
    [-_Fr(1, 2), 0, -_Fr(1, 2), 0, 0, 0, 1, 0],                      # px2 - hcx
    [0, _Fr(1, 2), 0, _Fr(1, 2), 0, -1, 0, 0],                       # hcy - py1
    [0, -_Fr(1, 2), 0, -_Fr(1, 2), 0, _Fr(2, 3), 0, _Fr(1, 3)],      # py1 + ph/3 - hcy
    [0, _Fr(1, 2), 0, _Fr(1, 2), 0, -_Fr(7, 6), 0, _Fr(1, 6)],       # hcy - (py1 - ph/6)
    [_Fr(1, 2), 0, _Fr(1, 2), 0, -_Fr(1, 2), 0, -_Fr(1, 2), 0],      # hcx - pcx
    [-1, 0, 1, 0, 0, 0, 0, 0],                                       # hardhat width
    [0, 0, 0, 0, 0, -1, 0, 1]]                                       # person height
G_INT = np.array([[int(c * GEO_SCALE / 32) for c in row] for row in _GEO], dtype=np.int64)
assert all(_Fr(int(c * GEO_SCALE / 32)) == c * GEO_SCALE / 32 for row in _GEO for c in row)
G_T = torch.tensor(G_INT, dtype=torch.float32) / GEO_SCALE

def quantize_headof(ltn):
    L1, L2, L3 = ltn.headof[0], ltn.headof[2], ltn.headof[4]
    W = lambda l: np.round(l.weight.detach().cpu().double().numpy() * Q_D).astype(np.int64)
    B = lambda l: np.round(l.bias.detach().cpu().double().numpy() * Q_D * GEO_SCALE).astype(np.int64)
    return dict(d=Q_D, W1=W(L1), b1=B(L1), W2=W(L2), b2=B(L2), w3=W(L3)[0], b3=int(B(L3)[0]))
def qnet_eval(Q, x):
    a = np.maximum(Q["W1"] @ x + Q["b1"], 0) // Q["d"]; a = np.maximum(Q["W2"] @ a + Q["b2"], 0) // Q["d"]
    return int(Q["w3"] @ a + Q["b3"])
def _aff(W, b, lo, hi):        # == Lean rowLo / rowHi (sign split, w = 0 contributes 0)
    Wp, Wn = np.maximum(W, 0), np.minimum(W, 0); return Wp @ lo + Wn @ hi + b, Wp @ hi + Wn @ lo + b
def qnet_ibp(Q, lo, hi):
    l, h = _aff(Q["W1"], Q["b1"], lo, hi); l, h = np.maximum(l, 0) // Q["d"], np.maximum(h, 0) // Q["d"]
    l, h = _aff(Q["W2"], Q["b2"], l, h); l, h = np.maximum(l, 0) // Q["d"], np.maximum(h, 0) // Q["d"]
    lo_, hi_ = _aff(Q["w3"][None], np.array([Q["b3"]]), l, h); return int(lo_[0]), int(hi_[0])

def _emb_point(feat1, b):
    t = torch.tensor([[list(b)]], dtype=torch.float32)
    return np.round(LTN.embed(feat1[None].float(), t)[0, 0].numpy().astype(np.float64) * GEO_SCALE).astype(np.int64)
def _emb_interval(feat1, b, delta):
    """Exact range of the bilinear sample over the jittered window (zero padding outside): on every
    sub-rectangle between feature-grid lines the sample is a convex combination of that
    sub-rectangle's corner samples (Lean: convex_bound), so min/max over those corners bound it."""
    C_, Hf, Wf = feat1.shape; S = CFG["img"]; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    xs = {cx - delta, cx + delta} | {(k + 0.5) * S / Wf for k in range(-1, Wf + 1) if cx - delta < (k + 0.5) * S / Wf < cx + delta}
    ys = {cy - delta, cy + delta} | {(k + 0.5) * S / Hf for k in range(-1, Hf + 1) if cy - delta < (k + 0.5) * S / Hf < cy + delta}
    pts = torch.tensor([[2 * x / S - 1, 2 * y / S - 1] for x in sorted(xs) for y in sorted(ys)], dtype=torch.float32)
    vals = F.grid_sample(feat1[None].float(), pts[None, :, None, :], align_corners=False)[0, :, :, 0].double().numpy()
    return np.floor(vals.min(1) * GEO_SCALE).astype(np.int64) - 1, np.ceil(vals.max(1) * GEO_SCALE).astype(np.int64) + 1

def headof_ibp(ltn, feat, hb, pb, delta):
    """Float IBP of the relation logit over box jitter ≤ δ (training-time surrogate of the Lean check).
    hb (B,K,4), pb (B,M,4) -> (lo, hi) logits (B,K,M). Embedding box from window-corner samples."""
    S = CFG["img"]
    def emb_box(boxes):
        cx, cy = (boxes[..., 0] + boxes[..., 2]) / 2, (boxes[..., 1] + boxes[..., 3]) / 2
        samples = []
        for ox, oy in ((-delta, -delta), (-delta, delta), (delta, -delta), (delta, delta), (0.0, 0.0)):
            g = torch.stack([2 * (cx + ox) / S - 1, 2 * (cy + oy) / S - 1], -1)
            samples.append(F.grid_sample(feat, g[:, :, None, :], align_corners=False)[..., 0].permute(0, 2, 1))
        st = torch.stack(samples, 0); return st.min(0).values, st.max(0).values
    (ehl, ehh), (epl, eph) = emb_box(hb), emb_box(pb)
    K, M = hb.shape[1], pb.shape[1]
    sh = (hb.shape[0], K, M)
    c = torch.cat([hb[:, :, None].expand(*sh, 4), pb[:, None].expand(*sh, 4)], -1)
    Gt = G_T.to(c.device); gmu = c @ Gt.T; grad = (delta * Gt.abs().sum(1)).expand_as(gmu)
    lo = torch.cat([gmu - grad, ehl[:, :, None].expand(*sh, -1), epl[:, None].expand(*sh, -1)], -1)
    hi = torch.cat([gmu + grad, ehh[:, :, None].expand(*sh, -1), eph[:, None].expand(*sh, -1)], -1)
    for li, layer in enumerate(ltn.headof):
        if isinstance(layer, nn.Linear):
            mu, rad = (hi + lo) / 2, (hi - lo) / 2
            mu, rad = layer(mu), rad @ layer.weight.abs().T
            lo, hi = mu - rad, mu + rad
        else: lo, hi = F.relu(lo), F.relu(hi)
    return lo.squeeze(-1), hi.squeeze(-1)

def rel_input(feat1, hb, pb):
    c = np.array(list(hb) + list(pb), dtype=np.int64)
    return np.concatenate([G_INT @ c, _emb_point(feat1, hb), _emb_point(feat1, pb)])

def cert_learned(Q, feat1, hb, pb, dmax=8):
    holds = qnet_eval(Q, rel_input(feat1, hb, pb)) >= 0
    c = np.array(list(hb) + list(pb), dtype=np.int64); best, rec = -1, None
    for d in range(dmax + 1):
        glo, ghi = _aff(G_INT, np.zeros(8, np.int64), c - d, c + d)
        (ehl, ehh), (epl, eph) = _emb_interval(feat1, hb, d), _emb_interval(feat1, pb, d)
        lo, hi = np.concatenate([glo, ehl, epl]), np.concatenate([ghi, ehh, eph])
        ol, oh = qnet_ibp(Q, lo, hi)
        if (holds and ol >= 0) or (not holds and oh < 0):
            best, rec = d, (int(holds), d, c.tolist(), np.concatenate([ehl, epl]).tolist(), np.concatenate([ehh, eph]).tolist())
        else: break
    return holds, best, rec

# ----------------------------------------------------------------------------
# 4. SAM (Foret et al. 2021) — ascent to w+e, descend with base AdamW
# ----------------------------------------------------------------------------
# ---- training-time augmentation (photometric families; test-time stress transforms in section 15 are separate) ----
def _gblur(x, sigma, k=5):
    ax = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2; w = torch.exp(-(ax ** 2) / (2 * sigma ** 2)); w = w / w.sum()
    ker = (w[:, None] * w[None, :]).expand(x.shape[1], 1, k, k).contiguous()
    return F.conv2d(F.pad(x, (k // 2,) * 4, mode="replicate"), ker, groups=x.shape[1])
def photo_aug(x, colour=False, blur_max=1.5):
    """Per-sample gain (low light), offset, haze, colour cast (luminance kept) + gray (IR), blur, sensor noise."""
    B, dev = x.shape[0], x.device; U = lambda lo, hi, c=1: torch.empty(B, c, 1, 1, device=dev).uniform_(lo, hi)
    r = lambda p: (torch.rand(B, 1, 1, 1, device=dev) < p).float()
    g = r(0.8); x = x * (g * U(0.3, 1.3) + (1 - g)) + U(-0.05, 0.05)
    h = r(0.25); x = h * (x * U(0.45, 0.9) + U(0.1, 0.45)) + (1 - h) * x
    if colour and x.shape[1] == 3:
        lum = lambda t: 0.299 * t[:, 0:1] + 0.587 * t[:, 1:2] + 0.114 * t[:, 2:3]
        t = x * U(0.5, 1.2, 3); t = t * (lum(x) / lum(t).clamp(min=1e-3)); c = r(0.4); x = c * t + (1 - c) * x
        gr = r(0.15); x = gr * lum(x).expand_as(x) + (1 - gr) * x
    bl = torch.rand(B, device=dev) < 0.25
    if bl.any(): x = x.clone(); x[bl] = _gblur(x[bl], float(np.random.uniform(0.5, blur_max)))
    return (x + U(0, 0.03) * torch.randn_like(x)).clamp(0, 1)

class SAM:
    def __init__(self, params, rho=0.05, **kw):
        self.params = [p for p in params if p.requires_grad]; self.rho = rho
        self.base = torch.optim.AdamW(self.params, **kw); self.e = {}
    def zero_grad(self): self.base.zero_grad(set_to_none=True)
    @torch.no_grad()
    def first_step(self):
        gn = torch.norm(torch.stack([p.grad.norm(2) for p in self.params if p.grad is not None]), 2)
        sc = self.rho / (gn + 1e-12)
        for p in self.params:
            if p.grad is None: continue
            e = p.grad * sc; p.add_(e); self.e[p] = e
        self.zero_grad()
    @torch.no_grad()
    def second_step(self):
        for p, e in self.e.items(): p.sub_(e)
        self.e = {}; self.base.step(); self.zero_grad()

def train(train_set, mode, tag, aug=None):
    aug = CFG["photo_aug"] if aug is None else aug
    """mode: 'none' | 'luk' (hand Lukasiewicz penalty) | 'ltn' (full Logic Tensor Network)"""
    torch.manual_seed(SEED); np.random.seed(SEED)     # same batch order for every variant
    m = MiniYOLOX().to(DEV); ltn = LTN().to(DEV)
    use_ltn = mode.startswith("ltn")
    params = list(m.parameters()) + (list(ltn.parameters()) if use_ltn else [])
    opt = SAM(params, rho=CFG["sam_rho"], lr=CFG["lr"], weight_decay=CFG["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt.base, max_lr=CFG["lr"], pct_start=0.15,
                total_steps=CFG["epochs"] * math.ceil(len(train_set) / CFG["batch"]))
    batches = [to_batch(train_set[i:i + CFG["batch"]]) for i in range(0, len(train_set), CFG["batch"])]
    for ep in range(CFG["epochs"]):
        m.train(); ltn.train(); t0 = time.time(); agg = np.zeros(2)
        warm = ep >= CFG["logic_warmup"]
        lam = CFG["logic_lambda"] if (mode == "luk" and warm) else (CFG["ltn_lambda"] if use_ltn else 0.0)
        pE = CFG["ltn_p_exists"][0] + (CFG["ltn_p_exists"][1] - CFG["ltn_p_exists"][0]) * ep / max(1, CFG["epochs"] - 1)
        for bi in np.random.permutation(len(batches)):
            imgs, pos, ct, bt, gt, al = batches[bi]
            imgs = imgs.to(DEV)
            if np.random.rand() < 0.5:   # horizontal flip augmentation (labels flipped too)
                imgs = imgs.flip(-1); S = CFG["img"]
                # re-assign on flipped boxes is exact for symmetric grids
                bt = bt.clone(); x1 = S - bt[..., 2]; x2 = S - bt[..., 0]; bt[..., 0], bt[..., 2] = x1, x2
                gt = gt.clone(); v = gt[..., 4] >= 0; gx1 = S - gt[..., 2]; gx2 = S - gt[..., 0]
                gt[..., 0] = torch.where(v, gx1, gt[..., 0]); gt[..., 2] = torch.where(v, gx2, gt[..., 2])
                if mode == "ltn_alert":   # zone is not mirror-symmetric: recompute alert labels
                    al = alert_labels_of([(None, g[g[:, 4] >= 0].numpy().astype(np.int64)) for g in gt])
                n = [(CFG["img"] // s) for s in CFG["strides"]]
                def fl(t):
                    parts, o = [], 0
                    for k in n:
                        seg = t[:, o:o + k * k].reshape(t.shape[0], k, k, *t.shape[2:]).flip(2)
                        parts.append(seg.reshape(t.shape[0], k * k, *t.shape[2:])); o += k * k
                    return torch.cat(parts, 1)
                pos, ct, bt = fl(pos), fl(ct), fl(bt)
            if aug: imgs = photo_aug(imgs)                 # photometric only: boxes / assignment unchanged
            for step in (0, 1):          # SAM: two forward/backward passes
                raw, feat = m(imgs, True)
                ld, pb = det_loss(raw, pos, ct, bt)
                if use_ltn:   # KB axioms compiled from KB_CE; before warm-up only HeadOf labelled facts
                    dI = CFG["ibp_delta"] * min(1.0, max(0.0, (ep - CFG["logic_warmup"] + 1) / max(1, CFG["epochs"] // 2)))
                    ll = 1 - sat_agg(kb_axioms(ltn, raw, feat, pb, gt, pE, full=warm,
                                               alert_labels=al if mode == "ltn_alert" else None, ibp_delta=dI))
                elif lam > 0: ll = logic_loss(raw, pb)
                else: ll = torch.zeros((), device=DEV)
                (ld + lam * ll).backward()
                if step == 0: opt.first_step(); agg += [ld.item(), ll.item()]
                else: opt.second_step()
            sched.step()
        print(f"[{tag}] ep {ep+1:02d}/{CFG['epochs']}  det={agg[0]/len(batches):.3f}  "
              f"logic={agg[1]/len(batches):.4f}  lam={lam}  {time.time()-t0:.1f}s")
    m.eval(); ltn.eval(); m.ltn = ltn if use_ltn else None
    m.qrel = quantize_headof(ltn) if use_ltn else None      # deployed integer relation head
    return m

# ----------------------------------------------------------------------------
# 5. Inference, temperature scaling, NMS
# ----------------------------------------------------------------------------
def nms(b, s, thr=0.5):
    order = np.argsort(-s); keep = []
    while order.size:
        i = order[0]; keep.append(i)
        if order.size == 1: break
        r = order[1:]
        xx1 = np.maximum(b[i, 0], b[r, 0]); yy1 = np.maximum(b[i, 1], b[r, 1])
        xx2 = np.minimum(b[i, 2], b[r, 2]); yy2 = np.minimum(b[i, 3], b[r, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ar = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])
        order = r[inter / (ar(b[i]) + ar(b[r]) - inter + 1e-9) <= thr]
    return keep

@torch.no_grad()
def raw_outputs(model, imgs, bs=64, feats=False):
    out, fs = [], []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(np.stack(imgs[i:i + bs]))[:, None].to(DEV); o, f = model(x, True)
        out.append(o.cpu()); fs.append(f.cpu())
    return (torch.cat(out), torch.cat(fs)) if feats else torch.cat(out)

def learned_headof(model, feat1):
    """HeadOf grounded by the DEPLOYED integer relation head (z ≥ 0), with per-pair certificates."""
    cache, feat1 = {}, feat1.cpu()
    def f(hb, pb):
        key = (tuple(hb), tuple(pb))
        if key not in cache: cache[key] = qnet_eval(model.qrel, rel_input(feat1, hb, pb)) >= 0
        return cache[key]
    f.cert = lambda hb, pb: cert_learned(model.qrel, feat1, hb, pb)
    return f

def detections(raw1, T=1.0, min_score=0.05):
    """raw1: (N, 5+C) for one image -> list of dict(box(int), cls, score)."""
    b = decode(raw1[None].to(DEV))[0].cpu().numpy()
    sc = (torch.sigmoid(raw1[:, 4:5] / T) * torch.sigmoid(raw1[:, 5:] / T)).numpy()
    dets = []
    for c in range(C):
        idx = np.where(sc[:, c] > min_score)[0]
        if not idx.size: continue
        for k in nms(b[idx], sc[idx, c]):
            j = idx[k]; bb = np.clip(np.round(b[j]), 0, CFG["img"] - 1).astype(int)
            dets.append(dict(box=bb, cls=c, score=float(sc[j, c])))
    return dets

def fit_temperature(model, cal):
    raw = raw_outputs(model, [i for i, _ in cal])
    tg = [assign(b) for _, b in cal]
    pos = torch.from_numpy(np.stack([t[0] for t in tg])); ct = torch.from_numpy(np.stack([t[1] for t in tg]))
    y = F.one_hot(ct, C).float() * pos[..., None].float()
    best = (1e9, 1.0)
    for T in np.linspace(0.5, 3.0, 26):
        s = (torch.sigmoid(raw[..., 4:5] / T) * torch.sigmoid(raw[..., 5:] / T)).clamp(1e-6, 1 - 1e-6)
        nll = F.binary_cross_entropy(s, y).item()
        best = min(best, (nll, float(T)))
    return best[1]

def iou_int(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter, union

def mondrian_sccp(model, cal, T):
    """Class-conditional split conformal: tau_c s.t. P(score(true obj of class c) >= tau_c) >= 1-alpha."""
    raw = raw_outputs(model, [i for i, _ in cal]); a = CFG["alpha"]; taus, ns = {}, {}
    ncs = {c: [] for c in range(C)}
    for r, (_, gt) in zip(raw, cal):
        dets = detections(r, T)
        for x1, y1, x2, y2, c in gt:
            best = 0.0
            for d in dets:
                if d["cls"] != c: continue
                inter, union = iou_int(d["box"], (x1, y1, x2, y2))
                if 2 * inter > union: best = max(best, d["score"])  # IoU > 1/2
            ncs[c].append(1.0 - best)                                  # nonconformity
    for c in range(C):
        n = len(ncs[c]); ns[c] = n
        assert n >= CFG["N_CAL_FORMAL_BOUND"], f"class {c}: n_cal={n} < N_CAL_FORMAL_BOUND"
        k = math.ceil((n + 1) * (1 - a) - 1e-9)          # Lean: sccp_index_valid  =>  k <= n
        q = np.sort(ncs[c])[k - 1]
        taus[c] = max(CFG["tau_floor"], 1.0 - q)
    return taus, ns

# ----------------------------------------------------------------------------
# 6. Symbol grounding — integer-pixel predicates (mirrors the Lean defs)
# ----------------------------------------------------------------------------
def c2(b): return (b[0] + b[2], b[1] + b[3])              # 2*center, stays integral
def above(a, b): return c2(a)[1] < c2(b)[1]               # Lean: above_irrefl/trans
def overlaps(a, b):
    inter, union = iou_int(a, b); return CFG["iou_den"] * inter > CFG["iou_num"] * union
def near(a, b):
    (ax, ay), (bx, by) = c2(a), c2(b); d = 2 * CFG["near_px"]
    return (ax - bx) ** 2 + (ay - by) ** 2 < d * d          # Lean: near_symm
def make_zone(zid, noun, poly):
    """Convex zone polygon (px) -> half-planes a·x + b·y ≤ c at 2× scale (Lean: edgeHP, inZone)."""
    v = [(2 * x, 2 * y) for x, y in poly]
    hps_of = lambda v: [(y2 - y1, x1 - x2, (y2 - y1) * x1 + (x1 - x2) * y1) for (x1, y1), (x2, y2) in zip(v, v[1:] + v[:1])]
    cx, cy = sum(x for x, _ in v) // len(v), sum(y for _, y in v) // len(v); h = hps_of(v)
    if not all(a * cx + b * cy <= c for a, b, c in h): v = v[::-1]; h = hps_of(v)
    assert all(a * cx + b * cy <= c for a, b, c in h), f"zone {zid} is not convex / degenerate"
    return dict(id=zid, zone=noun, poly=poly, verts2=v, hps=h, centre2=(cx, cy),
                box=(min(x for x, _ in poly), min(y for _, y in poly), max(x for x, _ in poly), max(y for _, y in poly)))
def foot2(b): return (b[0] + b[2], 2 * b[3])                   # foot point at 2× scale
def inside_zone(b, z):
    x, y = foot2(b); return all(a * x + bb * y <= c for a, bb, c in z["hps"])   # Lean: inZone
def head_of(h, p):
    hx2, hy2 = c2(h); ph = p[3] - p[1]
    return 2 * p[0] <= hx2 <= 2 * p[2] and 6 * hy2 >= 12 * p[1] - 2 * ph and 6 * hy2 <= 12 * p[1] + 4 * ph

def _isvar(t): return isinstance(t, str) and t[:1].isupper() and t not in ("Restricted",) and len(t) <= 2
# ----------------------------------------------------------------------------
# 7. System 2 — iogp-runtime (dhaneshkk/test1_logpeditor) is THE alert engine
#    iogp-editor exports config.json (schema iogp-alert-rules/v1). The same file drives
#      (a) inference : iogp-runtime via its C ABI (iogp_step_json), durations/grace/cooldown/proofs
#      (b) training  : LTN alert axioms = per-frame fuzzy relaxation of each rule's antecedent
#    and two checks tie them together:
#      runtime (static clip)  ==  crisp per-frame mirror of reference.rs::holds   (on GT and on predictions)
#      LTN body (max-∃, crisp groundings)  ==  crisp mirror                         (on GT)
# ----------------------------------------------------------------------------
import ctypes, copy
IOGP_REPO = "https://github.com/dhaneshkk/test1_logpeditor"
IOGP_DIR = os.environ.get("IOGP_DIR", os.path.join(OUT, "test1_logpeditor"))
IOGP_CONFIG = os.environ.get("IOGP_CONFIG")        # path to an exported /export/config.json, else DEMO_CONFIG
DETECTOR_OF_CLS = {P_: "person", H_: "hardhat", F_: "forklift"}   # model class -> catalog detector name
CLS_OF_DETECTOR = {v: k for k, v in DETECTOR_OF_CLS.items()}
PX_PER_METRE = 10.0                                # synthetic 128-px frame ≈ 12.8 m across
_zx1, _zy1, _zx2, _zy2 = CFG["zone"]
SITE_ZONES = [make_zone("Deck-East", "restricted-area", [(_zx1, _zy1), (_zx2, _zy1), (_zx2, _zy2), (_zx1, _zy2)])]

def _rb(head, *lines): return [head] + list(lines)
# Two rules in the editor's own vocabulary (catalog nouns: worker/person, helmet/hardhat, forklift),
# written in the exported schema by adapting fixture rules LSR9 and NEAR field-for-field.
# The catalog has no PPE alert noun, so the helmet rule raises work-authorisation-alert (LSR 8).
DEMO_CONFIG = {
  "schema": "iogp-alert-rules/v1", "agent": "VisionGuard",
  "timing": {"grace_seconds": 0.7, "cooldown_seconds": 3.0},
  "rules": [
    {"id": "HELMET_RA", "lsr": {"id": 8, "name": "Work Authorisation"},
     "text": "If a worker is in a restricted-area and does not wear a helmet for at least 3 seconds "
             "then VisionGuard raises a high work-authorisation-alert for the worker.",
     "alert": {"severity": "high", "subject": "W", "type": "work-authorisation-alert"},
     "entities": [
       {"var": "W", "kind": "class", "noun": "worker", "detector": "person", "human": True, "scope": "outer", "min_count": None},
       {"var": "Z", "kind": "zone", "noun": "restricted-area", "scope": "outer", "min_count": None},
       {"var": "H", "kind": "class", "noun": "helmet", "detector": "hardhat", "human": False, "scope": "negated", "min_count": None}],
     "conditions": [
       {"type": "spatial", "relation": "in", "detector": "inside_polygon", "subject": "W", "object": "Z", "negated": False, "min_seconds": None},
       {"type": "association", "relation": "wear", "detector": "ppe_association", "subject": "W", "object": "H", "negated": True, "min_seconds": 3.0}],
     "readback": _rb("VisionGuard raises a high Work Authorisation alert (IOGP Life-Saving Rule 8) about the worker when:",
                     "the worker is in the restricted-area", "the worker is not seen wearing a helmet for at least 3 seconds"),
     "fol": "fof(helmet_ra, axiom, ! [T, W, Z] : ( ( person(W) & restricted_area(Z) & in(W, Z, T) & ! [S] : (within(S, T, 3) => ~ (? [H] : (hardhat(H) & wear(W, H, S)))) ) => alert(work_authorisation, high, W, T) ))."},
    {"id": "NEAR_FORKLIFT", "lsr": {"id": 6, "name": "Line of Fire"},
     "text": "If a worker is near a forklift for at least 2 seconds then VisionGuard raises a high line-of-fire-alert for the worker.",
     "alert": {"severity": "high", "subject": "W", "type": "line-of-fire-alert"},
     "entities": [
       {"var": "W", "kind": "class", "noun": "worker", "detector": "person", "human": True, "scope": "outer", "min_count": None},
       {"var": "V", "kind": "class", "noun": "forklift", "detector": "forklift", "human": False, "scope": "inner", "min_count": None}],
     "conditions": [
       {"type": "spatial", "relation": "near", "detector": "within_distance", "metres": 4.0, "subject": "W", "object": "V", "negated": False, "min_seconds": 2.0}],
     "readback": _rb("VisionGuard raises a high Line of Fire alert (IOGP Life-Saving Rule 6) about the worker when:",
                     "the worker is near a forklift (within 4 m) for at least 2 seconds"),
     "fol": "fof(lsr6_near_forklift, axiom, ! [T, W] : ( ( person(W) & ! [S] : (within(S, T, 2) => ? [V] : (forklift(V) & near(W, V, S))) ) => alert(line_of_fire, high, W, T) ))."},
  ]}
IOGP_CFG = json.load(open(IOGP_CONFIG)) if IOGP_CONFIG else DEMO_CONFIG
assert IOGP_CFG.get("schema") == "iogp-alert-rules/v1", "not an iogp-editor config.json"
IOGP_RULES = IOGP_CFG["rules"]
GRACE = IOGP_CFG.get("timing", {}).get("grace_seconds", 0.7)

# ---- which rules can this detector ground? (unsupported ones still run in the runtime, fed nothing) ----
REL_DETECTORS = {"inside_polygon": "in", "ppe_association": "wear", "within_distance": "near"}
def rule_support(r):
    miss = [e["detector"] for e in r["entities"] if e["kind"] == "class" and e["detector"] not in CLS_OF_DETECTOR]
    miss += [c["detector"] for c in r["conditions"] if c["type"] != "signal" and c["detector"] not in REL_DETECTORS]
    miss += [f"signal:{e['noun']}" for e in r["entities"] if e["kind"] == "signal"]
    return sorted(set(miss))
SUPPORTED = [r for r in IOGP_RULES if not rule_support(r)]
ALERTS = [r["id"] for r in SUPPORTED]
NEAR_M = max([c.get("metres") or 3.0 for r in IOGP_RULES for c in r["conditions"] if c.get("detector") == "within_distance"] or [3.0])
print(f"=== iogp config: {len(IOGP_RULES)} rules, {len(SUPPORTED)} groundable by this detector ===")
for r in IOGP_RULES: print(f"  [{r['id']:14s}] {r['text']}" + (f"   (ungrounded: {rule_support(r)})" if rule_support(r) else ""))

# ---- detector -> runtime frame (objects + relation facts) -------------------------
def near_px(a, b, metres):
    (ax, ay), (bx, by) = c2(a), c2(b); d = 2 * metres * PX_PER_METRE
    return (ax - bx) ** 2 + (ay - by) ** 2 <= d * d
def iogp_frame(objs, hof=None, t=0.0, camera="CAM-SYN"):
    """objs: list (id, cls, box). Facts come from the detector modules the rules ask for."""
    hof = hof or head_of
    frame = dict(t=t, camera=camera, facts=[],
                 objects=[dict(id=i, **{"class": DETECTOR_OF_CLS[c]}) for i, c, _ in objs] +
                         [dict(id=z["id"], zone=z["zone"]) for z in SITE_ZONES])
    for i, c, b in objs:
        for z in SITE_ZONES:
            if inside_zone(b, z): frame["facts"].append(["in", i, z["id"]])                   # inside_polygon
        for j, c2_, b2 in objs:
            if i == j: continue
            if c == P_ and c2_ == H_ and hof(b2, b): frame["facts"].append(["wear", i, j])  # ppe_association
            if c == P_ and near_px(b, b2, NEAR_M): frame["facts"].append(["near", i, j])     # within_distance
    frame["_certs"] = frame_certificates(objs, hof)   # not sent to the runtime
    return frame

# ---- crisp per-frame mirror of reference.rs::holds (no durations / smoothing / alert machine) ----
def _type_key(e):
    return {"class": f"class:{e.get('detector')}", "zone": f"zone:{e['noun']}", "signal": f"signal:{e['noun']}"}.get(e["kind"], "none")
def iogp_eval_frame(frame, rules=None):
    rules = rules or IOGP_RULES
    by_type, cam = {}, {}
    for o in frame["objects"]:
        for k in ("class", "zone", "signal"):
            if o.get(k): by_type.setdefault(f"{k}:{o[k]}", []).append(o["id"])
        if o.get("camera") or frame.get("camera"): cam[o["id"]] = o.get("camera") or frame.get("camera")
    facts = {tuple(f) for f in frame["facts"]}
    def cands(e):
        v = list(by_type.get(_type_key(e), []))
        if e.get("instance"): v = [x for x in v if x == e["instance"]]
        if e.get("camera"): v = [x for x in v if cam.get(x) == e["camera"]]
        return v
    out = set()
    for r in rules:
        ent = {e["var"]: e for e in r["entities"]}; outer = [e for e in r["entities"] if e["scope"] == "outer"]
        binds = [{}]
        for e in outer: binds = [dict(b, **{e["var"]: x}) for b in binds for x in cands(e)]
        for b in binds:
            ok = True
            for c in r["conditions"]:
                s, o, rel = ent[c["subject"]], ent[c["object"]], c["relation"]
                if s.get("min_count"): v = sum((rel, x, b[c["object"]]) in facts for x in cands(s)) >= s["min_count"]
                elif o["scope"] != "outer": v = any((rel, b[c["subject"]], x) in facts for x in cands(o))
                else: v = (rel, b[c["subject"]], b[c["object"]]) in facts
                ok &= (v != c["negated"])
            if ok:
                sv = r["alert"].get("subject")
                subj = b[sv] if sv else next((b[e["var"]] for e in outer if e["kind"] == "zone"), "scene")
                out.add((r["id"], subj))
    return out

# ---- the real engine: libiogp_runtime.so through its C ABI ------------------------
def _find_or_build_runtime():
    so = os.environ.get("IOGP_RUNTIME_SO") or os.path.join(IOGP_DIR, "iogp-editor/iogp-runtime/target/release/libiogp_runtime.so")
    if os.path.exists(so): return so
    if not os.path.isdir(IOGP_DIR):
        subprocess.run(["git", "clone", "--depth", "1", IOGP_REPO, IOGP_DIR], check=False)
    cargo = shutil.which("cargo") or os.path.expanduser("~/.cargo/bin/cargo")
    if not os.path.exists(cargo) and os.path.isdir("/content"):
        subprocess.run("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal", shell=True)
    if os.path.exists(cargo) and os.path.isdir(os.path.dirname(os.path.dirname(os.path.dirname(so)))):
        subprocess.run([cargo, "build", "--release"], cwd=os.path.dirname(os.path.dirname(os.path.dirname(so))), check=False)
    return so if os.path.exists(so) else None

class IogpRuntime:
    lib = None
    @classmethod
    def load(cls):
        so = _find_or_build_runtime()
        if so:
            L = ctypes.CDLL(so)
            L.iogp_engine_new.restype = ctypes.c_void_p; L.iogp_engine_new.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            L.iogp_engine_free.argtypes = [ctypes.c_void_p]
            L.iogp_step_json.restype = ctypes.c_char_p; L.iogp_step_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            L.iogp_last_error.restype = ctypes.c_char_p; L.iogp_last_error.argtypes = [ctypes.c_void_p]
            cls.lib = L
        return so
    def __init__(self, cfg=None):
        err = ctypes.c_void_p()
        self.e = self.lib.iogp_engine_new(json.dumps(cfg or IOGP_CFG).encode(), ctypes.byref(err))
        if not self.e: raise RuntimeError(ctypes.string_at(err.value).decode() if err.value else "iogp_engine_new failed")
    def step(self, frame):
        r = self.lib.iogp_step_json(self.e, json.dumps(frame).encode())
        if r is None: raise RuntimeError(self.lib.iogp_last_error(self.e).decode())
        return json.loads(r.decode())
    def __del__(self):
        if getattr(self, "e", None) and self.lib: self.lib.iogp_engine_free(self.e)

RUNTIME_SO = IogpRuntime.load()
print("iogp-runtime:", RUNTIME_SO or "NOT AVAILABLE -> using the crisp per-frame mirror")
CLIP_S = max([c.get("min_seconds") or 0 for r in IOGP_RULES for c in r["conditions"]] + [0]) + GRACE + 1.0
def run_static_clip(frame, fps=5):
    """Hold one frame still for CLIP_S seconds and return the alerts iogp-runtime raises (with proofs)."""
    if IogpRuntime.lib is None:
        return {k: dict(rule=k[0], subject=k[1], proof=["(mirror) per-frame antecedent holds"]) for k in iogp_eval_frame(frame)}
    eng, raised = IogpRuntime(), {}
    frame = {k: v for k, v in frame.items() if not k.startswith("_")}
    for i in range(int(CLIP_S * fps) + 1):
        for ev in eng.step(dict(frame, t=round(i / fps, 6))):
            if ev["kind"] == "raised": raised.setdefault((ev["rule"], ev["subject"]), ev)
    return raised

# ---- LTN: per-frame fuzzy relaxation of each groundable rule ----------------------
def _rel_truth(G, rel, s_ent, o_ent):
    """(B, |dom s|, |dom o|) truth of rel(s, o)."""
    if rel == "in":   # class x zone
        zs = [z for z in SITE_ZONES if z["zone"] == o_ent["noun"] and (not o_ent.get("instance") or z["id"] == o_ent["instance"])]
        return torch.stack([G["zone_of"](z) for z in zs], -1) if zs else None
    if rel == "wear": return G["HeadOf"].transpose(1, 2)        # wear(p,h) = HeadOf(h,p)
    if rel == "near": return G["Near"]
    return None

def rule_body(G, r, p_exists, exists=None):
    """Fuzzy truth (B,) that the antecedent of rule r holds for SOME outer binding in this frame."""
    ex = exists or (lambda t, d: Exists(t, d, p_exists))
    ent = {e["var"]: e for e in r["entities"]}; outer = [e for e in r["entities"] if e["scope"] == "outer"]
    k = G["cand"].shape[1]; B = G["cand"].shape[0]
    size = lambda e: k if e["kind"] == "class" else len([z for z in SITE_ZONES if z["zone"] == e["noun"]
                                                          and (not e.get("instance") or z["id"] == e["instance"])])
    ax = {e["var"]: i + 1 for i, e in enumerate(outer)}; nax = len(outer)
    unary = lambda e: G["cand"][..., CLS_OF_DETECTOR[e["detector"]]]
    t = torch.ones([B] + [size(e) for e in outer], device=G["cand"].device)
    for e in outer:
        if e["kind"] == "class": t = t * _place(unary(e), [ax[e["var"]]], nax)
    for c in r["conditions"]:
        s, o = ent[c["subject"]], ent[c["object"]]; R = _rel_truth(G, c["relation"], s, o)
        if s.get("min_count"):                               # soft "at least N"
            cnt = (unary(s)[..., None] * R).sum(1)           # (B, |dom o|)
            v = _place(torch.sigmoid(4 * (cnt - s["min_count"] + 0.5)), [ax[c["object"]]], nax)
        elif o["scope"] != "outer":                          # ∃ x. Class_o(x) ∧ rel(s, x)
            v = _place(ex(unary(o)[:, None, :] * R, 2), [ax[c["subject"]]], nax)
        else:
            v = _place(R, [ax[c["subject"]], ax[c["object"]]], nax)
        t = t * (Not(v) if c["negated"] else v)
    for d in range(nax, 0, -1): t = ex(t, d)
    return t

def alert_axioms(G, labels, p_exists):
    pf = CFG["ltn_p_forall"]; sat = {}
    for j, r in enumerate(SUPPORTED):
        b = rule_body(G, r, p_exists); y = labels[:, j].to(b.device)
        sat[f"{r['id']}_alert"] = Forall(And(Implies(y, b), Implies(b, y)), p=pf)
    return sat

def crisp_context(gt):
    """Ground truth boxes as an LTN domain with crisp (0/1) groundings — for the agreement check."""
    k = max(1, len(gt)); cand = torch.zeros(1, k, C); cb = torch.zeros(1, k, 4)
    for i, (x1, y1, x2, y2, c) in enumerate(gt): cand[0, i, int(c)] = 1; cb[0, i] = torch.tensor([x1, y1, x2, y2], dtype=torch.float32)
    bx = [tuple(int(v) for v in g[:4]) for g in gt]
    HO = torch.tensor([[float(i != j and head_of(bx[i], bx[j])) for j in range(len(gt))] for i in range(len(gt))]).reshape(1, k, k) if len(gt) else torch.zeros(1, 1, 1)
    NE = torch.tensor([[float(i != j and near_px(bx[i], bx[j], NEAR_M)) for j in range(len(gt))] for i in range(len(gt))]).reshape(1, k, k) if len(gt) else torch.zeros(1, 1, 1)
    zone_of = lambda z: torch.tensor([[float(inside_zone(b, z)) for b in bx] or [0.0]])
    return dict(cand=cand, HeadOf=HO, Near=NE, zone_of=zone_of)

# ----------------------------------------------------------------------------
# 7c. CERTIFIED ADAPTER — every emitted fact carries a jitter certificate
#     Lean (Adapter namespace) proves: a fact certified with radius δ is unchanged by
#     ANY perturbation of every box coordinate by ≤ δ px (and, for `near`, by calibration
#     error ≤ ε). Certificates from held-out predictions are re-checked by Lean's kernel.
#     A frame's rule decision is certified iff it is constant over all settings of the
#     frame's uncertain facts (δ < jitter_px)  ⇒  invariant under any such perturbation.
# ----------------------------------------------------------------------------
JITTER_PX = CFG["jitter_px"]; CALIB_EPS_M = CFG["calib_eps_m"]
def _slack_cert(s, m):
    """(holds, δ): holds iff all slacks ≥ 0; δ = largest radius for which the outcome is certified."""
    if min(s) >= 0: return True, min(si // mi for si, mi in zip(s, m))
    return False, max((-si - 1) // mi for si, mi in zip(s, m) if si < 0)
def cert_in(b, z):
    x, y = foot2(b)
    h, d2 = _slack_cert([c - a * x - bb * y for a, bb, c in z["hps"]], [abs(a) + abs(bb) for a, bb, _ in z["hps"]])
    return h, d2, (x, y)                                   # d2 in 2× units: box jitter δpx ⇒ foot moves ≤ 2δpx
def cert_wear(hb, pb):
    a, b, c, d = hb; e, f, g, hh = pb
    return _slack_cert([a + c - 2 * e, 2 * g - (a + c), 6 * (b + d) - (12 * f - 2 * (hh - f)),
                        12 * f + 4 * (hh - f) - 6 * (b + d)], [4, 4, 28, 24])
def cert_near(ab, bb, metres):
    (ax, ay), (bx, by) = c2(ab), c2(bb); dx, dy = abs(ax - bx), abs(ay - by)
    holds = near_px(ab, bb, metres)
    D = math.floor(2 * (metres - CALIB_EPS_M) * PX_PER_METRE) if holds else math.ceil(2 * (metres + CALIB_EPS_M) * PX_PER_METRE)
    ok = (lambda t: (dx + 4 * t) ** 2 + (dy + 4 * t) ** 2 <= D * D) if holds else \
         (lambda t: D * D < max(dx - 4 * t, 0) ** 2 + max(dy - 4 * t, 0) ** 2)
    t = -1
    while t < 64 and ok(t + 1): t += 1
    return holds, t, (ax - bx, ay - by, D)                 # t = -1: inside the calibration band

def frame_certificates(objs, hof=None):
    """One certificate per candidate fact (present OR absent) the adapter decided on."""
    out = []
    for i, c, b in objs:
        for z in SITE_ZONES:
            h, d2, (x, y) = cert_in(b, z)
            out.append(dict(rel="in", s=i, o=z["id"], holds=h, delta=d2 // 2, lean=("in", z["id"], int(h), d2, x, y)))
        for j, c2_, b2 in objs:
            if i == j: continue
            if c == P_ and c2_ == H_:
                h, d = cert_wear(b2, b)
                if hof is None or hof is head_of:
                    out.append(dict(rel="wear", s=i, o=j, holds=h, delta=d, lean=("wear", int(h), d, *b2, *b)))
                elif hasattr(hof, "cert"):          # learned relation: IBP certificate on the integer net
                    hl, dl, rec = hof.cert(b2, b)
                    out.append(dict(rel="wear", s=i, o=j, holds=hl, delta=dl, lean=("relwear",) + rec if rec else None))
                else:
                    out.append(dict(rel="wear", s=i, o=j, holds=bool(hof(b2, b)), delta=-1, lean=None))
            if c == P_:
                h, d, (dx, dy, D) = cert_near(b, b2, NEAR_M)
                out.append(dict(rel="near", s=i, o=j, holds=h, delta=d, lean=("near", int(h), max(d, 0), dx, dy, D) if d >= 0 else None))
    return out

def certified_decision(frame, certs, delta=JITTER_PX, cap=10):
    """Per rule: is the decision identical for every setting of the uncertain facts?"""
    unc = [c for c in certs if c["delta"] < delta]
    base = {tuple(f) for f in frame["facts"]}
    if len(unc) > cap: return {r: False for r in ALERTS}, len(unc)
    seen = {r: set() for r in ALERTS}
    for mask in range(2 ** len(unc)):
        facts = set(base)
        for k, c in enumerate(unc):
            f = (c["rel"], c["s"], c["o"])
            (facts.add if (mask >> k) & 1 else facts.discard)(f)
        got = {rid for rid, _ in iogp_eval_frame(dict(frame, facts=[list(f) for f in facts]))}
        for r in ALERTS: seen[r].add(r in got)
    return {r: len(v) == 1 for r, v in seen.items()}, len(unc)

ADAPTER_LEAN = r"""/-!
# VG360 detection→facts adapter : specification and guarantees
Kernel only (core Lean 4, `omega`, no Mathlib). Coordinates are integers at 2× scale
(centres and foot points stay integral), exactly as the Python adapter computes them.
-/
namespace Adapter

/-! ## Absolute value and the one nonlinear helper everything else uses -/
def iabs (a : Int) : Int := if 0 ≤ a then a else -a
theorem iabs_nonneg (a : Int) : 0 ≤ iabs a := by unfold iabs; split <;> omega
theorem le_iabs (a : Int) : a ≤ iabs a ∧ -a ≤ iabs a := by unfold iabs; split <;> omega

/-- If `|d| ≤ δ` then `a·d ≤ |a|·δ`. -/
theorem mul_le_abs_mul (a d δ : Int) (h1 : -δ ≤ d) (h2 : d ≤ δ) : a * d ≤ iabs a * δ := by
  unfold iabs
  split
  · exact Int.mul_le_mul_of_nonneg_left h2 (by omega)
  · have : a * d ≤ a * (-δ) := Int.mul_le_mul_of_nonpos_left (by omega) h1
    have e : a * (-δ) = (-a) * δ := by rw [Int.mul_neg, Int.neg_mul]
    omega

/-! ## Zones as convex polygons = conjunction of half-planes  a·x + b·y ≤ c -/
structure HP where
  a : Int
  b : Int
  c : Int

def HP.holds (h : HP) (x y : Int) : Prop := h.a * x + h.b * y ≤ h.c
/-- Slack of the point, scaled by the half-plane's L1 norm: the certified jitter radius. -/
def HP.robust (h : HP) (δ x y : Int) : Prop := h.a * x + h.b * y + (iabs h.a + iabs h.b) * δ ≤ h.c
def HP.robustOut (h : HP) (δ x y : Int) : Prop := h.c < h.a * x + h.b * y - (iabs h.a + iabs h.b) * δ

def inZone : List HP → Int → Int → Prop
  | [], _, _ => True
  | h :: t, x, y => h.holds x y ∧ inZone t x y
def robustIn : List HP → Int → Int → Int → Prop
  | [], _, _, _ => True
  | h :: t, δ, x, y => h.robust δ x y ∧ robustIn t δ x y

/-- **Jitter stability (inside).** A foot point certified inside with margin δ stays
    inside for every displacement of at most δ per axis. -/
theorem hp_jitter_in (h : HP) (δ x y dx dy : Int)
    (hx1 : -δ ≤ dx) (hx2 : dx ≤ δ) (hy1 : -δ ≤ dy) (hy2 : dy ≤ δ) (hr : h.robust δ x y) :
    h.holds (x + dx) (y + dy) := by
  unfold HP.robust at hr; unfold HP.holds
  have ha := mul_le_abs_mul h.a dx δ hx1 hx2
  have hb := mul_le_abs_mul h.b dy δ hy1 hy2
  rw [Int.mul_add, Int.mul_add]
  rw [Int.add_mul] at hr
  omega

theorem zone_jitter_in (z : List HP) (δ x y dx dy : Int)
    (hx1 : -δ ≤ dx) (hx2 : dx ≤ δ) (hy1 : -δ ≤ dy) (hy2 : dy ≤ δ) (hr : robustIn z δ x y) :
    inZone z (x + dx) (y + dy) := by
  induction z with
  | nil => trivial
  | cons h t ih =>
    unfold robustIn at hr; unfold inZone
    exact ⟨hp_jitter_in h δ x y dx dy hx1 hx2 hy1 hy2 hr.1, ih hr.2⟩

/-- **Jitter stability (outside).** Certified outside one edge with margin δ ⇒ outside
    the zone for every displacement of at most δ per axis. -/
theorem hp_jitter_out (h : HP) (δ x y dx dy : Int)
    (hx1 : -δ ≤ dx) (hx2 : dx ≤ δ) (hy1 : -δ ≤ dy) (hy2 : dy ≤ δ) (hr : h.robustOut δ x y) :
    ¬ h.holds (x + dx) (y + dy) := by
  unfold HP.robustOut at hr; unfold HP.holds
  have ha := mul_le_abs_mul (-h.a) dx δ hx1 hx2
  have hb := mul_le_abs_mul (-h.b) dy δ hy1 hy2
  have ea : iabs (-h.a) = iabs h.a := by unfold iabs; split <;> split <;> omega
  have eb : iabs (-h.b) = iabs h.b := by unfold iabs; split <;> split <;> omega
  rw [ea, Int.neg_mul] at ha; rw [eb, Int.neg_mul] at hb
  rw [Int.mul_add, Int.mul_add]
  rw [Int.add_mul] at hr
  omega

theorem zone_jitter_out (z : List HP) (h : HP) (hm : h ∈ z) (δ x y dx dy : Int)
    (hx1 : -δ ≤ dx) (hx2 : dx ≤ δ) (hy1 : -δ ≤ dy) (hy2 : dy ≤ δ) (hr : h.robustOut δ x y) :
    ¬ inZone z (x + dx) (y + dy) := by
  induction z with
  | nil => cases hm
  | cons g t ih =>
    intro hz; unfold inZone at hz
    rcases List.mem_cons.mp hm with e | hm'
    · subst e; exact hp_jitter_out h δ x y dx dy hx1 hx2 hy1 hy2 hr hz.1
    · exact ih hm' hz.2

/-- Certification is sound: a margin certificate implies the plain fact. -/
theorem robust_implies_in (z : List HP) (δ x y : Int) (hδ : 0 ≤ δ) (hr : robustIn z δ x y) :
    inZone z x y := by
  have := zone_jitter_in z δ x y 0 0 (by omega) hδ (by omega) hδ hr
  simpa using this

/-! ## Polygon edges → half-planes (counter-clockwise vertices)
    Point p is on the inner side of edge v₁→v₂ iff  cross(v₂−v₁, p−v₁) ≥ 0. -/
def edgeHP (x1 y1 x2 y2 : Int) : HP :=
  ⟨y2 - y1, x1 - x2, (y2 - y1) * x1 + (x1 - x2) * y1⟩

theorem edgeHP_correct (x1 y1 x2 y2 px py : Int) :
    (edgeHP x1 y1 x2 y2).holds px py ↔ 0 ≤ (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1) := by
  unfold edgeHP HP.holds
  simp only [Int.sub_mul, Int.mul_sub]
  have c1 : (x2 * py) = py * x2 := Int.mul_comm _ _
  have c2 : (x1 * py) = py * x1 := Int.mul_comm _ _
  have c3 : (x2 * y1) = y1 * x2 := Int.mul_comm _ _
  have c4 : (x1 * y1) = y1 * x1 := Int.mul_comm _ _
  have c5 : (y2 * px) = px * y2 := Int.mul_comm _ _
  have c6 : (y1 * px) = px * y1 := Int.mul_comm _ _
  have c7 : (y2 * x1) = x1 * y2 := Int.mul_comm _ _
  have c8 : (y1 * x1) = x1 * y1 := Int.mul_comm _ _
  omega

/-! ## wear = ppe_association : head-region test (linear in the 8 box coordinates) -/
/-- hardhat box (hx1,hy1,hx2,hy2), person box (px1,py1,px2,py2); same inequalities as the
    Python `head_of` and the Datalog/LTN groundings. -/
def headOf (hx1 hy1 hx2 hy2 px1 py1 px2 py2 : Int) : Prop :=
  2 * px1 ≤ hx1 + hx2 ∧ hx1 + hx2 ≤ 2 * px2 ∧
  6 * (hy1 + hy2) ≥ 12 * py1 - 2 * (py2 - py1) ∧ 6 * (hy1 + hy2) ≤ 12 * py1 + 4 * (py2 - py1)

/-- Certified version: each inequality holds with slack ≥ (its L1 coefficient mass)·δ:
    4 for the two x-tests, 28 for the lower y-test (6+6+14+2), 24 for the upper (6+6+8+4). -/
def headOfRobust (δ hx1 hy1 hx2 hy2 px1 py1 px2 py2 : Int) : Prop :=
  2 * px1 + 4 * δ ≤ hx1 + hx2 ∧ hx1 + hx2 + 4 * δ ≤ 2 * px2 ∧
  6 * (hy1 + hy2) ≥ 12 * py1 - 2 * (py2 - py1) + 28 * δ ∧
  6 * (hy1 + hy2) + 24 * δ ≤ 12 * py1 + 4 * (py2 - py1)

/-- **Jitter stability of `wear`.** If every one of the 8 box coordinates moves by ≤ δ,
    a certified `wear` fact still holds. -/
theorem headOf_jitter (δ hx1 hy1 hx2 hy2 px1 py1 px2 py2 : Int)
    (e1 e2 e3 e4 e5 e6 e7 e8 : Int)
    (b1 : -δ ≤ e1 ∧ e1 ≤ δ) (b2 : -δ ≤ e2 ∧ e2 ≤ δ) (b3 : -δ ≤ e3 ∧ e3 ≤ δ) (b4 : -δ ≤ e4 ∧ e4 ≤ δ)
    (b5 : -δ ≤ e5 ∧ e5 ≤ δ) (b6 : -δ ≤ e6 ∧ e6 ≤ δ) (b7 : -δ ≤ e7 ∧ e7 ≤ δ) (b8 : -δ ≤ e8 ∧ e8 ≤ δ)
    (h : headOfRobust δ hx1 hy1 hx2 hy2 px1 py1 px2 py2) :
    headOf (hx1 + e1) (hy1 + e2) (hx2 + e3) (hy2 + e4) (px1 + e5) (py1 + e6) (px2 + e7) (py2 + e8) := by
  unfold headOfRobust at h; unfold headOf; omega

/-- Certified *absence*: some inequality fails by more than its mass·δ ⇒ no `wear` after jitter. -/
def headOfRobustOut (δ hx1 hy1 hx2 hy2 px1 py1 px2 py2 : Int) : Prop :=
  hx1 + hx2 + 4 * δ < 2 * px1 ∨ 2 * px2 + 4 * δ < hx1 + hx2 ∨
  6 * (hy1 + hy2) + 28 * δ < 12 * py1 - 2 * (py2 - py1) ∨
  12 * py1 + 4 * (py2 - py1) + 24 * δ < 6 * (hy1 + hy2)

theorem headOf_jitter_out (δ hx1 hy1 hx2 hy2 px1 py1 px2 py2 : Int)
    (e1 e2 e3 e4 e5 e6 e7 e8 : Int)
    (b1 : -δ ≤ e1 ∧ e1 ≤ δ) (b2 : -δ ≤ e2 ∧ e2 ≤ δ) (b3 : -δ ≤ e3 ∧ e3 ≤ δ) (b4 : -δ ≤ e4 ∧ e4 ≤ δ)
    (b5 : -δ ≤ e5 ∧ e5 ≤ δ) (b6 : -δ ≤ e6 ∧ e6 ≤ δ) (b7 : -δ ≤ e7 ∧ e7 ≤ δ) (b8 : -δ ≤ e8 ∧ e8 ≤ δ)
    (h : headOfRobustOut δ hx1 hy1 hx2 hy2 px1 py1 px2 py2) :
    ¬ headOf (hx1 + e1) (hy1 + e2) (hx2 + e3) (hy2 + e4) (px1 + e5) (py1 + e6) (px2 + e7) (py2 + e8) := by
  unfold headOfRobustOut at h; unfold headOf; omega

/-! ## near = within_distance : squared distance on 2× centres -/
def near (ax ay bx by' D : Int) : Prop := (ax - bx) * (ax - bx) + (ay - by') * (ay - by') ≤ D * D

theorem sq_le_of_abs_le (u U : Int) (h1 : -U ≤ u) (h2 : u ≤ U) : u * u ≤ U * U := by
  have hU : 0 ≤ U := by omega
  have e : u * u = iabs u * iabs u := by
    unfold iabs; split
    · rfl
    · rw [Int.neg_mul_neg]
  rw [e]
  exact Int.mul_self_le_mul_self (iabs_nonneg u) (by unfold iabs; split <;> omega)

theorem near_symm (ax ay bx by' D : Int) : near ax ay bx by' D ↔ near bx by' ax ay D := by
  unfold near
  have e1 : (bx - ax) * (bx - ax) = (ax - bx) * (ax - bx) := by
    rw [show bx - ax = -(ax - bx) by omega, Int.neg_mul_neg]
  have e2 : (by' - ay) * (by' - ay) = (ay - by') * (ay - by') := by
    rw [show by' - ay = -(ay - by') by omega, Int.neg_mul_neg]
  rw [e1, e2]

/-- **Jitter stability of `near`.** Per-axis centre gaps bounded by U, V after any jitter
    (the adapter certifies U = |Δx| + 2δ, V = |Δy| + 2δ) with U² + V² ≤ D² ⇒ still near. -/
theorem near_jitter (dx dy U V D : Int) (hu1 : -U ≤ dx) (hu2 : dx ≤ U) (hv1 : -V ≤ dy) (hv2 : dy ≤ V)
    (h : U * U + V * V ≤ D * D) : dx * dx + dy * dy ≤ D * D := by
  have := sq_le_of_abs_le dx U hu1 hu2
  have := sq_le_of_abs_le dy V hv1 hv2
  omega

/-- Certified *not near*: per-axis gaps at least L, M ≥ 0 after any jitter with L² + M² > D². -/
theorem far_jitter (dx dy L M D : Int) (hL : 0 ≤ L) (hM : 0 ≤ M)
    (hl : L ≤ dx ∨ dx ≤ -L) (hm : M ≤ dy ∨ dy ≤ -M) (h : D * D < L * L + M * M) :
    D * D < dx * dx + dy * dy := by
  have hx : L * L ≤ dx * dx := by
    rcases hl with hl | hl
    · exact Int.mul_self_le_mul_self hL hl
    · rw [← Int.neg_mul_neg dx dx]; exact Int.mul_self_le_mul_self hL (by omega)
  have hy : M * M ≤ dy * dy := by
    rcases hm with hm | hm
    · exact Int.mul_self_le_mul_self hM hm
    · rw [← Int.neg_mul_neg dy dy]; exact Int.mul_self_le_mul_self hM (by omega)
  omega

/-! ## Calibration: pixel→metre error budget
    The fact fires iff the *estimated* distance ≤ r. With |estimate − truth| ≤ ε:
    true distance ≤ r − ε always fires; true distance > r + ε never fires. Between the two
    is the calibration band, reported as `uncertain`. -/
theorem calib_fires (dTrue dEst r ε : Int) (he : dEst - dTrue ≤ ε) (h : dTrue + ε ≤ r) : dEst ≤ r := by
  omega
theorem calib_silent (dTrue dEst r ε : Int) (he : dTrue - dEst ≤ ε) (h : r + ε < dTrue) : ¬ dEst ≤ r := by
  omega
/-- Squared comparison used by the code is equivalent to the distance comparison. -/
theorem sq_compare (d D : Nat) : d * d ≤ D * D ↔ d ≤ D := Nat.mul_self_le_mul_self_iff

end Adapter

/-! ## Executable certificate checkers (Bool) and their soundness -/
namespace Adapter

def robustInB : List HP → Int → Int → Int → Bool
  | [], _, _, _ => true
  | h :: t, δ, x, y => decide (h.a * x + h.b * y + (iabs h.a + iabs h.b) * δ ≤ h.c) && robustInB t δ x y
theorem robustInB_sound (z : List HP) (δ x y : Int) (h : robustInB z δ x y = true) : robustIn z δ x y := by
  induction z with
  | nil => trivial
  | cons g t ih =>
    simp only [robustInB, Bool.and_eq_true, decide_eq_true_eq] at h
    exact ⟨h.1, ih h.2⟩

def robustOutB (z : List HP) (δ x y : Int) : Bool :=
  z.any (fun h => decide (h.c < h.a * x + h.b * y - (iabs h.a + iabs h.b) * δ))
theorem robustOutB_sound (z : List HP) (δ x y : Int) (h : robustOutB z δ x y = true) :
    ∃ g ∈ z, g.robustOut δ x y := by
  simp only [robustOutB, List.any_eq_true, decide_eq_true_eq] at h
  obtain ⟨g, hg, hr⟩ := h; exact ⟨g, hg, hr⟩

/-- A zone certificate (inside or outside with radius δ) is valid. -/
def certInB (z : List HP) (inside : Bool) (δ x y : Int) : Bool :=
  decide (0 ≤ δ) && (if inside then robustInB z δ x y else robustOutB z δ x y)

def headRobustB (δ a b c d e f g h : Int) : Bool :=
  decide (2 * e + 4 * δ ≤ a + c) && decide (a + c + 4 * δ ≤ 2 * g) &&
  decide (6 * (b + d) ≥ 12 * f - 2 * (h - f) + 28 * δ) && decide (6 * (b + d) + 24 * δ ≤ 12 * f + 4 * (h - f))
def headRobustOutB (δ a b c d e f g h : Int) : Bool :=
  decide (a + c + 4 * δ < 2 * e) || decide (2 * g + 4 * δ < a + c) ||
  decide (6 * (b + d) + 28 * δ < 12 * f - 2 * (h - f)) || decide (12 * f + 4 * (h - f) + 24 * δ < 6 * (b + d))
theorem headRobustB_sound (δ a b c d e f g h : Int) (hc : headRobustB δ a b c d e f g h = true) :
    headOfRobust δ a b c d e f g h := by
  simp only [headRobustB, Bool.and_eq_true, decide_eq_true_eq] at hc
  unfold headOfRobust; omega
theorem headRobustOutB_sound (δ a b c d e f g h : Int) (hc : headRobustOutB δ a b c d e f g h = true) :
    headOfRobustOut δ a b c d e f g h := by
  simp only [headRobustOutB, Bool.or_eq_true, decide_eq_true_eq] at hc
  unfold headOfRobustOut; omega
def certWearB (holds : Bool) (δ a b c d e f g h : Int) : Bool :=
  decide (0 ≤ δ) && (if holds then headRobustB δ a b c d e f g h else headRobustOutB δ a b c d e f g h)

/-- near certificate on 2× centre gaps (dx, dy); box jitter δ moves each gap by ≤ 4δ.
    near:  (|dx|+4δ)² + (|dy|+4δ)² ≤ D²         (hypotheses of `near_jitter`)
    far :  L = |dx|−4δ ≥ 0 or M = … with L² + M² > D²   (hypotheses of `far_jitter`) -/
def certNearB (holds : Bool) (δ dx dy D : Int) : Bool :=
  let U := iabs dx + 4 * δ; let V := iabs dy + 4 * δ
  let L := max (iabs dx - 4 * δ) 0; let M := max (iabs dy - 4 * δ) 0
  decide (0 ≤ δ) && (if holds then decide (U * U + V * V ≤ D * D) else decide (D * D < L * L + M * M))

end Adapter
"""
def _lean_bin():
    for p in (shutil.which("lean"), os.path.expanduser("~/.elan/bin/lean")):
        if p and os.path.exists(p): return p
    return None
def build_adapter_lean(cert_lists, chunk=60, cap=600):
    """Adapter proofs + per-site zone theorems + kernel-checked certificate vectors."""
    L = [ADAPTER_LEAN, "open Adapter", ""]
    for z in SITE_ZONES:
        n = "zone_" + re.sub(r"\W", "_", z["id"]); v = z["verts2"]
        edges = ", ".join(f"edgeHP ({x1}) ({y1}) ({x2}) ({y2})" for (x1, y1), (x2, y2) in zip(v, v[1:] + v[:1]))
        L += [f"/-- site zone {z['id']} ({z['zone']}), vertices at 2× scale -/", f"def {n} : List HP := [{edges}]",
              f"theorem {n}_hps : {n} = [" + ", ".join(f"⟨{a}, {b}, {c}⟩" for a, b, c in z["hps"]) + "] := rfl"]
        cx, cy = z["centre2"]
        L += [f"/-- orientation: the zone's centre is inside, so the half-planes face inward -/",
              f"theorem {n}_orient : inZone {n} ({cx}) ({cy}) := "
              f"robust_implies_in {n} 0 ({cx}) ({cy}) (by omega) (robustInB_sound _ _ _ _ (by decide))", ""]
    L += ["def chkWear : List Int → Bool", "  | [h, d, a, b, c, e, f, g, i, j] => certWearB (h == 1) d a b c e f g i j", "  | _ => false",
          "def chkNear : List Int → Bool", "  | [h, d, dx, dy, D] => certNearB (h == 1) d dx dy D", "  | _ => false", ""]
    counts = {}
    for kind in ("in", "wear", "near"):
        rows = [c for c in cert_lists if c[0] == kind][:cap]; counts[kind] = len(rows)
        for k in range(0, len(rows), chunk):
            part = rows[k:k + chunk]; nm = f"c_{kind}_{k // chunk}"
            if kind == "in":
                zn = {}
                for r_ in part: zn.setdefault(r_[1], []).append(r_[2:])
                for zid, rr in zn.items():
                    zname = "zone_" + re.sub(r"\W", "_", zid); nm2 = f"{nm}_{zname}"
                    L += [f"def {nm2} : List (List Int) := [" + ", ".join("[" + ", ".join(f"({v})" for v in r_) + "]" for r_ in rr) + "]",
                          f"theorem {nm2}_ok : {nm2}.all (fun r => match r with | [h, d, x, y] => certInB {zname} (h == 1) d x y | _ => false) = true := by decide"]
            else:
                chk = "chkWear" if kind == "wear" else "chkNear"
                L += [f"def {nm} : List (List Int) := [" + ", ".join("[" + ", ".join(f"({v})" for v in r_[1:]) + "]" for r_ in part) + "]",
                      f"theorem {nm}_ok : {nm}.all {chk} = true := by decide"]
    return "\n".join(L) + "\n", counts

INTNET_LEAN = r"""set_option linter.unusedVariables false
/-!
# Certified learned relation: integer ReLU networks and sound interval bound propagation
Kernel only (core Lean 4, no Mathlib). The deployed `HeadOf` head is an *integer* network:
  hidden layer  : a = max(W·x + b, 0) / 2^k        (floor division, int arithmetic)
  output layer  : z = w·x + b ;  HeadOf ⇔ z ≥ 0
`ibp` propagates an input box [lo, hi]; `net_sound` proves the true output lies in the
propagated box for EVERY input in the input box, for ANY weights.
-/
namespace IntNet

/-! ## Boxes -/
inductive Within : List Int → List Int → List Int → Prop
  | nil : Within [] [] []
  | cons {l x h : Int} {ls xs hs : List Int} : l ≤ x → x ≤ h → Within ls xs hs → Within (l :: ls) (x :: xs) (h :: hs)

theorem Within.append {l1 x1 h1 l2 x2 h2 : List Int} (a : Within l1 x1 h1) (b : Within l2 x2 h2) :
    Within (l1 ++ l2) (x1 ++ x2) (h1 ++ h2) := by
  induction a with
  | nil => exact b
  | cons hl hh _ ih => exact Within.cons hl hh ih

/-! ## One affine row -/
def dot : List Int → List Int → Int
  | w :: ws, x :: xs => w * x + dot ws xs
  | _, _ => 0
def rowLo : List Int → List Int → List Int → Int
  | w :: ws, l :: ls, h :: hs => (if 0 ≤ w then w * l else w * h) + rowLo ws ls hs
  | _, _, _ => 0
def rowHi : List Int → List Int → List Int → Int
  | w :: ws, l :: ls, h :: hs => (if 0 ≤ w then w * h else w * l) + rowHi ws ls hs
  | _, _, _ => 0

theorem row_sound (w lo x hi : List Int) (hb : Within lo x hi) :
    rowLo w lo hi ≤ dot w x ∧ dot w x ≤ rowHi w lo hi := by
  induction hb generalizing w with
  | nil => cases w <;> simp [rowLo, rowHi, dot]
  | @cons l x' h ls xs hs hl hh _ ih =>
    cases w with
    | nil => simp [rowLo, rowHi, dot]
    | cons w ws =>
      obtain ⟨i1, i2⟩ := ih ws
      simp only [rowLo, rowHi, dot]
      by_cases hw : 0 ≤ w
      · have a1 : w * l ≤ w * x' := Int.mul_le_mul_of_nonneg_left hl hw
        have a2 : w * x' ≤ w * h := Int.mul_le_mul_of_nonneg_left hh hw
        simp only [hw, if_true]; omega
      · have a1 : w * h ≤ w * x' := Int.mul_le_mul_of_nonpos_left (by omega) hh
        have a2 : w * x' ≤ w * l := Int.mul_le_mul_of_nonpos_left (by omega) hl
        simp only [hw, if_false]; omega

/-! ## Hidden layer: ReLU then floor division by a positive constant (monotone) -/
structure Row where
  w : List Int
  b : Int

def act (d z : Int) : Int := max z 0 / d
theorem act_mono (d z z' : Int) (hd : 0 < d) (h : z ≤ z') : act d z ≤ act d z' := by
  unfold act; exact Int.ediv_le_ediv hd (by omega)

def layer (d : Int) : List Row → List Int → List Int
  | [], _ => []
  | r :: rs, x => act d (dot r.w x + r.b) :: layer d rs x
def layerLo (d : Int) : List Row → List Int → List Int → List Int
  | [], _, _ => []
  | r :: rs, lo, hi => act d (rowLo r.w lo hi + r.b) :: layerLo d rs lo hi
def layerHi (d : Int) : List Row → List Int → List Int → List Int
  | [], _, _ => []
  | r :: rs, lo, hi => act d (rowHi r.w lo hi + r.b) :: layerHi d rs lo hi

theorem layer_sound (d : Int) (hd : 0 < d) (rs : List Row) (lo x hi : List Int) (hb : Within lo x hi) :
    Within (layerLo d rs lo hi) (layer d rs x) (layerHi d rs lo hi) := by
  induction rs with
  | nil => exact Within.nil
  | cons r rs ih =>
    obtain ⟨i1, i2⟩ := row_sound r.w lo x hi hb
    exact Within.cons (act_mono d _ _ hd (by omega)) (act_mono d _ _ hd (by omega)) ih

/-! ## Whole network: hidden layers + one output row -/
structure Net where
  d : Int
  hidden : List (List Row)
  out : Row

def evalHidden (d : Int) : List (List Row) → List Int → List Int
  | [], x => x
  | L :: Ls, x => evalHidden d Ls (layer d L x)
def ibpHidden (d : Int) : List (List Row) → List Int → List Int → List Int × List Int
  | [], lo, hi => (lo, hi)
  | L :: Ls, lo, hi => ibpHidden d Ls (layerLo d L lo hi) (layerHi d L lo hi)

theorem hidden_sound (d : Int) (hd : 0 < d) (Ls : List (List Row)) (lo x hi : List Int) (hb : Within lo x hi) :
    Within (ibpHidden d Ls lo hi).1 (evalHidden d Ls x) (ibpHidden d Ls lo hi).2 := by
  induction Ls generalizing lo x hi with
  | nil => exact hb
  | cons L Ls ih => exact ih _ _ _ (layer_sound d hd L lo x hi hb)

def Net.eval (n : Net) (x : List Int) : Int := dot n.out.w (evalHidden n.d n.hidden x) + n.out.b
def Net.outLo (n : Net) (lo hi : List Int) : Int :=
  let p := ibpHidden n.d n.hidden lo hi; rowLo n.out.w p.1 p.2 + n.out.b
def Net.outHi (n : Net) (lo hi : List Int) : Int :=
  let p := ibpHidden n.d n.hidden lo hi; rowHi n.out.w p.1 p.2 + n.out.b

/-- **IBP soundness.** For any integer network with positive divisor and any input box. -/
theorem net_sound (n : Net) (hd : 0 < n.d) (lo x hi : List Int) (hb : Within lo x hi) :
    n.outLo lo hi ≤ n.eval x ∧ n.eval x ≤ n.outHi lo hi := by
  have h := hidden_sound n.d hd n.hidden lo x hi hb
  have r := row_sound n.out.w _ _ _ h
  unfold Net.outLo Net.outHi Net.eval; simp only; omega

/-- Certified decision: the relation's verdict is the same for every input in the box. -/
theorem certified_pos (n : Net) (hd : 0 < n.d) (lo hi : List Int) (hc : 0 ≤ n.outLo lo hi) :
    ∀ x, Within lo x hi → 0 ≤ n.eval x := fun x hb => Int.le_trans hc (net_sound n hd lo x hi hb).1
theorem certified_neg (n : Net) (hd : 0 < n.d) (lo hi : List Int) (hc : n.outHi lo hi < 0) :
    ∀ x, Within lo x hi → n.eval x < 0 := fun x hb => Int.lt_of_le_of_lt (net_sound n hd lo x hi hb).2 hc

/-! ## Front end: integer geometry features are one affine map of the 8 box coordinates
    (no ReLU), so a coordinate jitter box maps to a sound feature box with the same lemma. -/
def affine : List Row → List Int → List Int
  | [], _ => []
  | r :: rs, x => (dot r.w x + r.b) :: affine rs x
def affineLo : List Row → List Int → List Int → List Int
  | [], _, _ => []
  | r :: rs, lo, hi => (rowLo r.w lo hi + r.b) :: affineLo rs lo hi
def affineHi : List Row → List Int → List Int → List Int
  | [], _, _ => []
  | r :: rs, lo, hi => (rowHi r.w lo hi + r.b) :: affineHi rs lo hi
theorem affine_sound (rs : List Row) (lo x hi : List Int) (hb : Within lo x hi) :
    Within (affineLo rs lo hi) (affine rs x) (affineHi rs lo hi) := by
  induction rs with
  | nil => exact Within.nil
  | cons r rs ih =>
    obtain ⟨i1, i2⟩ := row_sound r.w lo x hi hb
    exact Within.cons (by omega) (by omega) ih

/-- Jitter box for the 8 box coordinates. -/
def jitterLo (δ : Int) (c : List Int) : List Int := c.map (· - δ)
def jitterHi (δ : Int) (c : List Int) : List Int := c.map (· + δ)
theorem jitter_within (δ : Int) (c c' : List Int) (h : Within (jitterLo δ c) c' (jitterHi δ c)) :
    Within (jitterLo δ c) c' (jitterHi δ c) := h

/-- **End-to-end relation certificate.** If every box coordinate moves by ≤ δ and the sampled
    embedding stays in [elo, ehi], the certified verdict cannot change. -/
theorem relation_certified_pos (n : Net) (hd : 0 < n.d) (G : List Row) (δ : Int) (c elo ehi : List Int)
    (hc : 0 ≤ n.outLo (affineLo G (jitterLo δ c) (jitterHi δ c) ++ elo) (affineHi G (jitterLo δ c) (jitterHi δ c) ++ ehi)) :
    ∀ c' e, Within (jitterLo δ c) c' (jitterHi δ c) → Within elo e ehi → 0 ≤ n.eval (affine G c' ++ e) :=
  fun c' e hcb heb => certified_pos n hd _ _ hc _ (Within.append (affine_sound G _ _ _ hcb) heb)
theorem relation_certified_neg (n : Net) (hd : 0 < n.d) (G : List Row) (δ : Int) (c elo ehi : List Int)
    (hc : n.outHi (affineLo G (jitterLo δ c) (jitterHi δ c) ++ elo) (affineHi G (jitterLo δ c) (jitterHi δ c) ++ ehi) < 0) :
    ∀ c' e, Within (jitterLo δ c) c' (jitterHi δ c) → Within elo e ehi → n.eval (affine G c' ++ e) < 0 :=
  fun c' e hcb heb => certified_neg n hd _ _ hc _ (Within.append (affine_sound G _ _ _ hcb) heb)

/-! ## Embedding intervals: bilinear sampling is a convex combination of feature cells.
    With integer weights wᵢ ≥ 0 summing to W and every cell value in [m, M]:
    W·m ≤ Σ wᵢ vᵢ ≤ W·M. So the sampled (and rounded) embedding stays within the min/max of
    the cells the jittered centre can touch. -/
def wsum : List Int → Int
  | [] => 0
  | w :: ws => w + wsum ws
theorem convex_bound (ws vs : List Int) (m M : Int) (hlen : ws.length = vs.length)
    (hw : ∀ w ∈ ws, 0 ≤ w) (hv : ∀ v ∈ vs, m ≤ v ∧ v ≤ M) :
    wsum ws * m ≤ dot ws vs ∧ dot ws vs ≤ wsum ws * M := by
  induction ws generalizing vs with
  | nil => simp [wsum, dot]
  | cons w ws ih =>
    cases vs with
    | nil => simp at hlen
    | cons v vs =>
      have hw0 : 0 ≤ w := hw w (List.mem_cons_self ..)
      have hv0 := hv v (List.mem_cons_self ..)
      obtain ⟨i1, i2⟩ := ih vs (by simpa using hlen) (fun x hx => hw x (List.mem_cons_of_mem _ hx))
        (fun x hx => hv x (List.mem_cons_of_mem _ hx))
      have a1 : w * m ≤ w * v := Int.mul_le_mul_of_nonneg_left hv0.1 hw0
      have a2 : w * v ≤ w * M := Int.mul_le_mul_of_nonneg_left hv0.2 hw0
      simp only [wsum, dot, Int.add_mul]; omega

end IntNet
"""
def build_rel_lean(Q, rel_rows, evals, cap=200):
    """Deployed integer HeadOf net + kernel-checked conformance values + per-pair certificates."""
    li = lambda xs: "[" + ", ".join(f"({int(v)})" for v in xs) + "]"
    rows = lambda W, b: "[" + ", ".join(f"⟨{li(w)}, ({int(bb)})⟩" for w, bb in zip(W, b)) + "]"
    L = [INTNET_LEAN, "set_option maxRecDepth 100000", "open IntNet", "",
         "/-- the DEPLOYED integer relation head (quantized from the SAM+LTN-trained float head) -/",
         f"def Nq : Net := ⟨{Q['d']}, [{rows(Q['W1'], Q['b1'])}, {rows(Q['W2'], Q['b2'])}], ⟨{li(Q['w3'])}, ({Q['b3']})⟩⟩",
         "theorem Nq_d : (0 : Int) < Nq.d := by decide",
         "/-- exact integer geometry front end (192 × float features) -/",
         f"def Gq : List Row := {rows(G_INT, np.zeros(len(G_INT), np.int64))}", ""]
    for k, (x, z) in enumerate(evals):            # Python deployed evaluator == Lean semantics
        L += [f"def x{k} : List Int := {li(x)}", f"theorem conform_{k} : Nq.eval x{k} = ({z}) := by decide"]
    for k, (h, d, c, elo, ehi) in enumerate(rel_rows[:cap]):
        L += [f"def c{k} : List Int := {li(c)}", f"def lo{k} : List Int := {li(elo)}", f"def hi{k} : List Int := {li(ehi)}"]
        if h:
            L.append(f"theorem rel_{k} : ∀ c' e, Within (jitterLo ({d}) c{k}) c' (jitterHi ({d}) c{k}) → Within lo{k} e hi{k} → "
                     f"0 ≤ Nq.eval (affine Gq c' ++ e) := relation_certified_pos Nq Nq_d Gq ({d}) c{k} lo{k} hi{k} (of_decide_eq_true (by decide))")
        else:
            L.append(f"theorem rel_{k} : ∀ c' e, Within (jitterLo ({d}) c{k}) c' (jitterHi ({d}) c{k}) → Within lo{k} e hi{k} → "
                     f"Nq.eval (affine Gq c' ++ e) < 0 := relation_certified_neg Nq Nq_d Gq ({d}) c{k} lo{k} hi{k} (of_decide_eq_true (by decide))")
    return "\n".join(L) + "\n", dict(conformance=len(evals), certificates=min(len(rel_rows), cap))

def check_lean_file(path, timeout=1800):
    lean = _lean_bin()
    if lean is None: return dict(status="NOT_CHECKED", reason="lean not installed")
    r = subprocess.run([lean, path], capture_output=True, text=True, timeout=timeout)
    ok = r.returncode == 0 and "error" not in (r.stdout + r.stderr)
    return dict(status="VERIFIED" if ok else "FAILED", log=(r.stdout + r.stderr)[-3000:])

# ----------------------------------------------------------------------------
# 7b. Domain knowledge (training-only LTN axioms) in controlled English.
#     Alert rules are NOT here: they come from iogp-editor's config.json (section 7).
# ----------------------------------------------------------------------------
KB_CE = """
Every hardhat is on the head of a person.
No person is a hardhat.
No person is a forklift.
No hardhat is a forklift.
If a hardhat is on the head of a person then the hardhat is above the person.
"""
import re
from dataclasses import dataclass, field
NOUN2PRED = {"person": "Person", "hardhat": "Hardhat", "forklift": "Forklift"}
PRED2CLS = {"Person": P_, "Hardhat": H_, "Forklift": F_}

@dataclass
class Rule:
    name: str; kind: str                      # constraint | exclusion | definition | alert
    body: list; head: list = field(default_factory=list); ex_vars: list = field(default_factory=list)
    text: str = ""
    def fol(self):
        lit = lambda l: ("¬" if l[0] else "") + f"{l[1][0]}({', '.join(l[1][1:])})"
        conj = lambda ls: " ∧ ".join(lit(l) for l in ls)
        bv = sorted({a for _, at in self.body for a in at[1:] if _isvar(a)})
        q = "∀" + ",".join(bv) + ". " if bv else ""
        if self.kind == "exclusion": return f"{q}¬({conj(self.body)})"
        if self.kind == "alert":
            subj = next((x for _, at in self.body for x in at[1:] if _isvar(x)), "_")
            return f"{q}{conj(self.body)} → Violation({self.name}, {subj})"
        ex = ("∃" + ",".join(self.ex_vars) + ". ") if self.ex_vars else ""
        return f"{q}{conj(self.body)} → {ex}{conj(self.head)}"

class _Scope:
    def __init__(self, vars=None): self.vars = dict(vars or {}); self.lits = []; self.new = []
    def ref(self, det, noun):
        if noun not in NOUN2PRED: raise ValueError(f"unknown noun '{noun}'")
        if det == "the":
            if noun not in self.vars: raise ValueError(f"'the {noun}' has no antecedent")
            return self.vars[noun]
        v = noun[0].upper()
        while v in self.vars.values(): v = v + "2"
        self.vars[noun] = v; self.new.append(v); self.lits.append((False, (NOUN2PRED[noun], v)))
        return v

_NP = r"(a|an|the) (\w+)"
_CONDS = [
    (rf"^{_NP} is in the restricted zone$", lambda s, m: [(False, ("InsideZone", s.ref(m[1], m[2]), "Restricted"))]),
    (rf"^{_NP} does not wear an? (\w+)$",  lambda s, m: [(True, ("Wearing", s.ref(m[1], m[2]), m[3]))]),
    (rf"^{_NP} wears an? (\w+)$",          lambda s, m: [(False, ("Wearing", s.ref(m[1], m[2]), m[3]))]),
    (rf"^{_NP} is near {_NP}$",            lambda s, m: [(False, ("Near", s.ref(m[1], m[2]), s.ref(m[3], m[4])))]),
    (rf"^{_NP} is on the head of {_NP}$",  lambda s, m: [(False, ("HeadOf", s.ref(m[1], m[2]), s.ref(m[3], m[4])))]),
    (rf"^{_NP} is above {_NP}$",           lambda s, m: [(False, ("Above", s.ref(m[1], m[2]), s.ref(m[3], m[4])))]),
]
def _cond(s, scope):
    for pat, fn in _CONDS:
        m = re.match(pat, s)
        if m: return fn(scope, [None] + list(m.groups()))
    raise ValueError(f"cannot parse condition: '{s}'")
def _conds(s, scope):
    for c in s.split(" and "):
        lits = _cond(c.strip(), scope); scope.lits += lits
    return scope

def parse_ce(text):
    rules = []
    for i, raw in enumerate([t.strip() for t in text.strip().split(".") if t.strip()]):
        s = re.sub(r"\s+", " ", raw.lower()); name = f"R{i+1}"
        if m := re.match(r"^every (\w+) (.+)$", s):
            b = _Scope(); b.ref("a", m[1]); h = _Scope(b.vars); _conds(f"the {m[1]} {m[2]}", h)
            rules.append(Rule(name, "constraint", b.lits, h.lits, h.new, raw))
        elif m := re.match(r"^no (\w+) is an? (\w+)$", s):
            v = "X"; rules.append(Rule(name, "exclusion", [(False, (NOUN2PRED[m[1]], v)), (False, (NOUN2PRED[m[2]], v))], text=raw))
        elif m := re.match(r"^if (.+) then raise (\w+)$", s):
            b = _conds(m[1], _Scope()); rules.append(Rule(m[2].upper(), "alert", b.lits, text=raw))
        elif m := re.match(r"^if (.+) then (.+)$", s):
            b = _conds(m[1], _Scope()); h = _Scope(b.vars); _conds(m[2], h)
            h.lits = [l for l in h.lits if l[1][0] not in PRED2CLS or l[1][1] in h.new]
            rules.append(Rule(name, "constraint", b.lits, h.lits, h.new, raw))
        elif m := re.match(r"^(a|an) (\w+) wears an? (\w+) if (.+)$", s):
            b = _Scope(); x = b.ref("a", m[2]); _conds(m[4], b)
            rules.append(Rule(name, "definition", b.lits, [(False, ("Wearing", x, m[3]))], text=raw))
        else:
            raise ValueError(f"unsupported sentence: '{raw}'")
    return rules

KB = parse_ce(KB_CE)
DEFS = {r.head[0][1][0]: r for r in KB if r.kind == "definition"}
print("=== Domain knowledge base (training-only) ===")
for r in KB: print(f"  [{r.kind:10s}] {r.fol()}")

# ---- LTN back-end: evaluate IR formulas over the candidate domain ----------------
def _place(T, axes, nax):
    """T: (B, k per arg in arg order) -> (B, 1..k..1) with k at the given axes (1-based)."""
    order = sorted(range(len(axes)), key=lambda i: axes[i])
    T = T.permute(0, *[o + 1 for o in order])
    shape = [T.shape[0]] + [1] * nax
    for i, o in enumerate(order): shape[axes[o]] = T.shape[i + 1]
    return T.reshape(shape)

def _ground(G, atom, ax, nax, pE):
    p, args = atom[0], atom[1:]
    if p in PRED2CLS: return _place(G["cand"][..., PRED2CLS[p]], [ax[args[0]]], nax)
    if p == "InsideZone": return _place(G["zone"], [ax[args[0]]], nax)
    if p in ("HeadOf", "Near", "Above"): return _place(G[p], [ax[args[0]], ax[args[1]]], nax)
    if p in DEFS:                                   # unfold definition, ∃ over its private vars
        d = DEFS[p]; hv = d.head[0][1][1:]
        sub = {h: a for h, a in zip(hv, args) if _isvar(h)}
        priv = sorted({a for _, at in d.body for a in at[1:] if _isvar(a)} - set(sub))
        ax2 = dict(ax); n2 = nax
        for v in priv: n2 += 1; ax2["_" + v] = n2
        ren = lambda at: (at[0],) + tuple(("_" + a if a in priv else sub.get(a, a)) if _isvar(a) else a for a in at[1:])
        t = _conj([(n, ren(a)) for n, a in d.body], ax2, n2, G, pE)
        for dim in range(n2, nax, -1): t = Exists(t, dim, pE)
        return t
    raise ValueError(f"no grounding for predicate {p}")

def _conj(lits, ax, nax, G, pE):
    t = torch.ones([G["cand"].shape[0]] + [1] * nax, device=G["cand"].device)
    for neg, atom in lits:
        g = _ground(G, atom, ax, nax, pE); t = t * (Not(g) if neg else g)
    k = G["cand"].shape[1]
    return t.expand([t.shape[0]] + [k] * nax)

def ltn_context(ltn, raw, feat, pboxes):
    k = CFG["ltn_k"]
    sc = torch.sigmoid(raw[..., 4:5]) * torch.sigmoid(raw[..., 5:])
    idx = sc.max(-1).values.topk(k, 1).indices
    cand = torch.gather(sc, 1, idx[..., None].expand(-1, -1, C))
    cb = torch.gather(pboxes, 1, idx[..., None].expand(-1, -1, 4)).detach()
    off = 1 - torch.eye(k, device=raw.device)
    cx, cy = (cb[..., 0] + cb[..., 2]) / 2, (cb[..., 1] + cb[..., 3]) / 2
    dist = torch.sqrt((cx[:, :, None] - cx[:, None]) ** 2 + (cy[:, :, None] - cy[:, None]) ** 2 + 1e-6)
    fx2, fy2 = cb[..., 0] + cb[..., 2], 2 * cb[..., 3]
    def zone_of(zd):                     # soft half-plane membership, slack in px / 2
        t = torch.ones_like(fx2)
        for a, b_, c in zd["hps"]: t = t * torch.sigmoid((c - a * fx2 - b_ * fy2) / (abs(a) + abs(b_)) / 4)
        return t
    z = SITE_ZONES[0]
    return dict(cand=cand,
                HeadOf=ltn.HeadOf(feat, cb, cb) * off,
                Near=torch.sigmoid((NEAR_M * PX_PER_METRE - dist) / 4) * off,
                Above=torch.sigmoid((cy[:, None, :] - cy[:, :, None]) / 2) * off,
                zone=zone_of(z), zone_of=zone_of)

def kb_axioms(ltn, raw, feat, pboxes, gt, p_exists, full=True, alert_labels=None, ibp_delta=0.0):
    """LTN axioms generated from the compiled KB (+ labelled facts for learned predicates)."""
    pf = CFG["ltn_p_forall"]; sat = {}
    if full:
        G = ltn_context(ltn, raw, feat, pboxes)
        for r in KB:
            bv = sorted({a for _, at in r.body for a in at[1:] if _isvar(a)}, key=lambda v: (len(v), v))
            ax = {v: i + 1 for i, v in enumerate(bv)}; nax = len(bv)
            if r.kind == "exclusion":
                sat[f"{r.name}_excl"] = Forall(Not(_conj(r.body, ax, nax, G, p_exists)), p=pf)
            elif r.kind == "constraint":
                b = _conj(r.body, ax, nax, G, p_exists); ax2 = dict(ax); n2 = nax
                for v in r.ex_vars: n2 += 1; ax2[v] = n2
                h = _conj(r.head, ax2, n2, G, p_exists)
                for dim in range(n2, nax, -1): h = Exists(h, dim, p_exists)
                sat[f"{r.name}_constraint"] = Forall(Implies(b, h), p=pf)
        if alert_labels is not None:     # rule-level weak supervision from config.json rules
            sat.update(alert_axioms(G, alert_labels, p_exists))
    # labelled facts for the learned predicate HeadOf (oracle = verified integer rule)
    gb, gc = gt[..., :4].to(raw.device).clamp(min=0), gt[..., 4].to(raw.device)
    Rg = ltn.HeadOf(feat, gb, gb)
    pair = (gc[:, :, None] == H_) & (gc[:, None, :] == P_)
    lab = head_of_t(gb[:, :, None], gb[:, None, :]) & pair
    if lab.any(): sat["HeadOf_pos_facts"] = Forall(Rg, mask=lab, p=pf)
    if (pair & ~lab).any(): sat["HeadOf_neg_facts"] = Forall(Not(Rg), mask=pair & ~lab, p=pf)
    if ibp_delta > 0:   # certified labelled facts: the fact holds for EVERY box within δ px (IBP worst case)
        lo_, hi_ = headof_ibp(ltn, feat.detach(), gb, gb, ibp_delta)
        if lab.any(): sat["HeadOf_pos_certified"] = Forall(torch.sigmoid(lo_), mask=lab, p=pf)
        if (pair & ~lab).any(): sat["HeadOf_neg_certified"] = Forall(1 - torch.sigmoid(hi_), mask=pair & ~lab, p=pf)
    return sat

def alert_labels_of(items):
    return torch.tensor([[float(a in gt_alerts(b)) for a in ALERTS] for _, b in items])

# ----------------------------------------------------------------------------
# 8. Full neuro-symbolic decision for one frame
# ----------------------------------------------------------------------------
def symbolic_filter(dets, taus, hof=None):
    """(a) orphan Hardhat suppression  (b) contextual Person boost."""
    hof = hof or head_of
    head_of_ = lambda h, p: hof(tuple(int(v) for v in h), tuple(int(v) for v in p))
    keepH = [d for d in dets if d["cls"] == H_ and d["score"] >= taus[H_]]
    persons = [d for d in dets if d["cls"] == P_]
    strongP = [d for d in persons if d["score"] >= taus[P_]]
    weakP = [d for d in persons if taus[P_] * CFG["boost_ratio"] <= d["score"] < taus[P_]]
    boosted = [p for p in weakP if any(head_of_(h["box"], p["box"]) for h in keepH)]
    P = strongP + boosted
    H = [h for h in keepH if any(head_of_(h["box"], p["box"]) for p in P)]   # orphans removed
    Fk = [d for d in dets if d["cls"] == F_ and d["score"] >= taus[F_]]
    for d in boosted: d["boosted"] = True
    return P + H + Fk, dict(orphans_removed=len(keepH) - len(H), boosted=len(boosted))

def decide(dets, taus=None, use_symbolic=True, zone=None, hof=None):
    if use_symbolic: kept, stats = symbolic_filter([dict(d) for d in dets], taus, hof)
    else: kept, stats = [d for d in dets if d["score"] >= 0.5], {}
    objs = [(f"{CFG['classes'][d['cls']][0].lower()}{k}", d["cls"], tuple(int(v) for v in d["box"]), d["score"])
            for k, d in enumerate(kept)]
    byid = {o[0]: dict(cls=o[1], box=o[2], score=o[3]) for o in objs}
    frame = iogp_frame([(i, c, b) for i, c, b, _ in objs], hof)
    events = run_static_clip(frame)                       # iogp-runtime decides
    return dict(objects=byid, violations=sorted(events), events=events, frame=frame, stats=stats)

def gt_frame(gt):
    return iogp_frame([(f"g{k}", int(c), (int(a), int(b), int(x), int(y))) for k, (a, b, x, y, c) in enumerate(gt)])
def gt_alerts(gt):
    """Ground-truth alerts = config rules on ground-truth boxes (per-frame antecedent)."""
    return {rid for rid, _ in iogp_eval_frame(gt_frame(gt))}

# ----------------------------------------------------------------------------
# 9. MCC (sole primary metric)
# ----------------------------------------------------------------------------
def mcc(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp = int((y & p).sum()); tn = int((~y & ~p).sum()); fp = int((~y & p).sum()); fn = int((y & ~p).sum())
    den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)         # Lean: mcc_den_pos
    return (0.0 if den == 0 else (tp * tn - fp * fn) / math.sqrt(den)), dict(tp=tp, tn=tn, fp=fp, fn=fn)

def evaluate(model, test, T, taus, use_symbolic, learned=False, collect=None):
    raw, feats = raw_outputs(model, [i for i, _ in test], feats=True)
    Y = {k: [] for k in ALERTS + ["Hardhat_present"]}; Pd = {k: [] for k in Y}
    orphan_fp = 0; mirror_mismatch = 0; CERT = {k: [] for k in ALERTS}; n_unc = []
    for r, f1, (_, gt) in zip(raw, feats, test):
        hof = learned_headof(model, f1) if learned else None
        res = decide(detections(r, T if use_symbolic else 1.0), taus, use_symbolic, hof=hof)
        ga = gt_alerts(gt); pa = {v[0] for v in res["violations"]}
        mirror_mismatch += set(res["events"]) != iogp_eval_frame(res["frame"])
        cd, nu = certified_decision(res["frame"], res["frame"]["_certs"]); n_unc.append(nu)
        for k in ALERTS: CERT[k].append(cd[k])
        if collect is not None: collect += [c["lean"] for c in res["frame"]["_certs"] if c["lean"]]
        for k in ALERTS: Y[k].append(k in ga); Pd[k].append(k in pa)
        Y["Hardhat_present"].append(bool((gt[:, 4] == H_).any()) if len(gt) else False)
        hs = [o for o in res["objects"].values() if o["cls"] == H_]
        Pd["Hardhat_present"].append(len(hs) > 0)
        gth = [g for g in gt if g[4] == H_]
        for h in hs:   # hardhat detections not matching any GT hardhat
            if not any(2 * iou_int(h["box"], g[:4])[0] > iou_int(h["box"], g[:4])[1] for g in gth): orphan_fp += 1
    rep = {k: dict(zip(("mcc", "confusion"), mcc(Y[k], Pd[k]))) for k in Y}
    rep["hardhat_false_positives"] = orphan_fp; rep["runtime_vs_mirror_mismatches"] = int(mirror_mismatch)
    rep["certified"] = {}
    for k in ALERTS:
        c_ = np.array(CERT[k]); y_, p_ = np.array(Y[k]), np.array(Pd[k])
        rep["certified"][k] = dict(fraction=float(c_.mean()),
            mcc_certified=mcc(y_[c_], p_[c_])[0] if c_.any() else None,
            mcc_uncertain=mcc(y_[~c_], p_[~c_])[0] if (~c_).any() else None,
            errors_certified=int((y_[c_] != p_[c_]).sum()), errors_uncertain=int((y_[~c_] != p_[~c_]).sum()))
    rep["mean_uncertain_facts"] = float(np.mean(n_unc))
    return rep

@torch.no_grad()
def ltn_report(model, test):
    """Per-axiom satisfaction on held-out data + MCC of learned HeadOf vs the integer rule (GT pairs)."""
    raw, feats = raw_outputs(model, [i for i, _ in test], feats=True); y, p = [], []
    sats = {}; qd, qf = [], []
    for i in range(0, len(test), 64):
        items = test[i:i + 64]; bt_ = to_batch(items); gt = bt_[4]
        r_, f_ = raw[i:i + 64].to(DEV), feats[i:i + 64].to(DEV)
        s = kb_axioms(model.ltn, r_, f_, decode(r_), gt, CFG["ltn_p_exists"][1], True, bt_[5], ibp_delta=CFG["ibp_delta"])
        for k_, v in s.items(): sats.setdefault(k_, []).append(float(v))
        gb, gc = gt[..., :4].to(DEV).clamp(min=0), gt[..., 4].to(DEV)
        Rg = model.ltn.HeadOf(f_, gb, gb); pair = (gc[:, :, None] == H_) & (gc[:, None, :] == P_)
        lab = head_of_t(gb[:, :, None], gb[:, None, :])
        y += lab[pair].cpu().tolist(); p += (Rg[pair] >= 0.5).cpu().tolist()
        if getattr(model, "qrel", None) is not None:
            for bi in range(gb.shape[0]):
                for hi_, pi_ in zip(*torch.where(pair[bi])):
                    hb_ = tuple(int(v) for v in gb[bi, hi_]); pb_ = tuple(int(v) for v in gb[bi, pi_])
                    qd.append(qnet_eval(model.qrel, rel_input(f_[bi].cpu(), hb_, pb_)) >= 0); qf.append(bool(Rg[bi, hi_, pi_] >= 0.5))
    m_, conf = mcc(y, p)
    return dict(axiom_sat={k_: float(np.mean(v)) for k_, v in sats.items()},
                headof_mcc=m_, headof_confusion=conf,
                int_vs_float_agreement=float(np.mean(np.array(qd) == np.array(qf))) if qd else None,
                int_headof_mcc=mcc(y, qd)[0] if qd else None)

# ----------------------------------------------------------------------------
# 10. Lean 4 proofs (kernel only: Nat, omega, decide — no Mathlib)
# ----------------------------------------------------------------------------
LEAN = r'''
-- VG360 neuro-symbolic YOLOX : formal guarantees (Lean 4, core only)
namespace NSYolox

/-! ## Lukasiewicz logic on the integer scale S = 1000 -/
def luk (a b : Nat) : Nat := a + b - 1000            -- t-norm  max(0, a+b-1)
def impLoss (a b : Nat) : Nat := a - b               -- 1 - I_L(a,b) = relu(a-b)

theorem luk_comm (a b : Nat) : luk a b = luk b a := by unfold luk; omega
theorem luk_le_left (a b : Nat) (hb : b ≤ 1000) : luk a b ≤ a := by unfold luk; omega
theorem luk_le_right (a b : Nat) (ha : a ≤ 1000) : luk a b ≤ b := by unfold luk; omega
theorem luk_mono (a a' b : Nat) (h : a ≤ a') : luk a b ≤ luk a' b := by unfold luk; omega
theorem luk_one (a : Nat) (ha : a ≤ 1000) : luk a 1000 = a := by unfold luk; omega
/-- Logic loss vanishes exactly when the implication Hardhat -> Support holds. -/
theorem impl_loss_zero_iff (a b : Nat) : impLoss a b = 0 ↔ a ≤ b := by unfold impLoss; omega
theorem impl_loss_bounded (a b : Nat) (ha : a ≤ 1000) : impLoss a b ≤ 1000 := by unfold impLoss; omega

/-! ## LTN stable product real logic, truth values a,b ∈ [0,1000] (scale S)
    Reichenbach implication a → b = 1 - a + ab is represented at scale S² = 10^6. -/
def reich (a b : Nat) : Nat := 1000000 - 1000 * a + a * b
def tprod (a b : Nat) : Nat := a * b                        -- product t-norm at scale S²
theorem tprod_comm (a b : Nat) : tprod a b = tprod b a := by unfold tprod; exact Nat.mul_comm a b
theorem tprod_le_left (a b : Nat) (hb : b ≤ 1000) : tprod a b ≤ a * 1000 := by
  unfold tprod; exact Nat.mul_le_mul (Nat.le_refl a) hb
/-- Implication truth never exceeds 1 (well-typed truth value). -/
theorem reich_le_top (a b : Nat) (ha : a ≤ 1000) (hb : b ≤ 1000) : reich a b ≤ 1000000 := by
  unfold reich
  have hm : a * b ≤ a * 1000 := Nat.mul_le_mul (Nat.le_refl a) hb
  exact Nat.le_trans (Nat.add_le_add_left hm _) (by omega)
/-- Monotone in the consequent: more support for a hardhat ⇒ axiom A1 no less satisfied. -/
theorem reich_mono_conseq (a b b' : Nat) (h : b ≤ b') : reich a b ≤ reich a b' := by
  unfold reich; exact Nat.add_le_add_left (Nat.mul_le_mul (Nat.le_refl a) h) _
/-- Vacuous truth: no hardhat detected ⇒ A1 fully satisfied for that candidate. -/
theorem reich_vacuous (b : Nat) : reich 0 b = 1000000 := by unfold reich; omega
/-- True consequent ⇒ implication fully satisfied. -/
theorem reich_true_conseq (a : Nat) (ha : a ≤ 1000) : reich a 1000 = 1000000 := by unfold reich; omega

/-! ## Spatial predicates on integer pixel geometry (2x centers) -/
def above (ca cb : Nat) : Prop := ca < cb
theorem above_irrefl (c : Nat) : ¬ above c c := by unfold above; omega
theorem above_trans (a b c : Nat) (h1 : above a b) (h2 : above b c) : above a c := by
  unfold above at *; omega
theorem above_asymm (a b : Nat) (h : above a b) : ¬ above b a := by unfold above at *; omega

def absdiff (a b : Nat) : Nat := if a ≤ b then b - a else a - b
theorem absdiff_comm (a b : Nat) : absdiff a b = absdiff b a := by
  unfold absdiff; split <;> split <;> omega

def near (x1 y1 x2 y2 d : Nat) : Prop :=
  absdiff x1 x2 * absdiff x1 x2 + absdiff y1 y2 * absdiff y1 y2 < d * d
theorem near_symm (x1 y1 x2 y2 d : Nat) (h : near x1 y1 x2 y2 d) : near x2 y2 x1 y1 d := by
  unfold near at *; rw [absdiff_comm x2 x1, absdiff_comm y2 y1]; exact h

/-- Overlaps(IoU > p/q) as  p*union < q*inter : disjoint boxes never overlap. -/
def overlaps (p q inter union : Nat) : Prop := p * union < q * inter
theorem disjoint_no_overlap (p q union : Nat) : ¬ overlaps p q 0 union := by
  unfold overlaps; rw [Nat.mul_zero]; exact Nat.not_lt_zero _

/-! ## Zones: foot-point containment is monotone in the zone -/
def inZone (zx1 zy1 zx2 zy2 x y : Nat) : Prop := zx1 ≤ x ∧ x ≤ zx2 ∧ zy1 ≤ y ∧ y ≤ zy2
theorem zone_mono (a1 b1 a2 b2 c1 d1 c2 d2 x y : Nat)
    (hsub : c1 ≤ a1 ∧ d1 ≤ b1 ∧ a2 ≤ c2 ∧ b2 ≤ d2) (h : inZone a1 b1 a2 b2 x y) :
    inZone c1 d1 c2 d2 x y := by
  unfold inZone at *; omega

/-! ## Rule soundness & completeness (IOGP-style alert) -/
def ppeViolation (person inZone' wearing : Bool) : Bool := person && inZone' && !wearing
theorem ppe_sound (p z w : Bool) (h : ppeViolation p z w = true) :
    p = true ∧ z = true ∧ w = false := by
  revert h; cases p <;> cases z <;> cases w <;> decide
theorem ppe_complete (p z w : Bool) (hp : p = true) (hz : z = true) (hw : w = false) :
    ppeViolation p z w = true := by subst hp; subst hz; subst hw; rfl
/-- Wearing PPE can never raise a PPE alert (no false alert from a compliant worker). -/
theorem ppe_no_alert_if_wearing (p z : Bool) : ppeViolation p z true = false := by
  cases p <;> cases z <;> rfl

def lineOfFire (person forklift isNear : Bool) : Bool := person && forklift && isNear
theorem lof_sound (p f n : Bool) (h : lineOfFire p f n = true) : p = true ∧ f = true ∧ n = true := by
  revert h; cases p <;> cases f <;> cases n <;> decide

/-! ## Mondrian split-conformal, alpha = 1/30 :  k = ceil((n+1)*29/30) = ((n+1)*29 + 29) / 30
    The (1-alpha) quantile index is a valid order statistic iff n ≥ 29 = N_CAL_FORMAL_BOUND. -/
def sccpIndex (n : Nat) : Nat := ((n + 1) * 29 + 29) / 30
theorem sccp_index_valid (n : Nat) (h : 29 ≤ n) : sccpIndex n ≤ n := by unfold sccpIndex; omega
theorem sccp_index_pos (n : Nat) : 1 ≤ sccpIndex n := by unfold sccpIndex; omega
/-- The bound is tight: with 28 calibration objects the quantile index overflows. -/
theorem sccp_bound_tight : ¬ (sccpIndex 28 ≤ 28) := by unfold sccpIndex; omega
theorem sccp_valid_iff (n : Nat) : sccpIndex n ≤ n ↔ 29 ≤ n := by unfold sccpIndex; omega

/-! ## MCC is well-defined when every confusion marginal is non-empty -/
theorem mcc_den_pos (a b c d : Nat) (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) (hd : 0 < d) :
    0 < a * b * c * d := Nat.mul_pos (Nat.mul_pos (Nat.mul_pos ha hb) hc) hd

/-! ## Single-source soundness: on crisp truth values (0 or S) the compiled LTN
    connectives coincide with the Boolean semantics used by Datalog. -/
def toS : Bool → Nat
  | true => 1000
  | false => 0
theorem not_crisp (a : Bool) : 1000 - toS a = toS (!a) := by cases a <;> decide
theorem and_crisp (a b : Bool) : tprod (toS a) (toS b) = 1000 * toS (a && b) := by
  cases a <;> cases b <;> decide
theorem implies_crisp (a b : Bool) : reich (toS a) (toS b) = 1000 * toS (!a || b) := by
  cases a <;> cases b <;> decide
/-- The compiled PPE alert body, evaluated by LTN at scale S³, equals the Datalog rule. -/
theorem ppe_ltn_eq_datalog (p z w : Bool) :
    tprod (tprod (toS p) (toS z)) (1000 - toS w) = 1000000 * toS (ppeViolation p z w) := by
  cases p <;> cases z <;> cases w <;> decide
theorem lof_ltn_eq_datalog (p f n : Bool) :
    tprod (tprod (toS p) (toS f)) (toS n) = 1000000 * toS (lineOfFire p f n) := by
  cases p <;> cases f <;> cases n <;> decide

end NSYolox
'''

def check_lean():
    path = os.path.join(OUT, "NSYolox.lean")
    open(path, "w").write(LEAN)
    lean = shutil.which("lean") or (os.path.expanduser("~/.elan/bin/lean")
                                    if os.path.exists(os.path.expanduser("~/.elan/bin/lean")) else None)
    if lean is None and CFG["install_lean"]:
        print("installing Lean via elan ...")
        subprocess.run("curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh "
                       f"| sh -s -- -y --default-toolchain {CFG['lean_toolchain']}", shell=True)
        lean = os.path.expanduser("~/.elan/bin/lean")
    if lean is None or not os.path.exists(lean):
        return dict(status="NOT_CHECKED", reason="lean not installed", file=path)
    r = subprocess.run([lean, path], capture_output=True, text=True, timeout=600)
    ok = r.returncode == 0 and "error" not in (r.stdout + r.stderr)
    ver = subprocess.run([lean, "--version"], capture_output=True, text=True).stdout.strip()
    rep = dict(status="VERIFIED" if ok else "FAILED", lean=ver, file=path, log=(r.stdout + r.stderr)[-2000:])
    ia = os.path.join(IOGP_DIR, "iogp-editor/formal/IogpAlerts.lean")      # runtime semantics (35 theorems)
    if os.path.exists(ia):
        r2 = subprocess.run([lean, ia], capture_output=True, text=True, timeout=900)
        rep["IogpAlerts.lean"] = "VERIFIED" if r2.returncode == 0 and "error" not in (r2.stdout + r2.stderr) else \
            "FAILED (file targets Lean 4.15/4.25): " + (r2.stdout + r2.stderr)[-500:]
    return rep

# ----------------------------------------------------------------------------
# 11. Run: data -> train (SAM, +/- logic) -> calibrate -> MCC ablation -> proofs
# ----------------------------------------------------------------------------
t_all = time.time()
print(f"device={DEV}  quick={QUICK}  out={OUT}")
train_set = make_split(CFG["n_train"], 1); cal_set = make_split(CFG["n_cal"], 2); test_set = make_split(CFG["n_test"], 3)
def shrink_copy(img, boxes, ex, rng_):
    """Scale augmentation: the scene shrunk to s in scale_aug and pasted at a random offset (boxes follow)."""
    S = img.shape[0]; s_ = rng_.uniform(*CFG["scale_aug"]); n_ = int(S * s_); ox, oy = (int(v) for v in rng_.integers(0, S - n_ + 1, 2))
    sm = lambda a: np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((n_, n_), Image.BILINEAR), np.float32) / 255
    g2 = np.clip(np.full((S, S), np.median(img), np.float32) + rng_.normal(0, 0.03, (S, S)), 0, 1).astype(np.float32)
    r2 = np.clip(np.median(ex["rgb"].reshape(-1, 3), 0)[None, None] + rng_.normal(0, 0.03, (S, S, 3)), 0, 1).astype(np.float32)
    g2[oy:oy + n_, ox:ox + n_] = sm(img); r2[oy:oy + n_, ox:ox + n_] = sm(ex["rgb"])
    f = lambda b: tuple(int(round(v * s_ + o)) for v, o in zip(b, (ox, oy, ox, oy))) if b else None
    b2 = np.array([(*f(b[:4]), b[4]) for b in boxes.tolist()], np.int64).reshape(-1, 5)
    ex2 = dict(ex, rgb=r2, persons=[dict(p, box=f(p["box"]), torso_box=f(p["torso_box"]), hat_box=f(p["hat_box"])) for p in ex["persons"]],
               forklifts=[f(b) for b in ex["forklifts"]], fire_box=f(ex["fire_box"]), smoke_box=f(ex["smoke_box"]), tiles=np.zeros_like(ex["tiles"]))
    XTRA[id(g2)] = ex2; return g2, b2
_rs = np.random.default_rng(SEED + 99)
SCALE_COPIES = [shrink_copy(i, b, XTRA[id(i)], _rs) for i, b in train_set if _rs.random() < CFG["p_scale_copy"]]
TRAIN_DET = train_set + SCALE_COPIES          # detector / single-model training data (classifiers use train_set crops)
TRAIN_DET = [TRAIN_DET[i] for i in np.random.default_rng(SEED + 98).permutation(len(TRAIN_DET))]   # copies mixed into every batch
print(f"scale augmentation: {len(SCALE_COPIES)} shrunk scene copies added to {len(train_set)} training scenes")
cnt = np.bincount(np.concatenate([b[:, 4] for _, b in train_set]), minlength=C)
print("train objects:", dict(zip(CFG["classes"], cnt)))

LEAN_REPORT = check_lean(); print("Lean:", LEAN_REPORT["status"], LEAN_REPORT.get("lean", ""))
if LEAN_REPORT["status"] == "FAILED": print(LEAN_REPORT["log"])
if "IogpAlerts.lean" in LEAN_REPORT: print("Lean IogpAlerts.lean:", LEAN_REPORT["IogpAlerts.lean"][:300])

# ---- equivalence checks -----------------------------------------------------------
EQUIV = {"runtime": "iogp-runtime (C ABI)" if IogpRuntime.lib else "mirror only"}
frames_gt = [(b, gt_frame(b)) for _, b in test_set + cal_set]
# (1) the real engine on a held-still clip == crisp per-frame mirror of reference.rs::holds
EQUIV["runtime_vs_mirror_mismatches_GT"] = int(sum(set(run_static_clip(f)) != iogp_eval_frame(f) for _, f in frames_gt)) \
    if IogpRuntime.lib else None
# (2) LTN fuzzy antecedent (max-∃, crisp groundings) == crisp mirror
bad = 0
for b, f in frames_gt:
    G = crisp_context(b); m = {rid for rid, _ in iogp_eval_frame(f)}
    for r_ in SUPPORTED:
        v = float(rule_body(G, r_, 2.0, exists=lambda t, d: t.max(d).values)[0])
        bad += (v > 0.5) != (r_["id"] in m) or min(v, 1 - v) > 1e-6
EQUIV["ltn_vs_mirror_mismatches_GT"] = int(bad)
# (3) domain-KB axioms compiled from controlled English == hand-written LTN axioms
with torch.no_grad():
    torch.manual_seed(0); _m, _l = MiniYOLOX().to(DEV).eval(), LTN().to(DEV).eval()
    _b = to_batch(test_set[:16]); _raw, _f = _m(_b[0].to(DEV), True); _pb = decode(_raw)
    hand = ltn_axioms(_l, _raw, _f, _pb, _b[4], 4.0); comp = kb_axioms(_l, _raw, _f, _pb, _b[4], 4.0)
    pairs = [("A1_hardhat_on_person", "R1_constraint"), ("A2_excl_person_hardhat", "R2_excl"),
             ("A3_excl_person_forklift", "R3_excl"), ("A4_excl_hardhat_forklift", "R4_excl"),
             ("A6_headof_pos", "HeadOf_pos_facts"), ("A7_headof_neg", "HeadOf_neg_facts")]
    EQUIV["domain_axiom_max_abs_diff"] = max(abs(float(hand[a]) - float(comp[b])) for a, b in pairs)
# (4) mirror vs iogp-runtime on the repo's own 15-rule fixture (counts, exceptions, signals, scoping)
FIX = os.path.join(IOGP_DIR, "iogp-editor/iogp-runtime/tests/fixtures/config.json")
if IogpRuntime.lib and os.path.exists(FIX):
    fcfg = json.load(open(FIX)); rng_ = np.random.default_rng(1); mm = na = 0
    fd = sorted({e["detector"] for r_ in fcfg["rules"] for e in r_["entities"] if e["kind"] == "class"})
    fz = sorted({e["noun"] for r_ in fcfg["rules"] for e in r_["entities"] if e["kind"] == "zone"})
    fs = sorted({e["noun"] for r_ in fcfg["rules"] for e in r_["entities"] if e["kind"] == "signal"})
    frl = sorted({c["relation"] for r_ in fcfg["rules"] for c in r_["conditions"]})
    fclip = max(c.get("min_seconds") or 0 for r_ in fcfg["rules"] for c in r_["conditions"]) + 1.7
    ch = lambda xs: xs[int(rng_.integers(len(xs)))]
    for _ in range(300 if QUICK else 2000):
        ob = [dict(id=f"o{k}", **{"class": ch(fd)}) for k in range(int(rng_.integers(1, 6)))]
        ob += [dict(id=f"w{k}", **{"class": "person"}) for k in range(int(rng_.integers(0, 4)))]
        zs = list({z["id"]: z for z in [dict(id=ch(["Rig-Floor-East", "Moonpool", "z1", "z2"]), zone=ch(fz),
                   camera=ch(["CAM-03", "CAM-01"])) for _ in range(int(rng_.integers(0, 3)))]}.values())
        ss = [dict(id=f"s{k}", signal=ch(fs)) for k in range(int(rng_.integers(0, 2)))]
        ci, zi, si = [o["id"] for o in ob], [z["id"] for z in zs], [x["id"] for x in ss]
        def tf():
            rel = ch(frl)
            if rel == "in" and zi: return [rel, ch(ci), ch(zi)]
            if rel == "have" and si: return [rel, ch(zi + ci), ch(si)]
            return [rel, ch(ci), ch(ci)]
        fr = dict(t=0.0, camera=ch(["CAM-03", "CAM-01"]), objects=ob + zs + ss, facts=[tf() for _ in range(int(rng_.integers(0, 16)))])
        eng = IogpRuntime(fcfg); got = set()
        for i in range(int(fclip * 5) + 1):
            got |= {(ev["rule"], ev["subject"]) for ev in eng.step(dict(fr, t=round(i / 5, 6))) if ev["kind"] == "raised"}
        m = iogp_eval_frame(fr, fcfg["rules"]); mm += got != m; na += len(m)
    EQUIV["fixture_runtime_vs_mirror"] = dict(mismatches=int(mm), alerts=int(na), rules=len(fcfg["rules"]))
    assert mm == 0, "mirror disagrees with iogp-runtime on the fixture"
print("equivalence:", EQUIV)
assert EQUIV["ltn_vs_mirror_mismatches_GT"] == 0 and EQUIV["domain_axiom_max_abs_diff"] < 1e-5
assert not EQUIV["runtime_vs_mirror_mismatches_GT"], "iogp-runtime disagrees with the per-frame mirror"
print("GT alert prevalence (test):", {a: float(np.mean([a in gt_alerts(b) for _, b in test_set])) for a in ALERTS})

LEAN_CERT_ROWS = []
TAGS = {"plain": ("none", "SAM"), "luk": ("luk", "SAM+Luk"), "ltn": ("ltn", "SAM+LTN(KB)"),
        "ltn_alert": ("ltn_alert", "SAM+LTN(KB+alerts)")}
models = {n: train(TRAIN_DET, *TAGS[n]) for n in CFG["models"]}
REPORT = dict(config=CFG, lean=LEAN_REPORT, runs={})
CAL = {}
for name, m in models.items():
    T = fit_temperature(m, cal_set); taus, ns = mondrian_sccp(m, cal_set, T); CAL[name] = (T, taus)
    print(f"[{name}] T={T:.2f}  tau={ {CFG['classes'][c]: round(float(v),3) for c,v in taus.items()} }  n_cal={ns}")
    variants = [(False, False), (True, False)] + ([(True, True)] if name.startswith("ltn") else [])
    for sym, learned in variants:
        key = f"{name}{'+symbolic' if sym else '+neural_only'}{'(LTN HeadOf)' if learned else ''}"
        col = LEAN_CERT_ROWS if (sym and name == CFG["models"][-1]) else None
        REPORT["runs"][key] = evaluate(m, test_set, T, taus, sym, learned, collect=col)
        REPORT["runs"][key]["T"] = T; REPORT["runs"][key]["tau"] = {CFG["classes"][c]: v for c, v in taus.items()}
LTN_NAMES = [n for n in models if n.startswith("ltn")]
REPORT["ltn"] = {n: ltn_report(models[n], test_set) for n in LTN_NAMES}
REPORT["equivalence"] = EQUIV; REPORT["domain_kb_fol"] = [r.fol() for r in KB]
REPORT["iogp_rules"] = [dict(id=r["id"], text=r["text"], fol=r.get("fol", ""), ungrounded=rule_support(r)) for r in IOGP_RULES]

print("\n=== MCC on held-out test (frame level) ===")
hdr = f"{'run':32s} " + " ".join(f"{a[:13]:>13s}" for a in ALERTS) + f" {'Hardhat':>8s} {'HH FP':>6s} {'rt≠mirror':>9s}"
print(hdr); print("-" * len(hdr))
for k, r in REPORT["runs"].items():
    print(f"{k:32s} " + " ".join(f"{r[a]['mcc']:13.3f}" for a in ALERTS) +
          f" {r['Hardhat_present']['mcc']:8.3f} {r['hardhat_false_positives']:6d} {r['runtime_vs_mirror_mismatches']:9d}")

for n in LTN_NAMES:
    print(f"\n=== [{n}] compiled-KB satisfaction (held-out) ===")
    for k, v in REPORT["ltn"][n]["axiom_sat"].items(): print(f"  {k:28s} {v:.3f}")
    print(f"  learned HeadOf vs integer rule: MCC={REPORT['ltn'][n]['headof_mcc']:.3f}  "
          f"| deployed int net: MCC={REPORT['ltn'][n]['int_headof_mcc']:.3f}, agrees with float on "
          f"{100*REPORT['ltn'][n]['int_vs_float_agreement']:.2f}% of GT pairs")

print(f"\n=== Certified decisions (any box jitter ≤ {JITTER_PX}px, calibration ≤ {CALIB_EPS_M} m) ===")
print(f"{'run':32s} " + " ".join(f"{a[:13]+' cert%':>19s}" for a in ALERTS) + "   errors cert/uncert")
for k, r_ in REPORT["runs"].items():
    if "certified" not in r_: continue
    cs = r_["certified"]
    print(f"{k:32s} " + " ".join(f"{100*cs[a]['fraction']:18.1f}%" for a in ALERTS) + "   " +
          "  ".join(f"{cs[a]['errors_certified']}/{cs[a]['errors_uncertain']}" for a in ALERTS))
_lean_src, _counts = build_adapter_lean(LEAN_CERT_ROWS)
_ap = os.path.join(OUT, "AdapterCerts.lean"); open(_ap, "w").write(_lean_src)
t0_ = time.time(); ADAPTER_LEAN_REPORT = dict(check_lean_file(_ap), certificates=_counts, seconds=None)
ADAPTER_LEAN_REPORT["seconds"] = round(time.time() - t0_, 1)
REPORT["adapter_lean"] = ADAPTER_LEAN_REPORT
print("Adapter certificates (Lean kernel):", ADAPTER_LEAN_REPORT["status"], _counts, f"{ADAPTER_LEAN_REPORT['seconds']}s")
if ADAPTER_LEAN_REPORT["status"] == "FAILED": print(ADAPTER_LEAN_REPORT["log"])
_last = models[CFG["models"][-1]]
if getattr(_last, "qrel", None) is not None:
    _rel_rows = [r_[1:] for r_ in LEAN_CERT_ROWS if r_[0] == "relwear"]
    _raw_t, _feat_t = raw_outputs(_last, [i for i, _ in test_set[:40]], feats=True); _evals = []
    for f1, (_, gt) in zip(_feat_t, test_set[:40]):
        for hb in [g for g in gt if g[4] == H_][:1]:
            for pb in [g for g in gt if g[4] == P_][:1]:
                x = rel_input(f1, tuple(int(v) for v in hb[:4]), tuple(int(v) for v in pb[:4])); _evals.append((x.tolist(), qnet_eval(_last.qrel, x)))
    _rsrc, _rc = build_rel_lean(_last.qrel, _rel_rows, _evals[:20])
    _rp = os.path.join(OUT, "RelCerts.lean"); open(_rp, "w").write(_rsrc); t0_ = time.time()
    REL_LEAN_REPORT = dict(check_lean_file(_rp, timeout=3600), **_rc, seconds=None); REL_LEAN_REPORT["seconds"] = round(time.time() - t0_, 1)
    REPORT["relation_lean"] = REL_LEAN_REPORT
    print("Relation certificates (Lean kernel):", REL_LEAN_REPORT["status"], _rc, f"{REL_LEAN_REPORT['seconds']}s")
    if REL_LEAN_REPORT["status"] == "FAILED": print(REL_LEAN_REPORT["log"])

BN = "ltn_alert" if "ltn_alert" in models else LTN_NAMES[-1]
BEST = models[BN]; BEST_T, BEST_TAU = CAL[BN]

# ---- KB-satisfaction drift monitor (one-sided CUSUM on per-frame R1 satisfaction) ----
@torch.no_grad()
def frame_kb_sat(img):
    raw, feat = raw_outputs(BEST, [img], feats=True); raw, feat = raw.to(DEV), feat.to(DEV)
    G = ltn_context(BEST.ltn, raw, feat, decode(raw)); r1 = KB[0]
    b = _conj(r1.body, {"H": 1}, 1, G, CFG["ltn_p_exists"][1])
    h = _conj(r1.head, {"H": 1, "P": 2}, 2, G, CFG["ltn_p_exists"][1])
    return float(Forall(Implies(b, Exists(h, 2, CFG["ltn_p_exists"][1])), p=CFG["ltn_p_forall"]))
_cal_sat = np.array([frame_kb_sat(i) for i, _ in cal_set])
KBMON = dict(rule=KB[0].fol(), mu=float(_cal_sat.mean()), sd=float(_cal_sat.std() + 1e-6), s=0.0, alarm=False)
def kb_monitor_update(x):
    KBMON["s"] = max(0.0, KBMON["s"] + (KBMON["mu"] - x) / KBMON["sd"] - CFG["cusum_k"])
    KBMON["alarm"] = KBMON["s"] > CFG["cusum_h"]
    return dict(rule=KBMON["rule"], frame_sat=x, cusum=KBMON["s"], drift_alarm=KBMON["alarm"])
print(f"KB monitor calibrated: R1 sat mu={KBMON['mu']:.3f} sd={KBMON['sd']:.3f}")
torch.save({"detector": BEST.state_dict(), "ltn": BEST.ltn.state_dict()}, os.path.join(OUT, "ns_yolox_nano_gray_ltn.pt"))
json.dump(sanitize(REPORT), open(os.path.join(OUT, "report.json"), "w"), indent=2)

def explain(img, zone=None):
    raw = raw_outputs(BEST, [img])[0]
    res = decide(detections(raw, BEST_T), BEST_TAU, True, zone)
    proofs = ["\n".join(ev.get("proof", [])) for ev in res["events"].values()]
    # LTN fuzzy truth of HeadOf(h,p) for each kept hardhat/person pair (audit; alerts use the verified rule)
    _, feat = raw_outputs(BEST, [img], feats=True); fuzzy = {}; obs = res["objects"]
    t = lambda b: torch.tensor([[list(b)]], dtype=torch.float32, device=DEV)
    for hi, h in obs.items():
        for pi, p in obs.items():
            if h["cls"] == H_ and p["cls"] == P_:
                with torch.no_grad():
                    fuzzy[f"HeadOf({hi},{pi})"] = float(BEST.ltn.HeadOf(feat[:1].to(DEV), t(h["box"]), t(p["box"]))[0, 0, 0])
    return dict(objects=res["objects"], violations=[list(v) for v in res["violations"]],
                iogp_frame={k: v for k, v in res["frame"].items() if not k.startswith("_")},
                proofs=proofs, ltn_truth=fuzzy, filter_stats=res["stats"],
                certified=dict(zip(("per_rule", "uncertain_facts"), certified_decision(res["frame"], res["frame"]["_certs"]))),
                kb_monitor=kb_monitor_update(frame_kb_sat(img)))

demo = next((s for s in test_set if gt_alerts(s[1])), test_set[0])
ex = explain(demo[0])
print("\n=== Demo frame: iogp-runtime alerts with proofs ===")
for p in ex["proofs"]: print(p, "\n")

# ============================================================================
# 12. MERGED STAGE — colour-crop PPE / fire cascade on top of the gray NS detector
#     gray detector -> soft symbolic filter -> certified adapter -> colour crops (PPE) + colour
#     tiles (fire/smoke) -> three-valued fusion -> uncertain routing -> iogp-runtime alerts
# ============================================================================
for _m, _p in (("openvino", "openvino"), ("nncf", "nncf"), ("sklearn", "scikit-learn")):
    try: __import__(_m)
    except ImportError: _pip(_p)
import warnings; warnings.filterwarnings("ignore", category=FutureWarning, module="torch.jit")
import openvino as ov, nncf
from sklearn.metrics import matthews_corrcoef
core = ov.Core()
MCFG = dict(ppe_hw=(96, 48), tile_hw=(48, 48), epochs_ppe=4 if QUICK else 14, epochs_fire=4 if QUICK else 12,
            batch=128, lr=3e-3, wd=5e-4, label_smooth=0.05, T_min=0.5, T_max=5.0, mcc_tie_tol=0.005,
            int8_min_speedup=1.10, int8_max_drop=0.02, det_int8_min_agree=0.98, calib_subset=300,
            tile_unc_ratio=0.5, orphan_penalty=0.5, route_cap=8,
            # option A: a person kept only by symbolic rescue (hardhat-on-head / vest evidence) has UNCERTAIN existence;
            # its in/near facts are routed as uncertain and resolved to False, so it cannot raise any alert until a
            # later frame detects it confidently (the runtime's min_seconds then times the confirmed facts).
            rescued_existence_uncertain=True,
            # tile motion gate (per camera): classify only tiles whose gray content changed, tiles that were active
            # last frame, and every tile on a full refresh every N frames
            tile_gate=True, tile_motion_thr=0.03, tile_full_every=10,
            # what to do while a decision is uncertain:  hold = stay silent until certain (compliance rules),
            # raise = fail-safe alert (hazard rules), point = use the measured value (every alert still carries its
            # certain/deferred status). The runtime's min_seconds then confirms over time. Frame-level MCC: point is
            # highest (= NS-only for NEAR_FORKLIFT); raise trades about 0.15 MCC for fail-safe hazard alerts.
            policy={"HELMET_RA": "hold", "VEST_RA": "hold", "GOGGLES_RA": "hold", "NEAR_FORKLIFT": "raise", "FIRE_DECK": "raise",
                    "SMOKE_DECK": "raise", "EDGE": "raise", "LIFT": "raise", "FALL": "raise"})
NO, YES, UNK = 0, 1, 2
PPE_HEADS = {"hardhat": ["no", "yes", "unknown"], "vest": ["no", "yes", "unknown"], "goggles": ["no", "yes", "unknown"]}
FIRE_HEADS = {"scene": ["none", "fire", "smoke"]}
t_m = time.time()

# ---- 12a. extra iogp rules in the editor's own vocabulary (catalog nouns: vest/hi_vis_vest, flame, smoke) ----
def _rule(rid, lsr, text, alert, entities, conditions, readback, fol):
    return {"id": rid, "lsr": lsr, "text": text, "alert": alert, "entities": entities, "conditions": conditions,
            "readback": readback, "fol": fol}
_W = {"var": "W", "kind": "class", "noun": "worker", "detector": "person", "human": True, "scope": "outer", "min_count": None}
_RA = {"var": "Z", "kind": "zone", "noun": "restricted-area", "scope": "outer", "min_count": None}
_DECK = {"var": "Z", "kind": "zone", "noun": "exclusion-zone", "scope": "outer", "min_count": None}
EXTRA_RULES = [
    _rule("VEST_RA", {"id": 8, "name": "Work Authorisation"},
          "If a worker is in a restricted-area and does not wear a vest for at least 3 seconds then VisionGuard raises a high work-authorisation-alert for the worker.",
          {"severity": "high", "subject": "W", "type": "work-authorisation-alert"},
          [_W, _RA, {"var": "V", "kind": "class", "noun": "vest", "detector": "hi_vis_vest", "human": False, "scope": "negated", "min_count": None}],
          [{"type": "spatial", "relation": "in", "detector": "inside_polygon", "subject": "W", "object": "Z", "negated": False, "min_seconds": None},
           {"type": "association", "relation": "wear", "detector": "ppe_association", "subject": "W", "object": "V", "negated": True, "min_seconds": 3.0}],
          _rb("VisionGuard raises a high Work Authorisation alert (IOGP Life-Saving Rule 8) about the worker when:",
              "the worker is in the restricted-area", "the worker is not seen wearing a vest for at least 3 seconds"),
          "fof(vest_ra, axiom, ! [T, W, Z] : ( ( person(W) & restricted_area(Z) & in(W, Z, T) & ! [S] : (within(S, T, 3) => ~ (? [V] : (hi_vis_vest(V) & wear(W, V, S)))) ) => alert(work_authorisation, high, W, T) )).")]
EXTRA_RULES.append(_rule("GOGGLES_RA", {"id": 8, "name": "Work Authorisation"},
    "If a worker is in a restricted-area and does not wear goggles for at least 3 seconds then VisionGuard raises a high work-authorisation-alert for the worker.",
    {"severity": "high", "subject": "W", "type": "work-authorisation-alert"},
    [_W, _RA, {"var": "G", "kind": "class", "noun": "goggles", "detector": "goggles", "human": False, "scope": "negated", "min_count": None}],
    [{"type": "spatial", "relation": "in", "detector": "inside_polygon", "subject": "W", "object": "Z", "negated": False, "min_seconds": None},
     {"type": "association", "relation": "wear", "detector": "ppe_association", "subject": "W", "object": "G", "negated": True, "min_seconds": 3.0}],
    _rb("VisionGuard raises a high Work Authorisation alert (IOGP Life-Saving Rule 8) about the worker when:",
        "the worker is in the restricted-area", "the worker is not seen wearing goggles for at least 3 seconds"),
    "fof(goggles_ra, axiom, ! [T, W, Z] : ( ( person(W) & restricted_area(Z) & in(W, Z, T) & ! [S] : (within(S, T, 3) => ~ (? [G] : (goggles(G) & wear(W, G, S)))) ) => alert(work_authorisation, high, W, T) ))."))
# Rules that need a calibrated deck (Rust: vg360-core::deck, Rig Twin) or 3-D pose: exported, evaluated by the
# Rust runtime on site; they cannot be scored on these 128-px synthetic frames (no deck, no falls), so they stay
# unvalidated -> shadow under the approval + MCC gate until scored on site footage.
EXTRA_RULES.append(_rule("EDGE", {"id": 4, "name": "Working at Height"},
    "If a worker is near a height-zone then VisionGuard raises a critical working-at-height-alert for the worker.",
    {"severity": "critical", "subject": "W", "type": "working-at-height-alert"},
    [_W, {"var": "Z", "kind": "zone", "noun": "height-zone", "scope": "outer", "min_count": None}],
    [{"type": "spatial", "relation": "near", "detector": "within_distance", "metres": 1.0, "subject": "W", "object": "Z", "negated": False, "min_seconds": None}],
    _rb("VisionGuard raises a critical Working at Height alert (IOGP Life-Saving Rule 4) about the worker when:",
        "the worker is near the height-zone (within 1 m)"),
    "fof(edge, axiom, ! [T, W, Z] : ( ( person(W) & height_zone(Z) & near(W, Z, T) ) => alert(working_at_height, critical, W, T) ))."))
EXTRA_RULES.append(_rule("LIFT", {"id": 6, "name": "Line of Fire"},
    "If a worker is under a suspended-load for at least 3 seconds then VisionGuard raises a critical line-of-fire-alert for the worker.",
    {"severity": "critical", "subject": "W", "type": "line-of-fire-alert"},
    [_W, {"var": "S2", "kind": "class", "noun": "suspended-load", "detector": "suspended_load", "human": False, "scope": "inner", "min_count": None}],
    [{"type": "spatial", "relation": "under", "detector": "below_footprint", "subject": "W", "object": "S2", "negated": False, "min_seconds": 3.0}],
    _rb("VisionGuard raises a critical Line of Fire alert (IOGP Life-Saving Rule 6) about the worker when:",
        "the worker is under a suspended-load for at least 3 seconds"),
    "fof(lift, axiom, ! [T, W] : ( ( person(W) & ! [S] : (within(S, T, 3) => ? [L] : (suspended_load(L) & under(W, L, S))) ) => alert(line_of_fire, critical, W, T) ))."))
EXTRA_RULES.append(_rule("FALL", {"id": 4, "name": "Working at Height"},
    "If a fallen-person is in a walkway for at least 2 seconds then VisionGuard raises a high person-down-alert for the fallen-person.",
    {"severity": "high", "subject": "W", "type": "person-down-alert"},
    [{"var": "W", "kind": "class", "noun": "fallen-person", "detector": "fall_pose", "human": True, "scope": "outer", "min_count": None},
     {"var": "Z", "kind": "zone", "noun": "walkway", "scope": "outer", "min_count": None}],
    [{"type": "spatial", "relation": "in", "detector": "inside_polygon", "subject": "W", "object": "Z", "negated": False, "min_seconds": 2.0}],
    _rb("VisionGuard raises a high person-down alert about the fallen-person when:",
        "the fallen-person is in the walkway for at least 2 seconds"),
    "fof(fall, axiom, ! [T, W, Z] : ( ( fall_pose(W) & walkway(Z) & ! [S] : (within(S, T, 2) => in(W, Z, S)) ) => alert(person_down, high, W, T) ))."))
# Phone possession in a restricted area (IOGP LSR 8). Its `hold` facts come from the Rust camera pipeline's
# scored-choice bridge (YOLOMIT wholebody28 hands -> PPC answers per person track, bundle.json `phone`), not from
# this notebook's detector; the synthetic frames have no phones, so it is not scored here and stays in shadow
# until a site validates it on its own footage (`vg360-server tune-scored`).
EXTRA_RULES.append(_rule("PHONE_RA", {"id": 8, "name": "Work Authorisation"},
    "If a worker is in a restricted-area and holds a phone for at least 3 seconds then VisionGuard raises a medium work-authorisation-alert for the worker.",
    {"severity": "medium", "subject": "W", "type": "work-authorisation-alert"},
    [_W, _RA, {"var": "P", "kind": "class", "noun": "phone", "detector": "phone", "human": False, "scope": "inner", "min_count": None}],
    [{"type": "spatial", "relation": "in", "detector": "inside_polygon", "subject": "W", "object": "Z", "negated": False, "min_seconds": None},
     {"type": "association", "relation": "hold", "detector": "hold_association", "subject": "W", "object": "P", "negated": False, "min_seconds": 3.0}],
    _rb("VisionGuard raises a medium Work Authorisation alert (IOGP Life-Saving Rule 8) about the worker when:",
        "the worker is in the restricted-area", "the worker is seen holding a phone for at least 3 seconds"),
    "fof(phone_ra, axiom, ! [T, W, Z] : ( ( person(W) & restricted_area(Z) & in(W, Z, T) & ! [S] : (within(S, T, 3) => ? [P] : (phone(P) & hold(W, P, S))) ) => alert(work_authorisation, medium, W, T) ))."))
DECK_ONLY_RULES = {"EDGE", "LIFT", "FALL"}
SITE_SCORED_RULES = DECK_ONLY_RULES | {"PHONE_RA"}   # not scorable on the synthetic frames (no deck, falls or phones)
for _rid, _noun, _sev in (("FIRE_DECK", "flame", "critical"), ("SMOKE_DECK", "smoke", "high")):
    EXTRA_RULES.append(_rule(_rid, {"id": 5, "name": "Hot Work"},
        f"If a {_noun} is in an exclusion-zone for at least 1 second then VisionGuard raises a {_sev} hot-work-alert for the {_noun}.",
        {"severity": _sev, "subject": "F", "type": "hot-work-alert"},
        [{"var": "F", "kind": "class", "noun": _noun, "detector": _noun, "human": False, "scope": "outer", "min_count": None}, _DECK],
        [{"type": "spatial", "relation": "in", "detector": "inside_polygon", "subject": "F", "object": "Z", "negated": False, "min_seconds": 1.0}],
        _rb(f"VisionGuard raises a {_sev} Hot Work alert (IOGP Life-Saving Rule 5) about the {_noun} when:",
            f"the {_noun} is in the exclusion-zone for at least 1 second"),
        f"fof({_rid.lower()}, axiom, ! [T, F, Z] : ( ( {_noun}(F) & exclusion_zone(Z) & ! [S] : (within(S, T, 1) => in(F, Z, S)) ) => alert(hot_work, {_sev}, F, T) ))."))
_ids = {r["id"] for r in IOGP_RULES}
MERGED_CFG = dict(IOGP_CFG, rules=IOGP_RULES + [r for r in EXTRA_RULES if r["id"] not in _ids])
MERGED_RULES = MERGED_CFG["rules"]
M_ALERTS = ALERTS + [r["id"] for r in EXTRA_RULES if r["id"] not in ALERTS and r["id"] not in SITE_SCORED_RULES]
GEN_RULES = ["HELMET_RA", "NEAR_FORKLIFT", "VEST_RA", "FIRE_DECK", "SMOKE_DECK"]   # section 15 compares on these (the single model has no goggles)
DECK_ZONES = [dict(id="Deck-All", zone="exclusion-zone"),   # whole frame; replace with site polygons / permit signal
              dict(id="Deck", zone="walkway")]               # the walkway a fallen person is on (FALL; facts from the Rust pose model)
print(f"\n=== merged rule set: {len(MERGED_RULES)} rules, evaluated: {M_ALERTS} ===")

RELEVANT = {(c["relation"], ent[c["subject"]].get("detector") or ent[c["subject"]].get("noun"),
             ent[c["object"]].get("detector") or ent[c["object"]].get("noun"))
            for r in MERGED_RULES for ent in [{e["var"]: e for e in r["entities"]}] for c in r["conditions"] if c.get("object")}
def fact_policy(rel, subj_cls):
    """Value an UNCERTAIN fact takes under the routing policy: from every rule that tests this relation
    on this subject class -> the value that keeps a 'hold' rule silent / makes a 'raise' rule fire.
    Rules disagree or none applies -> None (keep the point estimate)."""
    want = set()
    for r in MERGED_RULES:
        ent = {e["var"]: e for e in r["entities"]}; pol = MCFG["policy"].get(r["id"], "hold")
        for c in r["conditions"]:
            s = ent[c["subject"]]
            if c["relation"] != rel or (s.get("detector") or s.get("noun")) != subj_cls: continue
            if pol == "point": continue                      # point: keep the measured value (no routing bias)
            fire_val = not c["negated"]; want.add(fire_val if pol == "raise" else not fire_val)
    return want.pop() if len(want) == 1 else None

# ---- 12b. colour crops & tiles from the scenes ----------------------------------------------------
def crop_rgb(rgb, box, hw, pad=(2, 2, 2, 1)):
    Hh, Ww = rgb.shape[:2]; x1, y1, x2, y2 = [int(v) for v in box]       # rows clip to height, columns to width
    x1, y1 = min(max(0, x1 - pad[0]), Ww - 2), min(max(0, y1 - pad[1]), Hh - 2)
    x2, y2 = min(Ww, max(x2 + pad[2] + 1, x1 + 2)), min(Hh, max(y2 + pad[3] + 1, y1 + 2))
    return np.asarray(Image.fromarray((rgb[y1:y2, x1:x2] * 255).astype(np.uint8)).resize((hw[1], hw[0]), Image.BILINEAR))
def win_starts(extent): return list(range(0, extent - CFG["tile"] + 1, CFG["tile_stride"]))
NWIN = len(win_starts(CFG["img"]))      # windows per row/column on a 128-px frame (7 at stride 16)
def tiles_of(rgb, idx=None):
    """Overlapping fire/smoke windows (tile px, stride tile_stride) from ONE resize of the whole frame, as 48x48 crops.
    A plume that straddles two fixed tiles is whole in some window (shift / scale robustness)."""
    t = CFG["tile"]; th, tw = MCFG["tile_hw"]; S = rgb.shape[0]; f = th / t; st = win_starts(S); n = len(st)
    big = np.asarray(Image.fromarray((rgb * 255).astype(np.uint8)).resize((int(round(S * f)), int(round(S * f))), Image.BILINEAR))
    idx = range(n * n) if idx is None else idx
    return [big[int(st[k // n] * f):int(st[k // n] * f) + th, int(st[k % n] * f):int(st[k % n] * f) + tw] for k in idx]
def win_labels(ex):
    """Window labels from the rendered masks: fire if >= 12 flame px, smoke if >= 30 plume px (same rule as tiles)."""
    t = CFG["tile"]; st = win_starts(ex["rgb"].shape[0]); out = []
    for y in st:
        for x in st:
            fm = ex["fire_mask"][y:y + t, x:x + t].sum(); sm = ex["smoke_mask"][y:y + t, x:x + t].sum()
            out.append(1 if fm >= 12 else (2 if sm >= 30 else 0))
    return np.array(out)
def win_moved(gray, prev):
    """Window k moved if any stride-size cell inside it changed."""
    s_, t = CFG["tile_stride"], CFG["tile"]; S = gray.shape[0]; st = win_starts(S)
    d = np.abs(gray - prev).reshape(S // s_, s_, S // s_, s_).mean((1, 3)) > MCFG["tile_motion_thr"]
    return np.array([d[y // s_:(y + t) // s_, x // s_:(x + t) // s_].any() for y in st for x in st])
def ppe_label(p): return [UNK if p["head_occ"] else (YES if p["hardhat"] else NO), UNK if p["torso_occ"] else (YES if p["vest"] else NO),
                          UNK if p["head_occ"] else (YES if p.get("goggles") else NO)]

def ppe_data(split, jitter, seed):
    rng_ = np.random.default_rng(seed); X, Y = [], []
    for img, _ in split:
        ex = XTRA[id(img)]
        for p in ex["persons"]:
            b = np.array(p["box"]) + (rng_.integers(-jitter, jitter + 1, 4) if jitter else 0)
            X.append(crop_rgb(ex["rgb"], b, MCFG["ppe_hw"])); Y.append(ppe_label(p))
    return np.stack(X), np.array(Y)
def fire_data(split, neg_ratio, seed):
    rng_ = np.random.default_rng(seed); X, Y = [], []
    for img, _ in split:
        ex = XTRA[id(img)]; lab = win_labels(ex)
        for t, y in zip(tiles_of(ex["rgb"]), lab):
            if y or neg_ratio is None or rng_.random() < neg_ratio: X.append(t); Y.append([int(y)])
    return np.stack(X), np.array(Y)
ppe_tr, ppe_va, ppe_te = ppe_data(train_set, 2, 11), ppe_data(cal_set, 0, 12), ppe_data(test_set, 0, 13)
fire_tr, fire_va, fire_te = fire_data(train_set, 0.25, 14), fire_data(cal_set, None, 15), fire_data(test_set, None, 16)
print(f"colour crops: PPE train={len(ppe_tr[0])} val={len(ppe_va[0])} | tiles train={len(fire_tr[0])} "
      f"(fire={int((fire_tr[1]==1).sum())}, smoke={int((fire_tr[1]==2).sum())}) val={len(fire_va[0])}")
print("PPE label mix (train) hardhat no/yes/unk:", np.bincount(ppe_tr[1][:, 0], minlength=3).tolist(),
      " vest:", np.bincount(ppe_tr[1][:, 1], minlength=3).tolist())

def to_tensor(X): return torch.from_numpy(np.ascontiguousarray(X)).permute(0, 3, 1, 2).float() / 255.0

# ---- 12c. tiny classifiers (OCEC-style, 2 stages, SE, max||mean pooling) ----------------------------
class SE(nn.Module):
    def __init__(s, c, r=8):
        super().__init__(); s.f1 = nn.Conv2d(c, c // r, 1); s.f2 = nn.Conv2d(c // r, c, 1)
    def forward(s, x): return x * torch.sigmoid(s.f2(F.relu(s.f1(x.mean((2, 3), keepdim=True)))))
class MB(nn.Module):
    def __init__(s, cin, cout, stride, exp=4):
        super().__init__(); m = cin * exp
        s.body = nn.Sequential(nn.Conv2d(cin, m, 1, bias=False), nn.BatchNorm2d(m), nn.SiLU(),
                               nn.Conv2d(m, m, 3, stride, 1, groups=m, bias=False), nn.BatchNorm2d(m), nn.SiLU(),
                               SE(m), nn.Conv2d(m, cout, 1, bias=False), nn.BatchNorm2d(cout))
        s.res = stride == 1 and cin == cout
    def forward(s, x):
        y = s.body(x); return F.silu(x + y) if s.res else y
class TinyNet(nn.Module):
    def __init__(s, heads):
        super().__init__(); s.heads = heads
        s.register_buffer("mean", torch.tensor([0.45, 0.45, 0.45]).view(1, 3, 1, 1))
        s.register_buffer("std", torch.tensor([0.25, 0.25, 0.25]).view(1, 3, 1, 1))
        cbs = lambda i, o, st: nn.Sequential(nn.Conv2d(i, o, 3, st, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU())
        s.feat = nn.Sequential(cbs(3, 32, 1), cbs(32, 32, 2), MB(32, 32, 1), MB(32, 64, 2), MB(64, 64, 1))
        s.neck = nn.Sequential(nn.BatchNorm1d(128), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1))
        s.out = nn.Linear(64, sum(len(v) for v in heads.values()))
    def forward(s, x):
        f = s.feat((x - s.mean) / s.std)
        return s.out(s.neck(torch.cat([f.amax((2, 3)), f.mean((2, 3))], 1)))
def split_logits(logits, heads):
    out, i = {}, 0
    for k, v in heads.items(): out[k] = logits[:, i:i + len(v)]; i += len(v)
    return out
def augment(x, strong=True, zoom=False):
    """strong: photo_aug families (low light, haze, colour cast, IR gray, blur, noise); zoom: content shrunk inside
    the tile (scale). strong=False reproduces the v3 recipe (mild gain/offset + 15% gray)."""
    B = x.shape[0]
    if strong:
        x = photo_aug(x, colour=True, blur_max=3.0)
        if zoom:
            sel = torch.rand(B, device=x.device) < 0.3
            if sel.any():
                s_ = float(np.random.uniform(0.5, 0.9)); n_ = max(8, int(x.shape[-1] * s_)); xs = x[sel]
                small = F.interpolate(xs, size=(n_, n_), mode="bilinear", align_corners=False)
                canvas = xs.mean((2, 3), keepdim=True).expand_as(xs).clone(); o = (x.shape[-1] - n_) // 2
                canvas[..., o:o + n_, o:o + n_] = small; x = x.clone(); x[sel] = canvas
        flip = torch.rand(B, device=x.device) < 0.5; x[flip] = x[flip].flip(-1)
        return x.clamp(0, 1)
    x = x * torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.6, 1.3) + torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.1, 0.1)
    m = (torch.rand(B, 1, 1, 1, device=x.device) < 0.15).float(); x = m * x.mean(1, keepdim=True).expand_as(x) + (1 - m) * x
    flip = torch.rand(B, device=x.device) < 0.5; x[flip] = x[flip].flip(-1)
    return (x + 0.02 * torch.randn_like(x)).clamp(0, 1)
@torch.no_grad()
def predict_torch(model, X, bs=512):
    model.eval(); Xt = to_tensor(X)
    return torch.cat([model(Xt[i:i + bs].to(DEV)).cpu() for i in range(0, len(Xt), bs)]).numpy()
def mcc_heads(logits, Y, heads):
    sp = split_logits(torch.from_numpy(logits), heads)
    return {k: float(matthews_corrcoef(Y[:, j], sp[k].argmax(1).numpy())) for j, k in enumerate(heads)}
def train_cls(heads, tr, va, epochs, tag, strong=True, zoom=False):
    model = TinyNet(heads).to(DEV)
    opt = SAM(model.parameters(), rho=CFG["sam_rho"], lr=MCFG["lr"], weight_decay=MCFG["wd"])   # NS SAM (AdamW base)
    Xt, Yt = to_tensor(tr[0]), torch.from_numpy(tr[1]).long(); nb = math.ceil(len(Xt) / MCFG["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt.base, max_lr=MCFG["lr"], total_steps=epochs * nb)
    lf = lambda lg, y: sum(F.cross_entropy(l, y[:, j], label_smoothing=MCFG["label_smooth"]) for j, l in enumerate(split_logits(lg, heads).values()))
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xt)); tot = 0.0
        for i in range(0, len(Xt), MCFG["batch"]):
            idx = perm[i:i + MCFG["batch"]]; x = augment(Xt[idx].to(DEV), strong, zoom); y = Yt[idx].to(DEV)
            loss = lf(model(x), y); loss.backward(); opt.first_step()
            lf(model(x), y).backward(); opt.second_step(); sched.step(); tot += loss.item() * len(idx)
        if ep == epochs - 1 or ep % 4 == 0:
            m = mcc_heads(predict_torch(model, va[0]), va[1], heads)
            print(f"[{tag}] ep{ep+1:02d} loss={tot/len(Xt):.4f} val MCC " + " ".join(f"{k}={v:.3f}" for k, v in m.items()))
    return model.eval()
ppe_model = train_cls(PPE_HEADS, ppe_tr, ppe_va, MCFG["epochs_ppe"], "PPE-crop")
fire_model = train_cls(FIRE_HEADS, fire_tr, fire_va, MCFG["epochs_fire"], "FIRE-tile", zoom=True)

# ---- 12d. calibration: clamped temperature + MCC-optimal thresholds (middle of the max-MCC plateau) ----
def softmax_np(z): z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)
def cls_temperature(z, y):
    t = torch.zeros(1, requires_grad=True); L = torch.from_numpy(z); Y = torch.from_numpy(y).long()
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=100)
    def cl():
        opt.zero_grad(); l = F.cross_entropy(L / t.exp(), Y); l.backward(); return l
    opt.step(cl); T = float(t.detach().exp().clamp(MCFG["T_min"], MCFG["T_max"]))
    return T if math.isfinite(T) else 1.0          # LBFGS can diverge on a degenerate head (tiny QUICK runs): no scaling
def cls_calibrate(logits, Y, heads, alarm):
    sp = split_logits(torch.from_numpy(logits), heads); out = {}
    for j, (k, names) in enumerate(heads.items()):
        z = sp[k].numpy(); y = Y[:, j]; T = cls_temperature(z, y); p = softmax_np(z / T); out[k] = {"T": T, "tau": {}, "mcc": {}}
        for a in alarm[k]:
            grid = np.linspace(0.05, 0.99, 95); truth = (y == a).astype(int)
            notunk = (p.argmax(1) != names.index("unknown")) if "unknown" in names else np.ones(len(p), bool)
            sc = np.array([matthews_corrcoef(truth, ((p[:, a] >= t) & notunk).astype(int)) for t in grid])
            out[k]["tau"][names[a]] = float(np.median(grid[sc >= sc.max() - MCFG["mcc_tie_tol"]])); out[k]["mcc"][names[a]] = float(sc.max())
    return out
CAL_PPE = cls_calibrate(predict_torch(ppe_model, ppe_va[0]), ppe_va[1], PPE_HEADS, {"hardhat": [NO, YES], "vest": [NO, YES], "goggles": [NO, YES]})
CAL_FIRE = cls_calibrate(predict_torch(fire_model, fire_va[0]), fire_va[1], FIRE_HEADS, {"scene": [1, 2]})
print("crop/tile calibration (T, tau, MCC):", json.dumps({**CAL_PPE, **CAL_FIRE}, default=lambda x: round(x, 3)))

def ppe_state(p, cal, names):
    if p.argmax() == names.index("unknown"): return "unknown"
    if p[NO] >= cal["tau"]["no"]: return "no"
    if p[YES] >= cal["tau"]["yes"]: return "yes"
    return "unknown"
def tile_state(p, cal=None):
    cal = cal or CAL_FIRE; tau = cal["scene"]["tau"]
    for ci, nm in ((1, "fire"), (2, "smoke")):
        if p[ci] >= tau[nm]: return dict(cls=nm, state="present", p=float(p[ci]))
    for ci, nm in ((1, "fire"), (2, "smoke")):
        if p[ci] >= MCFG["tile_unc_ratio"] * tau[nm]: return dict(cls=nm, state="uncertain", p=float(p[ci]))
    return dict(cls="none", state="none", p=float(max(p[1], p[2])))

# ---- 12e. OpenVINO IR (FP32 + NNCF INT8) for detector, PPE and fire; precision chosen by measurement ----
def _bench(compiled_or_model, shape, sec=2.0):
    c = compiled_or_model if hasattr(compiled_or_model, "create_infer_request") else core.compile_model(compiled_or_model, "CPU", {"PERFORMANCE_HINT": "LATENCY"})
    x = np.random.rand(*shape).astype(np.float32); r = c.create_infer_request(); [r.infer({0: x}) for _ in range(5)]
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < sec: r.infer({0: x}); n += 1
    return (time.perf_counter() - t0) / n * 1e3
def export_ir(model, in_shape, name, calib):
    m = copy.deepcopy(model).cpu().eval()
    fp = ov.convert_model(m, example_input=torch.zeros(1, *in_shape)); fp.reshape({fp.inputs[0]: ov.PartialShape([-1, *in_shape])})
    ov.save_model(fp, os.path.join(OUT, f"{name}_fp32.xml"), compress_to_fp16=False)   # the deployed file = the evaluated model
    q = nncf.quantize(fp, nncf.Dataset([calib[i:i + 1] for i in range(len(calib))]), subset_size=len(calib),
                      preset=nncf.QuantizationPreset.MIXED)
    ov.save_model(q, os.path.join(OUT, f"{name}_int8.xml"))
    return {"fp32": core.compile_model(fp, "CPU", {"PERFORMANCE_HINT": "LATENCY"}), "int8": core.compile_model(q, "CPU", {"PERFORMANCE_HINT": "LATENCY"})}
def ov_logits(c, X, bs=256):
    Xt = to_tensor(X).numpy(); return np.concatenate([c(Xt[i:i + bs])[0] for i in range(0, len(Xt), bs)])
OVM, PREC, BENCH = {}, {}, {}
for name, model, shape, tr, va, heads in (("ppe", ppe_model, (3, *MCFG["ppe_hw"]), ppe_tr, ppe_va, PPE_HEADS),
                                         ("fire", fire_model, (3, *MCFG["tile_hw"]), fire_tr, fire_va, FIRE_HEADS)):
    OVM[name] = export_ir(model, shape, name, to_tensor(tr[0][:MCFG["calib_subset"]]).numpy())
    mc = {p: mcc_heads(ov_logits(OVM[name][p], va[0]), va[1], heads) for p in ("fp32", "int8")}
    bs = 4 if name == "ppe" else 16
    sp = {p: _bench(OVM[name][p], (bs, *shape)) for p in ("fp32", "int8")}
    drop = max(mc["fp32"][k] - mc["int8"][k] for k in heads)
    PREC[name] = "int8" if drop <= MCFG["int8_max_drop"] and sp["fp32"] >= MCFG["int8_min_speedup"] * sp["int8"] else "fp32"
    BENCH[name] = dict(batch=bs, ms_fp32=sp["fp32"], ms_int8=sp["int8"], mcc_fp32=mc["fp32"], mcc_int8=mc["int8"])
    print(f"[OpenVINO {name}] batch {bs}: fp32 {sp['fp32']:.2f} ms, int8 {sp['int8']:.2f} ms | MCC drop {drop:.3f} -> {PREC[name]}")
# detector: gray 1x1x128x128 (no LTN / relation head in the deployed graph)
_cal_gray = np.stack([i for i, _ in cal_set[:MCFG["calib_subset"]]])[:, None].astype(np.float32)
OVM["det"] = export_ir(BEST, (1, CFG["img"], CFG["img"]), "detector_gray", _cal_gray)
def ns_alerts_from_raw(raw1):
    kept, _ = symbolic_filter(detections(torch.from_numpy(raw1), BEST_T), BEST_TAU)
    objs = [(f"{CFG['classes'][d['cls']][0].lower()}{k}", d["cls"], tuple(int(v) for v in d["box"])) for k, d in enumerate(kept)]
    return {r for r, _ in iogp_eval_frame(iogp_frame(objs))}
_agree = float(np.mean([ns_alerts_from_raw(OVM["det"]["fp32"](g[None])[0][0]) == ns_alerts_from_raw(OVM["det"]["int8"](g[None])[0][0])
                        for g in _cal_gray[:200]]))
_dsp = {p: _bench(OVM["det"][p], (1, 1, CFG["img"], CFG["img"])) for p in ("fp32", "int8")}
PREC["det"] = "int8" if _agree >= MCFG["det_int8_min_agree"] and _dsp["fp32"] >= MCFG["int8_min_speedup"] * _dsp["int8"] else "fp32"
BENCH["det"] = dict(batch=1, ms_fp32=_dsp["fp32"], ms_int8=_dsp["int8"], alert_agreement_int8=_agree)
print(f"[OpenVINO detector] fp32 {_dsp['fp32']:.2f} ms, int8 {_dsp['int8']:.2f} ms | INT8 alert agreement {_agree:.3f} -> {PREC['det']}")
print(f"CPU: {core.get_property('CPU', 'FULL_DEVICE_NAME')}")

# ---- 12f. soft symbolic filter, three-valued fusion, uncertain routing --------------------------------
def soft_symbolic_filter(dets, taus, hof=head_of):
    """Soft version of the NS filter: orphan hardhats are KEPT, flagged and down-weighted (not deleted);
    weak persons are boosted by a hardhat on their head (here) or by a hi-vis vest seen in the colour crop (later)."""
    hob = lambda h, p: hof(tuple(int(v) for v in h["box"]), tuple(int(v) for v in p["box"]))
    H = [dict(d) for d in dets if d["cls"] == H_ and d["score"] >= taus[H_]]
    P = [dict(d) for d in dets if d["cls"] == P_ and d["score"] >= taus[P_]]
    weak = [dict(d) for d in dets if d["cls"] == P_ and taus[P_] * CFG["boost_ratio"] <= d["score"] < taus[P_]]
    rest = []
    for p in weak:
        if any(hob(h, p) for h in H): p["boosted"] = "hardhat"; P.append(p)
        else: rest.append(p)
    for h in H:
        if not any(hob(h, p) for p in P): h["orphan"] = True; h["score"] *= MCFG["orphan_penalty"]
    Fk = [dict(d) for d in dets if d["cls"] == F_ and d["score"] >= taus[F_]]
    return P, H, Fk, rest

def build_merged_frame(objs, ppe, tiles, camera="CAM-SYN", t=0.0, rescued=()):
    """Certified adapter facts (in / near, with jitter certificates) + fused PPE facts + tile facts.
    Returns the frame of CERTAIN facts and the list of UNCERTAIN facts (with point value and policy value)."""
    base = iogp_frame([(i, c, b) for i, c, b in objs], t=t, camera=camera); certs = base.pop("_certs")
    objects = base["objects"] + [dict(z) for z in DECK_ZONES]
    kind_of = {o["id"]: o.get("class") or o.get("zone") for o in objects}
    # only facts some rule can use count as uncertain (person-near-hardhat etc. cannot change any decision)
    unc = [dict(f=(c["rel"], c["s"], c["o"]), point=bool(c["holds"]), kind="geometry", delta=c["delta"])
           for c in certs if c["rel"] != "wear" and c["delta"] < JITTER_PX
           and (c["rel"], kind_of.get(c["s"]), kind_of.get(c["o"])) in RELEVANT]
    uf = {u["f"] for u in unc}
    facts = [tuple(f) for f in base["facts"] if f[0] != "wear" and tuple(f) not in uf]
    for pid, st in ppe.items():
        det = [c for c in certs if c["rel"] == "wear" and c["s"] == pid]
        det_yes = [c for c in det if c["holds"] and c["delta"] >= JITTER_PX]; det_unc = [c for c in det if c["delta"] < JITTER_PX]
        hh = st["hardhat"]
        if hh == "yes" or (hh == "unknown" and det_yes and not det_unc): helmet = "yes"          # crop says yes, or certified HeadOf
        elif hh == "no" and not det_yes and not det_unc: helmet = "no"                            # both sources agree: no hardhat
        else: helmet = "unknown"                                                                  # occluded, or the two sources conflict
        st["helmet_fused"] = helmet; st["helmet_sources"] = dict(crop=hh, detector="certified" if det_yes else ("uncertain" if det_unc else "none"))
        if helmet == "yes":
            hid = det_yes[0]["o"] if det_yes else f"hc_{pid}"
            if not det_yes: objects.append({"id": hid, "class": "hardhat"})
            facts.append(("wear", pid, hid))
        elif helmet == "unknown":
            objects.append({"id": f"hu_{pid}", "class": "hardhat"}); unc.append(dict(f=("wear", pid, f"hu_{pid}"), point=False, kind="ppe"))
        if st["vest"] == "yes":
            objects.append({"id": f"vc_{pid}", "class": "hi_vis_vest"}); facts.append(("wear", pid, f"vc_{pid}"))
        elif st["vest"] == "unknown":
            objects.append({"id": f"vu_{pid}", "class": "hi_vis_vest"}); unc.append(dict(f=("wear", pid, f"vu_{pid}"), point=False, kind="ppe"))
        if st.get("goggles") == "yes":
            objects.append({"id": f"gc_{pid}", "class": "goggles"}); facts.append(("wear", pid, f"gc_{pid}"))
        elif st.get("goggles") == "unknown":
            objects.append({"id": f"gu_{pid}", "class": "goggles"}); unc.append(dict(f=("wear", pid, f"gu_{pid}"), point=False, kind="ppe"))
    for (r, c), st in tiles.items():
        if st["state"] == "none": continue
        oid = f"{st['cls']}_{r}_{c}"; objects.append({"id": oid, "class": "flame" if st["cls"] == "fire" else "smoke"})
        (facts.append if st["state"] == "present" else (lambda f: unc.append(dict(f=f, point=False, kind="tile"))))(("in", oid, "Deck-All"))
    cls_of = {o["id"]: o.get("class") or o.get("zone") for o in objects}
    for u in unc: u["policy"] = fact_policy(u["f"][0], cls_of.get(u["f"][1]))
    if rescued and MCFG["rescued_existence_uncertain"]:            # option A
        for f in [f for f in facts if f[0] in ("in", "near") and f[1] in rescued]:
            facts.remove(f); unc.append(dict(f=f, point=True, kind="existence", policy=False))
        for u in unc:
            if u["f"][0] in ("in", "near") and u["f"][1] in rescued: u["kind"] = "existence"; u["policy"] = False
    return dict(t=t, camera=camera, objects=objects, facts=[list(f) for f in facts]), unc

def route(frame, unc, rules=None):
    """Three-valued decision per (rule, subject): CERTAIN if identical for every setting of the uncertain
    facts, else DEFERRED. Deferred decisions follow the rule's policy (hold -> silent, raise -> fail-safe)."""
    rules = rules or MERGED_RULES; base = {tuple(f) for f in frame["facts"]}
    ev = lambda fs: iogp_eval_frame(dict(frame, facts=[list(x) for x in fs]), rules)
    resolved = base | {u["f"] for u in unc if (u["policy"] if u["policy"] is not None else u["point"])}
    raised = ev(resolved)
    if len(unc) <= MCFG["route_cap"]:
        sets = [ev(base | {u["f"] for k, u in enumerate(unc) if (m >> k) & 1}) for m in range(2 ** len(unc))]
        certain, possible = set.intersection(*sets), set.union(*sets)
    else:                                   # too many uncertain facts: nothing in this frame counts as certain
        certain, possible = set(), raised | ev(base | {u["f"] for u in unc if u["point"]})
    deferred = possible - certain
    point = ev(base | {u["f"] for u in unc if u["point"]})
    return dict(raised=raised, certain=certain, point=point, deferred=deferred, held=deferred - raised, fail_safe=raised & deferred,
                runtime_frame=dict(frame, facts=[list(x) for x in sorted(resolved)]))

class MergedPipeline:
    def __init__(s):
        s.det, s.ppe, s.fire = OVM["det"][PREC["det"]], OVM["ppe"][PREC["ppe"]], OVM["fire"][PREC["fire"]]
        s.cam = {}                                        # per-camera tile cache for the motion gate
    def _tile_probs(s, gray, rgb, camera, gate):
        n = NWIN; st = s.cam.get(camera) if gate else None
        if st is None or st["k"] % MCFG["tile_full_every"] == 0:
            idx = list(range(n * n))
        else:
            mv = win_moved(gray, st["gray"])
            idx = [k for k in range(n * n) if mv[k] or st["probs"][k][1:].max() >= MCFG["tile_unc_ratio"] * min(CAL_FIRE["scene"]["tau"].values())]
        probs = (np.array(st["probs"]) if st is not None else np.zeros((n * n, 3), np.float32))
        if idx:
            probs[idx] = softmax_np(s.fire(to_tensor(np.stack(tiles_of(rgb, idx))).numpy())[0] / CAL_FIRE["scene"]["T"])
        if gate: s.cam[camera] = dict(gray=gray.copy(), probs=probs, k=(st["k"] + 1) if st else 1)
        return probs, len(idx)
    def __call__(s, gray, rgb, camera="CAM-SYN", t=0.0, gate=None):
        gate = MCFG["tile_gate"] if gate is None else gate
        tm = {}; t0 = time.perf_counter()
        raw = torch.from_numpy(s.det(gray[None, None].astype(np.float32))[0][0]); dets = detections(raw, BEST_T)
        P, H, Fk, rest = soft_symbolic_filter(dets, BEST_TAU); tm["detector_ms"] = (time.perf_counter() - t0) * 1e3; t1 = time.perf_counter()
        cand = P + rest; states = []
        if cand:
            lg = split_logits(torch.from_numpy(s.ppe(to_tensor(np.stack([crop_rgb(rgb, d["box"], MCFG["ppe_hw"]) for d in cand])).numpy())[0]), PPE_HEADS)
            for i in range(len(cand)):
                pr = {k: softmax_np(lg[k][i].numpy() / CAL_PPE[k]["T"]) for k in PPE_HEADS}
                states.append({k: ppe_state(pr[k], CAL_PPE[k], PPE_HEADS[k]) for k in PPE_HEADS} | {f"p_{k}": pr[k].round(3).tolist() for k in PPE_HEADS})
        for d, st in zip(rest, states[len(P):]):          # neuro-symbolic support: a hi-vis vest is worn by a person
            if st["vest"] == "yes": d["boosted"] = "vest"; P.append(d); states.insert(len(P) - 1, st)
        states = states[:len(P)]; tm["ppe_ms"] = (time.perf_counter() - t1) * 1e3; t2 = time.perf_counter()
        tl, n_tiles = s._tile_probs(gray, rgb, camera, gate)
        n = NWIN; tiles = {(k // n, k % n): tile_state(p) for k, p in enumerate(tl)}
        tm["tiles_ms"] = (time.perf_counter() - t2) * 1e3; t3 = time.perf_counter()
        kept = P + H + Fk
        objs = [(f"{CFG['classes'][d['cls']][0].lower()}{k}", d["cls"], tuple(int(v) for v in d["box"])) for k, d in enumerate(kept)]
        ppe = {objs[k][0]: dict(states[k]) for k in range(len(P))}
        rescued = {objs[k][0] for k in range(len(P)) if kept[k].get("boosted")}
        frame, unc = build_merged_frame(objs, ppe, tiles, camera, t, rescued); dec = route(frame, unc)
        tm["symbolic_ms"] = (time.perf_counter() - t3) * 1e3; tm["total_ms"] = (time.perf_counter() - t0) * 1e3
        return dict(objects={o[0]: dict(cls=CFG["classes"][o[1]], box=list(o[2]), score=round(kept[k]["score"], 3),
                                        **{x: kept[k][x] for x in ("boosted", "orphan") if x in kept[k]}) for k, o in enumerate(objs)},
                    ppe=ppe, tiles={f"r{r}c{c}": v for (r, c), v in tiles.items() if v["state"] != "none"},
                    uncertain_facts=[dict(fact=list(u["f"]), kind=u["kind"], point=u["point"], policy=u["policy"]) for u in unc],
                    rescued=sorted(rescued), tiles_classified=n_tiles, decision=dec, timing=tm)
PIPE = MergedPipeline()

# ---- 12g. evaluation: ground truth = rules on TRUE attributes (occluded PPE still counts) ---------------
def gt_merged_alerts(img): return gt_alerts_from_extra(XTRA[id(img)])
def gt_alerts_from_extra(ex):
    objs = [(f"p{k}", P_, p["box"]) for k, p in enumerate(ex["persons"])] + [(f"f{k}", F_, b) for k, b in enumerate(ex["forklifts"])]
    fr = iogp_frame(objs); fr.pop("_certs"); objects = fr["objects"] + [dict(z) for z in DECK_ZONES]; facts = list(fr["facts"])
    for k, p in enumerate(ex["persons"]):
        if p["hardhat"]: objects.append({"id": f"hh{k}", "class": "hardhat"}); facts.append(["wear", f"p{k}", f"hh{k}"])
        if p["vest"]: objects.append({"id": f"v{k}", "class": "hi_vis_vest"}); facts.append(["wear", f"p{k}", f"v{k}"])
        if p.get("goggles"): objects.append({"id": f"g{k}", "class": "goggles"}); facts.append(["wear", f"p{k}", f"g{k}"])
    n = ex["tiles"].shape[0]
    for r in range(n):
        for c in range(n):
            if ex["tiles"][r, c]:
                oid = f"t{r}{c}"; objects.append({"id": oid, "class": "flame" if ex["tiles"][r, c] == 1 else "smoke"}); facts.append(["in", oid, "Deck-All"])
    return {r for r, _ in iogp_eval_frame(dict(t=0.0, camera="CAM-SYN", objects=objects, facts=facts), MERGED_RULES)}

EV = {k: dict(y=[], ns=[], merged=[], certain=[], deferred=[], hold=[], point=[]) for k in M_ALERTS}; TIMES = []; N_RESCUED = []
OVd = OVM["det"][PREC["det"]]
for img, _ in test_set:
    ex = XTRA[id(img)]; gt = gt_merged_alerts(img)
    ns = ns_alerts_from_raw(OVd(img[None, None].astype(np.float32))[0][0])           # NS notebook alone (gray, hard filter)
    out = PIPE(img, ex["rgb"], gate=False); d = out["decision"]; TIMES.append(out["timing"]); N_RESCUED.append(len(out["rescued"]))
    for k in M_ALERTS:
        e = EV[k]; e["y"].append(k in gt); e["ns"].append(k in ns if k in ALERTS else None)
        e["merged"].append(any(r == k for r, _ in d["raised"]))
        e["deferred"].append(any(r == k for r, _ in d["deferred"]))
        e["hold"].append(any(r == k for r, _ in d["certain"]))          # policy 'hold': alert only when certain
        e["point"].append(any(r == k for r, _ in d["point"]))           # no routing: uncertain facts at point value
MREP = dict(rules={}, ppe_crop_mcc_test=mcc_heads(ov_logits(OVM["ppe"][PREC["ppe"]], ppe_te[0]), ppe_te[1], PPE_HEADS),
            tile_mcc_test=mcc_heads(ov_logits(OVM["fire"][PREC["fire"]], fire_te[0]), fire_te[1], FIRE_HEADS),
            precision=PREC, bench=BENCH, policy=MCFG["policy"])
print("\n=== MERGED vs NS-only — frame-level MCC on held-out test (GT = rules on true attributes) ===")
print(f"{'rule':14s} {'policy':7s} {'prev':>5s} {'NS-only':>8s} {'merged':>8s} {'certain%':>9s} {'MCC certain':>12s} {'err cert/defer':>15s}")
for k in M_ALERTS:
    e = EV[k]; y = np.array(e["y"]); m = np.array(e["merged"]); dfr = np.array(e["deferred"]); c_ = ~dfr
    ns_m = mcc(y, np.array(e["ns"], bool))[0] if k in ALERTS else None
    r = dict(prevalence=float(y.mean()), mcc_ns_only=ns_m, mcc_merged=mcc(y, m)[0], certain_fraction=float(c_.mean()),
             mcc_certain=mcc(y[c_], m[c_])[0] if c_.any() else None,
             errors_certain=int((y[c_] != m[c_]).sum()), errors_deferred=int((y[dfr] != m[dfr]).sum()))
    MREP["rules"][k] = r
    print(f"{k:14s} {MCFG['policy'].get(k,'hold'):7s} {r['prevalence']:5.2f} {('%.3f' % ns_m) if ns_m is not None else '   n/a':>8s} "
          f"{r['mcc_merged']:8.3f} {100*r['certain_fraction']:8.1f}% {('%.3f' % r['mcc_certain']) if r['mcc_certain'] is not None else 'n/a':>12s} "
          f"{r['errors_certain']:7d}/{r['errors_deferred']:<7d}")
print("\n=== Diagnostics: where do the errors come from? ===")
print(f"{'rule':14s} {'certain errs':>12s} {'same as NS-only':>16s} {'MCC config':>10s} {'MCC hold':>9s} {'MCC point':>10s}")
for k in M_ALERTS:
    e = EV[k]; y = np.array(e["y"]); m = np.array(e["merged"]); c_ = ~np.array(e["deferred"])
    errc = c_ & (y != m)
    same = int((errc & (np.array(e["ns"], bool) == m)).sum()) if k in ALERTS else None
    pol = {p: mcc(y, np.array(e[p] if p != "raise" else e["merged"], bool))[0] for p in ("raise", "hold", "point")}
    MREP["rules"][k].update(certain_errors_same_as_ns=same, mcc_policy_raise=pol["raise"], mcc_policy_hold=pol["hold"], mcc_policy_point=pol["point"])
    print(f"{k:14s} {int(errc.sum()):12d} {str(same) if same is not None else 'n/a':>16s} {pol['raise']:10.3f} {pol['hold']:9.3f} {pol['point']:10.3f}")
print("(certain errors identical to NS-only = detector errors: missed or false boxes, which jitter certificates cannot detect)")
print("PPE crop MCC (test, GT boxes):", {k: round(v, 3) for k, v in MREP["ppe_crop_mcc_test"].items()},
      "| tile MCC:", {k: round(v, 3) for k, v in MREP["tile_mcc_test"].items()})
tt = {k: float(np.mean([t_[k] for t_ in TIMES])) for k in TIMES[0]}; MREP["timing_ms_mean"] = tt
MREP["rescued_persons_per_frame"] = float(np.mean(N_RESCUED))
print(f"rescued (existence-uncertain) persons: {np.mean(N_RESCUED):.2f}/frame in {100*np.mean(np.array(N_RESCUED)>0):.1f}% of frames")
print("per-frame CPU time, every tile classified (ms, mean): " + ", ".join(f"{k[:-3]}={v:.2f}" for k, v in tt.items()) + f"  -> {1000/tt['total_ms']:.0f} fps")
# motion gate on a fixed camera: each test scene held for 10 frames with sensor noise (+ a full refresh every N frames)
GT_ = []
for img, _ in test_set[:30]:
    rgb = XTRA[id(img)]["rgb"]
    for f_ in range(10):
        nz = np.random.default_rng(f_).normal(0, 0.01, img.shape).astype(np.float32)
        GT_.append(PIPE(np.clip(img + nz, 0, 1), np.clip(rgb + nz[..., None], 0, 1), camera=f"gate{id(img)}", gate=True))
tg = {k: float(np.mean([o["timing"][k] for o in GT_])) for k in GT_[0]["timing"]}
MREP["timing_ms_mean_gated"] = tg; MREP["tiles_per_frame_gated"] = float(np.mean([o["tiles_classified"] for o in GT_]))
print(f"with tile motion gate (static camera, {MREP['tiles_per_frame_gated']:.1f}/16 tiles per frame): "
      + ", ".join(f"{k[:-3]}={v:.2f}" for k, v in tg.items()) + f"  -> {1000/tg['total_ms']:.0f} fps")

# ---- 12h. Lean 4: soundness of three-valued routing (kernel only, no Mathlib) ---------------------------
ROUTING_LEAN = r"""/-! # Uncertain routing (VG360 merged pipeline)
A fact is `t`, `f` or `u` (uncertain: jitter below the certificate radius, an occluded or conflicting
PPE reading, or a tile between the uncertain and alarm thresholds). Rule antecedents are evaluated in
Kleene logic. A decision is CERTAIN iff its value is not `u`; this file proves that a certain value
equals the Boolean outcome for every completion of the uncertain facts, and that the two policies
behave as documented. Kernel only: `decide`, `rfl`, core `Nat` lemmas. -/
inductive Tri | t | f | u deriving DecidableEq, Repr
namespace Tri
def and : Tri → Tri → Tri
  | f, _ => f
  | _, f => f
  | t, t => t
  | _, _ => u
def not : Tri → Tri
  | t => f
  | f => t
  | u => u
def ofBool : Bool → Tri
  | true => t
  | false => f
/-- `refines b x` : the Boolean `b` is one completion of the three-valued `x`. -/
def refines : Bool → Tri → Bool
  | _, u => true
  | true, t => true
  | false, f => true
  | _, _ => false
def all : List Tri := [t, f, u]
end Tri
open Tri

/-- HELMET_RA / VEST_RA antecedent: in(W,Z) ∧ ¬wear(W,X). -/
def ppeRule (i w : Tri) : Tri := Tri.and i (Tri.not w)
/-- NEAR_FORKLIFT / FIRE_DECK antecedent: a single positive fact. -/
def hazardRule (n : Tri) : Tri := n

/-- Certain ⇒ every completion agrees (checked exhaustively over all 36 cases). -/
theorem ppe_certain_sound :
    (Tri.all.all fun i => Tri.all.all fun w => [true, false].all fun x => [true, false].all fun y =>
      !(refines x i && refines y w && (ppeRule i w != u)) || (ofBool (x && !y) == ppeRule i w)) = true := by
  decide

/-- Uncertain ⇒ both outcomes are reachable, so deferring is necessary (no sound certain answer exists). -/
theorem ppe_uncertain_ambiguous :
    (Tri.all.all fun i => Tri.all.all fun w =>
      !(ppeRule i w == u) ||
      (([true, false].any fun x => [true, false].any fun y => refines x i && refines y w && (x && !y))
       && ([true, false].any fun x => [true, false].any fun y => refines x i && refines y w && !(x && !y)))) = true := by
  decide

/-- hold policy: an uncertain `wear` fact is resolved to `true`, so a PPE alert never fires on it. -/
theorem hold_policy_silent (inZone : Bool) : (inZone && !true) = false := by
  cases inZone <;> rfl

/-- raise policy: an uncertain hazard fact is resolved to `true`, so the hazard alert fires (fail-safe). -/
theorem raise_policy_fires : hazardRule (ofBool true) = t := rfl

/-- Cascade recall (fixed point ×1000): an AND cascade never beats its weakest stage. -/
theorem cascade_recall (r1 r2 : Nat) (h1 : r1 ≤ 1000) (h2 : r2 ≤ 1000) :
    r1 * r2 ≤ r1 * 1000 ∧ r1 * r2 ≤ 1000 * r2 :=
  ⟨Nat.mul_le_mul (Nat.le_refl r1) h2, Nat.mul_le_mul h1 (Nat.le_refl r2)⟩
"""
_rlp = os.path.join(OUT, "MergedRouting.lean"); open(_rlp, "w").write(ROUTING_LEAN)
MREP["routing_lean"] = check_lean_file(_rlp, timeout=600)
print("Lean MergedRouting.lean:", MREP["routing_lean"]["status"])
if MREP["routing_lean"]["status"] == "FAILED": print(MREP["routing_lean"]["log"])
json.dump(sanitize(MREP), open(os.path.join(OUT, "merged_report.json"), "w"), indent=2)
print(f"merged stage done in {time.time()-t_m:.0f}s")


# ============================================================================
# 12i. EXPORT for the Rust inference crates (github.com/dhaneshkk/muti-modal)
#      bundle/  : OpenVINO IR (the precision chosen above), bundle.json (schema vg360-bundle/v1:
#                 calibration, geometry, routing policy, zones, camera-pipeline parameters), config.json
#                 (the merged iogp-alert-rules/v1 rule set)
#      golden/  : end-to-end parity vectors — PNG frames + what this notebook's MergedPipeline decides on
#                 them; `VG360_BUNDLE=<dir> cargo test -p vg360-engine` replays them through the Rust pipeline
#      Copy bundle/ to the deployment box and run:  vg360-server serve --bundle bundle/
# ============================================================================
CCFG = dict(W=768, H=448, fps=5.0, n_seq=3 if QUICK else 12, seq_len=20 if QUICK else 40,
            n_persons=(3, 7), p_forklift=0.8, p_fire=0.3, p_smoke=0.3, n_pipes=(1, 4), p_still=0.35,
            motion_tile=32, motion_thr=0.02, full_every=10, overlap=48, look_every=1, hold=10,
            regions_most=10, regions_margin=0.5, regions_full_share=0.5, ppe_every=5, tile_full_every=25,
            tile_every=5)   # fire/smoke tiles: once a second at 5 fps (FIRE_DECK needs 1 s), refresh spread round-robin
BUNDLE_DIR = os.path.join(OUT, "bundle"); GOLDEN_DIR = os.path.join(BUNDLE_DIR, "golden")
os.makedirs(GOLDEN_DIR, exist_ok=True)
_files = {"det": "detector_gray", "ppe": "ppe", "fire": "fire"}
for _k, _base in _files.items():
    for _ext in (".xml", ".bin"):
        shutil.copy(os.path.join(OUT, f"{_base}_{PREC[_k]}{_ext}"), os.path.join(BUNDLE_DIR, f"{_base}_{PREC[_k]}{_ext}"))
json.dump(sanitize(MERGED_CFG), open(os.path.join(BUNDLE_DIR, "config.json"), "w"), indent=1)
# ---- phone possession (PHONE_RA): YOLOMIT wholebody28 hands + PPC from PINTO0309/PPC's releases (MIT), pinned by
#      SHA-256. The Rust camera pipeline runs the hand detector every `every` frames on the colour frame, PPC on
#      2.5x hand crops, and gives the scored-choice bridge one answer per person (phone_in_hand / no_phone); a
#      person with no visible hand gets none (the bridge holds the last confident answer for hold_seconds,
#      then suppresses). tau 0.5 is PPC's own threshold until a site tunes it (`vg360-server tune-scored`).
PHONE_MODELS = {"yolomit_t_wholebody28_1x3x480x640.onnx": "e6e303752f94163f6f96dcbb9f3713e695221327982711f206557935f728e581",
                "ppc_s_48x48.onnx": "cb29a961e399612be776ae5dbb73e6f15081047241e9b53306f079cbae64d302"}
PHONE_JSON = None
if PHONE:
    import hashlib, urllib.request
    def _sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
    for _f, _want in PHONE_MODELS.items():
        _p = os.path.join(BUNDLE_DIR, _f)
        if not os.path.exists(_p) or _sha(_p) != _want:
            urllib.request.urlretrieve(f"https://github.com/PINTO0309/PPC/releases/download/onnx/{_f}", _p)
        assert _sha(_p) == _want, f"{_f}: SHA-256 {_sha(_p)} is not the pinned {_want}"
    _phone_every = CCFG["ppe_every"]
    json.dump(dict(schema="vg360-scored/v1",
                   questions=[{"id": "phone", "relation": "hold", "class": "phone", "present": "phone_in_hand",
                               "absent": "no_phone", "abstain": [], "min_confidence_bp": 5000,
                               # the hand detector runs every `every` frames: hold a confident answer across the gap
                               "hold_seconds": round(1.5 * _phone_every / CCFG["fps"], 3),
                               "on_abstain": "suppress", "default_tau_bp": 5000}],
                   bindings=[{"rule": "PHONE_RA", "question": "phone"}]),
              open(os.path.join(BUNDLE_DIR, "scored.json"), "w"), indent=1)
    PHONE_JSON = dict(hand_model="yolomit_t_wholebody28_1x3x480x640.onnx", hand_hw=[480, 640], classes=28, hand_class=23,
                      hand_score=0.35, hand_nms_iou=0.45, ppc_model="ppc_s_48x48.onnx", ppc_hw=[48, 48],
                      crop_expansion=2.5, every=_phone_every, scored="scored.json", question="phone",
                      present="phone_in_hand", absent="no_phone", model_id="ppc_s_48x48", sha256=PHONE_MODELS)
    print(f"phone path bundled: {list(PHONE_MODELS)} (hand detector every {_phone_every} frames)")
os.makedirs(os.path.join(BUNDLE_DIR, "proofs"), exist_ok=True)      # the Lean files this run checked (per-run certificates)
for _lf in ("NSYolox.lean", "AdapterCerts.lean", "RelCerts.lean", "MergedRouting.lean"):
    if os.path.exists(os.path.join(OUT, _lf)): shutil.copy(os.path.join(OUT, _lf), os.path.join(BUNDLE_DIR, "proofs", _lf))
BUNDLE_JSON = dict(
    schema="vg360-bundle/v1", classes=CFG["classes"],
    det=dict(model=f"detector_gray_{PREC['det']}.xml", img=CFG["img"], strides=CFG["strides"], T=float(BEST_T),
             tau=[float(BEST_TAU[c]) for c in range(C)], min_score=0.05, nms_iou=0.5, boost_ratio=CFG["boost_ratio"],
             precision=PREC["det"]),
    ppe=dict(model=f"ppe_{PREC['ppe']}.xml", hw=list(MCFG["ppe_hw"]), cal=CAL_PPE, heads=list(PPE_HEADS)),
    fire=dict(model=f"fire_{PREC['fire']}.xml", hw=list(MCFG["tile_hw"]), cal=CAL_FIRE["scene"],
              tile=CFG["tile"], tile_stride=CFG["tile_stride"]),
    geometry=dict(px_per_metre=PX_PER_METRE, near_m=NEAR_M, jitter_px=JITTER_PX, calib_eps_m=CALIB_EPS_M),
    routing=dict(policy=MCFG["policy"], route_cap=MCFG["route_cap"], orphan_penalty=MCFG["orphan_penalty"],
                 tile_unc_ratio=MCFG["tile_unc_ratio"], rescued_existence_uncertain=MCFG["rescued_existence_uncertain"]),
    zones=[dict(id=z["id"], noun=z["zone"], poly=[list(p) for p in z["poly"]]) for z in SITE_ZONES],
    deck_zones=DECK_ZONES,
    frame=dict(tile_gate=MCFG["tile_gate"], tile_motion_thr=MCFG["tile_motion_thr"], tile_full_every=MCFG["tile_full_every"]),
    camera=dict(motion_tile=CCFG["motion_tile"], motion_thr=CCFG["motion_thr"], full_every=CCFG["full_every"],
                overlap=CCFG["overlap"], look_every=CCFG["look_every"], hold=CCFG["hold"], regions_most=CCFG["regions_most"],
                regions_margin=CCFG["regions_margin"], regions_full_share=CCFG["regions_full_share"],
                ppe_every=CCFG["ppe_every"], tile_every=CCFG["tile_every"], tile_full_every=CCFG["tile_full_every"], zones=[]),
    config="config.json",
    **({"phone": PHONE_JSON} if PHONE_JSON else {}),
    metrics=dict(precision=PREC, bench=BENCH, ppe_crop_mcc_test=MREP.get("ppe_crop_mcc_test"),
                 rules=MREP.get("rules"), lean=dict(ns=LEAN_REPORT.get("status"), routing=MREP["routing_lean"]["status"])))
json.dump(sanitize(BUNDLE_JSON), open(os.path.join(BUNDLE_DIR, "bundle.json"), "w"), indent=1)
# ---- validation.json: per-rule MCC on the held-out test (12g), for the Rust approval + MCC gate. A rule
# raises alarms only when approved in iogp-editor (four-eyes) AND its MCC clears the floor of its severity
# (critical 0.85 / high 0.75 / else 0.60). Site-scored rules (EDGE, LIFT, FALL, PHONE_RA) are not scored here.
def _tier(sev): return {"critical": ("P1", 0.85), "high": ("P2", 0.75)}.get(sev, ("P3", 0.60))
_val = {}
for _k in M_ALERTS:
    _y = np.array(EV[_k]["y"], bool); _m = np.array(EV[_k]["merged"], bool)
    _sev = next(r["alert"]["severity"] for r in MERGED_RULES if r["id"] == _k); _tr, _fl = _tier(_sev)
    _val[_k] = dict(id=_k, severity=_sev, tier=_tr, floor=_fl, mcc=MREP["rules"][_k]["mcc_merged"],
                    cm=[int((_y & _m).sum()), int((~_y & _m).sum()), int((_y & ~_m).sum()), int((~_y & ~_m).sum())])
json.dump(sanitize(dict(config="config.json", rules=_val, validated_on=f"notebook held-out synthetic test, {len(EV[M_ALERTS[0]]['y'])} frames (QUICK={QUICK}); per-frame alert MCC of the merged system vs rules on true attributes")),
          open(os.path.join(BUNDLE_DIR, "validation.json"), "w"), indent=1)

# ---- golden: the deployed pipeline (OpenVINO IR, the chosen precision) on test scenes, gate off ----
def _png(path, u8):
    Image.fromarray(u8).save(path)
def _lum32(rgb01):             # BT.601, float32, left-to-right: the Rust pipeline's `imageops::luma`
    return (0.299 * rgb01[..., 0] + 0.587 * rgb01[..., 1] + 0.114 * rgb01[..., 2]).astype(np.float32)
_golden = []
PIPE_B = MergedPipeline()      # the same pipeline on the EXPORTED files, compiled as the Rust engine compiles them
PIPE_B.det, PIPE_B.ppe, PIPE_B.fire = [core.compile_model(os.path.join(BUNDLE_DIR, BUNDLE_JSON[k]["model"]), "CPU",
                                       {"PERFORMANCE_HINT": "LATENCY"}) for k in ("det", "ppe", "fire")]
for _k, (_img, _) in enumerate(test_set[: (12 if QUICK else 60)]):
    _u8 = (XTRA[id(_img)]["rgb"] * 255).astype(np.uint8); _rgb = _u8.astype(np.float32) / 255.0
    _png(os.path.join(GOLDEN_DIR, f"frame_{_k:03d}.png"), _u8)
    _o = PIPE_B(_lum32(_rgb), _rgb, camera=f"G{_k}", t=0.0, gate=False)
    _d = _o["decision"]
    _golden.append(dict(
        png=f"frame_{_k:03d}.png",
        objects=[dict(id=i, cls=v["cls"], box=v["box"], score=v["score"], boosted=v.get("boosted"), orphan=bool(v.get("orphan")))
                 for i, v in _o["objects"].items()],
        ppe={i: dict(hardhat=v["hardhat"], vest=v["vest"], goggles=v.get("goggles"), helmet_fused=v.get("helmet_fused")) for i, v in _o["ppe"].items()},
        tiles={k: dict(cls=v["cls"], state=v["state"]) for k, v in _o["tiles"].items()},
        uncertain=[dict(fact=u["fact"], kind=u["kind"], point=u["point"], policy=u["policy"]) for u in _o["uncertain_facts"]],
        rescued=_o["rescued"],
        decision={k: sorted([list(x) for x in _d[k]]) for k in ("raised", "certain", "point", "deferred", "held", "fail_safe")},
        runtime_facts=_d["runtime_frame"]["facts"]))
json.dump(sanitize(dict(schema="vg360-golden-e2e/v1", frames=_golden)), open(os.path.join(GOLDEN_DIR, "e2e.json"), "w"), indent=1)
_zip = shutil.make_archive(os.path.join(OUT, "vg360_bundle"), "zip", BUNDLE_DIR)
print(f"\n=== 12i. bundle for the Rust crates: {BUNDLE_DIR} ({len(_golden)} golden frames) -> {_zip}")
print("    deploy:  vg360-server serve --bundle bundle/   |   parity:  VG360_BUNDLE=bundle cargo test -p vg360-engine")

# ============================================================================
# 14. CASCADE AT REALISTIC RESOLUTION + ByteTrack + Rust decode/NMS (tamserve-boxes)
#     768x448 camera frames (a 1080p stream decoded with 2.4x hardware scaling: workers stay 28-44 px tall,
#     the detector's training scale). Per camera-frame:
#       tile delta (32-px tiles, gray) -> moved boxes -> tamserve-boxes tracker.rs step_regions:
#         squares (regions.rs) around what moved + what is followed, a whole-frame look every N frames,
#         ByteTrack association + Kalman (kalman.rs) -> track ids that persist across frames
#       every look is cut into 128x128 crops at FULL resolution (48 px overlap >= largest object),
#       inferred in one OpenVINO batch, decoded + NMS-ed in Rust (MiniYOLOX head), joined with regions::join
#     -> colour PPE per TRACK (cached) + gated colour tiles -> fusion -> routing -> iogp-runtime (per camera)
#     Latency is reported twice: detector per 128x128 region, and the full pipeline per camera-frame.
# ============================================================================
t_c = time.time()
# CCFG is defined in 12i (exported into bundle.json as the Rust camera pipeline's parameters)
TSB_REPO = "https://github.com/dhaneshkk/tamserve-boxes"
TSB_DIR = os.environ.get("TSB_DIR", os.path.join(OUT, "tamserve-boxes"))
RS_LIB = r"""//! vg360-cascade: C ABI over tamserve-boxes' own `tracker.rs` (ByteTrack + Kalman between looks),
//! `kalman.rs` and `regions.rs` (Frigate-style squares), compiled from the cloned repo, plus the
//! MiniYOLOX head decoder and per-class NMS. OpenVINO inference is a callback (the notebook's IR);
//! in tamserve-boxes proper it is `Detector` (openvino crate) and this decoder replaces `Head::decode`.
#![allow(dead_code)]
#[path = "@TSB@/src/kalman.rs"] mod kalman;
#[path = "@TSB@/src/regions.rs"] pub mod regions;
#[path = "@TSB@/src/tracker.rs"] mod tracker;

use std::collections::HashMap;
use std::time::Instant;
use regions::{Regions, Square};
use tracker::{BoxTracker, LookEvery, TrackerOptions};

// ---- crate-root items tracker.rs / regions.rs / kalman.rs use (same definitions as tamserve-boxes' lib.rs) ----
pub type BBox = [f32; 4];
#[derive(Debug)]
pub enum Error { Invalid(String), OpenVino(String) }
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Clone, Copy, Debug)]
pub struct GrayFrame<'a> { pub pixels: &'a [u8], pub width: usize, pub height: usize, pub stride: usize }
impl<'a> GrayFrame<'a> {
    pub fn new(pixels: &'a [u8], width: usize, height: usize) -> Result<Self> { Self::with_stride(pixels, width, height, width) }
    pub fn with_stride(pixels: &'a [u8], width: usize, height: usize, stride: usize) -> Result<Self> {
        if width == 0 || height == 0 || stride < width || pixels.len() < stride * (height - 1) + width {
            return Err(Error::Invalid(format!("bad {width}x{height} frame")));
        }
        Ok(GrayFrame { pixels, width, height, stride })
    }
    #[inline] pub(crate) fn row(&self, y: usize) -> &'a [u8] { &self.pixels[y * self.stride..y * self.stride + self.width] }
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Finds { pub boxes: Vec<BBox>, pub scores: Vec<f32>, pub labels: Vec<usize> }
impl Finds { pub fn len(&self) -> usize { self.boxes.len() } pub fn is_empty(&self) -> bool { self.boxes.is_empty() } }
#[derive(Clone, Debug, PartialEq)]
pub struct Found { pub bbox: BBox, pub score: f32, pub label: String }
pub trait Detect { fn names(&self) -> &[String]; fn detect(&mut self, frames: &[GrayFrame]) -> Result<Vec<Finds>>; }
#[inline]
pub(crate) fn iou(a: &BBox, b: &BBox) -> f32 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = w * h;
    let area = |x: &BBox| (x[2] - x[0]).max(0.0) * (x[3] - x[1]).max(0.0);
    inter / (area(a) + area(b) - inter).max(1e-9)
}
/// Stand-in for tamserve-boxes' OpenVINO `Detector` (only `from_model` names it).
pub struct Detector;
pub struct DetectorOptions;
impl Detector { pub fn new(_m: impl AsRef<std::path::Path>, _o: DetectorOptions) -> Result<Detector> { Err(Error::Invalid("callback detector only".into())) } }
impl Detect for Detector { fn names(&self) -> &[String] { &[] } fn detect(&mut self, _f: &[GrayFrame]) -> Result<Vec<Finds>> { Ok(Vec::new()) } }

// ---- MiniYOLOX head: decode + per-class greedy NMS (the notebook's decode()/nms(), step for step) ----
pub struct Head { size: usize, nc: usize, t: f32, min_score: f32, iou_thr: f32, cells: Vec<(f32, f32, f32)> }
impl Head {
    fn decode(&self, raw: &[f32]) -> Finds {
        let row = 5 + self.nc;
        let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
        let mut cand: Vec<(BBox, f32, usize)> = Vec::new();
        for (a, r) in raw.chunks_exact(row).enumerate() {
            let obj = sig(r[4] / self.t);
            let (gx, gy, s) = self.cells[a];
            let mut bx: Option<BBox> = None;
            for c in 0..self.nc {
                let sc = obj * sig(r[5 + c] / self.t);
                if sc > self.min_score {
                    let b = *bx.get_or_insert_with(|| {
                        let cx = (gx + 0.5 + r[0].tanh() * 1.5) * s;
                        let cy = (gy + 0.5 + r[1].tanh() * 1.5) * s;
                        let w = r[2].clamp(-4.0, 4.0).exp() * s;
                        let h = r[3].clamp(-4.0, 4.0).exp() * s;
                        [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]
                    });
                    cand.push((b, sc, c));
                }
            }
        }
        cand.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut out = Finds::default();
        let mut gone = vec![false; cand.len()];
        for i in 0..cand.len() {
            if gone[i] { continue; }
            for j in i + 1..cand.len() {
                if !gone[j] && cand[j].2 == cand[i].2 && iou(&cand[i].0, &cand[j].0) > self.iou_thr { gone[j] = true; }
            }
            out.boxes.push(cand[i].0); out.scores.push(cand[i].1); out.labels.push(cand[i].2);
        }
        out
    }
}

pub type Callback = extern "C" fn(n: i32, pixels: *const u8, out: *mut f32) -> i32;

/// `Detect` for tamserve-boxes' tracker: frames (whole frames or region squares) are cut into
/// model-size crops at FULL resolution (overlapping windows when larger than the model input),
/// inferred in one batch through the callback, decoded here, and joined with `regions::join`.
pub struct CbDetector { pub head: Head, pub cb: Option<Callback>, names: Vec<String>, overlap: usize,
                        pub crops: usize, pub det_ns: u128, pub dec_ns: u128 }
fn windows(extent: usize, size: usize, stride: usize) -> Vec<usize> {
    if extent <= size { return vec![0]; }
    let mut v = Vec::new(); let mut x = 0;
    while x + size < extent { v.push(x); x += stride; }
    v.push(extent - size); v.dedup(); v
}
impl CbDetector {
    fn infer(&mut self, crops: &[u8], n: usize) -> Result<Vec<Finds>> {
        let cb = self.cb.ok_or_else(|| Error::Invalid("no callback set".into()))?;
        let per = self.head.cells.len() * (5 + self.head.nc);
        let mut raw = vec![0f32; n * per];
        let t0 = Instant::now();
        if cb(n as i32, crops.as_ptr(), raw.as_mut_ptr()) != 0 { return Err(Error::OpenVino("callback failed".into())); }
        self.det_ns += t0.elapsed().as_nanos();
        let t1 = Instant::now();
        let s = self.head.size as f32;
        let out = (0..n).map(|i| {
            let mut f = self.head.decode(&raw[i * per..(i + 1) * per]);
            for b in f.boxes.iter_mut() { for v in b.iter_mut() { *v = v.clamp(0.0, s); } }
            f
        }).collect();
        self.dec_ns += t1.elapsed().as_nanos();
        Ok(out)
    }
}
impl Detect for CbDetector {
    fn names(&self) -> &[String] { &self.names }
    fn detect(&mut self, frames: &[GrayFrame]) -> Result<Vec<Finds>> {
        let size = self.head.size; let stride = size - self.overlap;
        let mut buf: Vec<u8> = Vec::new(); let mut plan: Vec<Vec<Square>> = Vec::new();
        for f in frames {
            let mut sq = Vec::new();
            for &y0 in &windows(f.height, size, stride) {
                for &x0 in &windows(f.width, size, stride) {
                    for y in 0..size { buf.extend_from_slice(&f.row(y0 + y)[x0..x0 + size]); }
                    sq.push([x0, y0, size]);
                }
            }
            plan.push(sq);
        }
        let n = plan.iter().map(|p| p.len()).sum::<usize>();
        if n == 0 { return Ok(Vec::new()); }
        self.crops += n;
        let mut finds = self.infer(&buf, n)?.into_iter();
        let t1 = Instant::now();
        let out = frames.iter().zip(&plan).map(|(f, sq)| {
            if sq.len() == 1 { return finds.next().unwrap_or_default(); }
            let parts: Vec<(Finds, Square)> = sq.iter().map(|&s| (finds.next().unwrap_or_default(), s)).collect();
            regions::join(&parts, f.width, f.height).0      // overlap >= largest object: cut finds are whole in a neighbour
        }).collect();
        self.dec_ns += t1.elapsed().as_nanos();
        Ok(out)
    }
}

pub struct Ctx { tracker: BoxTracker<CbDetector, u32>, regions: Option<Regions> }

/// params: [size, n_classes, T, min_score, iou_thr, overlap, look_every, hold, start, high,
///          use_regions, most, margin, full_share, n_strides, strides...]
#[no_mangle]
pub extern "C" fn vgc_new(p: *const f32, n: i32) -> *mut Ctx {
    let p = unsafe { std::slice::from_raw_parts(p, n as usize) };
    let size = p[0] as usize; let nc = p[1] as usize; let ns = p[14] as usize;
    let mut cells = Vec::new();
    for k in 0..ns {
        let s = p[15 + k] as usize; let g = size / s;
        for y in 0..g { for x in 0..g { cells.push((x as f32, y as f32, s as f32)); } }
    }
    let head = Head { size, nc, t: p[2], min_score: p[3], iou_thr: p[4], cells };
    let det = CbDetector { head, cb: None, names: (0..nc).map(|i| i.to_string()).collect(), overlap: p[5] as usize,
                           crops: 0, det_ns: 0, dec_ns: 0 };
    let regions = (p[10] > 0.5).then(|| Regions { size, most: p[11] as usize, margin: p[12], full_share: p[13] });
    let opts = TrackerOptions { look_every: LookEvery::All(p[6] as u32), hold: p[7] as u32, start: p[8], high: p[9],
                                regions: regions.clone() };
    match BoxTracker::new(det, opts) { Ok(tracker) => Box::into_raw(Box::new(Ctx { tracker, regions })), Err(_) => std::ptr::null_mut() }
}
#[no_mangle] pub extern "C" fn vgc_set_callback(c: *mut Ctx, cb: Callback) { unsafe { (*c).tracker.detector.cb = Some(cb); } }
#[no_mangle] pub extern "C" fn vgc_free(c: *mut Ctx) { if !c.is_null() { unsafe { drop(Box::from_raw(c)); } } }
#[no_mangle] pub extern "C" fn vgc_drop_camera(c: *mut Ctx, cam: u32) { unsafe { (*c).tracker.drop_camera(&cam); } }

/// One camera-frame. moved: n_moved boxes (x1,y1,x2,y2) of what changed; full=1 forces a whole-frame
/// (tiled, full-resolution) look. out rows: [id, x1, y1, x2, y2, score, class]. stats: [crops, detect_ms,
/// decode_join_ms, step_ms, looked]. Returns the number of rows, or -1.
#[no_mangle]
pub extern "C" fn vgc_step(c: *mut Ctx, cam: u32, px: *const u8, w: i32, h: i32, moved: *const f32, n_moved: i32,
                           full: i32, out: *mut f32, max_out: i32, stats: *mut f32) -> i32 {
    let ctx = unsafe { &mut *c };
    let (w, h) = (w as usize, h as usize);
    let pixels = unsafe { std::slice::from_raw_parts(px, w * h) };
    let mv: Vec<BBox> = (0..n_moved as usize).map(|i| unsafe { [*moved.add(4 * i), *moved.add(4 * i + 1), *moved.add(4 * i + 2), *moved.add(4 * i + 3)] }).collect();
    ctx.tracker.opts.regions = if full != 0 { None } else { ctx.regions.clone() };
    let d = &mut ctx.tracker.detector; d.crops = 0; d.det_ns = 0; d.dec_ns = 0;
    let frame = match GrayFrame::new(pixels, w, h) { Ok(f) => f, Err(_) => return -1 };
    let quiet_now = n_moved == 0 && full == 0;
    let t0 = Instant::now();
    let res = ctx.tracker.step_regions(&[(cam, frame)], &|_| quiet_now, &|_| mv.clone());
    let step_ns = t0.elapsed().as_nanos();
    let res: HashMap<u32, _> = match res { Ok(r) => r, Err(_) => return -1 };
    let d = &ctx.tracker.detector;
    unsafe {
        *stats = d.crops as f32; *stats.add(1) = d.det_ns as f32 / 1e6; *stats.add(2) = d.dec_ns as f32 / 1e6;
        *stats.add(3) = step_ns as f32 / 1e6; *stats.add(4) = (d.crops > 0) as i32 as f32;
    }
    let mut k = 0usize;
    if let Some(m) = res.get(&cam) {
        for (id, f) in m {
            if k >= max_out as usize { break; }
            let row = [*id as f32, f.bbox[0], f.bbox[1], f.bbox[2], f.bbox[3], f.score, f.label.parse::<f32>().unwrap_or(-1.0)];
            for (j, v) in row.iter().enumerate() { unsafe { *out.add(k * 7 + j) = *v; } }
            k += 1;
        }
    }
    k as i32
}

/// Decode + NMS only (for the equivalence check against the notebook's Python decoder).
/// out rows: [crop, x1, y1, x2, y2, score, class] (unclipped, as the Python decoder before rounding).
#[no_mangle]
pub extern "C" fn vgc_decode(c: *mut Ctx, raw: *const f32, n: i32, out: *mut f32, max_out: i32) -> i32 {
    let head = unsafe { &(*c).tracker.detector.head };
    let per = head.cells.len() * (5 + head.nc);
    let raw = unsafe { std::slice::from_raw_parts(raw, n as usize * per) };
    let mut k = 0usize;
    for i in 0..n as usize {
        let f = head.decode(&raw[i * per..(i + 1) * per]);
        for j in 0..f.len() {
            if k >= max_out as usize { return k as i32; }
            let row = [i as f32, f.boxes[j][0], f.boxes[j][1], f.boxes[j][2], f.boxes[j][3], f.scores[j], f.labels[j] as f32];
            for (q, v) in row.iter().enumerate() { unsafe { *out.add(k * 7 + q) = *v; } }
            k += 1;
        }
    }
    k as i32
}
"""

def canvas_zones(W, H):
    x1, y1, x2, y2 = int(0.55 * W), int(0.35 * H), int(0.97 * W), int(0.97 * H)
    return [make_zone("Deck-East", "restricted-area", [(x1, y1), (x2, y1), (x2, y2), (x1, y2)])]
class zones_as:
    """Swap the adapter's SITE_ZONES (module global) for a camera's own zones."""
    def __init__(s, zs): s.zs = zs
    def __enter__(s): s.old = list(SITE_ZONES); SITE_ZONES[:] = s.zs
    def __exit__(s, *a): SITE_ZONES[:] = s.old
CZONES = canvas_zones(CCFG["W"], CCFG["H"])

# ---- 14a. Rust: build vg360_cascade against tamserve-boxes' own tracker.rs / kalman.rs / regions.rs ----
class Cascade:
    lib = None
    CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float))
    @classmethod
    def build(cls):
        if not os.path.isdir(os.path.join(TSB_DIR, "src")):
            subprocess.run(["git", "clone", "-q", "--depth", "1", TSB_REPO, TSB_DIR], check=False)
        crate = os.path.join(OUT, "vg360_cascade"); os.makedirs(os.path.join(crate, "src"), exist_ok=True)
        open(os.path.join(crate, "src", "lib.rs"), "w").write(RS_LIB.replace("@TSB@", os.path.abspath(TSB_DIR)))
        open(os.path.join(crate, "Cargo.toml"), "w").write('[package]\nname = "vg360_cascade"\nversion = "0.1.0"\nedition = "2021"\n'
            '[lib]\ncrate-type = ["cdylib"]\n[profile.release]\nopt-level = 3\nlto = true\ncodegen-units = 1\n')
        cargo = shutil.which("cargo") or os.path.expanduser("~/.cargo/bin/cargo")
        if not os.path.exists(cargo) and os.path.isdir("/content"):
            subprocess.run("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal", shell=True)
        so = os.path.join(crate, "target", "release", "libvg360_cascade.so")
        if os.path.exists(cargo):
            r = subprocess.run([cargo, "build", "--release", "--offline"], cwd=crate, capture_output=True, text=True)
            if r.returncode != 0: print(r.stderr[-3000:])
        if not os.path.exists(so): return None
        L = ctypes.CDLL(so)
        L.vgc_new.restype = ctypes.c_void_p; L.vgc_new.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        L.vgc_set_callback.argtypes = [ctypes.c_void_p, cls.CB]; L.vgc_free.argtypes = [ctypes.c_void_p]
        L.vgc_drop_camera.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.vgc_step.restype = ctypes.c_int
        L.vgc_step.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
                               ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
                               ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        L.vgc_decode.restype = ctypes.c_int
        L.vgc_decode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        cls.lib = L; return so
    def __init__(s, det, use_regions=True):
        S = CFG["img"]; s.S = S; s.det = det
        s.min_score = CFG["boost_ratio"] * min(BEST_TAU.values()); s.high = min(BEST_TAU.values())
        p = [S, C, BEST_T, s.min_score, 0.5, CCFG["overlap"], CCFG["look_every"], CCFG["hold"], s.high, s.high,
             1.0 if use_regions else 0.0, CCFG["regions_most"], CCFG["regions_margin"], CCFG["regions_full_share"],
             len(CFG["strides"])] + list(CFG["strides"])
        arr = (ctypes.c_float * len(p))(*p); s.ctx = s.lib.vgc_new(arr, len(p))
        def _cb(n, px, out):
            try:
                x = np.ctypeslib.as_array(px, shape=(n * S * S,)).reshape(n, 1, S, S).astype(np.float32) / 255.0
                r = s.det(x)[0]; np.ctypeslib.as_array(out, shape=(r.size,))[:] = r.ravel(); return 0
            except Exception as e:
                print("detector callback:", e); return 1
        s._cb = s.CB(_cb); s.lib.vgc_set_callback(s.ctx, s._cb)
        s.out = (ctypes.c_float * (7 * 256))(); s.stats = (ctypes.c_float * 5)()
    def step(s, cam, gray_u8, moved, full):
        g = np.ascontiguousarray(gray_u8, np.uint8); H_, W_ = g.shape
        mv = np.ascontiguousarray(np.array(moved, np.float32).reshape(-1, 4))
        n = s.lib.vgc_step(s.ctx, cam, g.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), W_, H_,
                           mv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(mv), int(full), s.out, 256, s.stats)
        if n < 0: raise RuntimeError("vgc_step failed")
        rows = np.ctypeslib.as_array(s.out)[:7 * n].reshape(n, 7).copy()
        return rows, dict(crops=int(s.stats[0]), detect_ms=float(s.stats[1]), decode_join_ms=float(s.stats[2]),
                          step_ms=float(s.stats[3]), looked=bool(s.stats[4]))
    def decode(s, raw):
        raw = np.ascontiguousarray(raw, np.float32); out = (ctypes.c_float * (7 * 4096))()
        n = s.lib.vgc_decode(s.ctx, raw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(raw), out, 4096)
        return np.ctypeslib.as_array(out)[:7 * n].reshape(n, 7).copy()
    def drop(s, cam): s.lib.vgc_drop_camera(s.ctx, cam)

CASCADE_SO = Cascade.build() if RUN_CAMERA else None
print("\n=== Cascade (tamserve-boxes tracker.rs / kalman.rs / regions.rs + Rust decode/NMS):", CASCADE_SO or "BUILD FAILED", "===")
CREP = {}
if CASCADE_SO:
    DETC = OVM["det"][PREC["det"]]
    # ---- 14b. equivalence: Rust decode + NMS == the notebook's Python decode + NMS ----
    _probe = Cascade(DETC); _imgs = np.stack([i for i, _ in test_set[:100]])[:, None].astype(np.float32)
    _raw = DETC(_imgs)[0]; _rr = _probe.decode(_raw); mism = 0; nbox = 0
    for k in range(len(_raw)):
        py = {(d["cls"], tuple(int(v) for v in d["box"])) for d in detections(torch.from_numpy(_raw[k]), BEST_T, _probe.min_score)}
        rs_ = {(int(r[6]), tuple(int(v) for v in np.clip(np.round(r[1:5]), 0, CFG["img"] - 1))) for r in _rr[_rr[:, 0] == k]}
        mism += len(py ^ rs_); nbox += len(py)
    CREP["decode_equivalence"] = dict(frames=len(_raw), boxes=nbox, mismatches=mism)
    print(f"Rust decode+NMS vs Python: {nbox} boxes on {len(_raw)} frames, mismatches={mism}")
    MREP["regions_lean"] = check_lean_file(os.path.join(TSB_DIR, "proofs", "Regions.lean"), timeout=300) \
        if os.path.exists(os.path.join(TSB_DIR, "proofs", "Regions.lean")) else {"status": "MISSING"}
    print("Lean tamserve-boxes/proofs/Regions.lean (squares stay inside the frame):", MREP["regions_lean"]["status"])

# ---- 14c. synthetic CCTV sequences at camera resolution (moving workers, forklifts, pipes, fire/smoke) ----
def _draw_person(img, hue, x, y, w, h, a):
    hd = int(w * 0.8); cx = x + w / 2; torso_end = y + hd + int((h - hd) * 0.55); body = 0.44 if a["dim"] else 0.64
    img[y + hd:y + h, x:x + w] = body + a["rng"].normal(0, 0.02, (h - hd, w))
    hue[y + hd:torso_end, x:x + w] = a["torso"]; hue[torso_end:y + h, x:x + w] = HUE["trousers"]
    if a["vest"]:
        for sy in (y + hd + (torso_end - y - hd) // 3, y + hd + 2 * (torso_end - y - hd) // 3):
            img[sy, x:x + w] += 0.1; hue[sy, x:x + w] = HUE["neutral"]
    img[y + h - 2:y + h, x:x + w] = body - 0.1
    _disk(img, cx, y + hd / 2, w * 0.36, hd / 2, body + 0.06, hue=hue, col=a["skin"])
    if a.get("gog"):
        ey = int(y + hd * 0.45); gx0, gx1 = int(cx - w * 0.34), int(math.ceil(cx + w * 0.34))
        img[ey:ey + 2, gx0:gx1] = 0.2; hue[ey:ey + 2, gx0:gx1] = a["gogc"]
    if a["hat"]:
        r = w * 0.42; _disk(img, cx, y + r * 0.8, r, r * 0.8, 0.96, top_only=True, hue=hue, col=a["hatc"])
    return hd, torso_end

def make_sequence(seed):
    rng_ = np.random.default_rng(seed); W, H = CCFG["W"], CCFG["H"]; yy, xx = np.mgrid[0:H, 0:W]
    bg = (0.33 + 0.06 * np.sin(xx / rng_.uniform(5, 14) + rng_.uniform(0, 6)) + 0.05 * (yy / H) + rng_.normal(0, 0.03, (H, W))).astype(np.float32)
    for _ in range(rng_.integers(3, 9)): r = rng_.integers(0, H); bg[r:r + 1, :] += 0.12
    bgh = np.empty((H, W, 3), np.float32); bgh[:] = _pick(rng_, HUE["bg"]); bgh += rng_.normal(0, 0.03, (H, W, 3))
    pipes = []
    for _ in range(rng_.integers(*CCFG["n_pipes"])):
        L = int(rng_.integers(80, 220)); th = int(rng_.integers(8, 14)); x0 = int(rng_.integers(0, W - L)); y0 = int(rng_.integers(30, H - 40))
        pipes.append((x0, y0, x0 + L, y0 + th))
    agents = []
    for k in range(rng_.integers(*CCFG["n_persons"])):
        w, h = int(rng_.integers(10, 17)), int(rng_.integers(28, 44)); still = rng_.random() < CCFG["p_still"]
        ang = rng_.uniform(0, 2 * np.pi); sp = 0 if still else rng_.uniform(1.5, 4.0)
        vest = bool(rng_.random() < 0.5)
        agents.append(dict(kind="person", id=f"gp{k}", x=float(rng_.integers(2, W - w - 2)), y=float(rng_.integers(10, H - h - 2)), w=w, h=h,
                           vx=sp * np.cos(ang), vy=sp * np.sin(ang), hat=bool(rng_.random() < 0.55), vest=vest, dim=bool(rng_.random() < 0.3),
                           gog=bool(rng_.random() < 0.5), gogc=_pick(rng_, HUE["goggles"]),
                           skin=_pick(rng_, HUE["skin"]), torso=_pick(rng_, HUE["vest"] if vest else HUE["shirt"]), hatc=_pick(rng_, HUE["hat"]), rng=rng_))
    for k in range(rng_.integers(1, 3) if rng_.random() < CCFG["p_forklift"] else 0):
        w, h = int(rng_.integers(30, 42)), int(rng_.integers(20, 28)); sp = rng_.uniform(3, 6) * rng_.choice([-1, 1])
        horiz = rng_.random() < 0.6
        agents.append(dict(kind="forklift", id=f"gf{k}", x=float(rng_.integers(0, W - w)), y=float(rng_.integers(10, H - h - 6)), w=w, h=h,
                           vx=sp if horiz else 0.0, vy=0.0 if horiz else sp))
    T = CFG["tile"]; nr, nc = H // T, W // T
    fire = (int(rng_.integers(nr)), int(rng_.integers(nc))) if rng_.random() < CCFG["p_fire"] else None
    smoke = (int(rng_.integers(nr)), int(rng_.integers(nc))) if rng_.random() < CCFG["p_smoke"] else None
    if smoke == fire: smoke = None
    return dict(seed=seed, bg=bg, bgh=bgh, pipes=pipes, agents=agents, fire=fire, smoke=smoke, W=W, H=H, rng=rng_)

def render_seq_frame(Sq, t):
    rng_ = Sq["rng"]; W, H = Sq["W"], Sq["H"]; T = CFG["tile"]
    img = Sq["bg"] + rng_.normal(0, 0.01, Sq["bg"].shape).astype(np.float32); hue = Sq["bgh"].copy()
    fire_m = np.zeros((H, W), bool); smoke_a = np.zeros((H, W), np.float32)
    if Sq["fire"]:
        r, c = Sq["fire"]; x0, y0 = c * T, r * T; cx = x0 + 16 + int(rng_.integers(-2, 3)); base = y0 + T - 3; hgt = int(rng_.integers(14, 24))
        for yv in range(max(y0, base - hgt), base):
            tt = (base - yv) / hgt; half = int((1 - tt) * rng_.integers(4, 8) + rng_.integers(0, 2))
            xs = slice(max(x0, cx - half), min(x0 + T, cx + half + 1))
            img[yv, xs] = 0.72 + 0.24 * tt + rng_.normal(0, 0.03, xs.stop - xs.start); hue[yv, xs] = (1.0, 0.25 + 0.6 * tt, 0.05 + 0.15 * tt); fire_m[yv, xs] = True
    if Sq["smoke"]:
        r, c = Sq["smoke"]; x0, y0 = c * T, r * T; ty, tx = np.mgrid[0:T, 0:T]; cxs = 16 + 3 * np.sin(t / 3)
        plume = np.exp(-((tx - cxs - (T - ty) * 0.15) ** 2) / (2 * (3 + (T - ty) * 0.25) ** 2))
        noise = np.asarray(Image.fromarray(rng_.uniform(0, 255, (4, 4)).astype(np.uint8)).resize((T, T), Image.BILINEAR), np.float32) / 255
        a = np.clip(plume * (0.5 + noise) * 0.85, 0, 0.85).astype(np.float32); reg = (slice(y0, y0 + T), slice(x0, x0 + T))
        img[reg] = img[reg] * (1 - a) + a * 0.62; hue[reg] = hue[reg] * (1 - a[..., None]) + a[..., None]; smoke_a[reg] = a
    gt = dict(persons=[], forklifts=[])
    for a in Sq["agents"]:                                       # move (bounce at the frame edge)
        if t > 0:
            a["x"] += a["vx"]; a["y"] += a["vy"]
            if not 1 <= a["x"] <= W - a["w"] - 1: a["vx"] *= -1; a["x"] = float(np.clip(a["x"], 1, W - a["w"] - 1))
            if not 8 <= a["y"] <= H - a["h"] - 1: a["vy"] *= -1; a["y"] = float(np.clip(a["y"], 8, H - a["h"] - 1))
    for a in sorted([a for a in Sq["agents"] if a["kind"] == "forklift"], key=lambda a: a["y"] + a["h"]):
        x, y, w, h = int(a["x"]), int(a["y"]), a["w"], a["h"]
        img[y:y + h, x:x + w] = 0.14 + rng_.normal(0, 0.02, (h, w)); hue[y:y + h, x:x + w] = HUE["forklift"]
        img[y:y + h, x + w - 4:x + w - 2] = 0.78; hue[y:y + h, x + w - 4:x + w - 2] = HUE["steel"]
        _disk(img, x + 6, y + h, 4, 4, 0.05, hue=hue, col=HUE["neutral"]); _disk(img, x + w - 8, y + h, 4, 4, 0.05, hue=hue, col=HUE["neutral"])
        gt["forklifts"].append((a["id"], (x, y, x + w, y + h)))
    bands = {}
    for a in sorted([a for a in Sq["agents"] if a["kind"] == "person"], key=lambda a: a["y"] + a["h"]):
        x, y, w, h = int(a["x"]), int(a["y"]), a["w"], a["h"]; hd, te = _draw_person(img, hue, x, y, w, h, a); bands[a["id"]] = (x, y, w, h, hd, te)
    for (x0, y0, x1, y1) in Sq["pipes"]:                          # pipework in front of everything
        img[y0:y1, x0:x1] = 0.22 + rng_.normal(0, 0.015, (y1 - y0, x1 - x0)); hue[y0:y1, x0:x1] = HUE["steel"]
    def covered(x, w, ya, yb):
        if yb <= ya: return False
        cov = np.zeros(yb - ya, bool)
        for (x0, y0, x1, y1) in Sq["pipes"]:
            if min(x + w, x1) - max(x, x0) >= 0.6 * w: cov[max(0, y0 - ya):max(0, min(yb, y1) - ya)] = True
        return cov.mean() >= 0.5
    for a in Sq["agents"]:
        if a["kind"] != "person": continue
        x, y, w, h, hd, te = bands[a["id"]]
        gt["persons"].append(dict(id=a["id"], box=(x, y, x + w, y + h), hardhat=a["hat"], vest=a["vest"], goggles=a.get("gog", False),
                                  head_occ=covered(x, w, max(0, y - 2), y + hd), torso_occ=covered(x, w, y + hd + 1, te)))
    nr, nc = H // T, W // T; tiles = np.zeros((nr, nc), np.int64)
    for r in range(nr):
        for c in range(nc):
            reg = (slice(r * T, (r + 1) * T), slice(c * T, (c + 1) * T))
            tiles[r, c] = 1 if fire_m[reg].sum() >= 12 else (2 if (smoke_a[reg] > 0.25).sum() >= 30 else 0)
    gt["tiles"] = tiles
    img = np.clip(img, 0, 1).astype(np.float32)
    L = 0.299 * hue[..., 0] + 0.587 * hue[..., 1] + 0.114 * hue[..., 2]
    rgb = np.clip(img[..., None] * hue / np.maximum(L, 1e-3)[..., None], 0, 1).astype(np.float32)
    return img, rgb, gt

def gt_canvas_frame(gt, t, cam):
    objs = [(p["id"], P_, p["box"]) for p in gt["persons"]] + [(i, F_, b) for i, b in gt["forklifts"]]
    with zones_as(CZONES):
        fr = iogp_frame(objs, t=t, camera=cam)
    fr.pop("_certs"); objects = fr["objects"] + [dict(z) for z in DECK_ZONES]; facts = list(fr["facts"])
    for p in gt["persons"]:
        if p["hardhat"]: objects.append({"id": f"hh_{p['id']}", "class": "hardhat"}); facts.append(["wear", p["id"], f"hh_{p['id']}"])
        if p["vest"]: objects.append({"id": f"v_{p['id']}", "class": "hi_vis_vest"}); facts.append(["wear", p["id"], f"v_{p['id']}"])
        if p.get("goggles"): objects.append({"id": f"g_{p['id']}", "class": "goggles"}); facts.append(["wear", p["id"], f"g_{p['id']}"])
    nr, nc = gt["tiles"].shape
    for r in range(nr):
        for c in range(nc):
            if gt["tiles"][r, c]:
                oid = f"gt_{r}_{c}"; objects.append({"id": oid, "class": "flame" if gt["tiles"][r, c] == 1 else "smoke"}); facts.append(["in", oid, "Deck-All"])
    return dict(t=t, camera=cam, objects=objects, facts=facts)

# ---- 14d. one camera, frame by frame ----
def motion_grid(prev, gray):
    T = CCFG["motion_tile"]; H_, W_ = gray.shape
    return np.abs(gray - prev).reshape(H_ // T, T, W_ // T, T).mean((1, 3)) > CCFG["motion_thr"]
def grid_boxes(grid):
    """Connected moved tiles -> one box each (pixels)."""
    T = CCFG["motion_tile"]; seen = np.zeros_like(grid); out = []
    for r0, c0 in zip(*np.nonzero(grid)):
        if seen[r0, c0]: continue
        st = [(r0, c0)]; seen[r0, c0] = True; rs, cs = [r0], [c0]
        while st:
            r, c = st.pop()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < grid.shape[0] and 0 <= cc < grid.shape[1] and grid[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True; st.append((rr, cc)); rs.append(rr); cs.append(cc)
        out.append([min(cs) * T, min(rs) * T, (max(cs) + 1) * T, (max(rs) + 1) * T])
    return out
def canvas_tiles(rgb, idx):
    t = CFG["tile"]; th, tw = MCFG["tile_hw"]; H_, W_ = rgb.shape[:2]; nc = W_ // t
    big = np.asarray(Image.fromarray((rgb * 255).astype(np.uint8)).resize((nc * tw, (H_ // t) * th), Image.BILINEAR))
    return [big[(k // nc) * th:(k // nc + 1) * th, (k % nc) * tw:(k % nc + 1) * tw] for k in idx]

class CameraPipeline:
    """Stateful per-camera pipeline: cascade detector + ByteTrack (Rust) -> PPE per track -> tiles -> rules."""
    def __init__(s, dense=False):
        s.casc = Cascade(OVM["det"][PREC["det"]], use_regions=not dense); s.dense = dense
        s.ppe_m, s.fire_m = OVM["ppe"][PREC["ppe"]], OVM["fire"][PREC["fire"]]; s.cams = {}
    def reset(s, cam):
        if cam in s.cams: s.casc.drop(s.cams[cam]["id"]); del s.cams[cam]
    def step(s, cam, gray, rgb, t, zones=None):
        tm = {}; t0 = time.perf_counter(); H_, W_ = gray.shape
        st = s.cams.setdefault(cam, dict(id=len(s.cams) + 1, k=0, prev=None, ppe={}, tiles=None, rt=None))
        grid = motion_grid(st["prev"], gray) if st["prev"] is not None else np.ones((H_ // CCFG["motion_tile"], W_ // CCFG["motion_tile"]), bool)
        moved = grid_boxes(grid) if st["prev"] is not None else []
        full = s.dense or st["k"] % CCFG["full_every"] == 0
        tm["motion_ms"] = (time.perf_counter() - t0) * 1e3
        rows, cs = s.casc.step(st["id"], (gray * 255).astype(np.uint8), moved, full)
        tm["detector_ms"] = cs["detect_ms"]; tm["decode_nms_join_ms"] = cs["decode_join_ms"]
        tm["track_ms"] = max(0.0, cs["step_ms"] - cs["detect_ms"] - cs["decode_join_ms"]); t1 = time.perf_counter()
        objs = []
        for r in sorted(rows.tolist(), key=lambda r: (r[6], r[0])):
            cls = int(r[6]); b = tuple(int(v) for v in np.clip(np.round(r[1:5]), 0, [W_ - 1, H_ - 1, W_ - 1, H_ - 1]))
            if b[2] > b[0] and b[3] > b[1]: objs.append((f"{CFG['classes'][cls][0].lower()}{int(r[0])}", cls, b, float(r[5])))
        persons = [o for o in objs if o[1] == P_]
        need = [o for o in persons if o[0] not in st["ppe"] or                      # new track: classify now
                (st["k"] % CCFG["ppe_every"] == 3 and st["k"] - st["ppe"][o[0]]["k"] >= CCFG["ppe_every"])]   # refresh off the full-pass frames
        if need:                                                  # PPE per TRACK, refreshed every ppe_every frames
            lg = split_logits(torch.from_numpy(s.ppe_m(to_tensor(np.stack([crop_rgb(rgb, o[2], MCFG["ppe_hw"]) for o in need])).numpy())[0]), PPE_HEADS)
            for i, o in enumerate(need):
                pr = {k: softmax_np(lg[k][i].numpy() / CAL_PPE[k]["T"]) for k in PPE_HEADS}
                st["ppe"][o[0]] = dict(k=st["k"], **{k: ppe_state(pr[k], CAL_PPE[k], PPE_HEADS[k]) for k in PPE_HEADS})
        live = {o[0] for o in persons}; st["ppe"] = {k: v for k, v in st["ppe"].items() if k in live}
        tm["ppe_ms"] = (time.perf_counter() - t1) * 1e3; t2 = time.perf_counter()
        T = CFG["tile"]; nr, nc = H_ // T, W_ // T; N_ = nr * nc
        if st["tiles"] is None:
            idx = list(range(N_)); st["tiles"] = np.zeros((N_, 3), np.float32); st["tmoved"] = np.zeros(N_, bool)
        else:
            st["tmoved"] |= np.abs(gray - st["prev"]).reshape(nr, T, nc, T).mean((1, 3)).flatten() > CCFG["motion_thr"]
            if st["k"] % CCFG["tile_every"] != 2: idx = []        # tile frames offset from the full-pass frames
            else:
                act = st["tiles"][:, 1:].max(1) >= MCFG["tile_unc_ratio"] * min(CAL_FIRE["scene"]["tau"].values())
                per = -(-N_ // (CCFG["tile_full_every"] // CCFG["tile_every"]))      # round-robin share of a full refresh
                j = (st["k"] // CCFG["tile_every"]) * per % N_; rr = np.zeros(N_, bool); rr[j:j + per] = True
                idx = list(np.nonzero(st["tmoved"] | act | rr)[0]); st["tmoved"][:] = False
        if idx: st["tiles"][idx] = softmax_np(s.fire_m(to_tensor(np.stack(canvas_tiles(rgb, idx))).numpy())[0] / CAL_FIRE["scene"]["T"])
        tiles = {(k // nc, k % nc): tile_state(p) for k, p in enumerate(st["tiles"])}
        tm["tiles_ms"] = (time.perf_counter() - t2) * 1e3; t3 = time.perf_counter()
        ppe = {o[0]: dict(st["ppe"][o[0]]) for o in persons}
        with zones_as(zones or CZONES):
            frame, unc = build_merged_frame([(i, c, b) for i, c, b, _ in objs], ppe, tiles, cam, t)
            dec = route(frame, unc)
        events = []
        if IogpRuntime.lib is not None:
            st["rt"] = st["rt"] or IogpRuntime(MERGED_CFG); events = st["rt"].step(dict(dec["runtime_frame"], t=t))
        tm["symbolic_runtime_ms"] = (time.perf_counter() - t3) * 1e3; tm["total_ms"] = (time.perf_counter() - t0) * 1e3
        st["prev"] = gray.copy(); st["k"] += 1
        return dict(objects=objs, ppe=ppe, tiles={k: v for k, v in tiles.items() if v["state"] != "none"}, decision=dec, events=events,
                    timing=tm, crops=cs["crops"], full=bool(full), looked=cs["looked"], n_tiles=len(idx))

# ---- 14e. evaluation: cascade vs dense (whole frame, every frame), same tracker / rules ----
def match_tracks(gtp, tracks):
    pairs = sorted([(iou_int(g["box"], o[2])[0] / max(1, iou_int(g["box"], o[2])[1]), gi, ti)
                    for gi, g in enumerate(gtp) for ti, o in enumerate(tracks)], reverse=True)
    mg, mt, out = set(), set(), {}
    for v, gi, ti in pairs:
        if v < 0.5: break
        if gi not in mg and ti not in mt: mg.add(gi); mt.add(ti); out[gtp[gi]["id"]] = tracks[ti][0]
    return out
if CASCADE_SO:
    seqs = [make_sequence(10_000 + i) for i in range(CCFG["n_seq"])]
    RES = {}
    for mode in ("dense", "cascade"):
        pipe = CameraPipeline(dense=(mode == "dense")); R = dict(y={k: [] for k in M_ALERTS}, p={k: [] for k in M_ALERTS},
              tim=[], crops=[], full=[], gt_cov=0, gt_n=0, false_tracks=0, idsw=0, frames=0, ev_y={k: [] for k in M_ALERTS}, ev_p={k: [] for k in M_ALERTS})
        for si, sq0 in enumerate(seqs):
            sq = make_sequence(sq0["seed"]); cam = f"{mode}-seq{si}"; last = {}
            rt_gt = IogpRuntime(MERGED_CFG) if IogpRuntime.lib is not None else None; evg, evp = set(), set()
            for f in range(CCFG["seq_len"]):
                t = round(f / CCFG["fps"], 3); gray, rgb, gt = render_seq_frame(sq, f)
                o = pipe.step(cam, gray, rgb, t); gfr = gt_canvas_frame(gt, t, cam)
                gal = {r for r, _ in iogp_eval_frame(gfr, MERGED_RULES)}
                for k in M_ALERTS:
                    R["y"][k].append(k in gal); R["p"][k].append(any(r == k for r, _ in o["decision"]["raised"]))
                if rt_gt is not None:
                    evg |= {e["rule"] for e in rt_gt.step(gfr) if e.get("kind") == "raised"}
                    evp |= {e["rule"] for e in o["events"] if e.get("kind") == "raised"}
                if f > 0: R["tim"].append(o["timing"]); R["crops"].append(o["crops"]); R["full"].append(o["full"])
                tr = [x for x in o["objects"] if x[1] == P_]; m = match_tracks(gt["persons"], tr)
                R["gt_cov"] += len(m); R["gt_n"] += len(gt["persons"]); R["false_tracks"] += len(tr) - len(m); R["frames"] += 1
                for gid, tid in m.items():
                    if gid in last and last[gid] != tid: R["idsw"] += 1
                    last[gid] = tid
            for k in M_ALERTS: R["ev_y"][k].append(k in evg); R["ev_p"][k].append(k in evp)
            pipe.reset(cam)
        RES[mode] = R
    # benchmark: detector latency for ONE 128x128 region (batch 1), as the 2 ms target is defined
    REGION_MS = {p: _bench(OVM["det"][p], (1, 1, CFG["img"], CFG["img"]), sec=3.0) for p in ("fp32", "int8")}
    print(f"\n=== Latency target: detector per 128x128 region (batch 1, OpenVINO CPU) ===")
    for p, v in REGION_MS.items(): print(f"  {p}: {v:.3f} ms  -> {'MEETS' if v < 2.0 else 'MISSES'} the 2 ms target")
    print(f"\n=== Per camera-frame ({CCFG['W']}x{CCFG['H']}), {CCFG['n_seq']} sequences x {CCFG['seq_len']} frames ===")
    print(f"{'mode':8s} {'frames':>7s} {'crops/frame':>12s} {'det ms/crop':>12s} {'detector ms':>12s} {'total p50':>10s} {'total p95':>10s} {'total mean':>11s}")
    for mode, R in RES.items():
        for lab, sel in (("all", lambda f: True), ("cascade", lambda f: not f), ("full", lambda f: f)):
            ix = [i for i, f in enumerate(R["full"]) if sel(f)]
            if not ix or (mode == "dense" and lab != "all"): continue
            tot = np.array([R["tim"][i]["total_ms"] for i in ix]); det = np.array([R["tim"][i]["detector_ms"] for i in ix])
            cr = np.array([R["crops"][i] for i in ix]); per = det.sum() / max(1, cr.sum())
            CREP[f"{mode}_{lab}"] = dict(frames=len(ix), crops_per_frame=float(cr.mean()), detector_ms_per_crop=float(per),
                                         detector_ms=float(det.mean()), total_p50=float(np.percentile(tot, 50)),
                                         total_p95=float(np.percentile(tot, 95)), total_mean=float(tot.mean()),
                                         stages_mean={k: float(np.mean([R["tim"][i][k] for i in ix])) for k in R["tim"][0]})
            print(f"{mode + ('/' + lab if mode == 'cascade' else ''):8s} {len(ix):7d} {cr.mean():12.1f} {per:12.3f} {det.mean():12.2f} "
                  f"{np.percentile(tot, 50):10.2f} {np.percentile(tot, 95):10.2f} {tot.mean():11.2f}")
    print("  stage means, cascade frames (ms):", {k: round(v, 2) for k, v in CREP.get("cascade_cascade", CREP["cascade_all"])["stages_mean"].items()})
    if "cascade_full" in CREP: print("  stage means, full-pass frames (ms):", {k: round(v, 2) for k, v in CREP["cascade_full"]["stages_mean"].items()})
    print(f"\n=== Accuracy at camera resolution: per-frame alert MCC (GT = rules on true attributes) and tracking ===")
    print(f"{'rule':14s} {'prev':>5s} {'dense':>7s} {'cascade':>8s}" + ("   runtime-event MCC dense/cascade" if IogpRuntime.lib is not None else ""))
    for k in M_ALERTS:
        y = np.array(RES["cascade"]["y"][k]); md = mcc(np.array(RES["dense"]["y"][k]), np.array(RES["dense"]["p"][k]))[0]
        mc = mcc(y, np.array(RES["cascade"]["p"][k]))[0]; CREP.setdefault("mcc", {})[k] = dict(prevalence=float(y.mean()), dense=md, cascade=mc)
        ev = ""
        if IogpRuntime.lib is not None:
            ed = mcc(np.array(RES["dense"]["ev_y"][k]), np.array(RES["dense"]["ev_p"][k]))[0]; ec = mcc(np.array(RES["cascade"]["ev_y"][k]), np.array(RES["cascade"]["ev_p"][k]))[0]
            CREP["mcc"][k].update(runtime_event_dense=ed, runtime_event_cascade=ec); ev = f"   {ed:.3f} / {ec:.3f}"
        print(f"{k:14s} {y.mean():5.2f} {md:7.3f} {mc:8.3f}{ev}")
    for mode, R in RES.items():
        CREP[f"tracking_{mode}"] = dict(gt_person_coverage=R["gt_cov"] / max(1, R["gt_n"]), false_tracks_per_frame=R["false_tracks"] / R["frames"], id_switches=R["idsw"])
        print(f"tracking {mode:8s}: GT persons tracked {100 * R['gt_cov'] / max(1, R['gt_n']):.1f}% | false person tracks/frame "
              f"{R['false_tracks'] / R['frames']:.2f} | ID switches {R['idsw']} ({R['frames']} frames)")
    MREP["cascade"] = CREP; json.dump(sanitize(MREP), open(os.path.join(OUT, "merged_report.json"), "w"), indent=2)
    STREAM = CameraPipeline(dense=False)
print(f"cascade stage done in {time.time()-t_c:.0f}s")

# ============================================================================
# 15. GENERALIZATION — single multi-class YOLOX vs the system, trained with / without augmentation, 3 seeds
#     Baseline: ONE MiniYOLOX (same architecture, loss, SAM, assignment, conformal calibration) on the COLOUR
#     frame with 6 classes (person, hardhat, forklift, vest, fire, smoke) + the SAME iogp rules (facts from boxes).
#     System  : gray detector + colour PPE crops + colour tiles + fusion + routing (as section 12).
#     Variants: 'noaug' (v3 recipe: flips only / mild classifier aug) and 'aug' x seeds (photometric families +
#               shrunk scene copies; classifiers: colour cast, haze, blur, low light, IR gray, tile zoom).
#               The single model gets the same augmentation (+ colour cast / IR gray).
#     Stress  : fixed test-time transforms. Augmentation covers the FAMILIES (light, haze, blur, cast, scale) with
#               different random parameters; clutter (scaffold poles, orange barrels, railings) stays unseen.
# ============================================================================
if RUN_GEN:
    t_g = time.time()
    GCFG = dict(n_test=100 if QUICK else 300, epochs=3 if QUICK else CFG["epochs"], seeds=[SEED] if QUICK else [SEED, SEED + 1, SEED + 2])
    C6 = 6; NAMES6 = ["Person", "Hardhat", "Forklift", "Vest", "Fire", "Smoke"]; V6, FI6, SM6 = 3, 4, 5
    def targets6(img, boxes):
        ex = XTRA[id(img)]; out = [tuple(b) for b in boxes.tolist()]               # visible person / hardhat / forklift
        out += [(*p["torso_box"], V6) for p in ex["persons"] if p["vest"] and not p["torso_occ"]]
        if ex["fire_box"]: out.append((*ex["fire_box"], FI6))
        if ex["smoke_box"]: out.append((*ex["smoke_box"], SM6))
        return np.array(out, np.int64).reshape(-1, 5)
    def rgb_chw(img): return XTRA[id(img)]["rgb"].transpose(2, 0, 1).copy()

    def det_loss6(raw, pos, cls_t, box_t):
        pos = pos.to(DEV); npos = pos.sum().clamp(min=1).float(); pb = decode(raw)
        l_obj = F.binary_cross_entropy_with_logits(raw[..., 4], pos.float(), reduction="sum") / npos
        l_cls = F.binary_cross_entropy_with_logits(raw[..., 5:][pos], F.one_hot(cls_t.to(DEV)[pos], C6).float(), reduction="sum") / npos
        l_reg = (1 - giou(pb[pos], box_t.to(DEV)[pos])).sum() / npos
        return l_obj + l_cls + 5.0 * l_reg

    def train_single(seed=None, aug=True, data=None):
        seed = SEED if seed is None else seed; data = data if data is not None else (TRAIN_DET if aug else train_set)
        torch.manual_seed(seed); np.random.seed(seed)
        m = MiniYOLOX(nc=C6); m.stem = CBS(3, 16, 3, 2); m = m.to(DEV)
        opt = SAM(list(m.parameters()), rho=CFG["sam_rho"], lr=CFG["lr"], weight_decay=CFG["wd"])
        items = [(rgb_chw(i), targets6(i, b)) for i, b in data]
        batches = []
        for k in range(0, len(items), CFG["batch"]):
            chunk = items[k:k + CFG["batch"]]; tg = [assign(b) for _, b in chunk]
            batches.append((torch.from_numpy(np.stack([c for c, _ in chunk])), *[torch.from_numpy(np.stack([t[j] for t in tg])) for j in range(3)]))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt.base, max_lr=CFG["lr"], pct_start=0.15, total_steps=GCFG["epochs"] * len(batches))
        n = [(CFG["img"] // s) for s in CFG["strides"]]
        def fl(t):
            parts, o = [], 0
            for k in n:
                seg = t[:, o:o + k * k].reshape(t.shape[0], k, k, *t.shape[2:]).flip(2); parts.append(seg.reshape(t.shape[0], k * k, *t.shape[2:])); o += k * k
            return torch.cat(parts, 1)
        for ep in range(GCFG["epochs"]):
            m.train(); tot = 0.0; t0 = time.time()
            for bi in np.random.permutation(len(batches)):
                imgs, pos, ct, bt = batches[bi]; imgs = imgs.to(DEV)
                if np.random.rand() < 0.5:
                    imgs = imgs.flip(-1); S = CFG["img"]; bt = bt.clone(); x1 = S - bt[..., 2]; x2 = S - bt[..., 0]; bt[..., 0], bt[..., 2] = x1, x2
                    pos, ct, bt = fl(pos), fl(ct), fl(bt)
                if aug: imgs = photo_aug(imgs, colour=True)      # same families as the system's models (+ colour cast / IR gray)
                for step in (0, 1):
                    loss = det_loss6(m(imgs), pos, ct, bt); loss.backward()
                    if step == 0: opt.first_step(); tot += loss.item()
                    else: opt.second_step()
                sched.step()
            if ep % 5 == 0 or ep == GCFG["epochs"] - 1:
                print(f"[single YOLOX 6-cls RGB{' +aug' if aug else ''} s{seed}] ep {ep+1:02d}/{GCFG['epochs']}  det={tot/len(batches):.3f}  {time.time()-t0:.1f}s")
        return m.eval()

    @torch.no_grad()
    def raw6(m, chw_list, bs=64):
        return torch.cat([m(torch.from_numpy(np.stack(chw_list[i:i + bs])).to(DEV)).cpu() for i in range(0, len(chw_list), bs)])
    def dets6(raw1, T, min_score=0.05):
        b = decode(raw1[None].to(DEV))[0].cpu().numpy(); sc = (torch.sigmoid(raw1[:, 4:5] / T) * torch.sigmoid(raw1[:, 5:] / T)).numpy(); out = []
        for c in range(C6):
            idx = np.where(sc[:, c] > min_score)[0]
            for k in (nms(b[idx], sc[idx, c]) if idx.size else []):
                j = idx[k]; out.append(dict(box=np.clip(np.round(b[j]), 0, CFG["img"] - 1).astype(int), cls=c, score=float(sc[j, c])))
        return out
    def calibrate6(m):
        """Same recipe as the gray detector: temperature by NLL, then class-conditional split conformal tau_c."""
        chw = [rgb_chw(i) for i, _ in cal_set]; raw = raw6(m, chw); tg = [assign(targets6(i, b)) for i, b in cal_set]
        pos = torch.from_numpy(np.stack([t[0] for t in tg])); ct = torch.from_numpy(np.stack([t[1] for t in tg]))
        y = F.one_hot(ct, C6).float() * pos[..., None].float(); best = (1e9, 1.0)
        for T in np.linspace(0.5, 3.0, 26):
            s_ = (torch.sigmoid(raw[..., 4:5] / T) * torch.sigmoid(raw[..., 5:] / T)).clamp(1e-6, 1 - 1e-6)
            best = min(best, (F.binary_cross_entropy(s_, y).item(), float(T)))
        T = best[1]; ncs = {c: [] for c in range(C6)}
        for r, (img, b) in zip(raw, cal_set):
            d = dets6(r, T)
            for x1, y1, x2, y2, c in targets6(img, b):
                sc_ = [q["score"] for q in d if q["cls"] == c and 2 * iou_int(q["box"], (x1, y1, x2, y2))[0] > iou_int(q["box"], (x1, y1, x2, y2))[1]]
                ncs[c].append(1.0 - max(sc_, default=0.0))
        taus = {}
        for c in range(C6):
            n_ = len(ncs[c]); k = min(n_, math.ceil((n_ + 1) * (1 - CFG["alpha"]) - 1e-9))
            taus[c] = max(CFG["tau_floor"], 1.0 - np.sort(ncs[c])[k - 1]) if n_ else 0.5
        return T, taus

    def single_alerts(rgb, m, T, taus):
        """Single model -> boxes -> facts (same adapter + vest/fire/smoke from boxes) -> the same iogp rules."""
        d = [q for q in dets6(raw6(m, [rgb.transpose(2, 0, 1).copy()])[0], T) if q["score"] >= taus[q["cls"]]]
        pfh = [q for q in d if q["cls"] in (P_, H_, F_)]
        objs = [(f"{CFG['classes'][q['cls']][0].lower()}{k}", q["cls"], tuple(int(v) for v in q["box"])) for k, q in enumerate(pfh)]
        fr = iogp_frame(objs); fr.pop("_certs"); objects = fr["objects"] + [dict(z) for z in DECK_ZONES]; facts = list(fr["facts"])
        persons = [(o[0], o[2]) for o in objs if o[1] == P_]
        for k, q in enumerate([q for q in d if q["cls"] == V6]):
            vb = q["box"]; vid = f"v{k}"; objects.append({"id": vid, "class": "hi_vis_vest"})
            for pid, pb in persons:          # worn = >= 70% of the vest box inside the person box
                if iou_int(vb, pb)[0] >= 0.7 * max(1, (vb[2] - vb[0]) * (vb[3] - vb[1])): facts.append(["wear", pid, vid])
        for k, q in enumerate([q for q in d if q["cls"] in (FI6, SM6)]):
            oid = f"x{k}"; objects.append({"id": oid, "class": "flame" if q["cls"] == FI6 else "smoke"}); facts.append(["in", oid, "Deck-All"])
        return {r for r, _ in iogp_eval_frame(dict(t=0.0, camera="CAM-SYN", objects=objects, facts=facts), MERGED_RULES)}


    # ---- stress transforms (test time only) -------------------------------------------------------------
    def _lum(rgb): return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    def _keepout(ex, S, pad=3):
        m = np.zeros((S, S), bool)
        for p in ex["persons"]: x1, y1, x2, y2 = p["box"]; m[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad] = True
        for x1, y1, x2, y2 in ex["forklifts"]: m[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad] = True
        for b in (ex["fire_box"], ex["smoke_box"]):
            if b: m[max(0, b[1] - pad):b[3] + pad, max(0, b[0] - pad):b[2] + pad] = True
        return m
    def stress(name, img, ex, rng_):
        """Returns (gray, rgb, extras) for the transformed scene; extras carry transformed ground truth."""
        g, rgb, S = img.copy(), ex["rgb"].copy(), img.shape[0]
        if name == "clean": return g, rgb, ex
        if name == "low_light":
            rgb = np.clip(rgb * 0.35 + rng_.normal(0, 0.025, rgb.shape), 0, 1); return _lum(rgb), rgb.astype(np.float32), ex
        if name == "sodium":                           # sodium-vapour deck lights: orange cast, luminance kept
            t = rgb * np.array([1.0, 0.72, 0.32], np.float32); t *= (_lum(rgb) / np.maximum(_lum(t), 1e-3))[..., None]
            rgb = np.clip(t, 0, 1).astype(np.float32); return _lum(rgb), rgb, ex
        if name == "ir_mono": return g, np.repeat(g[..., None], 3, 2), ex
        if name == "haze": return (g * 0.55 + 0.35).astype(np.float32), (rgb * 0.55 + 0.35).astype(np.float32), ex
        if name == "blur":
            bl = lambda a: np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0)), np.float32) / 255
            rgb = bl(rgb); return bl(g), rgb, ex
        if name == "clutter":                          # objects of kinds never seen in training, away from GT objects
            keep = _keepout(ex, S); add = np.zeros((S, S), bool); col = np.zeros((S, S, 3), np.float32); val = np.zeros((S, S), np.float32)
            for _ in range(rng_.integers(2, 5)):       # scaffold poles (vertical, bright galvanised)
                x = int(rng_.integers(2, S - 4)); y0 = int(rng_.integers(0, S // 2)); y1 = int(rng_.integers(y0 + 30, S))
                add[y0:y1, x:x + 3] = True; val[y0:y1, x:x + 3] = 0.78; col[y0:y1, x:x + 3] = (0.85, 0.88, 0.9)
            for _ in range(rng_.integers(1, 4)):       # orange safety barrels (hi-vis colour, not a person)
                x = int(rng_.integers(2, S - 12)); y = int(rng_.integers(10, S - 16))
                add[y:y + 14, x:x + 10] = True; val[y:y + 14, x:x + 10] = 0.6; col[y:y + 14, x:x + 10] = (0.95, 0.45, 0.08)
            y = int(rng_.integers(20, S - 10)); add[y:y + 2, :] = True; val[y:y + 2, :] = 0.7; col[y:y + 2, :] = (0.95, 0.85, 0.1)  # yellow railing
            add &= ~keep; g[add] = val[add]; rgb[add] = col[add]; return g, rgb, ex
        if name == "clutter_novel":                    # a clutter family NOT in training: ladders, hanging chains, crates, traffic cones
            keep = _keepout(ex, S); add = np.zeros((S, S), bool); col = np.zeros((S, S, 3), np.float32); val = np.zeros((S, S), np.float32)
            for _ in range(rng_.integers(1, 3)):       # ladder: two rails + rungs
                x = int(rng_.integers(2, S - 12)); y0 = int(rng_.integers(0, S // 2)); y1 = min(S, y0 + int(rng_.integers(40, 80)))
                for xx in (x, x + 9): add[y0:y1, xx:xx + 2] = True; val[y0:y1, xx:xx + 2] = 0.7; col[y0:y1, xx:xx + 2] = (0.8, 0.82, 0.85)
                for yy in range(y0, y1, 6): add[yy, x:x + 11] = True; val[yy, x:x + 11] = 0.7; col[yy, x:x + 11] = (0.8, 0.82, 0.85)
            for _ in range(rng_.integers(1, 3)):       # hanging chain (diagonal, dark, dotted)
                x0 = int(rng_.integers(0, S)); L = int(rng_.integers(30, 70)); dx = rng_.choice([-1, 1])
                for k in range(0, L, 2):
                    yy, xx = k, x0 + dx * k // 3
                    if 0 <= xx < S and yy < S: add[yy, xx] = True; val[yy, xx] = 0.12; col[yy, xx] = (0.3, 0.3, 0.32)
            for _ in range(rng_.integers(1, 4)):       # wooden crate (brown, edged)
                x = int(rng_.integers(2, S - 16)); y = int(rng_.integers(10, S - 14))
                add[y:y + 12, x:x + 14] = True; val[y:y + 12, x:x + 14] = 0.45; col[y:y + 12, x:x + 14] = (0.62, 0.42, 0.22)
                val[y, x:x + 14] = val[y + 11, x:x + 14] = 0.3
            for _ in range(rng_.integers(1, 3)):       # traffic cone (orange triangle, white band)
                x = int(rng_.integers(6, S - 6)); y = int(rng_.integers(10, S - 12))
                for r_ in range(10):
                    add[y + r_, x - r_ // 2:x + r_ // 2 + 1] = True; val[y + r_, x - r_ // 2:x + r_ // 2 + 1] = 0.62 if r_ != 5 else 0.9
                    col[y + r_, x - r_ // 2:x + r_ // 2 + 1] = (1.0, 0.4, 0.05) if r_ != 5 else (1.0, 1.0, 1.0)
            add &= ~keep; g[add] = val[add]; rgb[add] = col[add]; return g, rgb, ex
        if name == "far_camera":                       # the whole scene at 70% size (camera farther away)
            s_ = 0.7; n_ = int(S * s_); off = (S - n_) // 2
            sm = lambda a: np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((n_, n_), Image.BILINEAR), np.float32) / 255
            g2 = np.full((S, S), float(np.median(g)), np.float32); r2 = np.empty((S, S, 3), np.float32); r2[:] = np.median(rgb.reshape(-1, 3), 0)
            g2[off:off + n_, off:off + n_] = sm(g); r2[off:off + n_, off:off + n_] = sm(rgb)
            tb = lambda b: tuple(int(round(v * s_ + off)) for v in b)
            ex2 = dict(ex, rgb=r2, persons=[dict(p, box=tb(p["box"])) for p in ex["persons"]], forklifts=[tb(b) for b in ex["forklifts"]])
            return g2, r2, ex2
        raise ValueError(name)
    STRESS = ["clean", "low_light", "sodium", "ir_mono", "haze", "blur", "clutter", "clutter_novel", "far_camera"]
    # 'clutter' (poles, railings, barrels) is now a TRAINING family (CFG p_distract); 'clutter_novel' stays unseen


    from PIL import ImageFilter
    @torch.no_grad()
    def system_decide(Bd, gray, rgb):
        """The section-12 system with a given model bundle (torch inference): detector -> soft filter -> PPE crops ->
        tiles -> fusion -> routing. Returns route()'s decision."""
        dets = detections(raw_outputs(Bd["det"], [gray])[0], Bd["T"]); P, H, Fk, rest = soft_symbolic_filter(dets, Bd["tau"])
        cand = P + rest; states = []
        if cand:
            lg = split_logits(Bd["ppe"](to_tensor(np.stack([crop_rgb(rgb, d["box"], MCFG["ppe_hw"]) for d in cand])).to(DEV)).cpu(), PPE_HEADS)
            for i in range(len(cand)):
                pr = {k: softmax_np(lg[k][i].numpy() / Bd["cal_ppe"][k]["T"]) for k in PPE_HEADS}
                states.append({k: ppe_state(pr[k], Bd["cal_ppe"][k], PPE_HEADS[k]) for k in PPE_HEADS})
        for d, st in zip(rest, states[len(P):]):
            if st["vest"] == "yes": d["boosted"] = "vest"; P.append(d); states.insert(len(P) - 1, st)
        states = states[:len(P)]
        tl = softmax_np(Bd["fire"](to_tensor(np.stack(tiles_of(rgb))).to(DEV)).cpu().numpy() / Bd["cal_fire"]["scene"]["T"])
        n = NWIN; tiles = {(k // n, k % n): tile_state(p, Bd["cal_fire"]) for k, p in enumerate(tl)}
        kept = P + H + Fk
        objs = [(f"{CFG['classes'][d['cls']][0].lower()}{k}", d["cls"], tuple(int(v) for v in d["box"])) for k, d in enumerate(kept)]
        ppe = {objs[k][0]: dict(states[k]) for k in range(len(P))}
        frame, unc = build_merged_frame(objs, ppe, tiles, rescued={objs[k][0] for k in range(len(P)) if kept[k].get("boosted")})
        return route(frame, unc)

    def make_bundle(seed, aug):
        global SEED
        tag = f"{'aug' if aug else 'noaug'}-s{seed}"; old = SEED; SEED = seed
        det = train(TRAIN_DET if aug else train_set, "none", f"gray det {tag}", aug=aug); SEED = old
        T = fit_temperature(det, cal_set); tau, _ = mondrian_sccp(det, cal_set, T)
        torch.manual_seed(seed); np.random.seed(seed)
        ppe = train_cls(PPE_HEADS, ppe_tr, ppe_va, MCFG["epochs_ppe"], f"PPE {tag}", strong=aug)
        fire = train_cls(FIRE_HEADS, fire_tr, fire_va, MCFG["epochs_fire"], f"FIRE {tag}", strong=aug, zoom=aug)
        cal_ppe = cls_calibrate(predict_torch(ppe, ppe_va[0]), ppe_va[1], PPE_HEADS, {"hardhat": [NO, YES], "vest": [NO, YES], "goggles": [NO, YES]})
        cal_fire = cls_calibrate(predict_torch(fire, fire_va[0]), fire_va[1], FIRE_HEADS, {"scene": [1, 2]})
        single = train_single(seed, aug); T6_, tau6 = calibrate6(single)
        return dict(det=det, T=T, tau=tau, ppe=ppe.eval(), fire=fire.eval(), cal_ppe=cal_ppe, cal_fire=cal_fire, single=single, T6=T6_, tau6=tau6)

    VARIANTS = [("noaug", SEED, False)] + [(f"aug-s{sd}", sd, True) for sd in GCFG["seeds"]]
    GEN = {}; subset = test_set[:GCFG["n_test"]]; RECALL = {}
    def _recall(boxes_gt, dets_):
        hit = 0
        for b in boxes_gt:
            hit += any(2 * iou_int(d, b)[0] > iou_int(d, b)[1] for d in dets_)
        return hit, len(boxes_gt)
    for vname, sd, aug in VARIANTS:
        Bd = make_bundle(sd, aug); GEN[vname] = {}
        for sname in STRESS:
            rng_s = np.random.default_rng(777); Y = {k: [] for k in GEN_RULES}; acc = {x: {k: [] for k in GEN_RULES} for x in ("system", "system_point", "single")}
            for img, _ in subset:
                g, rgb, ex = stress(sname, img, XTRA[id(img)], rng_s); gt = gt_alerts_from_extra(ex)
                o = system_decide(Bd, g, rgb); sa = single_alerts(rgb, Bd["single"], Bd["T6"], Bd["tau6"])
                if sname in ("clean", "far_camera"):          # detector recall per class at this scale (IoU >= 0.5, above tau_c)
                    with torch.no_grad():
                        ds = [d for d in detections(raw_outputs(Bd["det"], [g])[0], Bd["T"]) if d["score"] >= Bd["tau"][d["cls"]]]
                        d6 = [q for q in dets6(raw6(Bd["single"], [rgb.transpose(2, 0, 1).copy()])[0], Bd["T6"]) if q["score"] >= Bd["tau6"][q["cls"]]]
                    for cname, cid, gtb in (("person", P_, [p["box"] for p in ex["persons"]]), ("forklift", F_, list(ex["forklifts"]))):
                        for sysn, dd in (("system", [tuple(d["box"]) for d in ds if d["cls"] == cid]), ("single", [tuple(q["box"]) for q in d6 if q["cls"] == cid])):
                            h_, n_ = _recall(gtb, dd); key = (vname, sname, sysn, cname)
                            RECALL[key] = (RECALL.get(key, (0, 0))[0] + h_, RECALL.get(key, (0, 0))[1] + n_)
                for k in GEN_RULES:
                    Y[k].append(k in gt); acc["system"][k].append(any(r == k for r, _ in o["raised"]))
                    acc["system_point"][k].append(any(r == k for r, _ in o["point"])); acc["single"][k].append(k in sa)
            GEN[vname][sname] = {x: {k: mcc(np.array(Y[k]), np.array(v[k]))[0] for k in GEN_RULES} for x, v in acc.items()}
        print(f"[generalization] {vname} done ({time.time()-t_g:.0f}s)", flush=True)
        json.dump(sanitize(GEN), open(os.path.join(OUT, "generalization_partial.json"), "w"), indent=1)   # survives a restart
        LAST_SINGLE = Bd["single"]

    mean5 = lambda d: float(np.mean([d[k] for k in GEN_RULES]))
    AUGV = [v for v, _, a in VARIANTS if a]
    def agg(sys_, sname):
        xs = [mean5(GEN[v][sname][sys_]) for v in AUGV]; return float(np.mean(xs)), float(np.std(xs))
    print(f"\n=== Generalization: mean MCC over the 5 rules ({len(subset)} test scenes per condition; aug = mean ± sd over {len(AUGV)} seeds) ===")
    print(f"{'condition':12s} {'system no-aug':>14s} {'system aug':>16s} {'single no-aug':>14s} {'single aug':>16s}   better (aug)")
    rows = {}
    for sname in STRESS:
        sn = mean5(GEN["noaug"][sname]["system_point"]); gn = mean5(GEN["noaug"][sname]["single"])
        sa, ssd = agg("system_point", sname); ga, gsd = agg("single", sname); rows[sname] = (sn, sa, ssd, gn, ga, gsd)
        better = "system" if sa - ssd > ga + gsd else ("single" if ga - gsd > sa + ssd else "overlap")
        print(f"{sname:12s} {sn:14.3f} {sa:9.3f} ± {ssd:4.3f} {gn:14.3f} {ga:9.3f} ± {gsd:4.3f}   {better}")
    tot = {k: float(np.mean([rows[s_][i] for s_ in STRESS])) for k, i in (("sn", 0), ("sa", 1), ("gn", 3), ("ga", 4))}
    print(f"{'MEAN (' + str(len(STRESS)) + ')':12s} {tot['sn']:14.3f} {tot['sa']:16.3f} {tot['gn']:14.3f} {tot['ga']:16.3f}")
    print(f"\nper-rule MCC, aug models (mean over seeds), system (point) | single:")
    print(f"{'condition':12s} " + " ".join(f"{k[:9]:>15s}" for k in GEN_RULES))
    for sname in STRESS:
        cells = []
        for k in GEN_RULES:
            sv = np.mean([GEN[v][sname]["system_point"][k] for v in AUGV]); gv = np.mean([GEN[v][sname]["single"][k] for v in AUGV])
            cells.append(f"{sv:6.3f} | {gv:5.3f}")
        print(f"{sname:12s} " + " ".join(f"{c:>15s}" for c in cells))
    print("\ndetector recall (IoU>=0.5, above tau_c), aug models mean over seeds:  clean -> far_camera (70% scale)")
    for sysn in ("system", "single"):
        for cname in ("person", "forklift"):
            r_ = {sn: np.mean([RECALL[(v, sn, sysn, cname)][0] / max(1, RECALL[(v, sn, sysn, cname)][1]) for v in AUGV]) for sn in ("clean", "far_camera")}
            print(f"  {sysn:7s} {cname:9s} {r_['clean']:.3f} -> {r_['far_camera']:.3f}")
    GEN["recall"] = {"|".join(k): v for k, v in RECALL.items()}
    _s6 = ov.convert_model(copy.deepcopy(LAST_SINGLE).cpu().eval(), example_input=torch.zeros(1, 3, CFG["img"], CFG["img"]))
    GEN["single_ms_batch1"] = _bench(core.compile_model(_s6, "CPU", {"PERFORMANCE_HINT": "LATENCY"}), (1, 3, CFG["img"], CFG["img"]))
    print(f"\nsingle YOLOX 6-cls RGB, OpenVINO FP32 batch 1: {GEN['single_ms_batch1']:.3f} ms per 128x128 region "
          f"(gray 3-cls detector: {BENCH['det']['ms_' + PREC['det']]:.3f} ms; the system adds PPE crops + tiles)")
    MREP["generalization"] = dict(results=GEN, summary=rows, means=tot, variants=[v for v, _, _ in VARIANTS])
    json.dump(sanitize(MREP), open(os.path.join(OUT, "merged_report.json"), "w"), indent=2)
    print(f"generalization stage done in {time.time()-t_g:.0f}s")


print(f"\nDone in {time.time()-t_all:.0f}s | Lean: NS {LEAN_REPORT['status']}, routing {MREP['routing_lean']['status']} | bundle: {BUNDLE_DIR}")
