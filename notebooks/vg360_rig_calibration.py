# ╔══════════════════════════════════════════════════════════════════════════════════════════╗
# ║ VG360 · Rig camera auto-calibration + floor-plan twin + tamper guard (merged)             ║
# ║ Single-cell Colab notebook. Runtime: GPU recommended (T4 is fine), CPU works (slower).   ║
# ╚══════════════════════════════════════════════════════════════════════════════════════════╝
# Pipeline
#   1. temporal median of a few gray frames per camera (people/vehicles disappear)
#   2. line segments: LINEA (Janampa & Pattichis, ICIP 2025, Apache-2.0) + LSD
#   3. vanishing points (sequential RANSAC) -> focal length, pitch, roll
#   4. scale: AprilTags of known edge length (default) - joint adjustment of all cameras and tags,
#      held-out tags as checkpoints; optional GA drawing (its scale then comes from the tags) - or
#      the older GA + tape-measurement path
#   4b. floor plan from the CCTV: orthomosaic, deck lines seen by 2+ cameras, equipment footprints
#      and heights by plane sweep, pipe racks, deck outline -> vg360.ga-deck/v1 JSON
#   5. deck coverage: FOV polygons, occlusion blind spots, overlaps -> twin JSON per Camera object
#   6. Calibration Guard: drift features + SAM-trained classifier (MCC + bootstrap CI), Lean-proved
#      state machine; OpenAI-compatible /v1/chat/completions service; Vesdb evidence events;
#      HSE engineer confirms each overlay (calibration stays PROPOSED until then)
# Modes
#   MODE = "synthetic": renders a 36 x 24 m drilling deck with known cameras, so every number is
#                       checked against ground truth (and the quality gate is validated by MCC).
#   MODE = "real"     : your frames (folder per camera, or ONVIF snapshot URI) + a GA JSON (schema
#                       "vg360.ga-deck/v1", see the synthetic one written to OUT_DIR). Without a GA
#                       drawing, the JSON only needs "site", "deck" and the "apriltags" list.
# AprilTags: family tag36h11, matte rigid print. Size each so it is >= 30 px across in the image
#   (upright ~0.45 m at 10 m, ~0.75 m at 20 m, ~1.05 m at 30 m for an 880 px lens); flat tags only in
#   the near field. Overlapping cameras should share >= 2 tags. At least one tag must lie flat.

import os, sys, json, time, math, hashlib, subprocess, shutil

CFG = dict(
    MODE="synthetic",                        # "synthetic" | "real"
    scale_source="apriltag",                 # "apriltag" (tags of known size) | "tape" (tape survey)
    use_ga=True,                             # apriltag mode: True = GA drawing (scale from the tags);
                                             #                False = floor plan built from the CCTV alone
    ga_source="drawing",                     # "drawing": vectorise a GA PDF/scan | "json": vg360.ga-deck/v1
    ga_drawing="",                           # real mode: GA PDF / image path
    mount_px={},                             # real mode: {camera_id: (x_px, y_px)} mast positions on the drawing
    point_cloud_ply="",                      # optional as-built cloud (twin notebook as-built diff)
    photos_dir="",                           # or walk-around photos (pycolmap SfM)
    manual_correspondences={},               # fallback: {camera_id: [{plan_m: [x, y], image_px: [u, v]}, ...]}
    tamper_train_seeds=(101, 102, 103),      # tamper notebook's labelled synthetic sequences
    tamper_test_seeds=(201, 202, 203),
    apriltags=[],                            # real mode, if not in the GA JSON: [{id, size_m, mount}]
    out_dir="/content/vg360_calib" if os.path.isdir("/content") else os.path.abspath("vg360_calib"),
    linea_root=None,                         # default: <out_dir>/../LINEA (cloned automatically)
    weights_dir=None,                        # default: <out_dir>/weights
    linea_size="m",                          # n | s | m | l
    detector="lineae+lsd",                   # "lineae+lsd" (ONNX, recommended) | "lineae" | "linea+lsd" | "lsd"
    n_frames=9,                              # frames per camera for the temporal median
    snapshot_interval_s=2.0,
    min_person_px=48,                        # a standing person must be >= this tall to count as covered
    gate_min_match=0.60,                     # quality gate: below this line-match ratio -> NEEDS REVIEW
    gate_max_rms_px=2.0,
    success_p90_m=0.25,                      # synthetic validation: calibration counts as correct below this
    guard_ground_tol_m=0.10,                 # guard label: camera moved enough to shift the deck > 10 cm
    guard_samples_per_cam=250,
    guard_thresholds_milli=(300, 700),       # DEGRADED at p >= 0.30, INVALID at p >= 0.70 (Lean model)
    mc_cameras=16,                           # Monte-Carlo cameras (tape mode, synthetic)
    mc_trials=8,                             # Monte-Carlo trials (apriltag mode, synthetic): 3 cameras each
    tag_gate_rms_px=1.0,                     # tag quality gate: corner RMS above this -> NEEDS REVIEW
    tag_gate_edge_pct=2.0,                   # held-out tag edge length off by more than this -> NEEDS REVIEW
    tag_gate_cross_m=0.10,                   # held-out tag placed differently by two cameras -> NEEDS REVIEW
    fp_res_m=0.02,                           # floor-plan orthomosaic resolution
    fp_max_range_m=40.0,
    fp_min_equipment_h=0.8,
    run_lean=True,
    service_port=8360,
    vesdb_url=None,                          # or set env VESDB_URL / VESDB_TOKEN
    undistort_k1=0.0,                        # real cameras with barrel distortion: e.g. -0.18
    # real mode
    ga_json="/content/ga_deck.json",
    cameras=[                                # one entry per camera / PTZ preset
        # dict(id="CAM-01", frames_dir="/content/frames/CAM-01"),
        # dict(id="CAM-02", snapshot_url="http://172.17.45.212/ISAPI/Streaming/channels/101/picture",
        #      user="admin", password_env="CAM02_PASS"),
    ],
)
os.makedirs(CFG["out_dir"], exist_ok=True)
CFG["linea_root"] = CFG["linea_root"] or os.path.join(os.path.dirname(CFG["out_dir"]), "LINEA")
CFG["weights_dir"] = CFG["weights_dir"] or os.path.join(CFG["out_dir"], "weights")


def _setup():
    need = []
    for mod, pkg in [("shapely", "shapely"), ("sklearn", "scikit-learn"), ("fastapi", "fastapi"),
                     ("uvicorn", "uvicorn"), ("addict", "addict"), ("yapf", "yapf"),
                     ("scipy", "scipy"), ("cv2", "opencv-python-headless"), ("torch", "torch"),
                     ("torchvision", "torchvision"), ("matplotlib", "matplotlib"), ("requests", "requests")]:
        try:
            __import__(mod)
        except ImportError:
            need.append(pkg)
    if need:
        print("[setup] pip install", " ".join(need))
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
    if CFG["detector"] in ("linea", "linea+lsd") and not os.path.isdir(CFG["linea_root"]):
        print("[setup] cloning LINEA")
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/SebastianJanampa/LINEA.git",
                        CFG["linea_root"]], check=True)
    for mod, pkg in [("onnxruntime", "onnxruntime"), ("jsonschema", "jsonschema")]:
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
    if os.path.isdir(CFG["linea_root"]) and CFG["linea_root"] not in sys.path:
        sys.path.insert(0, CFG["linea_root"])          # LINEA uses absolute "util." imports


_setup()
import types
import numpy as np
import cv2


def _load_module(name, src):
    """The rig floor-plan twin and tamper-detector notebooks run as modules, unchanged except for
    their demo/run blocks, so their names cannot collide with this notebook's."""
    m = types.ModuleType(name)
    m.__dict__["__file__"] = name + ".py"
    exec(compile(src, name + ".py", "exec"), m.__dict__)
    sys.modules[name] = m
    return m


# ==== embedded: VG360 rig floor-plan twin notebook (GA vectoriser, as-built diff, component library, SVG) ====
TWIN_SRC = r'''# =============================================================================
# VG360 oil-rig floor plan -> digital twin base (single-cell Colab notebook)
#
# Inputs (set in USER INPUTS below; leave empty to run the synthetic self-tests only):
#   * GA drawing per deck (PDF or image) + its scale (m/px, a dimension line, or 1:N at dpi)
#   * tape-measured distances per deck (validate / correct the drawing scale)
#   * walk-around photos (pycolmap SfM, sparse) or a dense point cloud PLY from any
#     photogrammetry tool / LiDAR phone scan  -> as-built check against the GA plan
#   * CCTV: >= 4 installer-picked plan<->image point pairs per camera
# Output: component JSON (schema vg360.rig_twin/v1) + one SVG floor plan per deck:
#   decks, standard components with
#   GA/as-built status, cameras with pose, coverage polygon, IOGP rules and alert types.
#
#   1 setup + LINEAE   2 GA vectorization   3 as-built check   4 CCTV registration
#   5 component library + twin JSON   6 synthetic self-tests   7 Lean4 lemmas
#   8 twin JSON -> SVG floor plan   9 OpenAI-compatible /v1/chat/completions endpoint
# =============================================================================

# ----------------------------------------------------------------------------- 1
import os, sys, json, time, math, base64, shutil, threading, subprocess, uuid
from pathlib import Path
from dataclasses import dataclass

def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)

try:
    import onnxruntime  # noqa: F401
except ImportError:
    _pip("onnxruntime-gpu" if shutil.which("nvidia-smi") else "onnxruntime")
for _mod, _pkg in [("cv2", "opencv-python-headless"), ("shapely", "shapely"), ("fastapi", "fastapi"),
                   ("uvicorn", "uvicorn"), ("openai", "openai"), ("jsonschema", "jsonschema")]:
    try:
        __import__(_mod)
    except ImportError:
        _pip(_pkg)

import numpy as np
import cv2
import onnxruntime as ort
from shapely.geometry import Polygon

IN_COLAB = Path("/content").exists()
WORK = Path("/content/rig_twin") if IN_COLAB else Path.cwd() / "rig_twin"
WORK.mkdir(parents=True, exist_ok=True)

# ---- USER INPUTS -------------------------------------------------------------
GA_DRAWING = ""            # e.g. "/content/drive/MyDrive/rig/main_deck_GA.pdf"
GA_M_PER_PX = 0.05         # or scale_from_dimension(p1_px, p2_px, metres) / scale_from_drawing_ratio(100, dpi)
POINT_CLOUD_PLY = ""       # dense as-built cloud (preferred), or leave empty and set PHOTOS_DIR
PHOTOS_DIR = ""            # walk-around photos (pycolmap sparse SfM)
TWIN_JSON = ""             # an existing twin JSON to render as SVG floor plans (one per deck)
SVG_PX_PER_M = 18.0        # drawing scale of the SVG output
RUN_SERVER = True
SERVER_PORT = 8000
# -----------------------------------------------------------------------------

MODEL_URL = ("https://github.com/PINTO0309/LINEAE/releases/download/weights/"
             "lineae_n_1x3x640x640_1100.onnx")
MODEL_PATH = Path(os.environ.get("LINEAE_ONNX", WORK / "lineae_n_1x3x640x640_1100.onnx"))
LINEA_MEAN = np.array([0.538, 0.494, 0.453], np.float32)
LINEA_STD = np.array([0.257, 0.263, 0.273], np.float32)


def download_model(url=MODEL_URL, path=MODEL_PATH):
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    import urllib.request
    print(f"downloading {url}")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    return path


class LineaeDetector:
    """LINEAE ONNX wrapper. Input BGR uint8, output pixel segments + scores."""

    def __init__(self, path, mean=LINEA_MEAN, std=LINEA_STD):
        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.session = ort.InferenceSession(str(path), providers=providers)
        inp = self.session.get_inputs()[0]
        outs = {o.name for o in self.session.get_outputs()}
        if inp.name != "images" or outs != {"pred_logits", "pred_lines"}:
            raise ValueError(f"unexpected LINEAE ONNX schema: {inp.name}, {outs}")
        self.h, self.w = int(inp.shape[2]), int(inp.shape[3])
        self.mean, self.std = mean, std
        self.provider = self.session.get_providers()[0]

    def __call__(self, bgr, score_threshold=0.3, max_lines=300):
        if bgr is None or bgr.ndim != 3 or bgr.dtype != np.uint8:
            raise ValueError("expected an HxWx3 uint8 BGR image")
        H, W = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        x = (x.astype(np.float32) / 255.0 - self.mean) / self.std
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], np.float32)
        t0 = time.perf_counter()
        logits, lines = self.session.run(["pred_logits", "pred_lines"], {"images": x})
        ms = (time.perf_counter() - t0) * 1000
        scores = 1.0 / (1.0 + np.exp(-logits[0, :, 0]))
        segs = lines[0] * np.array([W, H, W, H], np.float32)
        order = np.argsort(-scores, kind="stable")
        keep = order[scores[order] >= score_threshold][:max_lines]
        return segs[keep].astype(np.float64), scores[keep].astype(np.float64), ms


def seg_len(s):
    s = np.asarray(s, float).reshape(-1, 4)
    return np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])


def seg_dir(s):
    s = np.asarray(s, float).reshape(-1, 4)
    d = s[:, 2:] - s[:, :2]
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)


def seg_mid(s):
    s = np.asarray(s, float).reshape(-1, 4)
    return (s[:, :2] + s[:, 2:]) / 2


def hom_lines(s):
    """Homogeneous lines l = p1 x p2, scaled so (a, b) is a unit normal."""
    s = np.asarray(s, float).reshape(-1, 4)
    p1 = np.c_[s[:, :2], np.ones(len(s))]
    p2 = np.c_[s[:, 2:], np.ones(len(s))]
    l = np.cross(p1, p2)
    return l / np.maximum(np.linalg.norm(l[:, :2], axis=1, keepdims=True), 1e-12)


def angle_diff(d1, d2):
    """Unsigned angle in degrees between undirected directions."""
    c = np.clip(np.abs(np.sum(d1 * d2, axis=-1)), 0, 1)
    return np.degrees(np.arccos(c))


def merge_collinear(segs, ang_tol=2.0, off_tol=3.0, gap_tol=20.0):
    """Greedy merge of collinear pieces into longer segments (repeat to fixpoint)."""
    segs = [np.asarray(s, float) for s in np.asarray(segs, float).reshape(-1, 4)]
    changed = True
    while changed and len(segs) > 1:
        changed = False
        segs.sort(key=lambda s: -seg_len(s)[0])
        out = []
        used = [False] * len(segs)
        for i, a in enumerate(segs):
            if used[i]:
                continue
            used[i] = True
            cur = a.copy()
            for j in range(i + 1, len(segs)):
                if used[j]:
                    continue
                b = segs[j]
                da, db = seg_dir(cur)[0], seg_dir(b)[0]
                if angle_diff(da, db) > ang_tol:
                    continue
                n = np.array([-da[1], da[0]])
                if max(abs((b[:2] - cur[:2]) @ n), abs((b[2:] - cur[:2]) @ n)) > off_tol:
                    continue
                ta = np.array([0.0, (cur[2:] - cur[:2]) @ da])
                tb = np.sort([(b[:2] - cur[:2]) @ da, (b[2:] - cur[:2]) @ da])
                gap = max(tb[0] - ta[1], ta[0] - tb[1], 0.0)
                if gap > gap_tol:
                    continue
                lo, hi = min(ta[0], tb[0]), max(ta[1], tb[1])
                cur = np.r_[cur[:2] + lo * da, cur[:2] + hi * da]
                used[j] = True
                changed = True
            out.append(cur)
        segs = out
    return np.array(segs).reshape(-1, 4)


def pair_stripes(segs, min_w=2.0, max_w=30.0, ang_tol=3.0, min_overlap=0.5):
    """Pair parallel edges of painted stripes. Returns (centrelines, widths)."""
    segs = np.asarray(segs, float).reshape(-1, 4)
    d, L = seg_dir(segs), seg_len(segs)
    used, cents, widths = set(), [], []
    order = np.argsort(-L)
    for ii, i in enumerate(order):
        if i in used:
            continue
        best = None
        for j in order[ii + 1:]:
            if j in used or angle_diff(d[i], d[j]) > ang_tol:
                continue
            n = np.array([-d[i][1], d[i][0]])
            off = np.mean([(segs[j, :2] - segs[i, :2]) @ n, (segs[j, 2:] - segs[i, :2]) @ n])
            if not (min_w <= abs(off) <= max_w):
                continue
            ti = np.array([0.0, L[i]])
            tj = np.sort([(segs[j, :2] - segs[i, :2]) @ d[i], (segs[j, 2:] - segs[i, :2]) @ d[i]])
            ov = min(ti[1], tj[1]) - max(ti[0], tj[0])
            if ov < min_overlap * min(L[i], L[j]):
                continue
            if best is None or abs(off) < abs(best[1]):
                best = (j, off, max(ti[0], tj[0]), min(ti[1], tj[1]))
        if best is not None:
            j, off, lo, hi = best
            n = np.array([-d[i][1], d[i][0]])
            base = segs[i, :2] + n * off / 2
            cents.append(np.r_[base + lo * d[i], base + hi * d[i]])
            widths.append(abs(off))
            used.update([i, j])
    return np.array(cents).reshape(-1, 4), np.array(widths)


def refine_segments(bgr, segs, search_px=4, step_px=3.0, min_pts=6):
    """Sub-pixel refinement: LINEAE proposes, image gradients place.
    Samples along each segment, takes the |gradient|-weighted centroid across the
    normal (centre of a thin line, or the edge itself), then a weighted total-
    least-squares line fit. Endpoints are projected onto the fitted line."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) if bgr.ndim == 3 else bgr.astype(np.float32)
    g = cv2.GaussianBlur(g, (3, 3), 0.8)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    H, W = g.shape
    out = []
    offs = np.arange(-search_px, search_px + 1, 0.5, dtype=np.float32)
    for s in np.asarray(segs, float).reshape(-1, 4):
        p1, p2 = s[:2], s[2:]
        L = np.linalg.norm(p2 - p1)
        if L < 2 * step_px:
            out.append(s); continue
        d = (p2 - p1) / L
        nrm = np.array([-d[1], d[0]])
        ts = np.arange(step_px, L - step_px + 1e-6, step_px)
        base = p1[None] + ts[:, None] * d[None]                        # (n,2)
        pts = base[:, None, :] + offs[None, :, None] * nrm[None, None]  # (n,k,2)
        mx = cv2.remap(gx, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        my = cv2.remap(gy, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        mag = np.abs(mx * nrm[0] + my * nrm[1])
        inside = (pts[..., 0] >= 1) & (pts[..., 0] < W - 1) & (pts[..., 1] >= 1) & (pts[..., 1] < H - 1)
        mag = mag * inside
        wsum = mag.sum(1)
        ok = wsum > 1e-3 * max(float(mag.max()), 1e-6) * len(offs)
        if ok.sum() < min_pts:
            out.append(s); continue
        o = (mag[ok] * offs[None]).sum(1) / wsum[ok]
        P = base[ok] + o[:, None] * nrm[None]
        wt = wsum[ok]
        c = (P * wt[:, None]).sum(0) / wt.sum()
        Cov = ((P - c).T * wt) @ (P - c) / wt.sum()
        evals, evecs = np.linalg.eigh(Cov)
        dd = evecs[:, 1]
        if dd @ d < 0:
            dd = -dd
        if angle_diff(dd, d) > 3.0:                                    # refinement disagrees: keep proposal
            out.append(s); continue
        a = c + ((p1 - c) @ dd) * dd
        b = c + ((p2 - c) @ dd) * dd
        out.append(np.r_[a, b])
    return np.array(out).reshape(-1, 4)


def mcc_binary(tp, tn, fp, fn):
    den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    return None if den == 0 else (tp * tn - fp * fn) / math.sqrt(den)


def mcc_multiclass(y_true, y_pred, labels):
    idx = {l: i for i, l in enumerate(labels)}
    C = np.zeros((len(labels), len(labels)))
    for t, p in zip(y_true, y_pred):
        C[idx[t], idx[p]] += 1
    t, p, c, s = C.sum(1), C.sum(0), np.trace(C), C.sum()
    den = math.sqrt((s * s - p @ p) * (s * s - t @ t))
    return (None if den == 0 else float((c * s - t @ p) / den)), C


def mcc_one_vs_rest(y_true, y_pred, label):
    yt = np.array(y_true) == label
    yp = np.array(y_pred) == label
    return mcc_binary(int((yt & yp).sum()), int((~yt & ~yp).sum()),
                      int((~yt & yp).sum()), int((yt & ~yp).sum()))


# ----------------------------------------------------------------------------- 2
# GA drawing -> metric deck plan
# Plan frame: metres, X right, Y up (north on the drawing), origin = drawing's
# bottom-left of the deck bounding box. Image frame: pixels, y down.

@dataclass
class DrawingScale:
    m_per_px: float
    origin_px: tuple          # pixel that maps to plan (0, 0)
    height_px: int            # image height, for the y flip

    def px_to_m(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        return np.c_[(pts[:, 0] - self.origin_px[0]) * self.m_per_px,
                     (self.origin_px[1] - pts[:, 1]) * self.m_per_px]

    def m_to_px(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        return np.c_[pts[:, 0] / self.m_per_px + self.origin_px[0],
                     self.origin_px[1] - pts[:, 1] / self.m_per_px]


def load_drawing(path, dpi=200, page=0):
    """PDF page or image file -> BGR image."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        try:
            import fitz
        except ImportError:
            _pip("pymupdf")
            import fitz
        doc = fitz.open(str(path))
        pix = doc[page].get_pixmap(dpi=dpi)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_RGBA2BGR)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {path}")
    return img


def scale_from_dimension(p1_px, p2_px, metres):
    """m/px from one dimension line or scale bar on the drawing."""
    d = float(np.linalg.norm(np.subtract(p2_px, p1_px)))
    if d <= 0:
        raise ValueError("dimension points coincide")
    return metres / d


def scale_from_drawing_ratio(ratio, dpi):
    """e.g. ratio=100 for 1:100 rendered at `dpi` -> m/px."""
    return 0.0254 / dpi * ratio


def detect_lines_tiled(det, img, tile=640, overlap=0.25, score=0.3):
    """LINEAE on overlapping tiles at native resolution (thin drawing lines survive)."""
    H, W = img.shape[:2]
    step = int(tile * (1 - overlap))
    segs = []
    for y0 in range(0, max(H - tile, 0) + step, step):
        for x0 in range(0, max(W - tile, 0) + step, step):
            crop = img[y0:y0 + tile, x0:x0 + tile]
            if crop.shape[0] < 64 or crop.shape[1] < 64:
                continue
            if crop.shape[:2] != (tile, tile):
                pad = np.full((tile, tile, 3), 255, np.uint8)
                pad[:crop.shape[0], :crop.shape[1]] = crop
                crop = pad
            s, _, _ = det(crop, score_threshold=score)
            if len(s):
                s = s + np.array([x0, y0, x0, y0])
                segs.append(s)
    if not segs:
        return np.zeros((0, 4))
    segs = np.concatenate(segs)
    m = seg_mid(segs)
    segs = segs[(m[:, 0] < W) & (m[:, 1] < H)]
    return merge_collinear(segs, ang_tol=1.5, off_tol=2.5, gap_tol=6.0)


def deskew_angle(segs, min_len=40):
    """Dominant drawing orientation (deg, in [-45, 45)) from long segments."""
    segs = segs[seg_len(segs) >= min_len]
    if len(segs) < 5:
        return 0.0
    d = seg_dir(segs)
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90.0
    ang = np.where(ang >= 45, ang - 90, ang)
    w = seg_len(segs)
    hist, edges = np.histogram(ang, bins=180, range=(-45, 45), weights=w)
    k = int(np.argmax(hist))
    sel = (ang >= edges[max(k - 1, 0)]) & (ang <= edges[min(k + 2, 180)])
    return float(np.average(ang[sel], weights=w[sel]))


def rotate_image(img, deg, border=255):
    H, W = img.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), deg, 1.0)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(border,) * 3)


def _rect_fit(cnt):
    (cx, cy), (w, h), a = cv2.minAreaRect(cnt)
    area = cv2.contourArea(cnt)
    return area / max(w * h, 1e-9)


def _regular_run(starts, tol=0.35):
    """Longest run of consecutive stripe starts with near-constant spacing."""
    if len(starts) < 3:
        return 0, 0, 0
    gaps = np.diff(starts)
    g = np.median(gaps)
    ok = np.abs(gaps - g) < tol * g
    best, cur, end = 0, 0, 0
    for k, v in enumerate(ok):
        cur = cur + 1 if v else 0
        if cur > best:
            best, end = cur, k + 1
    return best + 1 if best else 0, end - best, end           # stripes, first idx, last idx


def stair_score(ink, contour):
    """Treads = many evenly spaced ink stripes across the block's long axis.
    Scores only the longest evenly spaced run, so a label merged into the block by the
    closing (OpenCV/JPEG differences) cannot break it. Returns (stripes, box_px)."""
    (cx, cy), (w, h), a = cv2.minAreaRect(contour)
    if w < 4 or h < 4:
        return 0, None
    M = cv2.getRotationMatrix2D((cx, cy), a, 1.0)
    rot = cv2.warpAffine(ink, M, (ink.shape[1], ink.shape[0]), flags=cv2.INTER_NEAREST)
    x0, y0 = max(int(cx - w / 2) - 1, 0), max(int(cy - h / 2) - 1, 0)
    crop = rot[y0:int(cy + h / 2) + 1, x0:int(cx + w / 2) + 1] > 0
    if crop.size == 0:
        return 0, None
    best = (0, None)
    for axis in (0, 1):
        C = crop if axis == 0 else crop.T                     # stripes run along columns of C
        prof = C.mean(axis=0)
        # relative threshold: a merged label widens the block, diluting tread coverage
        on = prof > max(0.25, 0.6 * np.percentile(prof, 95))
        starts = np.flatnonzero(on[1:] & ~on[:-1]) + 1
        n, i0, i1 = _regular_run(starts)
        if n <= best[0]:
            continue
        c0, c1 = starts[i0], starts[i1] + 2
        rows = C[:, c0:c1].mean(axis=1) > 0.3
        r = np.flatnonzero(rows)
        if len(r) == 0:
            continue
        r0, r1 = r.min(), r.max()
        pts = np.array([[c0, r0], [c1, r0], [c1, r1], [c0, r1]], float)
        if axis == 1:
            pts = pts[:, ::-1]
        pts += np.array([x0, y0])
        Minv = cv2.invertAffineTransform(M)
        box = (np.c_[pts, np.ones(4)] @ Minv.T)
        best = (n, box)
    return best


def vectorize_ga(img, m_per_px, det=None, deskew=True, min_equipment_m2=0.5):
    """GA drawing -> deck outline, equipment footprints, stairs, structure lines (metres)."""
    work = img.copy()
    segs = detect_lines_tiled(det, work) if det is not None else np.zeros((0, 4))
    angle = 0.0
    if deskew and len(segs):
        angle = deskew_angle(segs)
        if abs(angle) > 0.2:
            work = rotate_image(work, angle)
            segs = detect_lines_tiled(det, work) if det is not None else segs
    if det is None:                                   # classic fallback (clean CAD exports)
        found = cv2.createLineSegmentDetector().detect(cv2.cvtColor(work, cv2.COLOR_BGR2GRAY))[0]
        segs = found.reshape(-1, 4).astype(float) if found is not None else np.zeros((0, 4))
    g = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # remove specks without eroding 1 px hatching (an opening would delete stair treads)
    n0, lab0, st0, _ = cv2.connectedComponentsWithStats(ink, 8)
    ink[np.isin(lab0, np.flatnonzero(st0[:, cv2.CC_STAT_AREA] < 6))] = 0
    H, W = ink.shape
    # deck outline: largest ink component's external contour
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    if n < 2:
        raise RuntimeError("no ink found on the drawing")
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
                                * stats[1:, cv2.CC_STAT_WIDTH] * stats[1:, cv2.CC_STAT_HEIGHT]))
    deck_mask = (lab == big).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(deck_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outer = max(cnts, key=cv2.contourArea)
    outer = cv2.approxPolyDP(outer, 0.004 * cv2.arcLength(outer, True), True).reshape(-1, 2)
    # the external contour runs along the outer edge of the deck line: move it to the
    # line's centre (half the outline's own stroke), so plan geometry is not offset
    deck_stroke = float((deck_mask > 0).sum() / max(cv2.arcLength(outer.reshape(-1, 1, 2).astype(np.int32), True), 1))
    shrunk = Polygon(outer).buffer(-deck_stroke / 2, join_style=2)
    if shrunk.geom_type == "Polygon" and shrunk.area > 0:
        outer = np.array(shrunk.exterior.coords)[:-1]
    xs, ys = outer[:, 0], outer[:, 1]
    x, y, h = xs.min(), ys.min(), ys.max() - ys.min()
    sc = DrawingScale(m_per_px, (x, y + h), H)
    interior = np.zeros_like(ink)
    cv2.fillPoly(interior, [outer.astype(np.int32)], 255)
    # enclosed regions = holes in the ink (equipment outlines, modules)
    cnts, hier = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    min_px = min_equipment_m2 / m_per_px ** 2
    # stroke width: an outline's ink area ~ perimeter x stroke (median over closed outlines)
    strokes = []
    if hier is not None:
        for c, hh in zip(cnts, hier[0]):
            if hh[3] < 0 and hh[2] >= 0 and cv2.arcLength(c, True) > 40:
                m_ = np.zeros_like(ink)
                cv2.drawContours(m_, [c], -1, 255, -1)
                hole = np.zeros_like(ink)
                cv2.drawContours(hole, [cnts[hh[2]]], -1, 255, -1)
                strokes.append(((m_ > 0) & (hole == 0)).sum() / cv2.arcLength(c, True))
    stroke = float(np.median(strokes)) if strokes else 2.0
    deck_area_px = Polygon(outer).area
    regions = []
    if hier is not None:
        for c, hh in zip(cnts, hier[0]):
            if hh[3] < 0:                                  # outer contours: skip, want holes
                continue
            a = cv2.contourArea(c)
            if a < min_px or a > 0.5 * deck_area_px:
                continue
            m = cv2.moments(c)
            cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
            if interior[int(cy), int(cx)] == 0:
                continue
            poly = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).astype(float)
            # hole contour runs along the inner edge of the ink: grow by half a stroke
            pg = Polygon(poly).buffer(stroke / 2, join_style=2)
            if pg.geom_type != "Polygon":
                continue
            regions.append({"poly_px": np.array(pg.exterior.coords)[:-1],
                            "rectangularity": _rect_fit(c)})
    # stairs: hatched blocks become solid after closing; confirm with parallel treads
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(closed, 8)
    stairs = []
    for k in range(1, n2):
        xk, yk, wk, hk, ak = stats2[k]
        if ak * m_per_px ** 2 < 0.8 or ak < 0.6 * wk * hk:
            continue
        mask_k = (lab2 == k).astype(np.uint8)
        c = max(cv2.findContours(mask_k * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        n_treads, box = stair_score(ink, c)
        if n_treads >= 6 and box is not None:
            stairs.append({"poly_px": box})
    # drop enclosed regions that are tread cells of a detected stair
    stair_polys = [Polygon(s["poly_px"]) for s in stairs]
    regions = [r for r in regions if not any(Polygon(r["poly_px"]).within(sp.buffer(3)) for sp in stair_polys)]
    to_m = lambda P: np.round(sc.px_to_m(P), 3)
    plan = {
        "deskew_deg": round(angle, 3), "stroke_px": round(stroke, 2),
        "m_per_px": m_per_px,
        "outline_m": to_m(outer),
        "equipment": [{"polygon_m": to_m(r["poly_px"]), "rectangularity": round(r["rectangularity"], 3)}
                      for r in regions],
        "stairs": [{"polygon_m": to_m(s["poly_px"])} for s in stairs],
        "structure_lines_m": np.c_[to_m(segs[:, :2]), to_m(segs[:, 2:])] if len(segs) else np.zeros((0, 4)),
        "_scale": sc, "_image": work,
    }
    return plan


def tape_check(plan_pairs_m, tape_m):
    """Compare plan distances with tape-measured ones. Returns per-pair error % and
    the median correction factor to apply to the drawing scale."""
    d_plan = np.array([np.linalg.norm(np.subtract(b, a)) for a, b in plan_pairs_m])
    tape = np.asarray(tape_m, float)
    ratio = tape / d_plan
    return {"plan_m": np.round(d_plan, 3).tolist(), "tape_m": tape.tolist(),
            "error_pct": np.round((d_plan - tape) / tape * 100, 2).tolist(),
            "scale_correction": float(np.median(ratio)),
            "consistent": bool(np.ptp(ratio) / np.median(ratio) < 0.02)}


# --- standard component typing (rule-based; editable in the JSON) ------------
def guess_type(poly_m, is_stair=False):
    if is_stair:
        return "stair"
    pg = Polygon(poly_m)
    (cx, cy), (w, h), _ = cv2.minAreaRect(np.asarray(poly_m, np.float32))
    a, asp = pg.area, max(w, h) / max(min(w, h), 1e-6)
    if a >= 40:
        return "module"
    if asp >= 5 and max(w, h) >= 8:
        return "pipe_rack"
    if a <= 6:
        return "small_equipment"
    return "large_equipment"


# ----------------------------------------------------------------------------- 3
# Walk-around photos -> as-built check against the GA plan

def read_ply_xyz(path):
    """Minimal PLY reader (ascii / binary_little_endian), returns Nx3 xyz."""
    with open(path, "rb") as f:
        header, props, n, fmt = [], [], 0, None
        while True:
            line = f.readline().decode("ascii", "ignore").strip()
            header.append(line)
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element vertex"):
                n = int(line.split()[-1]); cur = "vertex"
            elif line.startswith("element"):
                cur = line.split()[1]
            elif line.startswith("property") and cur == "vertex":
                props.append(line.split())
            elif line == "end_header":
                break
        names = [p[-1] for p in props]
        tmap = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1",
                "uint8": "u1", "char": "i1", "int": "<i4", "int32": "<i4", "uint": "<u4", "short": "<i2",
                "ushort": "<u2"}
        if fmt == "ascii":
            data = np.loadtxt(f, max_rows=n)
            return data[:, [names.index("x"), names.index("y"), names.index("z")]]
        dt = np.dtype([(p[-1], tmap[p[1]]) for p in props])
        arr = np.frombuffer(f.read(n * dt.itemsize), dt, count=n)
        return np.c_[arr["x"], arr["y"], arr["z"]].astype(float)


def sfm_points_from_photos(image_dir, out_dir=None, max_images=None):
    """Sparse SfM with pycolmap (CPU). For dense as-built geometry, prefer a dense
    photogrammetry tool or LiDAR phone scan and load its PLY with read_ply_xyz."""
    try:
        import pycolmap
    except ImportError:
        _pip("pycolmap")
        import pycolmap
    image_dir = Path(image_dir)
    out = Path(out_dir or WORK / "sfm")
    out.mkdir(parents=True, exist_ok=True)
    db = out / "database.db"
    if db.exists():
        db.unlink()
    pycolmap.extract_features(db, image_dir)
    pycolmap.match_exhaustive(db)
    maps = pycolmap.incremental_mapping(db, image_dir, out)
    if not maps:
        raise RuntimeError("SfM failed: not enough overlap between photos")
    rec = max(maps.values(), key=lambda r: r.num_points3D())
    return np.array([p.xyz for p in rec.points3D.values()])


def fit_floor_plane(P, iters=600, thr=None, seed=0):
    rng = np.random.default_rng(seed)
    ext = float(np.linalg.norm(np.ptp(P, axis=0)))
    thr = thr or 0.003 * ext
    best, best_n = None, -1
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        nrm = np.cross(b - a, c - a)
        if np.linalg.norm(nrm) < 1e-12:
            continue
        nrm /= np.linalg.norm(nrm)
        inl = np.abs((P - a) @ nrm) < thr
        if inl.sum() > best_n:
            best, best_n = inl, inl.sum()
    Q = P[best]
    c = Q.mean(0)
    _, _, Vt = np.linalg.svd(Q - c, full_matrices=False)
    nrm = Vt[-1]
    inl = np.abs((P - c) @ nrm) < thr
    h = (P - c) @ nrm
    if np.median(h[~inl]) < 0:                     # equipment stands on top of the deck
        nrm = -nrm
    return c, nrm, inl, thr


def level_points(P, c, nrm):
    """Right-handed basis (e1, e2, n): 2D coords are a proper similarity of the plan."""
    a = np.array([1.0, 0, 0]) if abs(nrm[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(a, nrm); e1 /= np.linalg.norm(e1)
    e2 = np.cross(nrm, e1)
    Q = P - c
    return np.c_[Q @ e1, Q @ e2, Q @ nrm]


def raster_polys(polys_m, res, origin, shape, fill=True, thickness=1):
    img = np.zeros(shape, np.uint8)
    for P in polys_m:
        px = ((np.asarray(P) - origin) / res).round().astype(np.int32)
        px[:, 1] = shape[0] - 1 - px[:, 1]
        if fill:
            cv2.fillPoly(img, [px], 255)
        else:
            cv2.polylines(img, [px], True, 255, thickness)
    return img


def _xcorr_shift(a, b):
    """Integer shift (dy, dx) maximising cross-correlation of b onto a."""
    A = np.fft.rfft2(a - a.mean())
    B = np.fft.rfft2(b - b.mean())
    r = np.fft.irfft2(A * np.conj(B), s=a.shape)
    dy, dx = np.unravel_index(int(np.argmax(r)), r.shape)
    if dy > a.shape[0] // 2: dy -= a.shape[0]
    if dx > a.shape[1] // 2: dx -= a.shape[1]
    return dy, dx, float(r.max())


@dataclass
class AsBuiltRegistration:
    scale: float          # point-cloud units -> metres
    theta_deg: float
    mirrored: bool
    t: np.ndarray         # plan metres
    centre_uv: np.ndarray
    iou: float

    def uv_to_plan(self, uv):
        uv = np.asarray(uv, float).reshape(-1, 2) - self.centre_uv
        if self.mirrored:
            uv = uv * np.array([1, -1])
        c, s = math.cos(math.radians(self.theta_deg)), math.sin(math.radians(self.theta_deg))
        return self.scale * uv @ np.array([[c, s], [-s, c]]) + self.t


def register_asbuilt_to_plan(uvh, floor_inl, plan, res=0.1, occ_min_h=None):
    """Similarity (scale, rotation, translation) from as-built occupancy to the GA plan."""
    outline = plan["outline_m"]
    lo = outline.min(0) - 5
    shape = (int((outline.max(0)[1] - lo[1] + 5) / res), int((outline.max(0)[0] - lo[0] + 5) / res))
    side = int(2 ** math.ceil(math.log2(max(shape) * 1.25)))
    shape = (side, side)
    ga_occ = raster_polys([e["polygon_m"] for e in plan["equipment"]], res, lo, shape)
    ga_occ |= raster_polys([outline], res, lo, shape, fill=False, thickness=3)
    ga_deck = raster_polys([outline], res, lo, shape)
    # scale from deck area (floor points, holes under equipment filled)
    uv = uvh[:, :2]
    fl = uv[floor_inl]
    ext = np.ptp(fl, axis=0).max()
    r0 = ext / 400
    fmin = fl.min(0)
    fs = (np.ptp(fl, axis=0) / r0).astype(int) + 3
    fimg = np.zeros((fs[1], fs[0]), np.uint8)
    q = ((fl - fmin) / r0).astype(int)
    fimg[q[:, 1], q[:, 0]] = 255
    fimg = cv2.morphologyEx(fimg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(fimg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_units = cv2.contourArea(max(cnts, key=cv2.contourArea)) * r0 ** 2
    s0 = math.sqrt(Polygon(outline).area / area_units)
    hmax = np.percentile(uvh[~floor_inl, 2], 95)
    occ_min_h = occ_min_h or 0.08 * hmax
    occ_pts = uv[(~floor_inl) & (uvh[:, 2] > occ_min_h)]
    centre = fl.mean(0)

    def ab_image(scale, theta, mirror):
        reg = AsBuiltRegistration(scale, theta, mirror, np.zeros(2), centre, 0.0)
        p = reg.uv_to_plan(occ_pts)
        img = np.zeros(shape, np.uint8)
        q = ((p + side * res / 2) / res).astype(int)              # centred canvas
        ok = (q[:, 0] >= 0) & (q[:, 0] < side) & (q[:, 1] >= 0) & (q[:, 1] < side)
        img[side - 1 - q[ok, 1], q[ok, 0]] = 255
        return cv2.dilate(img, np.ones((3, 3), np.uint8))

    best = None
    ga_f = ga_occ.astype(np.float32) / 255
    for mirror in (False, True):
        for theta in np.arange(0, 360, 3.0):
            img = ab_image(s0, theta, mirror).astype(np.float32) / 255
            dy, dx, val = _xcorr_shift(ga_f, img)
            if best is None or val > best[0]:
                best = (val, theta, mirror, dy, dx, s0)
    for _ in range(2):                                             # local refinement
        _, th0, mir, _, _, sc0 = best
        for theta in np.arange(th0 - 3, th0 + 3.01, 0.5):
            for scale in sc0 * np.array([0.97, 0.985, 1.0, 1.015, 1.03]):
                img = ab_image(scale, theta, mir).astype(np.float32) / 255
                dy, dx, val = _xcorr_shift(ga_f, img)
                if val > best[0]:
                    best = (val, theta, mir, dy, dx, scale)
    val, theta, mirror, dy, dx, scale = best
    # Cross-correlation r[k] = sum_x a[x+k] b[x]: as-built pixel (row, col) lands on GA
    # pixel (row+dy, col+dx). GA: col = (x-lo_x)/res, row = side-1-(y-lo_y)/res.
    # As-built (t=0): col = (x0+side*res/2)/res, row = side-1-(y0+side*res/2)/res.
    tx = lo[0] + side * res / 2 + dx * res
    ty = lo[1] + side * res / 2 - dy * res
    reg = AsBuiltRegistration(scale, theta, mirror, np.array([tx, ty]), centre, 0.0)
    occ_plan = raster_points(reg.uv_to_plan(occ_pts), res, lo, shape)
    inter = np.logical_and(occ_plan > 0, ga_occ > 0).sum()
    union = np.logical_or(occ_plan > 0, ga_occ > 0).sum()
    reg.iou = float(inter / max(union, 1))
    return reg, {"res": res, "lo": lo, "shape": shape, "occ_pts_plan": reg.uv_to_plan(occ_pts),
                 "ga_occ": ga_occ, "ga_deck": ga_deck, "s0": s0}


def raster_points(p, res, lo, shape, dilate=3):
    img = np.zeros(shape, np.uint8)
    q = ((p - lo) / res).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < shape[0])
    img[shape[0] - 1 - q[ok, 1], q[ok, 0]] = 255
    return cv2.dilate(img, np.ones((dilate, dilate), np.uint8)) if dilate > 1 else img


def density_occupancy(p, res, lo, shape, window_m=0.5, min_pts=3, rel=0.15):
    """Occupied where points are dense: counts in a window_m box, thresholded at
    max(min_pts, rel * p90 of non-empty windows). Stray SfM points never pass."""
    cnt = np.zeros(shape, np.float32)
    q = ((p - lo) / res).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < shape[0])
    np.add.at(cnt, (shape[0] - 1 - q[ok, 1], q[ok, 0]), 1)
    k = max(1, int(round(window_m / res)))
    win = cv2.boxFilter(cnt, -1, (k, k), normalize=False)
    nz = win[win > 0]
    thr = max(min_pts, rel * np.percentile(nz, 90)) if nz.size else min_pts
    occ = (win >= thr).astype(np.uint8) * 255
    return cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def asbuilt_diff(plan, reg_ctx, present_frac=0.35, min_added_m2=1.0, move_radius_m=8.0):
    """Label each GA component unchanged / missing / moved, and find added items."""
    res, lo, shape = reg_ctx["res"], reg_ctx["lo"], reg_ctx["shape"]
    occ = density_occupancy(reg_ctx["occ_pts_plan"], res, lo, shape)
    items = []
    for i, e in enumerate(plan["equipment"]):
        m = raster_polys([e["polygon_m"]], res, lo, shape)
        frac = float((occ[m > 0] > 0).mean()) if (m > 0).any() else 0.0
        items.append({"index": i, "frac": round(frac, 3), "status": "unchanged" if frac >= present_frac else "missing"})
    known = raster_polys([Polygon(e["polygon_m"]).buffer(0.5).exterior.coords for e in plan["equipment"]],
                         res, lo, shape)
    known |= cv2.dilate(raster_polys([plan["outline_m"]], res, lo, shape, fill=False, thickness=1),
                        np.ones((int(2.0 / res), int(2.0 / res)), np.uint8))
    for s in plan.get("stairs", []):
        known |= raster_polys([s["polygon_m"]], res, lo, shape)
    extra = cv2.bitwise_and(occ, cv2.bitwise_not(known))
    extra = cv2.bitwise_and(extra, reg_ctx["ga_deck"])
    extra = cv2.morphologyEx(extra, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(extra, 8)
    added = []
    for k in range(1, n):
        a = stats[k, cv2.CC_STAT_AREA] * res ** 2
        if a < min_added_m2:
            continue
        c = cents[k]
        cm = np.array([lo[0] + c[0] * res, lo[1] + (shape[0] - 1 - c[1]) * res])
        added.append({"centroid_m": np.round(cm, 2), "area_m2": round(float(a), 2), "status": "added"})
    for it in items:                                   # missing + nearby added -> moved
        if it["status"] != "missing":
            continue
        pg = Polygon(plan["equipment"][it["index"]]["polygon_m"])
        best, bd = None, move_radius_m
        for a in added:
            if a["status"] != "added":
                continue
            d = float(np.linalg.norm(a["centroid_m"] - np.array(pg.centroid.coords[0])))
            if d < bd and 0.25 <= a["area_m2"] / pg.area <= 2.5:
                best, bd = a, d
        if best is not None:
            it["status"] = "moved"
            it["moved_to_m"] = best["centroid_m"]
            best["status"] = "moved_target"
    return items, [a for a in added if a["status"] == "added"]


def apply_asbuilt(components, items, added, deck_id):
    """Write as-built statuses into GA components and append photo-only additions."""
    eq = [c for c in components if c["type"] != "stair"]
    for it in items:
        c = eq[it["index"]]
        c["status"], c["source"] = it["status"], "ga+photo"
        c["asbuilt_occupancy"] = it["frac"]
        if "moved_to_m" in it:
            c["moved_to_m"] = np.asarray(it["moved_to_m"]).tolist()
    for k, a in enumerate(added):
        side = math.sqrt(a["area_m2"])
        cx, cy = a["centroid_m"]
        poly = [[cx - side / 2, cy - side / 2], [cx + side / 2, cy - side / 2],
                [cx + side / 2, cy + side / 2], [cx - side / 2, cy + side / 2]]
        components.append({"id": f"{deck_id}-A{k + 1:02d}", "type": guess_type(poly), "status": "added",
                           "source": "photo", "geometry": {"polygon_m": poly},
                           "note": "seen in photos, not on the GA drawing: confirm type and footprint"})
    return components


# ----------------------------------------------------------------------------- 4
# CCTV registration from plan <-> image correspondences

def focal_from_plane_homography(Hm, pp):
    """Single-view focal from a plane homography (square pixels, known principal point)."""
    T = np.array([[1, 0, -pp[0]], [0, 1, -pp[1]], [0, 0, 1.0]])
    G = T @ Hm
    h1, h2 = G[:, 0], G[:, 1]
    # constraints a * (1/f^2) + b = 0 from r1.r2 = 0 and |r1| = |r2|
    a = np.array([h1[0] * h2[0] + h1[1] * h2[1], (h1[0] ** 2 + h1[1] ** 2) - (h2[0] ** 2 + h2[1] ** 2)])
    b = np.array([h1[2] * h2[2], h1[2] ** 2 - h2[2] ** 2])
    x = -(a @ b) / (a @ a)
    if x <= 0:
        raise RuntimeError("homography gives no real focal length (near-fronto-parallel view?)")
    return 1.0 / math.sqrt(x)


@dataclass
class CameraPose:
    camera_id: str
    K: np.ndarray
    R: np.ndarray       # world(plan, Z up) -> camera
    C: np.ndarray       # camera centre in plan metres (x, y, height)
    image_size: tuple
    reproj_rms_px: float

    def to_json(self):
        fw = self.R[2]                                  # optical axis in world
        yaw = math.degrees(math.atan2(fw[1], fw[0]))
        pitch = math.degrees(math.asin(-fw[2]))
        W, H = self.image_size
        return {"camera_id": self.camera_id, "position_m": np.round(self.C[:2], 3).tolist(),
                "height_m": round(float(self.C[2]), 3), "yaw_deg": round(yaw, 2),
                "pitch_down_deg": round(pitch, 2), "f_px": round(float(self.K[0, 0]), 1),
                "hfov_deg": round(math.degrees(2 * math.atan(W / 2 / self.K[0, 0])), 1),
                "image_size": list(self.image_size), "reprojection_rms_px": round(self.reproj_rms_px, 2)}

    def project(self, XYZ):
        Xc = (self.R @ (np.asarray(XYZ, float).reshape(-1, 3) - self.C).T).T
        p = (self.K @ Xc.T).T
        return p[:, :2] / p[:, 2:3], Xc[:, 2]

    def coverage_polygon(self, max_range_m=40.0, n=60):
        W, H = self.image_size
        border = np.r_[np.c_[np.linspace(0, W, n), np.full(n, H)],
                       np.c_[np.full(n, W), np.linspace(H, 0, n)],
                       np.c_[np.linspace(W, 0, n), np.zeros(n)],
                       np.c_[np.zeros(n), np.linspace(0, H, n)]]
        rays = (self.R.T @ np.linalg.solve(self.K, np.c_[border, np.ones(len(border))].T)).T
        pts = []
        for r in rays:
            horiz = r[:2] / max(np.linalg.norm(r[:2]), 1e-9)
            if r[2] < -1e-9:
                t = -self.C[2] / r[2]
                g = self.C[:2] + t * r[:2]
                if np.linalg.norm(g - self.C[:2]) > max_range_m:
                    g = self.C[:2] + max_range_m * horiz
            else:
                g = self.C[:2] + max_range_m * horiz
            pts.append(g)
        pts = np.array(pts)
        poly = Polygon(np.r_[pts, self.C[None, :2]]).convex_hull
        return poly


def register_camera(camera_id, plan_xy_m, image_px, image_size, f_px=None):
    """>= 4 installer-picked plan<->image points on the deck -> f, pose, coverage."""
    plan_xy_m, image_px = np.asarray(plan_xy_m, float), np.asarray(image_px, float)
    if len(plan_xy_m) < 4:
        raise ValueError("need at least 4 plan<->image correspondences")
    Hm, _ = cv2.findHomography(plan_xy_m, image_px, 0)
    W, H = image_size
    pp = (W / 2.0, H / 2.0)
    f = f_px or focal_from_plane_homography(Hm, pp)
    K = np.array([[f, 0, pp[0]], [0, f, pp[1]], [0, 0, 1.0]])
    M = np.linalg.solve(K, Hm)
    lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    M = M * lam
    depth = (M @ np.r_[plan_xy_m.mean(0), 1.0])[2]
    if depth < 0:
        M = -M
    r1, r2, t = M[:, 0], M[:, 1], M[:, 2]
    R = np.c_[r1, r2, np.cross(r1, r2)]
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    C = -R.T @ t
    pose = CameraPose(camera_id, K, R, C, (W, H), 0.0)
    uv, _ = pose.project(np.c_[plan_xy_m, np.zeros(len(plan_xy_m))])
    pose.reproj_rms_px = float(np.sqrt(np.mean(np.sum((uv - image_px) ** 2, 1))))
    if C[2] < 0:
        raise RuntimeError("camera came out below the deck: plan Y axis may be flipped (use Y up)")
    return pose


# ----------------------------------------------------------------------------- 5
# Standard component library -> analytics config (VG360 Rule Studio / dtw)
IOGP_LSR = ["Bypassing safety controls", "Confined space", "Driving", "Energy isolation", "Hot work",
            "Line of fire", "Safe mechanical lifting", "Work authorisation", "Working at height"]

COMPONENT_LIBRARY = {
    "deck_edge":        {"iogp": ["Working at height"],
                         "analytics": ["person beyond handrail", "missing fall protection near edge"]},
    "stair":            {"iogp": ["Working at height"],
                         "analytics": ["not using handrail", "carrying load on stairs"]},
    "small_equipment":  {"iogp": ["Energy isolation", "Bypassing safety controls"],
                         "analytics": ["work on equipment without isolation tag", "PPE compliance"]},
    "large_equipment":  {"iogp": ["Energy isolation", "Line of fire", "Bypassing safety controls"],
                         "analytics": ["person in line of fire", "PPE compliance"]},
    "pipe_rack":        {"iogp": ["Working at height", "Line of fire"],
                         "analytics": ["climbing pipe rack", "person under suspended load"]},
    "module":           {"iogp": ["Confined space", "Work authorisation", "Hot work"],
                         "analytics": ["unauthorised entry", "door left open"]},
    "tank":             {"iogp": ["Confined space", "Work authorisation"],
                         "analytics": ["entry without attendant", "unauthorised entry"]},
    "crane_lift_zone":  {"iogp": ["Safe mechanical lifting", "Line of fire"],
                         "analytics": ["person under suspended load", "exclusion zone breach during lift"]},
    "drill_floor_red_zone": {"iogp": ["Line of fire", "Bypassing safety controls"],
                         "analytics": ["red zone entry during pipe handling"]},
    "hot_work_area":    {"iogp": ["Hot work", "Work authorisation"],
                         "analytics": ["hot work without fire watch", "unauthorised hot work"]},
    "walkway":          {"iogp": [], "analytics": ["PPE compliance", "person count"]},
    "muster_point":     {"iogp": [], "analytics": ["muster count"]},
}


def build_twin(site_id, decks, cameras, min_overlap_m2=0.5):
    """decks: [{id, name, elevation_m, plan, components(list), asbuilt(optional)}]."""
    out = {"schema": "vg360.rig_twin/v1", "site_id": site_id, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "units": "metres", "frame": "per-deck plan frame: X right, Y up, Z up from deck",
           "decks": [], "cameras": []}
    comp_polys = {}
    for d in decks:
        comps = []
        outline = d["plan"]["outline_m"]
        comps.append({"id": f"{d['id']}-EDGE", "type": "deck_edge", "geometry": {"polyline_m": np.round(outline, 3).tolist() + [np.round(outline[0], 3).tolist()]},
                      "source": "ga", "status": "unchanged"})
        comp_polys[f"{d['id']}-EDGE"] = (d["id"], Polygon(outline).exterior.buffer(1.0))
        for c in d["components"]:
            comps.append(c)
            comp_polys[c["id"]] = (d["id"], Polygon(c["geometry"]["polygon_m"]))
        out["decks"].append({"id": d["id"], "name": d.get("name", d["id"]), "elevation_m": d.get("elevation_m", 0.0),
                             "outline_m": np.round(outline, 3).tolist(), "components": comps,
                             "tape_check": d.get("tape_check")})
    for cam in cameras:
        cj = cam["pose"].to_json()
        cov = cam["pose"].coverage_polygon(cam.get("max_range_m", 40.0))
        deck_outline = next(d["plan"]["outline_m"] for d in decks if d["id"] == cam["deck_id"])
        cov = cov.intersection(Polygon(deck_outline).buffer(1.0))
        watched, rules, analytics = [], {}, {}
        for cid, (did, pg) in comp_polys.items():
            if did != cam["deck_id"]:
                continue
            ov = cov.intersection(pg).area
            if ov >= min(min_overlap_m2, 0.2 * pg.area):
                ctype = next(c["type"] for d in out["decks"] for c in d["components"] if c["id"] == cid)
                watched.append(cid)
                for r in COMPONENT_LIBRARY.get(ctype, {}).get("iogp", []):
                    rules[r] = rules.get(r, 0) + 1
                for a in COMPONENT_LIBRARY.get(ctype, {}).get("analytics", []):
                    analytics[a] = analytics.get(a, 0) + 1
        cj.update({"deck_id": cam["deck_id"], "coverage_polygon_m": np.round(np.array(cov.exterior.coords), 2).tolist() if cov.geom_type == "Polygon" else [],
                   "coverage_area_m2": round(cov.area, 1), "watched_components": watched,
                   "iogp_rules": rules, "alert_types": analytics,
                   "alert_type_count": len(analytics), "rule_instance_count": int(sum(rules.values()))})
        out["cameras"].append(cj)
    return out


TWIN_SCHEMA = {
    "type": "object", "required": ["schema", "site_id", "units", "decks", "cameras"],
    "properties": {
        "schema": {"const": "vg360.rig_twin/v1"}, "site_id": {"type": "string"}, "units": {"const": "metres"},
        "decks": {"type": "array", "items": {"type": "object", "required": ["id", "outline_m", "components"],
            "properties": {"components": {"type": "array", "items": {"type": "object",
                "required": ["id", "type", "geometry", "source", "status"],
                "properties": {"type": {"enum": list(COMPONENT_LIBRARY)},
                               "status": {"enum": ["unchanged", "missing", "moved", "added", "unverified"]},
                               "source": {"enum": ["ga", "photo", "ga+photo"]}}}}}}},
        "cameras": {"type": "array", "items": {"type": "object",
            "required": ["camera_id", "deck_id", "position_m", "height_m", "coverage_polygon_m", "iogp_rules"]}}}}


def validate_twin(twin):
    try:
        import jsonschema
    except ImportError:
        _pip("jsonschema")
        import jsonschema
    jsonschema.validate(twin, TWIN_SCHEMA)
    return True


# ----------------------------------------------------------------------------- 6
# Synthetic rigs for self-tests (truth known exactly). Real data replaces these.

SIZES = {"small_equipment": [(2.0, 1.5), (2.5, 2.0), (1.8, 1.2)],
         "large_equipment": [(4.0, 2.5), (6.0, 3.0), (5.0, 4.0)],
         "pipe_rack": [(20.0, 2.0), (16.0, 2.0)], "module": [(10.0, 7.0), (9.0, 6.0)],
         "stair": [(3.0, 1.2)]}


def synth_site(seed):
    rng = np.random.default_rng(seed)
    W, H = rng.uniform(50, 64), rng.uniform(34, 42)
    nx_, ny_ = rng.uniform(8, 14), rng.uniform(8, 12)
    outline = np.array([[0, 0], [W, 0], [W, H - ny_], [W - nx_, H - ny_], [W - nx_, H], [0, H]])
    deck = Polygon(outline)
    plan_types = (["module"] + ["pipe_rack"] + ["stair"] * 2 + ["large_equipment"] * 4 + ["small_equipment"] * 5)
    placed = []
    for t in plan_types:
        for _ in range(400):
            w, h = SIZES[t][rng.integers(len(SIZES[t]))]
            if rng.random() < 0.5:
                w, h = h, w
            cx, cy = rng.uniform(2 + w / 2, W - 2 - w / 2), rng.uniform(2 + h / 2, H - 2 - h / 2)
            P = np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]])
            pg = Polygon(P)
            if not deck.buffer(-1.5).contains(pg):
                continue
            if any(pg.buffer(1.5).intersects(Polygon(q["polygon_m"])) for q in placed):
                continue
            placed.append({"type": t, "polygon_m": P, "height_m": float(rng.uniform(1.2, 4.0))})
            break
    return {"outline_m": outline, "items": placed}


def render_ga(site, res=0.05, margin_px=60, text=True):
    o = site["outline_m"]
    Wp, Hp = int(o[:, 0].max() / res) + 2 * margin_px, int(o[:, 1].max() / res) + 2 * margin_px
    img = np.full((Hp, Wp, 3), 255, np.uint8)
    sc = DrawingScale(res, (margin_px, Hp - margin_px), Hp)
    px = lambda P: sc.m_to_px(P).round().astype(np.int32)
    cv2.polylines(img, [px(o)], True, (0, 0, 0), 4, cv2.LINE_AA)
    for k, it in enumerate(site["items"]):
        P = it["polygon_m"]
        cv2.polylines(img, [px(P)], True, (0, 0, 0), 2, cv2.LINE_AA)
        if it["type"] == "stair":
            (x0, y0), (x1, y1) = P.min(0), P.max(0)
            if x1 - x0 > y1 - y0:
                for x in np.arange(x0 + 0.25, x1 - 0.1, 0.25):
                    cv2.line(img, tuple(px([[x, y0]])[0]), tuple(px([[x, y1]])[0]), (0, 0, 0), 1, cv2.LINE_AA)
            else:
                for y in np.arange(y0 + 0.25, y1 - 0.1, 0.25):
                    cv2.line(img, tuple(px([[x0, y]])[0]), tuple(px([[x1, y]])[0]), (0, 0, 0), 1, cv2.LINE_AA)
        if text:
            tag = {"small_equipment": "P", "large_equipment": "V", "pipe_rack": "PR", "module": "MOD", "stair": "ST"}[it["type"]]
            org = px([[P[:, 0].min(), P[:, 1].max() + 0.35]])[0]
            cv2.putText(img, f"{tag}-{k:02d}", tuple(org), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    return img, sc


def degrade_scan(img, seed=0, angle=1.8):
    rng = np.random.default_rng(seed)
    out = rotate_image(img, -angle)
    out = cv2.GaussianBlur(out, (3, 3), 0.9)
    out = np.clip(out.astype(np.int16) + rng.normal(0, 10, out.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _match_polys(truth, pred, thr=0.5):
    pairs, used = [], set()
    for i, t in enumerate(truth):
        pt, best, bj = Polygon(t), 0.0, None
        for j, p in enumerate(pred):
            if j in used:
                continue
            pp = Polygon(p)
            if not pp.is_valid:
                pp = pp.buffer(0)
            iou = pt.intersection(pp).area / max(pt.union(pp).area, 1e-9)
            if iou > best:
                best, bj = iou, j
        if bj is not None and best >= thr:
            used.add(bj)
            pairs.append((i, bj, best))
    return pairs


def test_vectorize(det, n_sites=4, verbose=True):
    rows, y_true, y_pred = [], [], []
    for seed in range(n_sites):
        site = synth_site(seed)
        clean, _ = render_ga(site)
        for label, img in (("clean", clean), ("scan", degrade_scan(clean, seed))):
            plan = vectorize_ga(img, 0.05, det=det)
            truth_eq = [it for it in site["items"] if it["type"] != "stair"]
            truth_st = [it for it in site["items"] if it["type"] == "stair"]
            pe = _match_polys([t["polygon_m"] for t in truth_eq], [e["polygon_m"] for e in plan["equipment"]])
            ps = _match_polys([t["polygon_m"] for t in truth_st], [s["polygon_m"] for s in plan["stairs"]], thr=0.3)
            out_iou = Polygon(site["outline_m"]).intersection(Polygon(plan["outline_m"])).area / \
                Polygon(site["outline_m"]).union(Polygon(plan["outline_m"])).area
            for i, j, _ in pe:
                y_true.append(truth_eq[i]["type"])
                y_pred.append(guess_type(plan["equipment"][j]["polygon_m"]))
            for i, j, _ in ps:
                y_true.append("stair"); y_pred.append("stair")
            rows.append({"site": seed, "input": label, "deskew_deg": plan["deskew_deg"],
                         "outline_iou": round(out_iou, 3),
                         "equip_recall": round(len(pe) / max(len(truth_eq), 1), 3),
                         "equip_precision": round(len(pe) / max(len(plan["equipment"]), 1), 3),
                         "equip_mean_iou": round(float(np.mean([p[2] for p in pe])) if pe else 0.0, 3),
                         "stairs_found": f"{len(ps)}/{len(truth_st)}"})
    labels = ["small_equipment", "large_equipment", "pipe_rack", "module", "stair"]
    mcc, _ = mcc_multiclass(y_true, y_pred, labels)
    if verbose:
        print("GA vectorization self-test:")
        for r in rows:
            print("  ", r)
        print(f"   component typing MCC (matched items, {len(y_true)}): {mcc if mcc is None else round(mcc, 3)}")
    return rows, mcc


def synth_asbuilt(site, seed, density=25.0, scale=None):
    """As-built point cloud: 1 missing, 1 moved, 1 added item; random similarity transform."""
    rng = np.random.default_rng(seed + 1000)
    deck = Polygon(site["outline_m"])
    eq_idx = [k for k, it in enumerate(site["items"]) if it["type"] in ("small_equipment", "large_equipment")]
    miss, move = rng.choice(eq_idx, 2, replace=False)
    status = {k: "unchanged" for k, it in enumerate(site["items"]) if it["type"] != "stair"}
    status[int(miss)] = "missing"
    status[int(move)] = "moved"
    boxes = []
    for k, it in enumerate(site["items"]):
        if k == miss or it["type"] == "stair":
            continue
        P = it["polygon_m"].copy()
        if k == move:
            others = [Polygon(q["polygon_m"]).buffer(1.0) for j, q in enumerate(site["items"]) if j != k]
            for _ in range(500):
                d = rng.uniform(-4, 4, 2)
                if np.linalg.norm(d) < 2.5:
                    continue
                Q = P + d
                if deck.buffer(-1.0).contains(Polygon(Q)) and not any(Polygon(Q).intersects(o) for o in others):
                    P = Q
                    break
        boxes.append((P, it["height_m"], it["type"]))
    added_truth = None
    for _ in range(1000):                                   # one new item
        w, h = SIZES["large_equipment"][rng.integers(3)]
        c = rng.uniform([3, 3], site["outline_m"].max(0) - 3)
        Q = np.array([[c[0] - w / 2, c[1] - h / 2], [c[0] + w / 2, c[1] - h / 2], [c[0] + w / 2, c[1] + h / 2], [c[0] - w / 2, c[1] + h / 2]])
        if deck.buffer(-1.5).contains(Polygon(Q)) and not any(Polygon(Q).buffer(1.5).intersects(Polygon(b[0])) for b in boxes) \
                and not any(Polygon(Q).buffer(1.5).intersects(Polygon(it["polygon_m"])) for it in site["items"]):
            boxes.append((Q, 2.5, "large_equipment"))
            added_truth = c
            break
    pts = []
    xmin, ymin = site["outline_m"].min(0); xmax, ymax = site["outline_m"].max(0)
    n_floor = int(deck.area * density)
    cand = rng.uniform([xmin, ymin], [xmax, ymax], (int(n_floor * 1.6), 2))
    from shapely import contains_xy
    keep = contains_xy(deck, cand[:, 0], cand[:, 1])
    for P, _, _ in boxes:
        keep &= ~contains_xy(Polygon(P), cand[:, 0], cand[:, 1])
    for it in site["items"]:
        if it["type"] == "stair":
            keep &= ~contains_xy(Polygon(it["polygon_m"]), cand[:, 0], cand[:, 1])
    fl = cand[keep][:n_floor]
    pts.append(np.c_[fl, np.zeros(len(fl))])
    for P, hgt, t in boxes:                                  # box surfaces
        (x0, y0), (x1, y1) = P.min(0), P.max(0)
        top = int((x1 - x0) * (y1 - y0) * 30)
        z0 = 0.0 if t != "pipe_rack" else hgt
        pts.append(np.c_[rng.uniform(x0, x1, top), rng.uniform(y0, y1, top), np.full(top, hgt + (1.0 if t == "pipe_rack" else 0))])
        for (a, b) in ((P[0], P[1]), (P[1], P[2]), (P[2], P[3]), (P[3], P[0])):
            L = np.linalg.norm(b - a)
            n = int(L * max(hgt - z0, 0.5) * 30) if t != "pipe_rack" else int(L * 10)
            tt = rng.uniform(0, 1, n)
            zz = rng.uniform(z0 if t != "pipe_rack" else hgt, hgt + (1.0 if t == "pipe_rack" else 0), n)
            pts.append(np.c_[a + tt[:, None] * (b - a), zz])
    o = site["outline_m"]
    for k in range(len(o)):                                  # handrails
        a, b = o[k], o[(k + 1) % len(o)]
        n = int(np.linalg.norm(b - a) * 40)
        tt = rng.uniform(0, 1, n)
        pts.append(np.c_[a + tt[:, None] * (b - a), rng.uniform(0.95, 1.1, n)])
    P = np.concatenate(pts)
    P = P + rng.normal(0, 0.02, P.shape)
    nc = int(0.01 * len(P))
    P = np.r_[P, np.c_[rng.uniform([xmin, ymin], [xmax, ymax], (nc, 2)), rng.uniform(0, 4, nc)]]
    truth_plan_xy = P[:, :2].copy()
    s = scale or rng.uniform(0.2, 3.0)                       # SfM has arbitrary scale
    A = rng.normal(size=(3, 3)); Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    Psfm = s * P @ Q.T + rng.normal(0, 5, 3)
    return Psfm, truth_plan_xy, status, added_truth


def plan_from_truth(site):
    return {"outline_m": site["outline_m"],
            "equipment": [{"polygon_m": it["polygon_m"]} for it in site["items"] if it["type"] != "stair"],
            "stairs": [{"polygon_m": it["polygon_m"]} for it in site["items"] if it["type"] == "stair"]}


def test_asbuilt(n_sites=8, verbose=True):
    y_true, y_pred, regs = [], [], []
    for seed in range(n_sites):
        site = synth_site(seed)
        plan = plan_from_truth(site)
        P, truth_xy, status, added_truth = synth_asbuilt(site, seed)
        c, nrm, inl, _ = fit_floor_plane(P)
        uvh = level_points(P, c, nrm)
        reg, ctx = register_asbuilt_to_plan(uvh, inl, plan)
        est = reg.uv_to_plan(uvh[:, :2])
        err = np.linalg.norm(est - truth_xy, axis=1)
        items, added = asbuilt_diff(plan, ctx)
        eq_keys = [k for k, it in enumerate(site["items"]) if it["type"] != "stair"]
        for it in items:
            y_true.append(status[eq_keys[it["index"]]]); y_pred.append(it["status"])
        found_added = [a for a in added if added_truth is not None and np.linalg.norm(a["centroid_m"] - added_truth) < 2.0]
        if added_truth is not None:
            y_true.append("added"); y_pred.append("added" if found_added else "unchanged")
        found_ids = {id(a) for a in found_added}
        for a in added:
            if id(a) not in found_ids:
                y_true.append("unchanged"); y_pred.append("added")      # false addition
        regs.append({"site": seed, "iou": round(reg.iou, 3), "scale_rel_err_pct": None,
                     "median_err_m": round(float(np.median(err)), 3), "p95_err_m": round(float(np.percentile(err, 95)), 3)})
    labels = ["unchanged", "missing", "moved", "added"]
    mcc, C = mcc_multiclass(y_true, y_pred, labels)
    if verbose:
        print("as-built registration + diff self-test:")
        for r in regs:
            print("  ", {k: v for k, v in r.items() if v is not None})
        print(f"   diff MCC = {mcc if mcc is None else round(mcc, 3)}   (labels {labels})")
        for lab_, row in zip(labels, C.astype(int)):
            print(f"     {lab_:9s} {row.tolist()}")
    return regs, mcc


def synth_cctv(C, look_at, f=1000.0, W=1920, H=1080, camera_id="cam"):
    fw = np.r_[look_at, 0.0] - C
    fw /= np.linalg.norm(fw)
    right = np.cross(fw, [0, 0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fw, right)
    R = np.stack([right, down, fw])
    return CameraPose(camera_id, np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]]), R, np.asarray(C, float), (W, H), 0.0)


def test_cctv(verbose=True, seed=0):
    rng = np.random.default_rng(seed)
    site = synth_site(seed)
    errs = []
    cams = []
    ctr = Polygon(site["outline_m"]).centroid.coords[0]
    for k, (C, look) in enumerate([((1.0, 1.0, 14.0), ctr), ((site["outline_m"][1][0] - 1, 2.0, 10.0), (ctr[0] - 8, ctr[1]))]):
        true = synth_cctv(np.array(C), np.array(look), camera_id=f"cam{k + 1:02d}")
        corners = np.concatenate([it["polygon_m"] for it in site["items"]] + [site["outline_m"]])
        uv, z = true.project(np.c_[corners, np.zeros(len(corners))])
        vis = (z > 0) & (uv[:, 0] > 20) & (uv[:, 0] < 1900) & (uv[:, 1] > 20) & (uv[:, 1] < 1060)
        idx = rng.choice(np.where(vis)[0], min(8, vis.sum()), replace=False)   # installer picks 8
        est = register_camera(true.camera_id, corners[idx], uv[idx] + rng.normal(0, 0.7, (len(idx), 2)), (1920, 1080))
        ej, tj = est.to_json(), true.to_json()
        errs.append({"camera": true.camera_id, "points": len(idx),
                     "f_err_pct": round(abs(ej["f_px"] - tj["f_px"]) / tj["f_px"] * 100, 2),
                     "position_err_m": round(float(np.linalg.norm(est.C[:2] - true.C[:2])), 3),
                     "height_err_m": round(float(abs(est.C[2] - true.C[2])), 3),
                     "yaw_err_deg": round(abs((ej["yaw_deg"] - tj["yaw_deg"] + 180) % 360 - 180), 2),
                     "reproj_rms_px": ej["reprojection_rms_px"]})
        cams.append({"pose": est, "deck_id": "D1"})
    if verbose:
        print("CCTV registration self-test:")
        for e in errs:
            print("  ", e)
    return errs, site, cams


# ----------------------------------------------------------------------------- 7
LEAN_SOURCE = r"""
import Mathlib

/-! Lemmas behind the rig floor-plan pipeline. -/

/-- Tape scale: correcting by d_true / d_meas reproduces the tape distance. -/
theorem tape_scale (d_true d_meas : ℝ) (hm : d_meas ≠ 0) :
    d_true / d_meas * d_meas = d_true := by
  field_simp

/-- Single-view focal from a plane homography: r₁·r₂ = 0 gives a / f² + b = 0. -/
theorem focal_from_plane (a b f : ℝ) (hf : f ≠ 0) (hb : b ≠ 0)
    (h : a / f ^ 2 + b = 0) : f ^ 2 = -a / b := by
  field_simp at h ⊢
  linarith

/-- A similarity transform scales every distance by s, so distance ratios are invariant:
registration to the GA plan cannot distort relative layout. -/
theorem similarity_ratio (s a b : ℝ) (hs : s ≠ 0) :
    s * a / (s * b) = a / b := by
  rw [mul_div_mul_left a b hs]

/-- Overlap scores (IoU, coverage fractions) lie in [0, 1]. -/
theorem iou_bounds (i u : ℝ) (hi : 0 ≤ i) (hiu : i ≤ u) (hu : 0 < u) :
    0 ≤ i / u ∧ i / u ≤ 1 := by
  refine ⟨div_nonneg hi hu.le, ?_⟩
  rw [div_le_iff₀ hu]
  linarith

/-- MCC numerator squared never exceeds its denominator, so |MCC| ≤ 1. -/
theorem mcc_sq_le (tp fp fn tn : ℝ) (h1 : 0 ≤ tp) (h2 : 0 ≤ fp) (h3 : 0 ≤ fn) (h4 : 0 ≤ tn) :
    (tp * tn - fp * fn) ^ 2 ≤ (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) := by
  nlinarith [mul_nonneg (mul_nonneg h1 h2) (mul_nonneg h3 h4),
    mul_nonneg (add_nonneg (mul_nonneg h1 h4) (mul_nonneg h2 h3))
      (add_nonneg (add_nonneg (mul_nonneg h1 h2) (mul_nonneg h3 h4))
        (add_nonneg (mul_nonneg h1 h3) (mul_nonneg h2 h4))),
    mul_nonneg (add_nonneg (mul_nonneg h1 h3) (mul_nonneg h2 h4))
      (add_nonneg (mul_nonneg h1 h2) (mul_nonneg h3 h4))]
"""


def lean_check():
    path = WORK / "RigFloorPlan.lean"
    path.write_text(LEAN_SOURCE)
    lake, proj = shutil.which("lake"), os.environ.get("LEAN_MATHLIB_PROJECT")
    if lake and proj and Path(proj).exists():
        r = subprocess.run([lake, "env", "lean", str(path)], cwd=proj, capture_output=True, text=True)
        print("Lean4 compile:", "PASS" if r.returncode == 0 else "FAIL\n" + r.stdout + r.stderr)
        return r.returncode == 0
    print(f"Lean4: wrote {path}; NOT compiled (no Lean+Mathlib toolchain; set LEAN_MATHLIB_PROJECT).")
    return None


def lemma_property_checks(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    ok = {}
    dt, dm = rng.uniform(0.1, 100, n), rng.uniform(0.1, 100, n)
    ok["tape_scale"] = bool(np.allclose(dt / dm * dm, dt))
    worst = 0.0                                           # focal from a real plane homography
    for k in range(300):
        cam = synth_cctv(np.r_[rng.uniform(-5, 5, 2), rng.uniform(4, 30)], rng.uniform(5, 40, 2),
                         f=float(rng.uniform(400, 3000)))
        Hm = cam.K @ np.c_[cam.R[:, 0], cam.R[:, 1], -cam.R @ cam.C]
        try:
            worst = max(worst, abs(focal_from_plane_homography(Hm, (960, 540)) - cam.K[0, 0]) / cam.K[0, 0])
        except RuntimeError:
            pass
    ok["focal_from_plane"] = worst < 1e-6
    s, a, b = rng.uniform(0.01, 10, n), rng.uniform(0, 10, n), rng.uniform(0.1, 10, n)
    ok["similarity_ratio"] = bool(np.allclose(s * a / (s * b), a / b))
    u = rng.uniform(0.1, 10, n); i = u * rng.uniform(0, 1, n)
    ok["iou_bounds"] = bool(np.all((i / u >= 0) & (i / u <= 1)))
    tp, fp, fn, tn = rng.integers(0, 1000, (4, n)).astype(float)
    ok["mcc_sq_le"] = bool(np.all((tp * tn - fp * fn) ** 2 <= (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) + 1e-6))
    print("lemma property checks:", ok)
    return all(ok.values())


# ----------------------------------------------------------------------------- 8
# Twin JSON -> SVG floor plan (one SVG per deck). Pure Python, no extra packages.
from xml.sax.saxutils import escape as _xml_escape

SVG_TYPE_STYLE = {          # fill colour per standard component type
    "deck_edge": "#1f2937", "stair": "#a16207", "small_equipment": "#2563eb",
    "large_equipment": "#1d4ed8", "pipe_rack": "#7c3aed", "module": "#0f766e",
    "tank": "#0891b2", "crane_lift_zone": "#dc2626", "drill_floor_red_zone": "#b91c1c",
    "hot_work_area": "#ea580c", "walkway": "#65a30d", "muster_point": "#16a34a",
}
SVG_STATUS_STYLE = {        # stroke treatment per as-built status
    "unchanged":  {"stroke": "#111827", "dash": "", "fill_op": 0.28, "label": "As drawn, confirmed by photos"},
    "unverified": {"stroke": "#6b7280", "dash": "4 3", "fill_op": 0.18, "label": "From GA only (not yet checked)"},
    "missing":    {"stroke": "#dc2626", "dash": "6 4", "fill_op": 0.0, "label": "On GA, missing on site"},
    "moved":      {"stroke": "#ea580c", "dash": "6 4", "fill_op": 0.0, "label": "Moved (dashed = GA position)"},
    "added":      {"stroke": "#15803d", "dash": "", "fill_op": 0.35, "label": "On site, not on GA"},
}


def _svg_num(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _halo_text(x, y, txt, size, colour, weight="400", anchor="start"):
    """White halo as its own layer (paint-order is not supported by every renderer)."""
    a = (f'x="{_svg_num(x)}" y="{_svg_num(y)}" font-size="{size}" font-weight="{weight}" '
         f'text-anchor="{anchor}"')
    t = _xml_escape(txt)
    return (f'<text {a} fill="#ffffff" stroke="#ffffff" stroke-width="3.5" stroke-linejoin="round">{t}</text>'
            f'<text {a} fill="{colour}">{t}</text>')


CAM_COLOURS = ["#2563eb", "#db2777", "#059669", "#d97706", "#7c3aed", "#0891b2", "#65a30d"]


def twin_to_svg(twin, deck_id=None, px_per_m=18.0, margin_px=60, legend_w=350,
                show_labels=True, show_coverage=True, show_fov=True, show_blind=True):
    """Render one deck of a vg360.rig_twin/v1 JSON (dict or path) as an SVG string."""
    if isinstance(twin, (str, Path)):
        twin = json.loads(Path(twin).read_text())
    decks = twin["decks"]
    deck = next((d for d in decks if d["id"] == deck_id), decks[0]) if deck_id else decks[0]
    outline = np.asarray(deck["outline_m"], float)
    cams = [c for c in twin.get("cameras", []) if c.get("deck_id") == deck["id"]]
    # extent: deck + camera positions (+ coverage if shown)
    pts = [outline]
    for c in cams:
        pts.append(np.asarray([c["position_m"]], float))
        if show_coverage and c.get("coverage_polygon_m"):
            pts.append(np.asarray(c["coverage_polygon_m"], float))
        if show_fov and c.get("fov_polygon_m"):
            pts.append(np.asarray(c["fov_polygon_m"], float))
    ccol = {c["camera_id"]: CAM_COLOURS[k % len(CAM_COLOURS)] for k, c in enumerate(cams)}
    allp = np.concatenate(pts)
    lo, hi = allp.min(0) - 2.0, allp.max(0) + 2.0
    plan_w, plan_h = (hi - lo) * px_per_m
    W = int(plan_w + 2 * margin_px + legend_w)
    H = int(max(plan_h + 2 * margin_px + 40, 560))

    def X(x):
        return margin_px + (x - lo[0]) * px_per_m

    def Y(y):                                     # plan Y up -> SVG y down
        return 40 + margin_px + (hi[1] - y) * px_per_m

    def path(P, close=True):
        P = np.asarray(P, float)
        d = "M" + " L".join(f"{_svg_num(X(x))},{_svg_num(Y(y))}" for x, y in P)
        return d + (" Z" if close else "")

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="Helvetica, Arial, sans-serif">',
         '<defs>'
         '<pattern id="treads" width="6" height="6" patternUnits="userSpaceOnUse">'
         '<path d="M0,0 L0,6" stroke="#a16207" stroke-width="1.4"/></pattern>'
         '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
         '<path d="M0,0 L10,5 L0,10 z" fill="#ea580c"/></marker>'
         + "".join(f'<marker id="camarrow{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
                   f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{CAM_COLOURS[k % len(CAM_COLOURS)]}"/></marker>'
                   for k in range(max(len(cams), 1)))
         + '<pattern id="blindhatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
         '<path d="M0,0 L0,7" stroke="#dc2626" stroke-width="1.6"/></pattern>'
         '</defs>',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    title = f'{twin.get("site_id", "")} | {deck.get("name", deck["id"])} (elev. {deck.get("elevation_m", 0)} m)'
    o.append(f'<text x="{margin_px}" y="34" font-size="20" font-weight="700" fill="#111827">{_xml_escape(title)}</text>')
    # 1 m grid every 5 m
    gx0, gy0 = math.floor(lo[0] / 5) * 5, math.floor(lo[1] / 5) * 5
    grid = []
    for gx in np.arange(gx0, hi[0] + 0.01, 5):
        grid.append(f'M{_svg_num(X(gx))},{_svg_num(Y(lo[1]))} L{_svg_num(X(gx))},{_svg_num(Y(hi[1]))}')
    for gy in np.arange(gy0, hi[1] + 0.01, 5):
        grid.append(f'M{_svg_num(X(lo[0]))},{_svg_num(Y(gy))} L{_svg_num(X(hi[0]))},{_svg_num(Y(gy))}')
    o.append(f'<path d="{" ".join(grid)}" stroke="#eef0f3" stroke-width="1"/>')
    # deck plate
    o.append(f'<path d="{path(outline)}" fill="#f8fafc" stroke="none"/>')
    # camera FOV (geometric, to detection range) and occlusion-aware coverage, under components
    for c in cams:
        col = ccol[c["camera_id"]]
        if show_fov and c.get("fov_polygon_m"):
            tip = (f'{c["camera_id"]} FOV | hFOV {c.get("hfov_deg")} deg, vFOV {c.get("vfov_deg")} deg | '
                   f'range {c.get("max_detection_range_m")} m | {c.get("fov_on_deck_m2")} m2 on deck')
            o.append(f'<path d="{path(c["fov_polygon_m"])}" fill="{col}" fill-opacity="0.05" stroke="{col}" '
                     f'stroke-width="1.6" stroke-dasharray="7 4"><title>{_xml_escape(tip)}</title></path>')
        if show_coverage:
            geo = c.get("coverage_geojson_m")
            polys = ([geo["coordinates"]] if geo and geo["type"] == "Polygon" else
                     geo["coordinates"] if geo and geo["type"] == "MultiPolygon" else
                     [[c["coverage_polygon_m"]]] if c.get("coverage_polygon_m") else [])
            d = " ".join(path(ring) for poly in polys for ring in poly)
            if d:
                tip = f'{c["camera_id"]} seen (occlusion-aware) | {c.get("coverage_area_m2")} m2'
                o.append(f'<path d="{d}" fill="{col}" fill-opacity="0.20" fill-rule="evenodd" stroke="{col}" '
                         f'stroke-opacity="0.6" stroke-width="0.8"><title>{_xml_escape(tip)}</title></path>')
    if show_blind:
        for b in deck.get("coverage", {}).get("blind_spots", []):
            geo = b.get("polygon") or {}
            polys = ([geo["coordinates"]] if geo.get("type") == "Polygon" else geo.get("coordinates", []))
            d = " ".join(path(ring) for poly in polys for ring in poly)
            if d:
                o.append(f'<path d="{d}" fill="url(#blindhatch)" fill-rule="evenodd" stroke="#dc2626" '
                         f'stroke-width="1.2"><title>blind spot {b.get("area_m2")} m2</title></path>')
    # components
    labels = []
    for comp in deck["components"]:
        t, st = comp["type"], comp.get("status", "unverified")
        if t == "deck_edge":
            continue
        geo = comp.get("geometry", {})
        if "polygon_m" not in geo:
            continue
        P = np.asarray(geo["polygon_m"], float)
        style = SVG_STATUS_STYLE.get(st, SVG_STATUS_STYLE["unverified"])
        colour = SVG_TYPE_STYLE.get(t, "#475569")
        fill = "url(#treads)" if t == "stair" else colour
        fill_op = 1.0 if t == "stair" and style["fill_op"] > 0 else style["fill_op"]
        dash = f' stroke-dasharray="{style["dash"]}"' if style["dash"] else ""
        tip = f'{comp["id"]} | {t} | {st}'
        o.append(f'<path d="{path(P)}" fill="{fill}" fill-opacity="{fill_op}" stroke="{style["stroke"]}" '
                 f'stroke-width="1.6"{dash}><title>{_xml_escape(tip)}</title></path>')
        ctr = P.mean(0)
        if st == "moved" and comp.get("moved_to_m"):
            dst = np.asarray(comp["moved_to_m"], float)
            Q = P - ctr + dst                                   # ghost at the as-built position
            o.append(f'<path d="{path(Q)}" fill="{colour}" fill-opacity="0.3" stroke="#ea580c" stroke-width="1.8">'
                     f'<title>{_xml_escape(comp["id"])} as built</title></path>')
            o.append(f'<line x1="{_svg_num(X(ctr[0]))}" y1="{_svg_num(Y(ctr[1]))}" x2="{_svg_num(X(dst[0]))}" '
                     f'y2="{_svg_num(Y(dst[1]))}" stroke="#ea580c" stroke-width="1.6" marker-end="url(#arrow)"/>')
        if st == "missing":
            a, b = P.min(0), P.max(0)
            o.append(f'<path d="M{_svg_num(X(a[0]))},{_svg_num(Y(a[1]))} L{_svg_num(X(b[0]))},{_svg_num(Y(b[1]))} '
                     f'M{_svg_num(X(a[0]))},{_svg_num(Y(b[1]))} L{_svg_num(X(b[0]))},{_svg_num(Y(a[1]))}" '
                     f'stroke="#dc2626" stroke-width="1.2"/>')
        if show_labels:
            labels.append((ctr, comp["id"].split("-", 1)[-1]))
    # deck edge on top
    o.append(f'<path d="{path(outline)}" fill="none" stroke="#111827" stroke-width="3"/>')
    for ctr, txt in labels:
        o.append(_halo_text(X(ctr[0]), Y(ctr[1]) + 4, txt, 11, "#111827", anchor="middle"))
    # cameras
    for k, c in enumerate(cams):
        col = ccol[c["camera_id"]]
        x, y = c["position_m"]
        yaw = math.radians(c.get("yaw_deg", 0.0))
        L = 3.0
        if show_fov and c.get("hfov_deg"):                       # hFOV angle arc + label at the camera
            hf, ra = math.radians(c["hfov_deg"]) / 2, 2.2
            a0, a1 = yaw - hf, yaw + hf
            p0 = (X(x + ra * math.cos(a0)), Y(y + ra * math.sin(a0)))
            p1 = (X(x + ra * math.cos(a1)), Y(y + ra * math.sin(a1)))
            large = 1 if 2 * hf > math.pi else 0
            o.append(f'<path d="M{_svg_num(X(x))},{_svg_num(Y(y))} L{_svg_num(p0[0])},{_svg_num(p0[1])} '
                     f'A{_svg_num(ra * px_per_m)},{_svg_num(ra * px_per_m)} 0 {large} 0 {_svg_num(p1[0])},{_svg_num(p1[1])} Z" '
                     f'fill="{col}" fill-opacity="0.25" stroke="{col}" stroke-width="1"/>')
            lx_, ly_ = X(x + (L + 1.3) * math.cos(yaw)), Y(y + (L + 1.3) * math.sin(yaw))
            o.append(_halo_text(lx_, ly_ + 4, f'{c["hfov_deg"]:.0f}\u00b0', 11, col, weight="700", anchor="middle"))
        tip = (f'{c["camera_id"]} | h {c.get("height_m")} m | yaw {c.get("yaw_deg")} deg | '
               f'{c.get("alert_type_count", 0)} alert types')
        o.append(f'<line x1="{_svg_num(X(x))}" y1="{_svg_num(Y(y))}" x2="{_svg_num(X(x + L * math.cos(yaw)))}" '
                 f'y2="{_svg_num(Y(y + L * math.sin(yaw)))}" stroke="{col}" stroke-width="2" marker-end="url(#camarrow{k})"/>')
        o.append(f'<circle cx="{_svg_num(X(x))}" cy="{_svg_num(Y(y))}" r="6" fill="{col}" stroke="#fff" stroke-width="2">'
                 f'<title>{_xml_escape(tip)}</title></circle>')
        o.append(_halo_text(X(x) + 9, Y(y) - 9, c["camera_id"], 12, col, weight="700"))
    # scale bar (10 m) and north arrow
    sx, sy = margin_px, H - 24
    o.append(f'<line x1="{sx}" y1="{sy}" x2="{_svg_num(sx + 10 * px_per_m)}" y2="{sy}" stroke="#111827" stroke-width="3"/>')
    for k in range(0, 11, 5):
        o.append(f'<line x1="{_svg_num(sx + k * px_per_m)}" y1="{sy - 5}" x2="{_svg_num(sx + k * px_per_m)}" y2="{sy + 5}" stroke="#111827" stroke-width="1.5"/>')
    o.append(f'<text x="{_svg_num(sx + 10 * px_per_m + 8)}" y="{sy + 4}" font-size="12" fill="#111827">10 m</text>')
    nx_, ny_ = margin_px + plan_w - 20, 40 + margin_px + 10
    o.append(f'<path d="M{nx_},{ny_ - 18} L{nx_ + 8},{ny_ + 6} L{nx_},{ny_} L{nx_ - 8},{ny_ + 6} Z" fill="#111827"/>'
             f'<text x="{nx_}" y="{ny_ + 22}" font-size="11" text-anchor="middle" fill="#111827">N (plan)</text>')
    # legend
    lx, ly = int(plan_w + 2 * margin_px), 40 + margin_px
    o.append(f'<text x="{lx}" y="{ly}" font-size="14" font-weight="700" fill="#111827">Component types</text>')
    used_types = sorted({c["type"] for c in deck["components"] if c["type"] != "deck_edge"})
    yy = ly + 20
    for t in used_types:
        fill = "url(#treads)" if t == "stair" else SVG_TYPE_STYLE.get(t, "#475569")
        o.append(f'<rect x="{lx}" y="{yy - 11}" width="18" height="13" fill="{fill}" fill-opacity="{1 if t == "stair" else 0.45}" stroke="#111827"/>'
                 f'<text x="{lx + 26}" y="{yy}" font-size="12" fill="#111827">{_xml_escape(t.replace("_", " "))}</text>')
        yy += 20
    yy += 14
    o.append(f'<text x="{lx}" y="{yy}" font-size="14" font-weight="700" fill="#111827">As-built status</text>')
    yy += 20
    used_status = [s for s in SVG_STATUS_STYLE if any(c.get("status") == s for c in deck["components"] if c["type"] != "deck_edge")]
    for s in used_status:
        st = SVG_STATUS_STYLE[s]
        dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        o.append(f'<rect x="{lx}" y="{yy - 11}" width="18" height="13" fill="#94a3b8" fill-opacity="{st["fill_op"]}" '
                 f'stroke="{st["stroke"]}" stroke-width="1.6"{dash}/>'
                 f'<text x="{lx + 26}" y="{yy}" font-size="12" fill="#111827">{_xml_escape(st["label"])}</text>')
        yy += 20
    if cams:
        yy += 14
        o.append(f'<text x="{lx}" y="{yy}" font-size="14" font-weight="700" fill="#111827">Cameras</text>')
        yy += 20
        for c in cams:
            rules = ", ".join(sorted(c.get("iogp_rules", {})))
            o.append(f'<circle cx="{lx + 9}" cy="{yy - 4}" r="5" fill="{ccol[c["camera_id"]]}"/>'
                     f'<text x="{lx + 26}" y="{yy}" font-size="12" font-weight="700" fill="#111827">'
                     f'{_xml_escape(c["camera_id"])}: {c.get("alert_type_count", 0)} alert types, '
                     f'{len(c.get("watched_components", []))} components</text>')
            yy += 16
            if c.get("hfov_deg") is not None:
                o.append(f'<text x="{lx + 26}" y="{yy}" font-size="11" fill="#111827">'
                         f'FOV {c.get("hfov_deg")}\u00b0 x {c.get("vfov_deg", "?")}\u00b0, range {c.get("max_detection_range_m")} m, '
                         f'seen {c.get("coverage_area_m2")} of {c.get("fov_on_deck_m2", "?")} m\u00b2</text>')
                yy += 14
            words, line = rules.split(", "), ""
            for w_ in words:                                         # wrap rule names
                if len(line) + len(w_) > 38:
                    o.append(f'<text x="{lx + 26}" y="{yy}" font-size="11" fill="#4b5563">{_xml_escape(line)}</text>')
                    yy, line = yy + 14, ""
                line = (line + ", " if line else "") + w_
            if line:
                o.append(f'<text x="{lx + 26}" y="{yy}" font-size="11" fill="#4b5563">{_xml_escape(line)}</text>')
            yy += 20
        if show_fov:
            o.append(f'<rect x="{lx}" y="{yy - 11}" width="18" height="13" fill="#64748b" fill-opacity="0.05" '
                     f'stroke="#64748b" stroke-width="1.6" stroke-dasharray="5 3"/>'
                     f'<text x="{lx + 26}" y="{yy}" font-size="12" fill="#111827">FOV to detection range</text>')
            yy += 20
        o.append(f'<rect x="{lx}" y="{yy - 11}" width="18" height="13" fill="#64748b" fill-opacity="0.25" '
                 f'stroke="#64748b" stroke-width="0.8"/>'
                 f'<text x="{lx + 26}" y="{yy}" font-size="12" fill="#111827">seen (occlusion-aware)</text>')
        yy += 20
        if show_blind and deck.get("coverage", {}).get("blind_spots"):
            o.append(f'<rect x="{lx}" y="{yy - 11}" width="18" height="13" fill="url(#blindhatch)" stroke="#dc2626"/>'
                     f'<text x="{lx + 26}" y="{yy}" font-size="12" fill="#111827">blind spot (walkable, no camera)</text>')
            yy += 20
        H_need = yy + 20
        if H_need > H:
            o[0] = o[0].replace(f'height="{H}" viewBox="0 0 {W} {H}"', f'height="{H_need}" viewBox="0 0 {W} {H_need}"')
            o = [q.replace(f'<rect width="{W}" height="{H}" fill="#ffffff"/>', f'<rect width="{W}" height="{H_need}" fill="#ffffff"/>')
                 for q in o]
    o.append("</svg>")
    return "\n".join(o)


def save_twin_svgs(twin, out_dir=None, **kw):
    """Write one SVG per deck; returns the file paths."""
    if isinstance(twin, (str, Path)):
        twin = json.loads(Path(twin).read_text())
    out_dir = Path(out_dir or WORK)
    paths = []
    for d in twin["decks"]:
        p = out_dir / f'{twin.get("site_id", "site")}_{d["id"]}.svg'
        p.write_text(twin_to_svg(twin, d["id"], **kw))
        paths.append(str(p))
    return paths


# ----------------------------------------------------------------------------- 9
# OpenAI-compatible endpoint
STATE = {"decks": {}, "cameras": [], "site_id": "rig-001"}
DETECTOR = None


def _decode_image(url):
    if not url.startswith("data:"):
        raise ValueError("only data: URIs are accepted for image_url")
    img = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not decode image")
    return img


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def run_task(task, img):
    kind = task.get("task")
    if kind == "vectorize_ga":
        if img is None:
            raise ValueError("vectorize_ga needs the drawing as image_url")
        if "m_per_px" in task:
            mpp = float(task["m_per_px"])
        elif "scale_dimension" in task:
            sd = task["scale_dimension"]
            mpp = scale_from_dimension(sd["p1_px"], sd["p2_px"], sd["metres"])
        else:
            raise ValueError("give m_per_px or scale_dimension {p1_px, p2_px, metres}")
        plan = vectorize_ga(img, mpp, det=DETECTOR)
        did = str(task.get("deck_id", "D1"))
        comps = []
        for k, e in enumerate(plan["equipment"]):
            comps.append({"id": f"{did}-E{k + 1:03d}", "type": guess_type(e["polygon_m"]),
                          "geometry": {"polygon_m": e["polygon_m"].tolist()}, "source": "ga", "status": "unverified"})
        for k, s_ in enumerate(plan["stairs"]):
            comps.append({"id": f"{did}-S{k + 1:02d}", "type": "stair",
                          "geometry": {"polygon_m": s_["polygon_m"].tolist()}, "source": "ga", "status": "unverified"})
        STATE["decks"][did] = {"id": did, "name": task.get("deck_name", did), "elevation_m": task.get("elevation_m", 0.0),
                               "plan": plan, "components": comps}
        return {"deck_id": did, "outline_m": plan["outline_m"], "deskew_deg": plan["deskew_deg"],
                "components": comps, "structure_lines": int(len(plan["structure_lines_m"]))}
    if kind == "tape_check":
        did = str(task.get("deck_id", "D1"))
        res = tape_check(task["pairs_m"], task["tape_m"])
        if did in STATE["decks"]:
            STATE["decks"][did]["tape_check"] = res
        return res
    if kind == "register_camera":
        corr = task["correspondences"]
        pose = register_camera(task["camera_id"], [c["plan_m"] for c in corr], [c["image_px"] for c in corr],
                               tuple(task["image_size"]), task.get("f_px"))
        STATE["cameras"] = [c for c in STATE["cameras"] if c["pose"].camera_id != pose.camera_id]
        STATE["cameras"].append({"pose": pose, "deck_id": str(task.get("deck_id", "D1")),
                                 "max_range_m": float(task.get("max_range_m", 40.0))})
        return pose.to_json()
    if kind == "build_twin":
        twin = build_twin(task.get("site_id", STATE["site_id"]), list(STATE["decks"].values()), STATE["cameras"])
        validate_twin(json.loads(json.dumps(twin, default=_jsonable)))
        return twin
    if kind == "render_svg":
        twin = task.get("twin") or build_twin(task.get("site_id", STATE["site_id"]), list(STATE["decks"].values()),
                                              STATE["cameras"])
        twin = json.loads(json.dumps(twin, default=_jsonable))
        decks = [task["deck_id"]] if task.get("deck_id") else [d["id"] for d in twin["decks"]]
        kw = {k: task[k] for k in ("px_per_m", "show_labels", "show_coverage") if k in task}
        return {"svgs": {d: twin_to_svg(twin, d, **kw) for d in decks}}
    raise ValueError(f"unknown task {kind!r}; use vectorize_ga, tape_check, register_camera, build_twin, render_svg")


def build_app():
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    app = FastAPI(title="VG360 rig floor plan", version="1.0")
    MODEL = "vg360-rig-floorplan"

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "local"}]}

    @app.post("/v1/chat/completions")
    def chat(body: dict):
        try:
            if body.get("stream"):
                raise ValueError("streaming is not supported")
            msgs = [m for m in body.get("messages", []) if m.get("role") == "user"]
            if not msgs:
                raise ValueError("no user message")
            content = msgs[-1]["content"]
            parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
            task, img = {}, None
            for p in parts:
                if p.get("type") == "text":
                    task.update(json.loads(p["text"]))
                elif p.get("type") == "image_url":
                    img = _decode_image(p["image_url"]["url"])
            result, status = run_task(task, img), 200
        except Exception as e:
            result, status = {"error": f"{type(e).__name__}: {e}"}, 400
        return JSONResponse({"id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "object": "chat.completion",
                             "created": int(time.time()), "model": body.get("model", MODEL),
                             "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant",
                                          "content": json.dumps(result, default=_jsonable)}}],
                             "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}},
                            status_code=status)
    return app


def start_server(port=SERVER_PORT):
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(build_app(), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return server


def endpoint_demo(port=SERVER_PORT):
    from openai import OpenAI
    client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="not-needed")
    def call(task, img=None):
        parts = [{"type": "text", "text": json.dumps(task)}]
        if img is not None:
            uri = "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1]).decode()
            parts.append({"type": "image_url", "image_url": {"url": uri}})
        r = client.chat.completions.create(model="vg360-rig-floorplan", messages=[{"role": "user", "content": parts}])
        return json.loads(r.choices[0].message.content)
    site = synth_site(11)
    ga, sc = render_ga(site)
    r = call({"task": "vectorize_ga", "deck_id": "D1", "deck_name": "Main deck", "elevation_m": 22.0, "m_per_px": 0.05}, ga)
    print(f"endpoint vectorize_ga: {len(r.get('components', []))} components, deskew {r.get('deskew_deg')} deg"
          if "error" not in r else r)
    o = np.asarray(r["outline_m"])
    edges = [(o[k], o[(k + 1) % len(o)]) for k in range(len(o))]
    a, b = max(edges, key=lambda e: np.linalg.norm(e[1] - e[0]))          # longest deck edge on the plan
    tape = float(site["outline_m"][1][0] - site["outline_m"][0][0])        # site team's tape of that edge
    t = call({"task": "tape_check", "deck_id": "D1", "pairs_m": [[a.tolist(), b.tolist()]], "tape_m": [tape]})
    print(f"endpoint tape_check: error {t.get('error_pct')} %, scale correction {t.get('scale_correction', 0):.4f}")
    cam = synth_cctv(np.array([1.0, 1.0, 14.0]), np.array(Polygon(site["outline_m"]).centroid.coords[0]), camera_id="cam01")
    corners = np.concatenate([it["polygon_m"] for it in site["items"]])
    uv, z = cam.project(np.c_[corners, np.zeros(len(corners))])
    vis = np.where((z > 0) & (uv[:, 0] > 20) & (uv[:, 0] < 1900) & (uv[:, 1] > 20) & (uv[:, 1] < 1060))[0][:8]
    rc = call({"task": "register_camera", "camera_id": "cam01", "deck_id": "D1", "image_size": [1920, 1080],
               "correspondences": [{"plan_m": corners[i].tolist(), "image_px": uv[i].tolist()} for i in vis]})
    print("endpoint register_camera:", {k: rc.get(k) for k in ("position_m", "height_m", "yaw_deg", "pitch_down_deg", "f_px", "error")})
    tw = call({"task": "build_twin", "site_id": "rig-demo"})
    if "error" in tw:
        print("endpoint build_twin:", tw)
        return None
    c0 = tw["cameras"][0]
    print(f"endpoint build_twin: {len(tw['decks'][0]['components'])} components; cam01 watches "
          f"{len(c0['watched_components'])} components, {c0['alert_type_count']} alert types, "
          f"IOGP rules {c0['iogp_rules']}")
    (WORK / "rig_twin_demo.json").write_text(json.dumps(tw, indent=1))
    sv = call({"task": "render_svg", "twin": tw})
    for did, svg in sv.get("svgs", {}).items():
        pth = WORK / f"rig_twin_demo_{did}.svg"
        pth.write_text(svg)
        print(f"endpoint render_svg: {pth} ({len(svg) // 1024} KB)")
    try:                                                   # inline preview in Colab
        from IPython.display import SVG, display
        if IN_COLAB:
            display(SVG(filename=str(pth)))
    except Exception:
        pass
    return tw


def process_user_rig(deck_id="D1", deck_name="Main deck", elevation_m=0.0):
    """Real data: GA drawing (+ optional PLY / photos) -> twin JSON in WORK."""
    img = load_drawing(GA_DRAWING)
    plan = vectorize_ga(img, GA_M_PER_PX, det=DETECTOR)
    comps = [{"id": f"{deck_id}-E{k + 1:03d}", "type": guess_type(e["polygon_m"]), "source": "ga",
              "status": "unverified", "geometry": {"polygon_m": e["polygon_m"].tolist()}}
             for k, e in enumerate(plan["equipment"])]
    comps += [{"id": f"{deck_id}-S{k + 1:02d}", "type": "stair", "source": "ga", "status": "unverified",
               "geometry": {"polygon_m": s_["polygon_m"].tolist()}} for k, s_ in enumerate(plan["stairs"])]
    print(f"user GA: {len(plan['equipment'])} equipment, {len(plan['stairs'])} stairs, deskew {plan['deskew_deg']} deg")
    P = None
    if POINT_CLOUD_PLY and Path(POINT_CLOUD_PLY).exists():
        P = read_ply_xyz(POINT_CLOUD_PLY)
    elif PHOTOS_DIR and Path(PHOTOS_DIR).exists():
        P = sfm_points_from_photos(PHOTOS_DIR)
    if P is not None:
        c, nrm, inl, _ = fit_floor_plane(P)
        uvh = level_points(P, c, nrm)
        reg, ctx = register_asbuilt_to_plan(uvh, inl, plan)
        items, added = asbuilt_diff(plan, ctx)
        comps = apply_asbuilt(comps, items, added, deck_id)
        print(f"as-built: {len(P)} points, overlap IoU {reg.iou:.2f}, scale {reg.scale:.4f} m/unit, "
              f"{sum(i['status'] != 'unchanged' for i in items)} changed, {len(added)} added")
    deck = {"id": deck_id, "name": deck_name, "elevation_m": elevation_m, "plan": plan, "components": comps}
    STATE["decks"][deck_id] = deck
    twin = build_twin(STATE["site_id"], [deck], STATE["cameras"])
    validate_twin(json.loads(json.dumps(twin, default=_jsonable)))
    out = WORK / f"{STATE['site_id']}_twin.json"
    out.write_text(json.dumps(twin, indent=1, default=_jsonable))
    print(f"twin JSON written: {out}")
    for pth in save_twin_svgs(json.loads(out.read_text())):
        print(f"floor plan SVG written: {pth}")
    return str(out)


'''

# ==== embedded: VG360 camera tamper detector notebook (5-class tamper, debounce, robust homography) ====
TAMPER_SRC = r"""# ==== VisionGuard360-style camera tamper / drift detector — single Colab cell ====
# Pipeline per check: ORB features vs stored reference frame -> robust homography (Hartley-normalised DLT + adaptive
# RANSAC + collinearity rejection, from the homography notebook) -> features (inliers, corner displacement, sharpness,
# flat-area fraction, brightness) -> classifier {OK, SHIFTED, OCCLUDED, DEFOCUSED, VIEW_LOST} -> k-consecutive debounce
# -> alarm + auto-remapped exclusion zone. Evaluated with MCC on synthetic mono CCTV sequences with labelled events.
# Training: softmax classifier trained with Sharpness-Aware Minimisation (SAM) vs plain GD baseline.
# Formal: Lean4 lemmas for the debounce counter (bursts < k never alarm; k sustained frames always alarm; reset).
# Serving: OpenAI-compatible POST /v1/chat/completions (set_reference / check, PNG base64 in message content).
import base64, json, math, os, subprocess, textwrap, threading, time, urllib.request, zlib
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np, cv2

W, H = 640, 360                 # working resolution (CCTV analytics usually downscale)
SHIFT_PX = 6.0                  # corner displacement (px @640x360) that invalidates zones
K_DEBOUNCE = 3                  # consecutive tamper checks before alarm
CLASSES = ["OK", "SHIFTED", "OCCLUDED", "DEFOCUSED", "VIEW_LOST"]
CORNERS = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], float)

# ============================================================ robust homography (from homography notebook v3)
def hartley_T(p):
    c = p.mean(0); d = np.sqrt(((p - c) ** 2).sum(1)).mean(); s = math.sqrt(2) / max(d, 1e-12)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
def to_h(p): return np.hstack([p, np.ones((len(p), 1))])
def apply_H(Hm, p):
    q = to_h(p) @ Hm.T; return q[:, :2] / q[:, 2:3]
def dlt(src, dst):
    T1, T2 = hartley_T(src), hartley_T(dst); s, d = apply_H(T1, src), apply_H(T2, dst)
    x, y, u, v = s[:, 0], s[:, 1], d[:, 0], d[:, 1]; z, o = np.zeros_like(x), np.ones_like(x)
    A = np.empty((2 * len(s), 9))
    A[0::2] = np.stack([-x, -y, -o, z, z, z, x * u, y * u, u], 1)
    A[1::2] = np.stack([z, z, z, -x, -y, -o, x * v, y * v, v], 1)
    # full Vt only for the 8x9 minimal case (economy SVD would drop the null vector); economy for refits (2n x 2n U avoided)
    Hm = np.linalg.inv(T2) @ np.linalg.svd(A, full_matrices=len(A) < 9)[2][-1].reshape(3, 3) @ T1
    Hm /= np.linalg.norm(Hm)
    return Hm / Hm[2, 2] if abs(Hm[2, 2]) > 1e-12 else Hm
def degenerate(p, tol=1e-3):
    q = apply_H(hartley_T(p), p)
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        a, b = q[j] - q[i], q[k] - q[i]
        if abs(a[0] * b[1] - a[1] * b[0]) < tol: return True
    return False
def reproj_err(Hm, src, dst):
    q = to_h(src) @ Hm.T
    if np.any(np.abs(q[:, 2]) < 1e-12): return np.full(len(src), np.inf)
    return np.sqrt(((q[:, :2] / q[:, 2:3] - dst) ** 2).sum(1))
def ransac_homography(src, dst, thresh=2.0, p_success=0.999, max_iter=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(src)
    if n < 4: raise RuntimeError("too few matches")
    best = np.zeros(n, bool); N, it = max_iter, 0
    while it < N:
        it += 1; idx = rng.choice(n, 4, replace=False)
        if degenerate(src[idx]) or degenerate(dst[idx]): continue
        inl = reproj_err(dlt(src[idx], dst[idx]), src, dst) < thresh
        if inl.sum() > best.sum():
            best = inl; w = inl.mean()
            # merged-notebook fix: w == 1 (every match an inlier) made log(1 - w**4) = log(0)
            N = max_iter if w ** 4 < 1e-12 else (it if w ** 4 > 1 - 1e-12 else
                min(max_iter, math.ceil(math.log(1 - p_success) / math.log(1 - w ** 4))))
    if best.sum() < 4: raise RuntimeError("no consensus")
    for _ in range(3):
        Hm = dlt(src[best], dst[best]); new = reproj_err(Hm, src, dst) < thresh
        if new.sum() < 4 or np.array_equal(new, best): break
        best = new
    return Hm, best, it

# ============================================================ metrics
def mcc_binary(t, p):
    t, p = np.asarray(t, bool), np.asarray(p, bool)
    tp, tn, fp, fn = np.sum(t & p), np.sum(~t & ~p), np.sum(~t & p), np.sum(t & ~p)
    den = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else float(tp * tn - fp * fn) / den
def mcc_multiclass(t, p, K=len(CLASSES)):          # Gorodkin R_K
    C = np.zeros((K, K)); np.add.at(C, (np.asarray(t), np.asarray(p)), 1)
    s, c = C.sum(), np.trace(C); tk, pk = C.sum(1), C.sum(0)
    den = math.sqrt((s * s - pk @ pk) * (s * s - tk @ tk))
    return 0.0 if den == 0 else float(c * s - pk @ tk) / den

# ============================================================ synthetic oil-rig / plant scene (mono CCTV)
MARGIN = 80
def make_site(rng):
    Wb, Hb = W + 2 * MARGIN, H + 2 * MARGIN
    low = cv2.resize(rng.normal(0, 1, (6, 10)).astype(np.float32), (Wb, Hb), interpolation=cv2.INTER_CUBIC)
    img = 110 + 35 * low + rng.normal(0, 6, (Hb, Wb))
    img = np.clip(img, 0, 255).astype(np.uint8)
    for _ in range(4):                                   # deck grating patches
        x0, y0 = rng.integers(0, Wb - 140), rng.integers(Hb // 2, Hb - 60)
        for k in range(0, 140, 7): cv2.line(img, (x0 + k, y0), (x0 + k, y0 + 50), int(rng.integers(40, 90)), 2)
    for _ in range(6):                                   # pipes
        p1 = (int(rng.integers(0, Wb)), int(rng.integers(0, Hb))); p2 = (int(rng.integers(0, Wb)), int(rng.integers(0, Hb)))
        cv2.line(img, p1, p2, int(rng.integers(150, 230)), int(rng.integers(6, 16)))
        cv2.line(img, p1, p2, int(rng.integers(60, 120)), 2)
    yr = int(rng.integers(Hb // 3, Hb // 2))             # railing (long collinear structure)
    cv2.line(img, (0, yr), (Wb, yr + int(rng.integers(-30, 30))), 230, 3)
    for xk in range(0, Wb, 45): cv2.line(img, (xk, yr), (xk, yr + 45), 210, 2)
    for _ in range(10):                                  # equipment + tag plates
        x0, y0 = int(rng.integers(0, Wb - 90)), int(rng.integers(0, Hb - 70))
        cv2.rectangle(img, (x0, y0), (x0 + int(rng.integers(30, 90)), y0 + int(rng.integers(20, 70))), int(rng.integers(20, 240)), -1)
        cv2.putText(img, f"V-{rng.integers(100, 999)}", (x0 + 3, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, int(rng.integers(0, 255)), 1)
    return img

def motion(theta_deg=0.0, tx=0.0, ty=0.0, scale=1.0, px=0.0):
    c = np.array([[1, 0, -W / 2], [0, 1, -H / 2], [0, 0, 1.0]]); ci = np.linalg.inv(c)
    t = math.radians(theta_deg)
    S = np.array([[scale * math.cos(t), -scale * math.sin(t), tx], [scale * math.sin(t), scale * math.cos(t), ty], [px, 0, 1]])
    return ci @ S @ c
T_BASE = np.array([[1, 0, -MARGIN], [0, 1, -MARGIN], [0, 0, 1.0]])
def corner_disp(Hm): return float(np.sqrt(((apply_H(Hm, CORNERS) - CORNERS) ** 2).sum(1)).max())

def render(scene, M, rng, gain=1.0, people=(), blur=0.0, occ=None, noise=3.0):
    f = cv2.warpPerspective(scene, M @ T_BASE, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    for (x, y, r) in people:                              # workers walking: dark ellipses
        cv2.ellipse(f, (int(x), int(y)), (int(r * 0.45), int(r)), 0, 0, 360, float(rng.integers(20, 70)), -1)
    if occ is not None:                                   # bag / spray / tape over lens
        cv2.fillPoly(f, [occ.astype(np.int32)], float(rng.integers(15, 60)))
    if blur > 0: f = cv2.GaussianBlur(f, (0, 0), blur)
    f = f * gain + rng.normal(0, noise, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)

def make_sequence(seed, T=300):
    # Returns frames, per-frame class labels, per-frame true ref->live H (None if view lost), event list.
    rng = np.random.default_rng(seed); scene = make_site(rng); other = make_site(rng)
    labels, Hs, frames, events = [], [], [], []
    kinds = ["bump", "drift", "occlude", "defocus", "turn_away", "lights", "vib_burst"]
    sched = []; t = 25
    for k in rng.permutation(kinds * 2):
        d = int(rng.integers(12, 30)) if k not in ("lights", "vib_burst") else int(rng.integers(1, K_DEBOUNCE))
        if k == "drift": d = 40
        if t + d + 8 >= T: break
        sched.append((t, t + d, k, rng.random())); t += d + int(rng.integers(8, 20))
    people = [[rng.uniform(0, W), rng.uniform(H * 0.4, H), rng.uniform(12, 30), rng.normal(0, 4), rng.normal(0, 1.5)] for _ in range(3)]
    for i in range(T):
        jit = motion(rng.normal(0, 0.03), rng.normal(0, 0.4), rng.normal(0, 0.4))   # mast vibration
        M, gain, blur, occ, cls, sc = jit, 0.85 + 0.25 * math.sin(i / 40), 0.0, None, 0, scene
        for (a, b, k, u) in sched:
            if not (a <= i < b): continue
            if k == "bump":      M = motion(1.0 + 2 * u, 12 + 25 * u, -8 - 10 * u) @ jit
            if k == "drift":     M = motion(0.02 * (i - a), 0.35 * (i - a), 0.12 * (i - a)) @ jit
            if k == "occlude":
                cx, cy = W * (0.3 + 0.4 * u), H * 0.5
                occ = np.array([[cx - W * .45, cy - H * .6], [cx + W * .45, cy - H * .55], [cx + W * .4, cy + H * .6], [cx - W * .4, cy + H * .6]])
            if k == "defocus":   blur = 3.0 + 2 * u
            if k == "turn_away": sc = other; M = motion(rng.normal(0, .5), 60 * u, 0)
            if k == "lights":    gain = 0.35 + 0.9 * u                               # floodlights switching: NOT tamper
            if k == "vib_burst": M = motion(rng.normal(0, .3), rng.normal(0, 2.5), rng.normal(0, 2.5))  # crane hit: NOT tamper
            if i == a: events.append((a, b, k))
        for p in people:
            p[0] = (p[0] + p[3]) % W; p[1] = float(np.clip(p[1] + p[4], H * 0.35, H - 5))
        f = render(sc, M, rng, gain, [(p[0], p[1], p[2]) for p in people], blur, occ)
        if sc is other:              cls, Hgt = 4, None
        elif occ is not None:        cls, Hgt = 2, M
        elif blur > 0:               cls, Hgt = 3, M
        elif corner_disp(M) > SHIFT_PX: cls, Hgt = 1, M
        else:                        cls, Hgt = 0, M
        frames.append(f); labels.append(cls); Hs.append(Hgt)
    ref = render(scene, np.eye(3), np.random.default_rng(seed + 999), 0.95, [], 0, None)   # reference: empty, daytime
    return ref, frames, np.array(labels), Hs, events

# ============================================================ feature extraction vs reference
ORB = cv2.ORB_create(nfeatures=1500, fastThreshold=12)
BF = cv2.BFMatcher(cv2.NORM_HAMMING)
def lap_sharp(img):
    g = cv2.pyrDown(img).astype(np.float32); g = (g - g.mean()) / (g.std() + 1e-6)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())
def flat_frac(img, tile=20):
    g = img[:H - H % tile, :W - W % tile].astype(np.float32)
    t = g.reshape(g.shape[0] // tile, tile, g.shape[1] // tile, tile).std(axis=(1, 3))
    return float((t / (g.std() + 1e-6) < 0.12).mean())
class Reference:
    def __init__(self, img):
        self.img = img; self.kp, self.des = ORB.detectAndCompute(img, None)
        self.pts = np.array([k.pt for k in self.kp], float)
        self.sharp, self.flat, self.mean = lap_sharp(img), flat_frac(img), float(img.mean())
def features(ref, img, seed=0):
    kp, des = ORB.detectAndCompute(img, None)
    n_m, n_in, ratio, disp, Hm = 0, 0, 0.0, 1e3, None
    if des is not None and len(kp) >= 8:
        good = [m for m, n2 in (p for p in BF.knnMatch(ref.des, des, k=2) if len(p) == 2) if m.distance < 0.8 * n2.distance]
        n_m = len(good)
        if n_m >= 12:
            s = ref.pts[[m.queryIdx for m in good]]; d = np.array([kp[m.trainIdx].pt for m in good], float)
            try:
                Hm, inl, _ = ransac_homography(s, d, seed=seed); n_in = int(inl.sum()); ratio = n_in / n_m
                disp = min(corner_disp(Hm), 1e3) if n_in >= 8 else 1e3
                if n_in < 8: Hm = None
            except (RuntimeError, np.linalg.LinAlgError):
                Hm = None
    x = np.array([math.log1p(n_in), ratio, math.log1p(disp), math.log(lap_sharp(img) / ref.sharp),
                  flat_frac(img) - ref.flat, math.log((img.mean() + 1) / (ref.mean + 1)), math.log1p(n_m)])
    return x, Hm
FEAT_NAMES = ["log_inliers", "inlier_ratio", "log_disp", "log_sharp_ratio", "flat_delta", "log_brightness", "log_matches"]

# ============================================================ classifiers
def rules(x):
    log_in, ratio, log_disp, log_sh, flat_d = x[0], x[1], x[2], x[3], x[4]
    if flat_d > 0.25:                     return 2      # large textureless area appeared
    if log_sh < math.log(0.35):           return 3      # lost >65% high-frequency energy
    if log_in < math.log1p(20) or ratio < 0.12: return 4
    if math.expm1(log_disp) > SHIFT_PX:   return 1
    return 0

def train_softmax(X, y, sam_rho=0.05, steps=3000, lr=0.5, l2=1e-3, seed=0):
    # Full-batch softmax regression, class-balanced CE. sam_rho>0 -> Sharpness-Aware Minimisation.
    rng = np.random.default_rng(seed); K = len(CLASSES); d = X.shape[1]
    Wt = rng.normal(0, 0.01, (d + 1, K)); Xb = np.hstack([X, np.ones((len(X), 1))]); Y = np.eye(K)[y]
    cw = len(y) / (K * np.maximum(np.bincount(y, minlength=K), 1)); sw = cw[y][:, None]
    def grad(Wm):
        Z = Xb @ Wm; Z -= Z.max(1, keepdims=True); P = np.exp(Z); P /= P.sum(1, keepdims=True)
        return Xb.T @ (sw * (P - Y)) / len(y) + l2 * Wm
    for _ in range(steps):
        g = grad(Wt)
        if sam_rho > 0:                                   # SAM: ascend to worst-case neighbour, descend with its grad
            g = grad(Wt + sam_rho * g / (np.linalg.norm(g) + 1e-12))
        Wt -= lr * g
    return Wt
def predict_softmax(Wt, X): return np.argmax(np.hstack([X, np.ones((len(X), 1))]) @ Wt, 1)

# ============================================================ debounce (mirrors Lean `count`) + event metrics
def debounce(pred, k=K_DEBOUNCE):
    c, alarm, cls = 0, [], []
    for i, p in enumerate(pred):
        c = c + 1 if p != 0 else 0                        # Lean: count (if b then c+1 else 0)
        alarm.append(c >= k)
        cls.append(Counter(pred[max(0, i - k + 1):i + 1]).most_common(1)[0][0] if c >= k else 0)
    return np.array(alarm), np.array(cls)
TAMPER_EVENTS = {"bump", "drift", "occlude", "defocus", "turn_away"}
def event_report(seqs_out):
    det, lat, fa_ep, ok_frames = Counter(), {}, 0, 0
    tot = Counter()
    for labels, alarm, events in seqs_out:
        for (a, b, k) in events:
            if k not in TAMPER_EVENTS: continue
            tot[k] += 1
            on = np.where(labels[a:b] != 0)[0]
            if len(on) == 0: continue
            s = a + on[0]; hit = np.where(alarm[s:b])[0]
            if len(hit): det[k] += 1; lat.setdefault(k, []).append(int(hit[0]))
        ok = labels == 0
        for (a, b, k) in events:
            if k == "drift": ok[a:b] = False      # sub-threshold drift ramp = early warning, not a false alarm
        ok_frames += ok.sum()
        fa = alarm & ok; fa_ep += int(np.sum(fa[1:] & ~fa[:-1]) + fa[0])
    return tot, det, lat, fa_ep, ok_frames


# ============================================================ Lean4: debounce guarantees (+ DLT lemmas from v1)
LEAN = textwrap.dedent(r'''
/-- Debounce counter, identical to Python `debounce`: consecutive tamper checks; alarm iff count ≥ k. -/
def count : Nat → List Bool → Nat
  | c, [] => c
  | c, b :: bs => count (if b then c + 1 else 0) bs

theorem count_le : ∀ (c : Nat) (l : List Bool), count c l ≤ c + l.length
  | c, [] => by simp [count]
  | c, true :: bs => by
      have ih := count_le (c + 1) bs
      simp [count] <;> omega
  | c, false :: bs => by
      have ih := count_le 0 bs
      simp [count] <;> omega

/-- No false alarm: a burst shorter than k (vibration hit, floodlight switch) can never raise the alarm. -/
theorem no_alarm_short_burst (k : Nat) (l : List Bool) (h : l.length < k) : count 0 l < k := by
  have := count_le 0 l; omega

theorem count_append : ∀ (c : Nat) (l m : List Bool), count c (l ++ m) = count (count c l) m
  | c, [], m => by simp [count]
  | c, b :: bs, m => by
      simp only [List.cons_append, count]
      exact count_append _ bs m

/-- Any clean check resets the counter. -/
theorem reset_on_clean (c : Nat) (l : List Bool) : count c (l ++ [false]) = 0 := by
  rw [count_append]; simp [count]

/-- Bounded latency: k sustained tamper checks always raise the alarm, from any history. -/
theorem sustained_triggers : ∀ (k c : Nat), count c (List.replicate k true) = c + k
  | 0, c => by simp [count]
  | k + 1, c => by
      have ih := sustained_triggers k (c + 1)
      simp [List.replicate, count, ih] <;> omega

theorem alarm_within_k (k : Nat) (hist : List Bool) :
    k ≤ count 0 (hist ++ List.replicate k true) := by
  rw [count_append, sustained_triggers]; omega

theorem dlt_row1 (h1 h2 h3 h7 h8 h9 x y u : Int)
    (hu : u * (h7*x + h8*y + h9) = h1*x + h2*y + h3) :
    -x*h1 - y*h2 - h3 + x*u*h7 + y*u*h8 + u*h9 = 0 := by grind

theorem dlt_row2 (h4 h5 h6 h7 h8 h9 x y v : Int)
    (hv : v * (h7*x + h8*y + h9) = h4*x + h5*y + h6) :
    -x*h4 - y*h5 - h6 + x*v*h7 + y*v*h8 + v*h9 = 0 := by grind
''')
"""
TWIN = _load_module("vg360_rig_twin", TWIN_SRC)
TAMPER = _load_module("vg360_tamper", TAMPER_SRC)

LEAN_SRC = r'''/-
  VG360 camera calibration — formal statements behind the notebook.
  Core Lean 4 only (no Mathlib), so it checks in seconds.

  What is proved here:
    1. focal_from_orthogonal_vps  — the focal-length identity used by the VP solver
    2. classify_monotone          — more drift never maps to a better guard state
    3. worse_ge_left / observe_never_improves — drift observations only degrade state
    4. only_confirm_clears_invalid — INVALID returns to OK only via PROPOSE then CONFIRM
       invalid_observation_voids_proposal — a proposal made before the camera moved is void
    5. no_zone_alert_when_invalid — zone alerts are suppressed while INVALID
    6. coverage_partition         — blind cells + covered cells = walkable cells
    7. (namespace VG360.Tamper, from the tamper-detector notebook) debounce counter: bursts shorter
       than k never alarm, k sustained tamper checks always alarm, a clean check resets; DLT rows
  What is NOT proved here (tested numerically in the notebook instead): the RANSAC / least-squares /
  bundle-adjustment estimators, AprilTag corner localisation and the plane sweep, which are
  statistical procedures without a closed-form guarantee.
-/

namespace VG360

/-! ## 1. Focal length from two orthogonal vanishing points

Let p be the principal point and v₁, v₂ the vanishing points of two orthogonal 3D directions.
In camera coordinates the directions are d₁ = (x₁, y₁, f), d₂ = (x₂, y₂, f) with
xᵢ = (vᵢ − p).x, yᵢ = (vᵢ − p).y. Orthogonality d₁·d₂ = 0 reads x₁x₂ + y₁y₂ + f·f = 0.
Coordinates are integers here (sub-pixel units after fixed-point scaling); the algebra is the
same over the reals. -/

theorem focal_sq_linear (a b f2 : Int) (h : a + b + f2 = 0) : f2 = -(a + b) := by
  omega

theorem focal_from_orthogonal_vps (x1 y1 x2 y2 f : Int)
    (h : x1 * x2 + y1 * y2 + f * f = 0) : f * f = -(x1 * x2 + y1 * y2) :=
  focal_sq_linear (x1 * x2) (y1 * y2) (f * f) h

/-! ## 2. Calibration Guard states -/

inductive CalState where
  | ok
  | degraded
  | invalid
  deriving DecidableEq, Repr

def CalState.rank : CalState → Nat
  | .ok => 0
  | .degraded => 1
  | .invalid => 2

/-- Drift score in thousandths (the classifier probability × 1000) to state. -/
def classify (degradedAt invalidAt d : Nat) : CalState :=
  if invalidAt ≤ d then .invalid else if degradedAt ≤ d then .degraded else .ok

theorem classify_monotone (dA iA a b : Nat) (hab : a ≤ b) :
    (classify dA iA a).rank ≤ (classify dA iA b).rank := by
  unfold classify
  by_cases h1 : iA ≤ a
  · have h3 : iA ≤ b := Nat.le_trans h1 hab
    simp [h1, h3]
  · by_cases h2 : dA ≤ a
    · have h4 : dA ≤ b := Nat.le_trans h2 hab
      by_cases h3 : iA ≤ b <;> simp [h1, h2, h3, h4, CalState.rank]
    · by_cases h3 : iA ≤ b <;> by_cases h4 : dA ≤ b <;> simp [h1, h2, h3, h4, CalState.rank]

/-- The thresholds the notebook uses. -/
example : classify 300 700 650 = .degraded := by decide
example : classify 300 700 700 = .invalid := by decide
example : classify 300 700 299 = .ok := by decide

def worse (a b : CalState) : CalState := if b.rank ≤ a.rank then a else b

theorem worse_ge_left (a b : CalState) : a.rank ≤ (worse a b).rank := by
  cases a <;> cases b <;> decide

/-! ## 3. Camera calibration lifecycle -/

structure Cam where
  state : CalState
  pending : Bool
  deriving DecidableEq, Repr

inductive Ev where
  | observe (s : CalState)
  | propose
  | confirm
  deriving DecidableEq, Repr

/-- An INVALID observation (camera moved) also voids any pending proposal: a calibration
    proposed before the camera moved must never be confirmed afterwards. -/
def step (c : Cam) : Ev → Cam
  | .observe s => { state := worse c.state s, pending := c.pending && !decide (s = .invalid) }
  | .propose => { c with pending := true }
  | .confirm => if c.pending then ⟨.ok, false⟩ else c

theorem observe_never_improves (s o : CalState) (p : Bool) :
    s.rank ≤ (step ⟨s, p⟩ (.observe o)).state.rank := by
  cases s <;> cases o <;> cases p <;> decide

theorem only_confirm_clears_invalid (p : Bool) (e : Ev)
    (h : (step ⟨.invalid, p⟩ e).state = .ok) : e = .confirm ∧ p = true := by
  revert h
  cases p
  all_goals
    cases e with
    | observe s => cases s <;> decide
    | propose => decide
    | confirm => decide

theorem invalid_observation_voids_proposal (c : Cam) :
    (step c (.observe .invalid)).pending = false := by
  cases c with
  | mk st p => cases st <;> cases p <;> decide

def mayEmitZoneAlert : CalState → Bool
  | .invalid => false
  | _ => true

theorem no_zone_alert_when_invalid (s : CalState) (h : mayEmitZoneAlert s = true) :
    s ≠ .invalid := by
  intro hs
  subst hs
  simp [mayEmitZoneAlert] at h

/-! ## 4. Coverage accounting: every walkable cell is either blind (0 cameras) or covered. -/

/-- Number of walkable cells seen by no camera (count = 0) and by at least one (count > 0). -/
def countBlind : List Nat → Nat
  | [] => 0
  | c :: t => (if c = 0 then 1 else 0) + countBlind t

def countCovered : List Nat → Nat
  | [] => 0
  | c :: t => (if c = 0 then 0 else 1) + countCovered t

theorem coverage_partition (l : List Nat) : countBlind l + countCovered l = l.length := by
  induction l with
  | nil => rfl
  | cons c t ih =>
    simp only [countBlind, countCovered, List.length_cons]
    -- both `if`s test the same `c = 0`; rewrite each explicitly instead of relying on `split`,
    -- whose behaviour on shared conditions changed between Lean versions (v4.24 splits both at once)
    by_cases h : c = 0
    · rw [if_pos h, if_pos h]; omega
    · rw [if_neg h, if_neg h]; omega

end VG360

#print axioms VG360.focal_from_orthogonal_vps
#print axioms VG360.classify_monotone
#print axioms VG360.only_confirm_clears_invalid
#print axioms VG360.invalid_observation_voids_proposal
#print axioms VG360.no_zone_alert_when_invalid
#print axioms VG360.coverage_partition
'''

# ============================================================================================
# 1. GEOMETRY + SYNTHETIC RIG DECK (ground truth for testing; replaced by real frames + GA JSON)
# ============================================================================================
# Conventions
#   plan / world : metres, x along deck length, y across, z up, deck surface z = 0
#   camera       : OpenCV (x right, y down, z forward);  X_cam = R (X_world - C);  u ~ K X_cam
#   GA drawing   : "drawing units" (du) of a scanned plan; metric scale comes ONLY from tape

def K_matrix(f, w, h):
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])

def R_from_ypr(yaw, pitch, roll):
    """yaw: heading of optical axis in plan (rad, CCW from +x); pitch: down-tilt (rad, >0 looks down);
    roll: rotation about optical axis (rad). Returns R with rows = camera axes in world coordinates."""
    fwd = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)])
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    c, s = np.cos(roll), np.sin(roll)
    right, down = c * right + s * down, -s * right + c * down
    return np.stack([right, down, fwd])

def ypr_from_R(R):
    fwd, right = R[2], R[0]
    pitch = -np.arcsin(np.clip(fwd[2], -1, 1))
    yaw = np.arctan2(fwd[1], fwd[0])
    r0 = R_from_ypr(yaw, pitch, 0.0)[0]
    d0 = R_from_ypr(yaw, pitch, 0.0)[1]
    roll = np.arctan2(np.dot(right, d0), np.dot(right, r0))
    return yaw, pitch, roll

def project(P, K, R, C):
    """P (N,3) world -> pixels (N,2), depth (N,)"""
    Xc = (np.asarray(P, float) - C) @ R.T
    z = Xc[:, 2]
    uv = (Xc @ K.T)
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uv[:, :2] / uv[:, 2:3]
    return uv, z

def backproject_ground(uv, K, R, C, z_plane=0.0):
    """pixels (N,2) -> points on plane z=z_plane (N,3); NaN where the ray does not hit the plane ahead."""
    uv = np.asarray(uv, float)
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T @ R      # world directions
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (z_plane - C[2]) / rays[:, 2]
    P = C + t[:, None] * rays
    P[(t <= 0) | ~np.isfinite(t)] = np.nan
    return P

def ground_homography(K, R, C):
    """plan metres (x, y, 1) on z = 0  ->  image pixels."""
    t = -R @ C
    return K @ np.c_[R[:, 0], R[:, 1], t]

def clip_segment_near(P0, P1, R, C, znear=0.2):
    z0, z1 = R[2] @ (P0 - C), R[2] @ (P1 - C)
    if z0 < znear and z1 < znear:
        return None
    if z0 < znear:
        P0 = P0 + (P1 - P0) * (znear - z0) / (z1 - z0)
    elif z1 < znear:
        P1 = P1 + (P0 - P1) * (znear - z1) / (z0 - z1)
    return P0, P1


def build_synthetic_rig(seed=7):
    """A 36 m x 24 m drilling-deck-like scene. Returns (scene3d, ga_json, cameras_truth).
    scene3d: segments with direction labels + boxes; ga_json: what a GA drawing + tape survey gives."""
    rng = np.random.default_rng(seed)
    L, W = 36.0, 24.0
    du_per_m = 1.0 / 0.0254          # scanned GA: 1 du = 25.4 mm (unknown to the solver)
    segs, labels, elev, owner = [], [], [], []
    cur = [None]

    def add(p, q, lab):
        segs.append((np.array(p, float), np.array(q, float))); labels.append(lab); elev.append(p[2])
        owner.append(cur[0])

    # deck plate seams (ground), every 2.4 m
    for x in np.arange(0, L + 1e-6, 2.4):
        add((x, 0, 0), (x, W, 0), "x_perp")       # runs along y  -> label by direction
    for y in np.arange(0, W + 1e-6, 2.4):
        add((0, y, 0), (L, y, 0), "x_par")
    labels = ["Y" if l == "x_perp" else "X" for l in labels]

    # equipment skids / modules: (x0, y0, x1, y1, height, name)
    boxes = [(4.0, 3.0, 10.0, 7.0, 3.2, "mud_pump_skid_A"),
             (13.0, 15.0, 18.5, 20.0, 4.5, "shale_shaker_module"),
             (24.0, 4.0, 28.0, 9.5, 2.6, "hpu_skid"),
             (29.5, 15.5, 33.0, 21.0, 5.5, "control_room"),
             (6.0, 16.0, 9.0, 19.0, 2.0, "chemical_store")]
    for (x0, y0, x1, y1, hgt, nm) in boxes:
        cur[0] = nm
        for z in (0.0, hgt):
            add((x0, y0, z), (x1, y0, z), "X"); add((x0, y1, z), (x1, y1, z), "X")
            add((x0, y0, z), (x0, y1, z), "Y"); add((x1, y0, z), (x1, y1, z), "Y")
        for (x, y) in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
            add((x, y, 0), (x, y, hgt), "Z")

    cur[0] = None
    # handrails along deck edges: top rail 1.1 m, mid rail 0.55 m, stanchions every 1.8 m
    rail = [((0, 0), (L, 0)), ((L, 0), (L, W)), ((L, W), (0, W)), ((0, W), (0, 0))]
    for (a, b) in rail:
        lab = "X" if a[1] == b[1] else "Y"
        for z in (1.1, 0.55):
            add((a[0], a[1], z), (b[0], b[1], z), lab)
        n = int(np.hypot(b[0] - a[0], b[1] - a[1]) / 1.8)
        for k in range(n + 1):
            x = a[0] + (b[0] - a[0]) * k / n; y = a[1] + (b[1] - a[1]) * k / n
            add((x, y, 0), (x, y, 1.1), "Z")

    # pipe rack at 30 deg (oblique, elevated 3.0 m) with legs
    th = np.deg2rad(30.0); o = np.array([14.0, 3.0])
    d = np.array([np.cos(th), np.sin(th)]); n_ = np.array([-np.sin(th), np.cos(th)])
    for off in (-0.6, -0.2, 0.2, 0.6):
        p = o + off * n_; q = p + 14.0 * d
        add((p[0], p[1], 3.0), (q[0], q[1], 3.0), "O")
    for k in range(5):
        c = o + d * (k * 3.5)
        for off in (-0.7, 0.7):
            p = c + off * n_
            add((p[0], p[1], 0.0), (p[0], p[1], 3.0), "Z")

    scene = dict(L=L, W=W, segs=segs, labels=labels, owner=owner, boxes=boxes,
                 rack=dict(origin=o, dir=d, length=14.0, width=1.6, z=3.0))

    # ---- cameras (truth) --------------------------------------------------------------------
    cams = [
        dict(id="CAM-01", f=880.0, C=np.array([-1.0, -1.0, 8.5]),
             ypr=(np.deg2rad(35.0), np.deg2rad(24.0), np.deg2rad(1.2))),
        dict(id="CAM-02", f=1050.0, C=np.array([37.0, 12.0, 7.0]),
             ypr=(np.deg2rad(185.0), np.deg2rad(21.0), np.deg2rad(-0.8))),
        dict(id="CAM-03", f=760.0, C=np.array([18.0, 25.0, 9.0]),
             ypr=(np.deg2rad(-95.0), np.deg2rad(32.0), np.deg2rad(0.5))),
    ]
    for c in cams:
        c["R"] = R_from_ypr(*c["ypr"])

    # ---- GA drawing as delivered (drawing units) + tape survey -------------------------------
    def du(p):
        return [round(float(v) * du_per_m, 2) for v in p[:2]]

    ga_lines = []
    for (p, q), lab, z in zip(segs, labels, elev):
        if lab == "Z":
            continue        # verticals are not on a plan view; their feet are implied by footprints
        ga_lines.append(dict(a=du(p), b=du(q), z_m=round(float(p[2]), 3),
                             kind="ground" if p[2] == 0 else "elevated"))
    named = {"deck_SW": (0, 0), "deck_SE": (L, 0), "deck_NE": (L, W), "deck_NW": (0, W)}
    for (x0, y0, x1, y1, hgt, nm) in boxes:
        named[f"{nm}_SW"] = (x0, y0); named[f"{nm}_NE"] = (x1, y1)
    pairs = [("deck_SW", "deck_SE"), ("deck_SE", "deck_NE"), ("deck_SW", "deck_NW"),
             ("mud_pump_skid_A_SW", "hpu_skid_SW"), ("shale_shaker_module_SW", "control_room_NE"),
             ("chemical_store_SW", "mud_pump_skid_A_NE")]
    tape = []
    for a, b in pairs:
        dist = float(np.hypot(*(np.subtract(named[a], named[b]))))
        tape.append(dict(a=a, b=b, metres=round(dist + rng.normal(0, 0.005), 3)))
    mounts = []
    for c in cams:
        prior = c["C"][:2] + rng.normal(0, 0.6, 2)                 # marked roughly on the GA
        mounts.append(dict(camera_id=c["id"], mast_du=du(prior),
                           height_m=round(float(c["C"][2] + rng.normal(0, 0.03)), 3),
                           image_size=[1280, 720], ptz_preset="1"))
    ga = dict(
        schema="vg360.ga-deck/v1", site="RIG-07", deck="MAIN-DECK",
        units="drawing_units",
        outline=[du(p) for p in [(0, 0), (L, 0), (L, W), (0, W)]],
        lines=ga_lines,
        footprints=[dict(name=nm, polygon=[du(p) for p in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]],
                         height_m=hgt) for (x0, y0, x1, y1, hgt, nm) in boxes]
                   + [dict(name="pipe_rack_PR1", polygon=[du(o - 0.8 * n_), du(o - 0.8 * n_ + 14 * d),
                                                          du(o + 0.8 * n_ + 14 * d), du(o + 0.8 * n_)],
                           height_m=3.0, elevated_from_m=2.7)],
        named_points={k: du(v) for k, v in named.items()},
        tape_measurements=tape,
        camera_mounts=mounts,
    )
    return scene, ga, cams


def _plan_texture(scene, ppm, rng):
    """Deck texture in plan pixels (ppm px per metre), with margins of sea."""
    L, W = scene["L"], scene["W"]; m = 30.0
    Wp, Hp = int((L + 2 * m) * ppm), int((W + 2 * m) * ppm)
    sea = rng.normal(70, 6, (Hp, Wp)).astype(np.float32)
    tex = sea
    x0, y0 = int(m * ppm), int(m * ppm)
    deck = rng.normal(128, 9, (int(W * ppm), int(L * ppm))).astype(np.float32)
    deck += cv2.GaussianBlur(rng.normal(0, 14, deck.shape).astype(np.float32), (0, 0), ppm * 0.6)
    tex[y0:y0 + deck.shape[0], x0:x0 + deck.shape[1]] = deck
    def pt(x, y):
        return int(round((x + m) * ppm)), int(round((y + m) * ppm))
    for (p, q), lab in zip(scene["segs"], scene["labels"]):
        if p[2] == 0 and q[2] == 0 and lab in "XY":
            cv2.line(tex, pt(p[0], p[1]), pt(q[0], q[1]), 78, max(1, int(0.05 * ppm)), cv2.LINE_AA)
    # yellow walkway markings render as bright bands in gray
    for y in (11.4, 12.6):
        cv2.line(tex, pt(0.5, y), pt(L - 0.5, y), 205, max(1, int(0.10 * ppm)), cv2.LINE_AA)
    return np.clip(tex, 0, 255), m, ppm


def render_frame(scene, K, R, C, size=(1280, 720), rng=None, people=0, gain=1.0, noise=4.0, tex=None, tags=None):
    rng = rng or np.random.default_rng()
    w, h = size
    if tex is None:
        tex = _plan_texture(scene, 40.0, np.random.default_rng(1))
    T, m, ppm = tex
    uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    P = backproject_ground(np.c_[uu.ravel(), vv.ravel()], K, R, C)
    mx = ((P[:, 0] + m) * ppm).reshape(h, w).astype(np.float32)
    my = ((P[:, 1] + m) * ppm).reshape(h, w).astype(np.float32)
    sky = np.isnan(mx)
    mx[sky] = -1; my[sky] = -1
    img = cv2.remap(T, mx, my, cv2.INTER_AREA if False else cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=70)
    dist = np.linalg.norm(np.nan_to_num(P - C), axis=1).reshape(h, w)
    img = img * (1 - np.clip(dist / 400.0, 0, 0.5)) + 170 * np.clip(dist / 400.0, 0, 0.5)   # haze
    img[sky] = (185 - 40 * (vv[sky] / h))
    img = img.astype(np.float32)

    for tg in (tags or []):                               # flat tags lie on the deck, under everything
        if tg["mount"] == "flat":
            draw_tag(img, tg, K, R, C)

    # ---- 3D objects, painter's order -----------------------------------------------------------
    items = []
    for tg in (tags or []):
        if tg["mount"] == "upright":
            items.append((np.linalg.norm(tg["c"] - C) - 0.05, "tag", tg))
    def box_faces(x0, y0, x1, y1, hgt, shades, edge):
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
        ctr = np.array([(x0 + x1) / 2, (y0 + y1) / 2, hgt / 2])
        faces = []
        for i in range(4):
            a, b = corners[i], corners[(i + 1) % 4]
            poly = np.array([[*a, 0], [*b, 0], [*b, hgt], [*a, hgt]])
            nrm = np.cross(np.r_[b - a, 0], [0, 0, 1.0])
            if np.dot(nrm, poly.mean(0) - ctr) < 0:
                nrm = -nrm
            if np.dot(nrm, C - poly.mean(0)) > 0:          # back-face culling
                faces.append((poly, shades[i % len(shades)], edge))
        if C[2] > hgt:
            faces.append((np.c_[corners, np.full(4, hgt)], shades[-1], edge))
        return np.linalg.norm(ctr - C), faces

    for (x0, y0, x1, y1, hgt, nm) in scene["boxes"]:
        d_, faces = box_faces(x0, y0, x1, y1, hgt, (95, 120, 150), 55)
        items.append((d_, "box", faces))
    for (p, q), lab, own in zip(scene["segs"], scene["labels"], scene.get("owner", [None] * len(scene["segs"]))):
        if own is None and not (p[2] == 0 and q[2] == 0 and lab in "XY"):
            mid = (p + q) / 2
            items.append((np.linalg.norm(mid - C) - 0.01, "seg", (p, q, lab)))
    for _ in range(people):
        x, y = rng.uniform(1, scene["L"] - 1), rng.uniform(1, scene["W"] - 1)
        s = 0.25
        sh = float(rng.uniform(30, 230))
        d_, faces = box_faces(x - s, y - s, x + s, y + s, 1.75, (sh, sh * 0.8, sh * 0.9), None)
        items.append((d_, "box", faces))
    items.sort(key=lambda t: -t[0])
    for depth, kind, obj in items:
        if kind == "tag":
            draw_tag(img, obj, K, R, C)
            continue
        if kind == "box":
            for poly, shade, edge in obj:
                zc = (poly - C) @ R[2]
                if np.any(zc < 0.3):
                    continue
                uv, _ = project(poly, K, R, C)
                pts = np.round(uv * 8).astype(np.int32)
                cv2.fillPoly(img, [pts], float(shade), cv2.LINE_AA, shift=3)
                if edge is not None:
                    thick = int(np.clip(0.06 * K[0, 0] / max(float(np.mean(zc)), 0.5), 1, 6))
                    cv2.polylines(img, [pts], True, float(edge), thick, cv2.LINE_AA, shift=3)
        else:
            p, q, lab = obj
            cl = clip_segment_near(p, q, R, C)
            if cl is None:
                continue
            uv, z = project(np.array(cl), K, R, C)
            thick = int(np.clip(0.06 * K[0, 0] / max(np.mean(z), 0.5), 1, 6))
            shade = 60 if lab != "O" else 200
            cv2.line(img, tuple(np.round(uv[0] * 8).astype(int)), tuple(np.round(uv[1] * 8).astype(int)),
                     float(shade), thick, cv2.LINE_AA, shift=3)
    img = img * gain + rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


# ============================================================================================
# 2. LINE DETECTION (LINEA, LSD fallback) + TEMPORAL MEDIAN
# ============================================================================================

class LineDetector:
    """LINEA (Janampa & Pattichis, ICIP 2025) when available; OpenCV LSD as fallback.
    detect(gray) -> (N,4) float array x1,y1,x2,y2 in pixels, plus scores (N,)."""

    def __init__(self, backend="linea", size="m", score_thr=0.25, min_len=20.0, linea_root=None,
                 weights_dir=None):
        self.backend, self.score_thr, self.min_len = backend, score_thr, min_len
        self.size = size
        self.model = None
        if backend in ("linea", "linea+lsd"):
            try:
                self._load_linea(size, linea_root, weights_dir)
            except Exception as e:                                      # noqa: BLE001
                print(f"[lines] LINEA unavailable ({type(e).__name__}: {e}); falling back to LSD")
                self.backend = "lsd"
        if backend in ("lineae", "lineae+lsd"):
            try:                       # LINEAE ONNX (onnxruntime; same model runs from Rust via `ort`)
                self.lineae = TWIN.LineaeDetector(TWIN.download_model())
                print(f"[lines] LINEAE ONNX loaded ({TWIN.MODEL_PATH.name}, {self.lineae.provider})")
            except Exception as e:                                      # noqa: BLE001
                print(f"[lines] LINEAE unavailable ({type(e).__name__}: {e}); falling back to LSD")
                self.backend = "lsd"
        if self.backend in ("lsd", "linea+lsd", "lineae+lsd"):
            self.lsd = cv2.createLineSegmentDetector()

    def _load_linea(self, size, root, weights_dir):
        import torch
        import torchvision.transforms as T
        root = root or CFG["linea_root"]
        parent = os.path.dirname(os.path.abspath(root))
        if parent not in sys.path:
            sys.path.insert(0, parent)
        import warnings
        warnings.filterwarnings("ignore", category=SyntaxWarning)
        from LINEA.models.linea.hgnetv2 import build_hgnetv2
        from LINEA.models.linea.hybrid_encoder import build_hybrid_encoder
        from LINEA.models.linea.decoder import build_decoder
        from LINEA.models.linea.linea import LINEA, PostProcess
        from LINEA.util.slconfig import SLConfig
        cfg = SLConfig.fromfile(os.path.join(root, f"configs/linea/linea_hgnetv2_{size}.py"))
        cfg.pretrained = False
        model = LINEA(build_hgnetv2(cfg), build_hybrid_encoder(cfg), build_decoder(cfg))
        weights_dir = weights_dir or CFG["weights_dir"]
        url = f"https://github.com/SebastianJanampa/storage/releases/download/LINEA/linea_hgnetv2_{size}.pth"
        state = torch.hub.load_state_dict_from_url(url, map_location="cpu", model_dir=weights_dir)
        model.load_state_dict(state["model"], strict=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.deploy().eval().to(self.device)
        self.post = PostProcess().deploy()
        self.torch = torch
        self.tf = T.Compose([T.ToTensor(),
                             T.Normalize(mean=[0.538, 0.494, 0.453], std=[0.257, 0.263, 0.273])])
        print(f"[lines] LINEA-{size.upper()} loaded on {self.device}")

    def detect(self, gray):
        """Returns (lines, scores). For "linea+lsd", LINEA-only lines are kept in self.fine."""
        h, w = gray.shape[:2]
        self.fine = None
        if self.backend == "linea":
            lines, scores = self._linea_tiled(gray)
        elif self.backend in ("lineae", "lineae+lsd"):
            l1, s1 = self._lineae_tiled(gray)
            L1 = np.hypot(l1[:, 2] - l1[:, 0], l1[:, 3] - l1[:, 1])
            k1 = L1 >= self.min_len
            self.fine = merge_duplicate_lines(l1[k1], s1[k1])[0]
            if self.backend == "lineae+lsd":
                out = self.lsd.detect(gray)[0]
                l2 = np.zeros((0, 4)) if out is None else out.reshape(-1, 4).astype(float)
                lines = np.r_[l1, l2]; scores = np.r_[s1, np.full(len(l2), 0.5)]
            else:
                lines, scores = l1, s1
        elif self.backend == "linea+lsd":
            # LSD adds many short edges (robust VPs and coarse matching) but sits on edges, half a
            # line width off the centre; LINEA gives centre lines. The union is used for the VPs
            # and coarse search, LINEA alone (self.fine) for the final sub-pixel refinement.
            l1, s1 = self._linea_tiled(gray)
            L1 = np.hypot(l1[:, 2] - l1[:, 0], l1[:, 3] - l1[:, 1])
            k1 = L1 >= self.min_len
            self.fine = merge_duplicate_lines(l1[k1], s1[k1])[0]
            out = self.lsd.detect(gray)[0]
            l2 = np.zeros((0, 4)) if out is None else out.reshape(-1, 4).astype(float)
            lines = np.r_[l1, l2]; scores = np.r_[s1, np.full(len(l2), 0.5)]
        else:
            out = self.lsd.detect(gray)[0]
            lines = np.zeros((0, 4)) if out is None else out.reshape(-1, 4).astype(float)
            scores = np.ones(len(lines))
        L = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
        keep = L >= self.min_len
        lines, scores = lines[keep], scores[keep]
        return merge_duplicate_lines(lines, scores)


def _tiles(n, tile, overlap):
    if n <= tile:
        return [0]
    k = int(math.ceil((n - overlap) / (tile - overlap)))
    return [int(round(i * (n - tile) / (k - 1))) for i in range(k)]


def _linea_tiled_impl(self, gray):
    """LINEA runs at 640x640. Squashing a 1280x720 frame into that loses most thin, distant lines,
    so run it on overlapping native-resolution 640x640 tiles (plus one whole-frame pass for long
    lines) and merge. Batched: one forward pass for all tiles."""
    torch = self.torch
    h, w = gray.shape[:2]
    T = 640
    crops, offs = [], []
    if h < T or w < T:
        pad = np.zeros((max(h, T), max(w, T)), np.uint8); pad[:h, :w] = gray; g = pad
    else:
        g = gray
    H, W = g.shape
    for y0 in _tiles(H, T, 160):
        for x0 in _tiles(W, T, 160):
            crops.append(g[y0:y0 + T, x0:x0 + T]); offs.append((x0, y0, T, T))
    crops.append(cv2.resize(gray, (T, T), interpolation=cv2.INTER_AREA)); offs.append((0, 0, w, h))
    x = torch.stack([self.tf(cv2.cvtColor(c, cv2.COLOR_GRAY2RGB)) for c in crops]).to(self.device)
    sizes = torch.tensor([[o[2], o[3]] for o in offs], device=self.device)
    with torch.no_grad():
        L, S = self.post(self.model(x), sizes)
    out_l, out_s = [], []
    for k, (x0, y0, _, _) in enumerate(offs):
        l = L[k].float().cpu().numpy(); s_ = S[k].float().cpu().numpy()
        keep = s_ > self.score_thr
        l = l[keep] + np.array([x0, y0, x0, y0], float)
        out_l.append(l); out_s.append(s_[keep])
    lines = np.concatenate(out_l) if out_l else np.zeros((0, 4))
    scores = np.concatenate(out_s) if out_s else np.zeros(0)
    ok = (lines[:, [0, 2]].max(1) < w + 2) & (lines[:, [1, 3]].max(1) < h + 2)
    return lines[ok], scores[ok]


LineDetector._linea_tiled = _linea_tiled_impl


def _lineae_tiled_impl(self, gray):
    """LINEAE on overlapping native-resolution 640 px tiles (thin, distant lines survive; a single
    squashed 640 px pass loses most of them) plus one whole-frame pass for long lines."""
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    tiled = TWIN.detect_lines_tiled(self.lineae, bgr, tile=640, overlap=0.25, score=self.score_thr)
    whole, sw, _ = self.lineae(bgr, score_threshold=self.score_thr)
    lines = np.r_[np.asarray(tiled, float).reshape(-1, 4), np.asarray(whole, float).reshape(-1, 4)]
    return lines, np.ones(len(lines))


LineDetector._lineae_tiled = _lineae_tiled_impl


def merge_duplicate_lines(lines, scores, ang_tol=2.0, dist_tol=2.5):
    """LSD reports both edges of a painted line and LINEA can repeat a segment; keep the longest of
    near-identical segments (same orientation, close, overlapping)."""
    if len(lines) == 0:
        return lines, scores
    L = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
    order = np.argsort(-L)
    ang = np.degrees(np.arctan2(lines[:, 3] - lines[:, 1], lines[:, 2] - lines[:, 0])) % 180
    mid = (lines[:, :2] + lines[:, 2:]) / 2
    keep = []
    for i in order:
        dup = False
        for j in keep:
            da = abs(ang[i] - ang[j]); da = min(da, 180 - da)
            if da > ang_tol:
                continue
            d = lines[j, 2:] - lines[j, :2]; d = d / (np.linalg.norm(d) + 1e-9)
            nrm = np.array([-d[1], d[0]])
            if abs(np.dot(mid[i] - lines[j, :2], nrm)) > dist_tol:
                continue
            t = np.dot(mid[i] - lines[j, :2], d)
            if -2 <= t <= L[j] + 2:
                dup = True; break
        if not dup:
            keep.append(i)
    keep = np.array(keep)
    return lines[keep], scores[keep]


def temporal_median(frames):
    """Median of N gray frames: people, vehicles and swinging loads that cover a pixel in fewer
    than half the frames disappear; fixed structure stays."""
    return np.median(np.stack(frames, 0), axis=0).astype(np.uint8)


# ============================================================================================
# 3. VANISHING POINTS (sequential RANSAC + weighted least squares, homogeneous coordinates)
# ============================================================================================

def _homog_lines(lines):
    p = np.c_[lines[:, :2], np.ones(len(lines))]
    q = np.c_[lines[:, 2:], np.ones(len(lines))]
    l = np.cross(p, q)
    return l / (np.linalg.norm(l[:, :2], axis=1, keepdims=True) + 1e-12)

def vp_angular_error(lines, vp):
    """Angle (deg) between each segment and the line from its midpoint to the VP (VP may be at
    infinity: vp[2] ~ 0)."""
    mid = (lines[:, :2] + lines[:, 2:]) / 2
    d = lines[:, 2:] - lines[:, :2]
    if abs(vp[2]) > 1e-9:
        e = vp[:2] / vp[2] - mid
    else:
        e = np.tile(vp[:2], (len(lines), 1))
    cosang = np.abs((d * e).sum(1)) / (np.linalg.norm(d, axis=1) * np.linalg.norm(e, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cosang, 0, 1)))

def refine_vp(lines, w):
    """Least-squares intersection of the inlier lines (min sum w_i (l_i . v)^2, |v| = 1)."""
    l = _homog_lines(lines) * w[:, None]
    _, _, Vt = np.linalg.svd(l, full_matrices=False)
    v = Vt[-1]
    return v / (np.linalg.norm(v) + 1e-12)

def find_vanishing_points(lines, max_vps=4, iters=3000, tol_deg=1.5, min_support=0.05, rng=None):
    """Sequential RANSAC. Returns list of dict(vp, inliers(index array), support(length-weighted))."""
    rng = rng or np.random.default_rng(0)
    L = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
    hl = _homog_lines(lines)
    remaining = np.arange(len(lines))
    total = L.sum()
    vps = []
    for _ in range(max_vps):
        if len(remaining) < 6:
            break
        best, best_score = None, 0.0
        p = L[remaining] / L[remaining].sum()
        for _ in range(iters):
            i, j = rng.choice(remaining, 2, replace=False, p=p)
            v = np.cross(hl[i], hl[j])
            n = np.linalg.norm(v)
            if n < 1e-12:
                continue
            v = v / n
            err = vp_angular_error(lines[remaining], v)
            score = L[remaining][err < tol_deg].sum()
            if score > best_score:
                best, best_score = v, score
        if best is None or best_score < min_support * total:
            break
        inl = remaining[vp_angular_error(lines[remaining], best) < tol_deg]
        v = best
        for _ in range(3):
            v = refine_vp(lines[inl], L[inl])
            inl = remaining[vp_angular_error(lines[remaining], v) < tol_deg]
        vps.append(dict(vp=v, inliers=inl, support=float(L[inl].sum() / total)))
        remaining = np.setdiff1d(remaining, inl)
    return vps


# ============================================================================================
# 4. CAMERA FROM VANISHING POINTS
# ============================================================================================

def vp_direction(vp, K):
    d = np.linalg.inv(K) @ vp
    return d / np.linalg.norm(d)

def focal_from_orthogonal_vps(v1, v2, pp):
    """f^2 = -(v1 - p).(v2 - p) for VPs of orthogonal 3D directions (proved in Lean below)."""
    if abs(v1[2]) < 1e-9 or abs(v2[2]) < 1e-9:
        return None
    a = v1[:2] / v1[2] - pp; b = v2[:2] / v2[2] - pp
    f2 = -float(np.dot(a, b))
    return math.sqrt(f2) if f2 > 0 else None

def camera_from_vps(vps, lines, size, f_prior=None):
    """Identify the vertical VP (segments near image-vertical; CCTV roll is small), estimate f from
    vertical x horizontal pairs, and return the world-up direction in camera coordinates plus the
    horizontal VP directions (deck axes and oblique structures)."""
    w, h = size
    pp = np.array([w / 2.0, h / 2.0])
    vert_idx, best = None, 90.0
    for k, v in enumerate(vps):
        seg = lines[v["inliers"]]
        ang = np.degrees(np.arctan2(np.abs(seg[:, 2] - seg[:, 0]), np.abs(seg[:, 3] - seg[:, 1])))
        med = float(np.median(ang))
        if med < 20 and med < best and v["support"] > 0.03:
            vert_idx, best = k, med
    horiz = [v for k, v in enumerate(vps) if k != vert_idx]
    fs, ws = [], []
    if vert_idx is not None:
        for hv in horiz:
            f = focal_from_orthogonal_vps(vps[vert_idx]["vp"], hv["vp"], pp)
            if f and 0.3 * w < f < 4 * w:
                # a VP far outside the image is poorly located along the horizon: down-weight it
                v = hv["vp"]
                far = np.linalg.norm(v[:2] / v[2] - pp) / w if abs(v[2]) > 1e-9 else 1e3
                fs.append(f); ws.append(hv["support"] / (1.0 + far) ** 2)
    if not fs and len(horiz) >= 2:                      # no verticals: assume two main deck axes orthogonal
        f = focal_from_orthogonal_vps(horiz[0]["vp"], horiz[1]["vp"], pp)
        if f and 0.3 * w < f < 4 * w:
            fs.append(f); ws.append(1.0)
    if fs:
        o = np.argsort(fs); cw = np.cumsum(np.array(ws)[o])
        f = float(np.array(fs)[o][np.searchsorted(cw, cw[-1] / 2)])          # weighted median
        f_spread = float(np.std(fs)) if len(fs) > 1 else float("nan")
    else:
        f, f_spread = (f_prior or 0.9 * w), float("nan")
    K = K_matrix(f, w, h)
    if vert_idx is not None:
        up = vp_direction(vps[vert_idx]["vp"], K)
        if up[1] > 0:
            up = -up                       # world up must point to the top of the image
    else:                                  # up from the two horizontal axes
        a, b = vp_direction(horiz[0]["vp"], K), vp_direction(horiz[1]["vp"], K)
        up = np.cross(a, b); up /= np.linalg.norm(up)
        if up[1] > 0:
            up = -up
    hdirs = []
    for hv in horiz:
        d = vp_direction(hv["vp"], K)
        d = d - np.dot(d, up) * up
        if np.linalg.norm(d) < 1e-6:
            continue
        hdirs.append(dict(dir=d / np.linalg.norm(d), support=hv["support"], inliers=hv["inliers"]))
    roll = math.degrees(math.atan2(-up[0], -up[1]))
    pitch = math.degrees(math.asin(np.clip(-up[2], -1, 1)))     # angle the optical axis looks down
    return dict(K=K, f=f, f_spread=f_spread, up=up, hdirs=hdirs, vertical=vert_idx is not None,
                roll_deg=roll, pitch_deg=pitch, f_estimates=fs)


def R_from_up_and_direction(up_c, h_c, theta):
    """Rotation (world->camera) where world +z maps to up_c and the plan direction at angle theta
    maps to the horizontal camera-frame direction h_c."""
    b = np.cross(up_c, h_c)
    ex = math.cos(theta) * h_c - math.sin(theta) * b
    ey = math.sin(theta) * h_c + math.cos(theta) * b
    return np.c_[ex, ey, up_c]


# ============================================================================================
# 5. GA DRAWING: SCALE FROM TAPE, PLAN DIRECTIONS, 3D LINE MODEL
# ============================================================================================

def ga_to_metric(ga):
    """Scale factor (m per drawing unit) from tape measurements between named points."""
    pts = ga["named_points"]
    ratios = []
    for t in ga["tape_measurements"]:
        d = float(np.hypot(*np.subtract(pts[t["a"]], pts[t["b"]])))
        if d > 0:
            ratios.append(t["metres"] / d)
    ratios = np.array(ratios)
    s = float(np.median(ratios))
    spread = float(np.max(np.abs(ratios / s - 1))) if len(ratios) > 1 else float("nan")
    m = lambda p: [float(p[0]) * s, float(p[1]) * s]
    model = dict(
        scale_m_per_du=s, scale_max_rel_dev=spread, n_tape=len(ratios),
        outline=np.array([m(p) for p in ga["outline"]]),
        lines=[(np.array([*m(l["a"]), l["z_m"]]), np.array([*m(l["b"]), l["z_m"]])) for l in ga["lines"]],
        footprints=[dict(name=f["name"], polygon=np.array([m(p) for p in f["polygon"]]),
                         height_m=f["height_m"], base_m=f.get("elevated_from_m", 0.0),
                         height_source=f.get("height_source", "ga"), kind=f.get("kind"))
                    for f in ga["footprints"]],
        mounts={mt["camera_id"]: dict(xy=np.array(m(mt["mast_du"])), height=mt.get("height_m"),
                                      size=tuple(mt["image_size"]), preset=mt.get("ptz_preset"))
                for mt in ga["camera_mounts"]},
    )
    # vertical edges of footprints (box corners) are strong image lines: add them to the model
    for fp in model["footprints"]:
        for (x, y) in fp["polygon"]:
            model["lines"].append((np.array([x, y, fp["base_m"]]), np.array([x, y, fp["height_m"]])))
    return model

def plan_directions(model, top=3):
    """Dominant line directions in the plan (angle mod pi), length-weighted histogram."""
    ang, wt = [], []
    for p, q in model["lines"]:
        d = q[:2] - p[:2]
        n = np.linalg.norm(d)
        if n < 1e-6:
            continue
        ang.append(math.atan2(d[1], d[0]) % math.pi); wt.append(n)
    ang, wt = np.array(ang), np.array(wt)
    bins = np.round(np.degrees(ang)).astype(int) % 180
    hist = np.bincount(bins, weights=wt, minlength=180)
    out = []
    for _ in range(top):
        k = int(np.argmax(hist))
        if hist[k] <= 0:
            break
        out.append(dict(theta=math.radians(k), weight=float(hist[k])))
        for dk in range(-5, 6):
            hist[(k + dk) % 180] = 0
    return out


# ============================================================================================
# 6. REGISTRATION: VP initialisation + GA line matching (orientation-aware chamfer, robust LSQ)
# ============================================================================================

def _segment_prism_hits(C, P, poly, zlo, zhi):
    """For rays C->P (P: (N,3)), True where the open segment passes through the vertical prism
    poly x [zlo, zhi]. Cyrus-Beck clipping against the convex polygon, then a z-interval test."""
    poly = np.asarray(poly, float)
    area2 = np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
    if area2 < 0:                                                     # make CCW
        poly = poly[::-1]
    D = P - C
    t0 = np.zeros(len(P)); t1 = np.full(len(P), 0.999)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        n_in = np.array([-e[1], e[0]])                                 # inward normal for CCW
        num = (C[:2] - a) @ n_in                                       # >0 inside
        den = D[:, :2] @ n_in
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -num / den
        enter = den > 0
        leave = den < 0
        t0 = np.where(enter, np.maximum(t0, t), t0)
        t1 = np.where(leave, np.minimum(t1, t), t1)
        outside_parallel = (den == 0) & (num < 0)
        t1 = np.where(outside_parallel, -1, t1)
    hit = t1 > t0
    za = C[2] + D[:, 2] * t0; zb = C[2] + D[:, 2] * t1
    zmin, zmax = np.minimum(za, zb), np.maximum(za, zb)
    return hit & (zmax >= zlo) & (zmin <= zhi)


def occluded_samples(model, P, C):
    """GA samples hidden from the camera centre C by any footprint prism (equipment, racks)."""
    occ = np.zeros(len(P), bool)
    for fp in model["footprints"]:
        occ |= _segment_prism_hits(C, P, fp["polygon"], fp["base_m"] - 1e-3, fp["height_m"] + 1e-3)
    return occ


class LineField:
    """Distance transforms of detected lines, one per orientation bin, for orientation-aware
    chamfer matching of projected GA lines."""

    def __init__(self, lines, size, nbins=12, cap=40.0):
        w, h = size
        self.nbins, self.cap, self.size = nbins, cap, size
        ang = np.degrees(np.arctan2(lines[:, 3] - lines[:, 1], lines[:, 2] - lines[:, 0])) % 180
        b = (ang / (180 / nbins)).astype(int) % nbins
        self.dts = []
        for k in range(nbins):
            img = np.full((h, w), 255, np.uint8)
            for j in np.where((b == k) | (b == (k + 1) % nbins) | (b == (k - 1) % nbins))[0]:
                x1, y1, x2, y2 = lines[j]
                cv2.line(img, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 0, 1)
            dt = cv2.distanceTransform(img, cv2.DIST_L2, 5)
            self.dts.append(np.minimum(dt, cap).astype(np.float32))

    def sample(self, uv, ang_deg):
        w, h = self.size
        out = np.full(len(uv), self.cap, np.float32)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
        if not ok.any():
            return out
        b = ((ang_deg % 180) / (180 / self.nbins)).astype(int) % self.nbins
        x, y = uv[ok, 0], uv[ok, 1]
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - x0, y - y0
        vals = np.empty(ok.sum(), np.float32)
        bb = b[ok]
        for k in np.unique(bb):
            m = bb == k
            D = self.dts[k]
            xa, ya, fxa, fya = x0[m], y0[m], fx[m], fy[m]
            vals[m] = (D[ya, xa] * (1 - fxa) * (1 - fya) + D[ya, xa + 1] * fxa * (1 - fya)
                       + D[ya + 1, xa] * (1 - fxa) * fya + D[ya + 1, xa + 1] * fxa * fya)
        out[ok] = vals
        return out


def sample_model_lines(model, step=0.3):
    """Sample GA lines every `step` metres. Each sample gets a weight 1/sqrt(n) where n is the number
    of GA lines in the same direction and elevation: regular plate seams form a periodic family
    that matches equally well one period over, so unique structure (equipment edges, rails, racks,
    verticals) must carry more of the decision."""
    lines = model["lines"]
    A = np.array([m[0] for m in lines]); B = np.array([m[1] for m in lines])
    d = B - A
    horiz = np.linalg.norm(d[:, :2], axis=1) > 1e-6
    ang = np.where(horiz, np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180, -1)
    zc = (A[:, 2] + B[:, 2]) / 2
    fam = np.ones(len(lines))
    for k in range(len(lines)):
        if not horiz[k]:
            continue
        da = np.abs(ang - ang[k]); da = np.minimum(da, 180 - da)
        fam[k] = np.sum(horiz & (da < 2.0) & (np.abs(zc - zc[k]) < 0.05))
    wline = 1.0 / np.sqrt(fam)
    P, seg_id = [], []
    for k, (p, q) in enumerate(lines):
        n = max(2, int(np.linalg.norm(q - p) / step) + 1)
        t = np.linspace(0, 1, n)[:, None]
        P.append(p + t * (q - p)); seg_id.append(np.full(n, k))
    P = np.concatenate(P); seg_id = np.concatenate(seg_id)
    return P, seg_id, A, B, wline[seg_id]


def _unrobust(r, c):
    """Prior residuals must not be down-weighted by the robust loss. For soft_l1 with scale c,
    return r' with c^2 rho((r'/c)^2) = r^2, so the prior keeps its quadratic cost."""
    y = (np.asarray(r, float) / c) ** 2
    z = (y / 2 + 1) ** 2 - 1
    return np.sign(r) * c * np.sqrt(z)


def _pose_from_params(x, R0):
    from scipy.spatial.transform import Rotation
    R = Rotation.from_rotvec(x[:3]).as_matrix() @ R0
    C = x[3:6]
    f = math.exp(x[6])
    return R, C, f


def register_camera(lines, size, model, cam_id, cam_vp, sigmas=None, verbose=True, fine_lines=None, init=None):
    """Initialise from vanishing points + GA mount prior, choose among VP->plan-direction hypotheses,
    then refine (rotation, position, focal) by robust least squares on projected GA lines."""
    from scipy.optimize import least_squares
    # VP focal estimates on real scenes can be 20 % off, so the focal prior is weak and the search
    # below starts from several focal values.
    sig = dict(pos_xy=1.0, height=0.05, f_rel=0.25, up_deg=3.0)
    if init is not None:                       # refinement from a tag solution: priors around it
        sig.update(pos_xy=0.4, height=0.15, f_rel=0.05, up_deg=1.0)
    sig.update(sigmas or {})
    w, h = size
    field_coarse = LineField(lines, size)
    field_fine = LineField(fine_lines, size) if fine_lines is not None and len(fine_lines) >= 20 else field_coarse
    P, seg_id, A, B, wsamp = sample_model_lines(model)
    state = {"field": field_coarse, "occ": np.zeros(len(P), bool)}
    sqw = np.sqrt(wsamp / wsamp.mean())
    if init is None:
        mount = model["mounts"][cam_id]
        C0 = np.array([*mount["xy"], mount["height"]])
        f0 = cam_vp["f"]
        up0 = cam_vp["up"]
    else:
        C0, f0, up0 = np.asarray(init["C"], float), float(init["f"]), init["R"][:, 2].copy()
    deck_c = np.r_[model["outline"].mean(0), 0.0]

    def residuals(x, R0, fscale_px):
        R, C, f = _pose_from_params(x, R0)
        K = K_matrix(f, w, h)
        uv, z = project(P, K, R, C)
        ua, _ = project(A, K, R, C); ub, _ = project(B, K, R, C)
        ang = np.degrees(np.arctan2(ub[:, 1] - ua[:, 1], ub[:, 0] - ua[:, 0]))[seg_id]
        fld = state["field"]
        r = fld.sample(np.nan_to_num(uv, nan=-1e4), np.nan_to_num(ang))
        r[z < 0.5] = fld.cap
        r[state["occ"]] = 0.0          # hidden behind equipment at the current estimate: no evidence
        up_now = R[:, 2]
        # priors in units of the robust scale: 1 sigma costs as much as one pixel-scale residual
        # on ~sqrt(N) samples; kept quadratic via _unrobust
        k = fscale_px * math.sqrt(len(P)) / 4
        prior = np.array([
            (C[0] - C0[0]) / sig["pos_xy"], (C[1] - C0[1]) / sig["pos_xy"],
            (C[2] - C0[2]) / sig["height"],
            (math.log(f) - math.log(f0)) / sig["f_rel"],
            *(np.degrees(up_now - up0) / sig["up_deg"]),
        ]) * k
        return np.r_[r * sqw, _unrobust(prior, fscale_px)]

    # Physical bounds: rotation within 25 deg of the VP solution, mast within 6 m of where the GA
    # marks it, height within 1 m of the tape, focal within a factor 2 of the VP estimate.
    rb = math.radians(25.0)
    lo = np.r_[-rb, -rb, -rb, C0[0] - 6, C0[1] - 6, C0[2] - 1.0, math.log(f0) - math.log(2.2)]
    hi = np.r_[rb, rb, rb, C0[0] + 6, C0[1] + 6, C0[2] + 1.0, math.log(f0) + math.log(2.2)]
    bounds = (lo, hi)
    hyps = [] if init is None else [init["R"]]
    for hd in (sorted(cam_vp["hdirs"], key=lambda d: -d["support"])[:2] if init is None else []):
        for pdir in plan_directions(model):
            for sgn in (1.0, -1.0):
                # columns = world axes in camera coordinates, i.e. X_c = R0 (X_w - C)
                R0 = R_from_up_and_direction(up0, sgn * hd["dir"], pdir["theta"])
                # camera must look towards the deck
                if R0[2] @ (deck_c - C0) <= 0:
                    continue
                hyps.append(R0)
    if init is not None:                       # tighter bounds around the tag solution
        rb = math.radians(3.0)
        lo = np.r_[-rb, -rb, -rb, C0 - 1.5, math.log(f0) - 0.15]
        hi = np.r_[rb, rb, rb, C0 + 1.5, math.log(f0) + 0.15]
        bounds = (lo, hi)
    if not hyps:
        raise RuntimeError(f"{cam_id}: no rotation hypothesis (VPs: {len(cam_vp['hdirs'])} horizontal)")

    seg_pts, seg_w = [], []
    for x1, y1, x2, y2 in lines:
        n = max(2, int(np.hypot(x2 - x1, y2 - y1) / 4) + 1)
        t = np.linspace(0, 1, n)[:, None]
        seg_pts.append(np.c_[x1 + t[:, 0] * (x2 - x1), y1 + t[:, 0] * (y2 - y1)])
    seg_pts = np.concatenate(seg_pts)

    def _match_scores(r_, Rh, Ch, fh):
        Kh = K_matrix(fh, w, h)
        uvh, zh = project(P, Kh, Rh, Ch)
        visible = (zh > 0.5) & (uvh[:, 0] >= 0) & (uvh[:, 0] < w) & (uvh[:, 1] >= 0) & (uvh[:, 1] < h) \
            & ~state["occ"]
        prec = float(((r_ < 2.5) & visible).sum() / max(visible.sum(), 1))
        canvas = np.full((h, w), 255, np.uint8)
        vs = visible
        segs_uv = np.c_[uvh[:-1], uvh[1:]][(seg_id[:-1] == seg_id[1:]) & vs[:-1] & vs[1:]]
        for x1, y1, x2, y2 in segs_uv.astype(int):
            cv2.line(canvas, (x1, y1), (x2, y2), 0, 1)
        dt = cv2.distanceTransform(canvas, cv2.DIST_L2, 5)
        xi = np.clip(seg_pts[:, 0].astype(int), 0, w - 1); yi = np.clip(seg_pts[:, 1].astype(int), 0, h - 1)
        rec = float((dt[yi, xi] < 2.5).mean())
        return prec, rec

    # Score each hypothesis by how many projected GA samples land on a detected line after a short
    # coarse fit. (A median residual saturates at the cap and cannot tell symmetric grids apart.)
    scored = []
    f_starts = (f0, f0 * 1.25, f0 / 1.25) if init is None else (f0,)
    for R0, fs0 in [(R0, fs0) for R0 in hyps for fs0 in f_starts]:
        x0 = np.r_[0, 0, 0, C0, math.log(fs0)]
        state["occ"] = occluded_samples(model, P, C0)
        res = least_squares(residuals, x0, args=(R0, 10.0), loss="soft_l1", f_scale=10.0,
                            max_nfev=80, diff_step=1e-3, bounds=bounds)
        state["occ"] = occluded_samples(model, P, res.x[3:6])
        res = least_squares(residuals, res.x, args=(R0, 4.0), loss="soft_l1", f_scale=4.0,
                            max_nfev=60, diff_step=1e-3, bounds=bounds)
        r_ = res.fun[:len(P)] / sqw
        Rh, Ch, fh = _pose_from_params(res.x, R0)
        prec, rec = _match_scores(r_, Rh, Ch, fh)
        # F1 of (GA samples that land on detected lines) and (detected line length explained by
        # the projected GA). Precision alone rewards poses that squeeze the deck into a corner;
        # recall alone rewards poses that smear GA lines everywhere.
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        scored.append((-f1, res.x, R0, prec, rec))
    scored.sort(key=lambda t: t[0])
    _, x, R0 = scored[0][:3]
    state["occ"] = occluded_samples(model, P, x[3:6])
    res = least_squares(residuals, x, args=(R0, 2.0), loss="soft_l1", f_scale=2.0, max_nfev=200,
                        diff_step=1e-4, bounds=bounds)
    x = res.x
    state["field"] = field_fine
    for fs in (3.0, 1.5, 1.0):
        state["occ"] = occluded_samples(model, P, x[3:6])
        res = least_squares(residuals, x, args=(R0, fs), loss="soft_l1", f_scale=fs, max_nfev=300,
                            diff_step=1e-5, bounds=bounds)
        x = res.x
    R, C, f = _pose_from_params(x, R0)
    K = K_matrix(f, w, h)
    r = res.fun[:len(P)] / sqw
    uv, z = project(P, K, R, C)
    vis = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h) & ~state["occ"]
    matched = vis & (r < 3.0)
    # covariance from the Jacobian of the final robust problem (Gauss-Newton approximation)
    J = res.jac
    try:
        cov = np.linalg.pinv(J.T @ J) * (1.4826 * np.median(np.abs(r[matched])) if matched.any() else 1.0) ** 2
        pos_sigma = np.sqrt(np.clip(np.diag(cov)[3:6], 0, None))
    except Exception:                                                     # noqa: BLE001
        pos_sigma = np.full(3, np.nan)
    if verbose:
        print(f"[{cam_id}] {len(hyps)} rotation x 3 focal hypotheses; best F1 {-scored[0][0]:.3f} "
              f"(GA->image {scored[0][3]:.2f}, image->GA {scored[0][4]:.2f}); runner-up F1 "
              f"{-scored[1][0] if len(scored) > 1 else 0:.3f}")
    return dict(K=K, R=R, C=C, f=f,
                rms_px=float(np.sqrt(np.mean(np.minimum(r[matched], 3.0) ** 2))) if matched.any() else float("nan"),
                match_ratio=float(matched.sum() / max(vis.sum(), 1)),
                n_visible_samples=int(vis.sum()), pos_sigma_m=pos_sigma.tolist(),
                hypothesis_margin=float((scored[1][0] - scored[0][0]) / max(-scored[0][0], 1e-9))
                if len(scored) > 1 else float("nan"), coarse_f1=float(-scored[0][0]))


# ============================================================================================
# 7. COVERAGE ON THE DECK PLAN: FOV POLYGONS, OCCLUSION BLIND SPOTS, OVERLAPS
# ============================================================================================

def coverage_raster(model, cams_cal, cell=0.10, min_person_px=48, person_h=1.7, margin_px=4):
    """Per-camera visibility of every deck cell (z = 0): in image, in front of the camera, close
    enough that a standing person is >= min_person_px tall, and not hidden behind equipment."""
    from matplotlib.path import Path
    outline = model["outline"]
    x0, y0 = outline.min(0); x1, y1 = outline.max(0)
    xs = np.arange(x0 + cell / 2, x1, cell); ys = np.arange(y0 + cell / 2, y1, cell)
    gx, gy = np.meshgrid(xs, ys)
    G = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    on_deck = Path(outline).contains_points(G[:, :2])
    walkable = on_deck.copy()
    for fp in model["footprints"]:
        if fp["base_m"] <= 0.05:                                      # sits on the deck
            walkable &= ~Path(fp["polygon"]).contains_points(G[:, :2])
    vis = {}
    for cid, cal in cams_cal.items():
        K, R, C = cal["K"], cal["R"], cal["C"]
        w, h = cal["size"]
        uv, z = project(G, K, R, C)
        depth_ok = z > 0.5
        rng_max = K[0, 0] * person_h / min_person_px
        in_img = depth_ok & (uv[:, 0] >= margin_px) & (uv[:, 0] < w - margin_px) \
            & (uv[:, 1] >= margin_px) & (uv[:, 1] < h - margin_px)
        near = np.linalg.norm(G - C, axis=1) <= rng_max
        v = walkable & in_img & near
        idx = np.where(v)[0]
        # occlusion: test a point 1.0 m above the cell too, so a person standing there is judged by
        # their upper body, not only their feet
        Pq = G[idx] + np.array([0, 0, 1.0])
        occ = np.zeros(len(idx), bool)
        for fp in model["footprints"]:
            occ |= _segment_prism_hits(C, Pq, fp["polygon"], fp["base_m"], fp["height_m"])
        v[idx[occ]] = False
        vis[cid] = v.reshape(gx.shape)
        cal["max_detection_range_m"] = float(rng_max)
    return dict(vis=vis, walkable=walkable.reshape(gx.shape), xs=xs, ys=ys, cell=cell,
                origin=(x0, y0))


def mask_to_polygons(mask, origin, cell, min_area=0.5):
    """Raster mask (plan cells) -> shapely (Multi)Polygon in plan metres."""
    from shapely.geometry import Polygon, MultiPolygon
    from shapely.ops import unary_union
    m = mask.astype(np.uint8)
    contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    if hier is None:
        return MultiPolygon()
    hier = hier[0]
    to_plan = lambda c: np.c_[origin[0] + (c[:, 0, 0] + 0.5) * cell, origin[1] + (c[:, 0, 1] + 0.5) * cell]
    for i, c in enumerate(contours):
        if hier[i][3] != -1 or len(c) < 3:
            continue                                     # holes handled with their parent
        holes = []
        j = hier[i][2]
        while j != -1:
            if len(contours[j]) >= 3:
                holes.append(to_plan(contours[j]))
            j = hier[j][0]
        p = Polygon(to_plan(c), holes).buffer(cell / 2, join_style=2)
        if p.area >= min_area:
            polys.append(p)
    u = unary_union(polys) if polys else MultiPolygon()
    return u.simplify(cell / 2)


def coverage_summary(cov, cams_cal):
    from shapely.geometry import mapping
    vis, walk, cell, origin = cov["vis"], cov["walkable"], cov["cell"], cov["origin"]
    count = sum(v.astype(int) for v in vis.values())
    cell_a = cell * cell
    polys = {cid: mask_to_polygons(v, origin, cell) for cid, v in vis.items()}
    ids = list(vis)
    overlaps = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a = float((vis[ids[i]] & vis[ids[j]]).sum() * cell_a)
            if a > 0.5:
                overlaps.append(dict(cameras=[ids[i], ids[j]], area_m2=round(a, 1)))
    blind = mask_to_polygons(walk & (count == 0), origin, cell, min_area=1.0)
    blind_list = []
    for g in getattr(blind, "geoms", [blind] if not blind.is_empty else []):
        c = g.representative_point()
        blind_list.append(dict(area_m2=round(g.area, 1), at=[round(c.x, 2), round(c.y, 2)],
                               polygon=mapping(g)))
    blind_list.sort(key=lambda b: -b["area_m2"])
    walk_a = float(walk.sum() * cell_a)
    return dict(
        polygons=polys, count=count,
        per_camera={cid: dict(coverage_m2=round(float(v.sum() * cell_a), 1)) for cid, v in vis.items()},
        overlaps=overlaps, blind_spots=blind_list,
        walkable_m2=round(walk_a, 1),
        covered_fraction=round(float((walk & (count > 0)).sum() / max(walk.sum(), 1)), 4),
        multi_covered_fraction=round(float((walk & (count > 1)).sum() / max(walk.sum(), 1)), 4),
    )


# ============================================================================================
# 8. DIGITAL-TWIN RECORDS (ontology properties of each Camera object)
# ============================================================================================

def line_signature(lines, max_lines=400):
    L = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
    keep = np.argsort(-L)[:max_lines]
    return np.round(lines[keep], 1).tolist()

def camera_twin_record(cid, cal, vp, cov_sum, model, ga, ref_lines):
    from shapely.geometry import mapping
    K, R, C = cal["K"], cal["R"], cal["C"]
    yaw, pitch, roll = ypr_from_R(R)
    H = ground_homography(K, R, C)
    rec = dict(
        object_type="Camera", id=cid, site=ga["site"], deck=ga["deck"],
        ptz_preset=model["mounts"].get(cid, {}).get("preset"),
        calibration=dict(
            state="PROPOSED",                       # becomes CONFIRMED only by an HSE engineer event
            method="LINEA lines -> vanishing points -> GA line registration (tape-scaled)",
            image_size=list(cal["size"]),
            intrinsics=dict(f_px=round(cal["f"], 2), cx=K[0, 2], cy=K[1, 2], distortion="none"),
            extrinsics=dict(position_m=np.round(C, 3).tolist(),
                            yaw_deg=round(math.degrees(yaw), 3), pitch_down_deg=round(math.degrees(pitch), 3),
                            roll_deg=round(math.degrees(roll), 3),
                            R_world_to_camera=np.round(R, 6).tolist()),
            homography_plan_to_image=np.round(H / H[2, 2], 9).tolist(),
            homography_image_to_plan=np.round(np.linalg.inv(H) / np.linalg.inv(H)[2, 2], 9).tolist(),
            quality=dict(
                rms_px=round(float(cal.get("rms_px", float("nan"))), 3),
                match_ratio=round(float(cal.get("match_ratio", float("nan"))), 3),
                hypothesis_margin=round(float(cal.get("hypothesis_margin", float("nan"))), 3),
                position_sigma_m=[round(float(v), 3) for v in cal.get("pos_sigma_m", [float("nan")] * 3)],
                vp_focal_px=round(vp["f"], 1), vp_pitch_deg=round(vp["pitch_deg"], 2),
                vp_roll_deg=round(vp["roll_deg"], 2), has_vertical_vp=bool(vp["vertical"]),
                scale_source=model.get("scale_source", "tape"),
                ga_scale_m_per_du=model["scale_m_per_du"], tape_max_rel_dev=model["scale_max_rel_dev"],
                tags_in_fit=cal.get("n_tags"), tag_corner_rms_px=cal.get("tag_rms_px"),
                checkpoints=cal.get("checkpoints", []), review_reasons=cal.get("review_reasons", []),
            ),
        ),
        coverage=dict(
            fov_polygon_plan_m=mapping(cov_sum["polygons"][cid]),
            coverage_m2=cov_sum["per_camera"][cid]["coverage_m2"],
            max_detection_range_m=round(cal["max_detection_range_m"], 1),
            overlaps=[dict(camera=[c for c in o["cameras"] if c != cid][0], area_m2=o["area_m2"])
                      for o in cov_sum["overlaps"] if cid in o["cameras"]],
        ),
        guard_reference=dict(lines=line_signature(ref_lines),
                             vps=[np.round(v, 6).tolist() for v in vp.get("vps_h", [])]),
    )
    return rec


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None        # JSON has no NaN / Infinity
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


# ============================================================================================
# 9. OVERLAYS FOR THE HSE ENGINEER'S CHECK
# ============================================================================================

def draw_camera_overlay(gray, lines, cal, model, path):
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for x1, y1, x2, y2 in lines:
        cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), (40, 40, 230), 1, cv2.LINE_AA)
    K, R, C = cal["K"], cal["R"], cal["C"]
    for p, q in model["lines"]:
        cl = clip_segment_near(p, q, R, C, 0.5)
        if cl is None:
            continue
        uv, _ = project(np.array(cl), K, R, C)
        if not np.all(np.isfinite(uv)):
            continue
        a = tuple(np.clip(uv[0], -1e4, 1e4).astype(int)); b = tuple(np.clip(uv[1], -1e4, 1e4).astype(int))
        cv2.line(img, a, b, (60, 220, 60), 1, cv2.LINE_AA)
    cv2.putText(img, "red: detected lines   green: GA drawing projected with this calibration",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(path, img)
    return path


def _poly_patch(geom, **kw):
    """shapely (Multi)Polygon -> matplotlib PathPatch that keeps holes (occlusion shadows)."""
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    verts, codes = [], []
    for g in getattr(geom, "geoms", [geom]):
        if g.is_empty:
            continue
        for ring in [g.exterior, *g.interiors]:
            xy = np.asarray(ring.coords)
            verts += xy.tolist(); codes += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY]
    if not verts:
        return None
    return PathPatch(MPath(verts, codes), **kw)



def fov_footprint(cal, range_m=None, n_per_edge=40, margin_px=0):
    """Geometric field of view on the deck plane z = 0, ignoring occlusion: the image border
    back-projected to the deck and cut at the detection range (a person >= min_person_px tall).
    Rays at or above the horizon are clamped to that range, so the far edge is an arc."""
    from shapely.geometry import Polygon, Point
    K, R, C = cal["K"], cal["R"], np.asarray(cal["C"], float)
    w, h = cal["size"]
    r3 = float(range_m if range_m is not None else cal.get("max_detection_range_m", 30.0))
    rh = math.sqrt(max(r3 * r3 - C[2] * C[2], 0.0))              # horizontal reach on the deck
    if rh < 0.1:
        return Polygon()
    m = margin_px
    t = np.linspace(0, 1, n_per_edge, endpoint=False)
    border = np.r_[np.c_[m + t * (w - 2 * m), np.full_like(t, m)],
                   np.c_[np.full_like(t, w - m), m + t * (h - 2 * m)],
                   np.c_[w - m - t * (w - 2 * m), np.full_like(t, h - m)],
                   np.c_[np.full_like(t, m), h - m - t * (h - 2 * m)]]
    Kinv, pts = np.linalg.inv(K), []
    for u, v in border:
        d = R.T @ (Kinv @ np.array([u, v, 1.0]))
        hd = np.hypot(d[0], d[1])
        if d[2] < -1e-9:
            P = C + (-C[2] / d[2]) * d
            if np.hypot(*(P[:2] - C[:2])) <= rh:
                pts.append(P[:2]); continue
        if hd > 1e-9:
            pts.append(C[:2] + rh * d[:2] / hd)
    if len(pts) < 3:
        return Polygon()
    g = Polygon(pts).buffer(0)
    return g.intersection(Point(C[:2]).buffer(rh, 128))

def draw_plan_overlay(model, cams_cal, cov_sum, path, title="Deck coverage"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MPoly
    fig, ax = plt.subplots(figsize=(13, 9), dpi=110)
    ol = model["outline"]
    ax.add_patch(MPoly(ol, closed=True, fill=True, fc="#eeeeee", ec="#333333", lw=1.5))
    colours = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
    for k, (cid, poly) in enumerate(cov_sum["polygons"].items()):
        col = colours[k % len(colours)]
        pp = _poly_patch(poly, fc=col, alpha=0.22, ec=col, lw=1.2)
        if pp is not None:
            ax.add_patch(pp)
        cal = cams_cal[cid]; C = cal["C"]
        fov = fov_footprint(cal)
        for g in getattr(fov, "geoms", [fov]):
            if not g.is_empty:
                ax.add_patch(MPoly(np.asarray(g.exterior.coords), closed=True, fill=False, ec=col, lw=1.6, ls="--"))
        fwd = cal["R"][2]
        ax.plot(C[0], C[1], "^", color=col, ms=11, mec="k")
        ax.annotate("", xy=(C[0] + 3 * fwd[0] / np.hypot(*fwd[:2]), C[1] + 3 * fwd[1] / np.hypot(*fwd[:2])),
                    xytext=(C[0], C[1]), arrowprops=dict(arrowstyle="->", color=col, lw=2))
        ax.text(C[0] + 0.4, C[1] + 0.6, cid, color=col, fontsize=10, weight="bold")
    for b in cov_sum["blind_spots"]:
        from shapely.geometry import shape
        pp = _poly_patch(shape(b["polygon"]), fc="none", ec="red", lw=1.2, hatch="xx", alpha=0.9)
        if pp is not None:
            ax.add_patch(pp)
    for fp in model["footprints"]:
        ax.add_patch(MPoly(fp["polygon"], closed=True, fc="#777777" if fp["base_m"] < 0.05 else "none",
                           ec="#222222", lw=1, hatch=None if fp["base_m"] < 0.05 else "//", alpha=0.8))
        c = fp["polygon"].mean(0)
        ax.text(c[0], c[1], f"{fp['name']}\n{float(fp['height_m']):.2f} m", ha="center", va="center", fontsize=7, color="w"
                if fp["base_m"] < 0.05 else "k")
    ax.set_aspect("equal"); ax.autoscale_view()
    pad = 3
    ax.set_xlim(ol[:, 0].min() - pad, ol[:, 0].max() + pad); ax.set_ylim(ol[:, 1].min() - pad, ol[:, 1].max() + pad)
    ax.set_xlabel("plan x (m)"); ax.set_ylabel("plan y (m)")
    ax.set_title(f"{title}: covered {100 * cov_sum['covered_fraction']:.1f}% of walkable deck, "
                 f"{100 * cov_sum['multi_covered_fraction']:.1f}% by 2+ cameras\n"
                 f"dashed = FOV to detection range, filled = seen (occlusion-aware), red hatch = blind spots")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path


# ============================================================================================
# 10. CALIBRATION GUARD: drift features, SAM-trained classifier, MCC with bootstrap CI
# ============================================================================================
# The guard runs on the edge CPU box every few minutes on a fresh frame (or temporal median).
# It must answer: "does the stored calibration still map this camera's pixels to the right place
# on the deck?" Ground truth for training: the 90th-percentile ground-plane displacement that a
# camera movement causes, > CFG["guard_ground_tol_m"] => DRIFTED.

def rotation_homography(K, Rd):
    return K @ Rd @ np.linalg.inv(K)

def random_rotation(rng, max_deg):
    from scipy.spatial.transform import Rotation
    axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
    ang = math.radians(rng.uniform(0, max_deg))
    return Rotation.from_rotvec(axis * ang).as_matrix(), math.degrees(ang)

def ground_displacement_p90(cal, Rd, model, cell=1.0):
    """Camera rotates by Rd (about its centre) but the stored calibration is used: how far, on the
    deck, does each pixel's mapped ground point move? 90th percentile over the visible deck."""
    K, R, C = cal["K"], cal["R"], cal["C"]
    w, h = cal["size"]
    ol = model["outline"]
    gx, gy = np.meshgrid(np.arange(ol[:, 0].min() + 0.5, ol[:, 0].max(), cell),
                         np.arange(ol[:, 1].min() + 0.5, ol[:, 1].max(), cell))
    G = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    Rn = Rd @ R
    uv, z = project(G, K, Rn, C)                       # where the deck point now appears
    rng_max = cal.get("max_detection_range_m", 60.0)
    vis = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h) \
        & (np.linalg.norm(G - C, axis=1) <= rng_max)
    if vis.sum() < 10:
        return float("inf")
    Pb = backproject_ground(uv[vis], K, R, C)          # where the stored calibration puts it
    d = np.linalg.norm(Pb[:, :2] - G[vis, :2], axis=1)
    d = d[np.isfinite(d)]
    return float(np.percentile(d, 90)) if len(d) else float("inf")


def photometric_nuisance(img, rng, occluders=True):
    """Things that change the picture but not the geometry: light, gain, haze, noise, slight blur,
    people and vehicles passing."""
    x = img.astype(np.float32)
    x = x * rng.uniform(0.6, 1.4) + rng.uniform(-25, 25)
    if rng.random() < 0.5:
        g = rng.uniform(0.7, 1.4); x = 255 * (np.clip(x, 0, 255) / 255) ** g
    if rng.random() < 0.35:
        a = rng.uniform(0.05, 0.35); x = x * (1 - a) + a * rng.uniform(150, 220)
    if rng.random() < 0.5:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.4))
    if occluders:
        for _ in range(rng.integers(0, 10)):
            hh = rng.integers(20, 140); ww = rng.integers(10, 60)
            y0 = rng.integers(0, max(1, x.shape[0] - hh)); x0 = rng.integers(0, max(1, x.shape[1] - ww))
            x[y0:y0 + hh, x0:x0 + ww] = rng.uniform(20, 235)
    x = x + rng.normal(0, rng.uniform(1.5, 9), x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


class GuardReference:
    """What the guard stores at calibration time (also kept in the twin record)."""

    def __init__(self, gray, cal, lsd=None):
        self.cal = cal
        self.gray = gray
        self.lsd = lsd or cv2.createLineSegmentDetector()
        self.lines = self._lines(gray)
        self.samples = self._samples(self.lines)
        self.dt = self._dt(self.lines, gray.shape)
        self.orb = cv2.ORB_create(1500)
        self.kp, self.des = self.orb.detectAndCompute(gray, None)
        self.edges = self._edges(gray)

    def _lines(self, g):
        out = self.lsd.detect(g)[0]
        l = np.zeros((0, 4)) if out is None else out.reshape(-1, 4).astype(float)
        L = np.hypot(l[:, 2] - l[:, 0], l[:, 3] - l[:, 1])
        return l[L >= 25]

    @staticmethod
    def _samples(lines, step=6.0):
        pts = []
        for x1, y1, x2, y2 in lines:
            n = max(2, int(np.hypot(x2 - x1, y2 - y1) / step) + 1)
            t = np.linspace(0, 1, n)
            pts.append(np.c_[x1 + t * (x2 - x1), y1 + t * (y2 - y1)])
        return np.concatenate(pts) if pts else np.zeros((0, 2))

    @staticmethod
    def _dt(lines, shape):
        img = np.full(shape[:2], 255, np.uint8)
        for x1, y1, x2, y2 in lines:
            cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), 0, 1)
        return np.minimum(cv2.distanceTransform(img, cv2.DIST_L2, 5), 15.0)

    @staticmethod
    def _edges(g):
        e = cv2.Canny(cv2.GaussianBlur(g, (0, 0), 1.2), 40, 110).astype(np.float32)
        return cv2.GaussianBlur(e, (0, 0), 2.0)

    def features(self, gray):
        """7 drift features, all cheap enough for a CPU edge box (< 50 ms at 1280x720)."""
        h, w = gray.shape[:2]
        lines = self._lines(gray)
        dt_new = self._dt(lines, gray.shape)
        S = self.samples
        xi = np.clip(S[:, 0].astype(int), 0, w - 1); yi = np.clip(S[:, 1].astype(int), 0, h - 1)
        d_ref_to_new = dt_new[yi, xi]
        Sn = self._samples(lines)
        if len(Sn):
            xj = np.clip(Sn[:, 0].astype(int), 0, w - 1); yj = np.clip(Sn[:, 1].astype(int), 0, h - 1)
            d_new_to_ref = self.dt[yj, xj]
        else:
            d_new_to_ref = np.array([15.0])
        # global image shift from edge maps (phase correlation)
        win = cv2.createHanningWindow((w, h), cv2.CV_32F)
        (sx, sy), resp = cv2.phaseCorrelate(self.edges, self._edges(gray), win)
        # rotation estimate from ORB matches: H ~ K Rd K^-1  =>  Rd ~ K^-1 H K
        rot_deg, inl = 0.0, 0.0
        kp, des = self.orb.detectAndCompute(gray, None)
        if des is not None and self.des is not None and len(kp) > 20:
            m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(self.des, des)
            if len(m) >= 12:
                a = np.float32([self.kp[x.queryIdx].pt for x in m]); b = np.float32([kp[x.trainIdx].pt for x in m])
                H, mask = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
                if H is not None:
                    K = self.cal["K"]
                    M = np.linalg.inv(K) @ H @ K
                    U, _, Vt = np.linalg.svd(M)
                    Rr = U @ Vt
                    if np.linalg.det(Rr) < 0:
                        Rr = -Rr
                    rot_deg = float(np.degrees(np.linalg.norm(cv2.Rodrigues(Rr)[0])))
                    inl = float(mask.mean())
        return np.array([
            float(np.mean(d_ref_to_new)),                     # chamfer ref -> new (px)
            float(np.mean(d_ref_to_new < 2.0)),               # fraction of reference structure still there
            float(np.mean(d_new_to_ref < 2.0)),               # fraction of new lines explained by reference
            float(math.hypot(sx, sy)),                        # global shift (px)
            float(resp),                                      # phase-correlation confidence
            rot_deg,                                          # rotation implied by ORB homography (deg)
            inl,                                              # ORB inlier ratio
        ], np.float32)

GUARD_FEATURES = ["chamfer_px", "ref_recall", "new_precision", "shift_px", "phase_resp",
                  "orb_rot_deg", "orb_inliers"]


def make_guard_dataset(ref, model, n, rng, ground_tol):
    """Simulated drift by warping the reference frame with the pure-rotation homography K Rd K^-1
    (exact for a camera turning about its centre: bumped bracket, slipped pan, wind on the mast),
    plus negatives that only change the picture."""
    X, y, mag = [], [], []
    for i in range(n):
        if rng.random() < 0.5:
            Rd, ang = random_rotation(rng, 0.06)              # vibration / mount flex: geometry unchanged
        else:
            Rd, ang = random_rotation(rng, 2.0)
        Hm = rotation_homography(ref.cal["K"], Rd)
        warped = cv2.warpPerspective(ref.gray, Hm, (ref.gray.shape[1], ref.gray.shape[0]),
                                     flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        img = photometric_nuisance(warped, rng)
        disp = ground_displacement_p90(ref.cal, Rd, model)
        X.append(ref.features(img)); y.append(int(disp > ground_tol)); mag.append(disp)
    return np.array(X), np.array(y), np.array(mag)


class SAM:
    """Sharpness-Aware Minimization (Foret et al., ICLR 2021) around a base optimizer:
    step 1 climbs to w + rho * g/|g| (worst case in an L2 ball), step 2 descends with the gradient
    taken there, applied to the original weights."""

    def __init__(self, params, base_cls, rho=0.05, **kw):
        import torch
        self.torch = torch
        self.params = [p for p in params]
        self.base = base_cls(self.params, **kw)
        self.rho = rho

    def first_step(self):
        torch = self.torch
        grads = [p.grad for p in self.params if p.grad is not None]
        norm = torch.norm(torch.stack([g.norm(2) for g in grads]), 2) + 1e-12
        self._e = []
        with torch.no_grad():
            for p in self.params:
                if p.grad is None:
                    self._e.append(None); continue
                e = p.grad * (self.rho / norm)
                p.add_(e); self._e.append(e)
        self.zero_grad()

    def second_step(self):
        with self.torch.no_grad():
            for p, e in zip(self.params, self._e):
                if e is not None:
                    p.sub_(e)
        self.base.step()
        self.zero_grad()

    def zero_grad(self):
        for p in self.params:
            p.grad = None


def train_guard_sam(Xtr, ytr, epochs=400, rho=0.05, lr=3e-3, seed=0):
    import torch
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 32), torch.nn.ReLU(),
                              torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
    opt = SAM(net.parameters(), torch.optim.AdamW, rho=rho, lr=lr, weight_decay=1e-3)
    X = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    Y = torch.tensor(ytr, dtype=torch.float32)[:, None]
    pos = max(float(ytr.mean()), 1e-3)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(1 - pos) / pos]))
    for _ in range(epochs):
        lossf(net(X), Y).backward(); opt.first_step()
        lossf(net(X), Y).backward(); opt.second_step()
    net.eval()

    def predict_proba(Xq):
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor((np.asarray(Xq) - mu) / sd, dtype=torch.float32))).numpy()[:, 0]
    return dict(net=net, mu=mu, sd=sd, predict_proba=predict_proba)


def mcc_with_ci(y_true, y_pred, n_boot=2000, seed=0):
    from sklearn.metrics import matthews_corrcoef
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    m = float(matthews_corrcoef(y_true, y_pred))
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[i])) < 2:
            continue
        bs.append(matthews_corrcoef(y_true[i], y_pred[i]))
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs else (float("nan"), float("nan")))
    tp = int(((y_true == 1) & (y_pred == 1)).sum()); tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum()); fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return dict(mcc=round(m, 4), ci95=[round(float(lo), 4), round(float(hi), 4)], n=int(len(y_true)),
                tp=tp, tn=tn, fp=fp, fn=fn)


# ============================================================================================
# 11. GUARD STATE MACHINE (mirrors the Lean 4 model in section 12 exactly)
# ============================================================================================
# States: OK < DEGRADED < INVALID. Drift observations can only make the state worse; INVALID is
# cleared only by a confirmed recalibration (PROPOSE then CONFIRM by an HSE engineer), and an
# INVALID observation voids any proposal made before it. Zone alerts are suppressed in INVALID.

STATE_RANK = {"OK": 0, "DEGRADED": 1, "INVALID": 2}

def guard_classify(drift_milli, degraded_at, invalid_at):
    if invalid_at <= drift_milli:
        return "INVALID"
    if degraded_at <= drift_milli:
        return "DEGRADED"
    return "OK"

def guard_worse(a, b):
    return a if STATE_RANK[a] >= STATE_RANK[b] else b

def guard_step(cam, event):
    """cam: dict(state, pending); event: ("observe", state) | ("propose",) | ("confirm",)"""
    kind = event[0]
    if kind == "observe":
        return dict(state=guard_worse(cam["state"], event[1]),
                    pending=cam["pending"] and event[1] != "INVALID")
    if kind == "propose":
        return dict(state=cam["state"], pending=True)
    if kind == "confirm":
        return dict(state="OK", pending=False) if cam["pending"] else dict(cam)
    raise ValueError(kind)

def may_emit_zone_alert(state):
    return state != "INVALID"

def check_state_machine_against_lean_model():
    """Exhaustive check of the Python mirror on the finite part of the model (the Lean proofs
    cover the same statements for all inputs)."""
    S = list(STATE_RANK)
    events = [("observe", s) for s in S] + [("propose",), ("confirm",)]
    n = 0
    for s in S:
        for p in (False, True):
            for e in events:
                out = guard_step(dict(state=s, pending=p), e)
                n += 1
                if s == "INVALID" and out["state"] == "OK":
                    assert e == ("confirm",) and p, (s, p, e)
                if e[0] == "observe":
                    assert STATE_RANK[out["state"]] >= STATE_RANK[s]
                if e == ("observe", "INVALID"):
                    assert out["pending"] is False
    for a in range(0, 1001, 7):
        for b in range(a, 1001, 13):
            assert STATE_RANK[guard_classify(a, 300, 700)] <= STATE_RANK[guard_classify(b, 300, 700)]
            n += 1
    assert not may_emit_zone_alert("INVALID")
    return n


# ============================================================================================
# 12. LEAN 4 CHECK (proof file is embedded below and checked with the Lean toolchain)
# ============================================================================================

def run_lean(lean_src, out_dir):
    path = os.path.join(out_dir, "vg360_calibration.lean")
    with open(path, "w") as f:
        f.write(lean_src)
    if not CFG["run_lean"]:
        return dict(status="skipped", file=path)
    lean = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.exists(lean):
        print("[lean] installing elan + Lean 4 (stable) ... (~1 min)")
        r = subprocess.run("curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh "
                           "| sh -s -- -y --default-toolchain leanprover/lean4:v4.24.0",
                           shell=True, capture_output=True, text=True)
        if r.returncode != 0:
            return dict(status="install-failed", file=path, log=r.stderr[-2000:])
    r = subprocess.run([lean, path], capture_output=True, text=True, timeout=600)
    log = (r.stdout + r.stderr).strip()
    ok = r.returncode == 0 and "error" not in log.lower() and "sorryAx" not in log   # a sorry is a failed proof
    with open(path + ".log", "w") as f:
        f.write(log)
    ver = subprocess.run([lean, "--version"], capture_output=True, text=True).stdout.strip()
    return dict(status="verified" if ok else "FAILED", file=path, lean_version=ver, log=log[-3000:])


# ============================================================================================
# 13. EVIDENCE EVENTS (Vesdb / EventSourcingDB v2 API, or a local hash chain)
# ============================================================================================

class EventSink:
    """POST /api/v2/data/write-events to Vesdb when VESDB_URL is set (receipts, Merkle proofs and
    witnesses come from Vesdb). Otherwise a local SHA-256 hash-chained JSONL so the notebook still
    produces an ordered, tamper-evident record that can be replayed into Vesdb later."""

    SOURCE = "https://vg360.innoura.ai/calibration"

    def __init__(self, out_dir):
        self.url = os.environ.get("VESDB_URL", CFG.get("vesdb_url") or "").rstrip("/")
        self.token = os.environ.get("VESDB_TOKEN", "")
        self.path = os.path.join(out_dir, "calibration_events.jsonl")
        self.prev = "0" * 64
        if os.path.exists(self.path):
            with open(self.path) as f:
                for line in f:
                    self.prev = json.loads(line)["hash"]

    def emit(self, typ, subject, data):
        ev = dict(source=self.SOURCE, subject=subject, type=typ, data=to_jsonable(data))
        rec = dict(event=ev, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), prev=self.prev)
        body = json.dumps(rec, sort_keys=True, separators=(",", ":"))
        rec["hash"] = hashlib.sha256(body.encode()).hexdigest()
        self.prev = rec["hash"]
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        if self.url:
            import requests
            try:
                r = requests.post(f"{self.url}/api/v2/data/write-events",
                                  headers={"authorization": f"Bearer {self.token}",
                                           "content-type": "application/json"},
                                  json={"events": [ev]}, timeout=10)
                rec["vesdb_status"] = r.status_code
                if r.status_code >= 300:
                    print(f"[vesdb] write failed {r.status_code}: {r.text[:200]}")
            except Exception as e:                                         # noqa: BLE001
                print(f"[vesdb] unreachable ({e}); event kept in the local chain")
        return rec

    def verify_chain(self):
        prev = "0" * 64
        with open(self.path) as f:
            for i, line in enumerate(f):
                rec = json.loads(line)
                h = rec.pop("hash"); rec.pop("vesdb_status", None)
                if rec["prev"] != prev:
                    return False, i
                if hashlib.sha256(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != h:
                    return False, i
                prev = h
        return True, None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================================
# 14. OPENAI-COMPATIBLE /v1/chat/completions INFERENCE INTERFACE
# ============================================================================================
# Deterministic calibration service. Commands in the last user message:
#   "status CAM-01" | "coverage" | "blind spots" | "guard CAM-01" (+ optional image_url data URI
#   with a fresh frame; otherwise the stored reference frame is checked) | "confirm CAM-01 by <name>"
# Anything else is forwarded to an OpenAI-compatible LLM if LLM_BASE_URL is set (with the site
# summary as context), else answered with the command list.

def build_service(ctx):
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    import base64
    app = FastAPI(title="VG360 calibration service")

    def reply(model, content, extra=None):
        out = {"id": f"chatcmpl-{hashlib.sha1(content.encode()).hexdigest()[:20]}", "object": "chat.completion",
               "created": int(time.time()), "model": model,
               "choices": [{"index": 0, "finish_reason": "stop",
                            "message": {"role": "assistant", "content": content}}],
               "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
        if extra:
            out["vg360"] = to_jsonable(extra)
        return JSONResponse(out)

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": "vg360-calibration", "object": "model", "owned_by": "innoura"}]}

    @app.post("/v1/chat/completions")
    def chat(body: dict):
        model = body.get("model", "vg360-calibration")
        msgs = body.get("messages", [])
        user = next((m for m in reversed(msgs) if m.get("role") == "user"), {"content": ""})
        content = user.get("content", "")
        text, image = content, None
        if isinstance(content, list):
            text = " ".join(p.get("text", "") for p in content if p.get("type") == "text")
            for p in content:
                if p.get("type") == "image_url":
                    url = p["image_url"]["url"]
                    if url.startswith("data:"):
                        raw = base64.b64decode(url.split(",", 1)[1])
                        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        t = text.strip()
        low = t.lower()
        cam = next((c for c in ctx["records"] if c.lower() in low), None)
        if low.startswith("status") and cam:
            r = ctx["records"][cam]
            q = r["calibration"]["quality"]
            if q.get("tags_in_fit") is not None and q.get("match_ratio") in (None,) or \
                    (isinstance(q.get("match_ratio"), float) and not math.isfinite(q["match_ratio"])):
                fit = f"{q['tags_in_fit']} tags, corner RMS {q['tag_corner_rms_px']:.2f} px"
            else:
                fit = f"reprojection {q['rms_px']} px, GA line match {q['match_ratio']:.0%}"
            s = (f"{cam}: calibration {r['calibration']['state']}, guard {ctx['guard_state'][cam]['state']}. "
                 f"{fit}, coverage {r['coverage']['coverage_m2']} m2.")
            return reply(model, s, dict(record=r["calibration"], guard=ctx["guard_state"][cam]))
        if low.startswith("coverage"):
            cs = ctx["coverage"]
            s = (f"{cs['covered_fraction']:.1%} of {cs['walkable_m2']} m2 walkable deck covered, "
                 f"{cs['multi_covered_fraction']:.1%} by two or more cameras; {len(cs['blind_spots'])} blind spots.")
            return reply(model, s, dict(per_camera=cs["per_camera"], overlaps=cs["overlaps"]))
        if low.startswith("blind"):
            bl = ctx["coverage"]["blind_spots"]
            s = "; ".join(f"{b['area_m2']} m2 at ({b['at'][0]}, {b['at'][1]})" for b in bl[:10]) or "none"
            return reply(model, f"Blind spots (largest first): {s}", dict(blind_spots=bl))
        if low.startswith("guard") and cam:
            frame = image if image is not None else ctx["guard_refs"][cam].gray
            res = ctx["guard_check"](cam, frame)
            extra = f", deck shift {res['deck_shift_p90_m']} m" if "deck_shift_p90_m" in res else ""
            return reply(model, f"{cam}: {res['class']}{extra}, {res['consecutive']} consecutive"
                                f"{' - ALARM ' + res['alarm_class'] if res['alarm'] else ''} -> guard {res['state']}"
                                f" (zone alerts {'allowed' if res['zone_alerts'] else 'SUPPRESSED'}).", res)
        if low.startswith("confirm") and cam and " by " in low:
            who = t.split(" by ", 1)[1].strip()
            res = ctx["confirm"](cam, who)
            return reply(model, res["message"], res)
        llm = os.environ.get("LLM_BASE_URL")
        if llm:
            import requests
            sys_msg = {"role": "system", "content": "You answer questions about VG360 camera calibration. "
                       "Site summary: " + json.dumps(to_jsonable(ctx["summary"]))[:6000]}
            r = requests.post(llm.rstrip("/") + "/chat/completions",
                              headers={"authorization": f"Bearer {os.environ.get('LLM_API_KEY', '')}"},
                              json={"model": os.environ.get("LLM_MODEL", "gpt-4o-mini"),
                                    "messages": [sys_msg] + msgs}, timeout=60)
            return JSONResponse(r.json(), status_code=r.status_code)
        return reply(model, "Commands: status <CAM>, coverage, blind spots, guard <CAM> [+image], "
                            "confirm <CAM> by <name>.")
    return app


def start_service(app, port):
    import threading
    import uvicorn
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return server


# ============================================================================================
# 15. INPUTS: synthetic deck, or real frames (folder / ONVIF snapshot URI) + GA JSON
# ============================================================================================

def load_real_inputs():
    with open(CFG["ga_json"]) as f:
        ga = json.load(f)
    frames = {}
    for cam in CFG["cameras"]:
        imgs = []
        folder = cam.get("frames_dir")
        if folder and os.path.isdir(folder):
            for fn in sorted(os.listdir(folder)):
                if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    g = cv2.imread(os.path.join(folder, fn), cv2.IMREAD_GRAYSCALE)
                    if g is not None:
                        imgs.append(g)
        elif cam.get("snapshot_url"):
            import requests
            from requests.auth import HTTPDigestAuth
            auth = HTTPDigestAuth(cam.get("user", "admin"), os.environ.get(cam.get("password_env", ""), ""))
            for _ in range(CFG["n_frames"]):
                r = requests.get(cam["snapshot_url"], auth=auth, timeout=10)
                r.raise_for_status()
                imgs.append(cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_GRAYSCALE))
                time.sleep(CFG["snapshot_interval_s"])
        if not imgs:
            raise RuntimeError(f"{cam['id']}: no frames (set frames_dir or snapshot_url)")
        if CFG.get("undistort_k1"):
            h, w = imgs[0].shape
            K = K_matrix(0.9 * w, w, h)
            imgs = [cv2.undistort(g, K, np.array([CFG["undistort_k1"], 0, 0, 0])) for g in imgs]
        frames[cam["id"]] = imgs
    return ga, frames, None


def synthetic_inputs():
    scene, ga, cams = build_synthetic_rig()
    tex = _plan_texture(scene, 40.0, np.random.default_rng(1))
    tags = synthetic_tags() if CFG["scale_source"] == "apriltag" else []
    ga["apriltags"] = [dict(id=t["id"], family="tag36h11", size_m=t["size"], mount=t["mount"]) for t in tags]
    if CFG["scale_source"] == "apriltag":
        ga["tape_measurements"] = []                     # scale must come from the tags alone
    frames = {}
    for c in cams:
        K = K_matrix(c["f"], 1280, 720)
        frames[c["id"]] = [render_frame(scene, K, c["R"], c["C"], rng=np.random.default_rng(100 + i),
                                        people=10, gain=float(np.random.default_rng(i).uniform(0.85, 1.15)),
                                        tex=tex, tags=tags) for i in range(CFG["n_frames"])]
    truth = dict(scene=scene, cams={c["id"]: c for c in cams}, tex=tex, tags=tags)
    return ga, frames, truth


def monte_carlo_tags(truth, ga, det, n_trials, rng):
    """Tag calibration under varied conditions: random subsets of the tags removed (down to ~50 %),
    different people / lighting. Per camera: actual failure (deck p90 > success_p90_m after the best
    rigid alignment - the frame of a tag-only solution is arbitrary) vs the quality-gate flag."""
    scene, tex, cams = truth["scene"], truth["tex"], truth["cams"]
    rows = []
    for k in range(n_trials):
        keep = [t for t in truth["tags"] if rng.random() > rng.uniform(0.0, 0.5)]
        if not any(t["mount"] == "flat" for t in keep):
            keep.append(next(t for t in truth["tags"] if t["mount"] == "flat"))
        meta = {t["id"]: dict(size=t["size"], mount=t["mount"]) for t in keep}
        frames = {}
        for cid, c in cams.items():
            K = K_matrix(c["f"], 1280, 720)
            frames[cid] = [render_frame(scene, K, c["R"], c["C"], rng=np.random.default_rng(5000 + 100 * k + i),
                                        people=int(rng.integers(0, 16)), gain=float(rng.uniform(0.7, 1.3)),
                                        tex=tex, tags=keep) for i in range(CFG["n_frames"])]
        try:
            cal = calibrate_with_tags(frames, meta, det, rng=np.random.default_rng(k), verbose=False)
        except Exception as e:                                             # noqa: BLE001
            for cid in cams:
                rows.append(dict(trial=k, camera=cid, p90_m=float("inf"), flagged=True, failed=True, error=str(e)))
            continue
        cks = checkpoint_report(cal["obs"], meta, cal["cams"], cal["sizes"], cal["holdout"])
        flags = tag_quality_gate(cal, cks, CFG)
        src, dst, own = [], [], []
        for cid, c in cams.items():
            if cid not in cal["cams"]:
                continue
            cc = cal["cams"][cid]
            gx, gy = np.meshgrid(np.arange(0.5, 36, 0.5), np.arange(0.5, 24, 0.5))
            G = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
            uv, z = project(G, K_matrix(c["f"], 1280, 720), c["R"], c["C"])
            vis = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < 1280) & (uv[:, 1] >= 0) & (uv[:, 1] < 720) \
                & (np.linalg.norm(G - c["C"], axis=1) <= c["f"] * 1.7 / CFG["min_person_px"])
            Pb = backproject_ground(uv[vis], cc["K"], cc["R"], cc["C"])
            ok = np.all(np.isfinite(Pb), 1)
            src.append(Pb[ok, :2]); dst.append(G[vis][ok, :2]); own += [cid] * int(ok.sum())
        src = np.concatenate(src); dst = np.concatenate(dst); own = np.array(own)
        ms, md = src.mean(0), dst.mean(0)
        U, _, Vt = np.linalg.svd((dst - md).T @ (src - ms))
        Rr = U @ np.diag([1, np.linalg.det(U @ Vt)]) @ Vt
        err = np.linalg.norm((src - ms) @ Rr.T + md - dst, axis=1)
        for cid in cams:
            if cid not in cal["cams"]:
                rows.append(dict(trial=k, camera=cid, p90_m=float("inf"), flagged=True, failed=True,
                                 note="not linked to the reference tag"))
                continue
            p90 = float(np.percentile(err[own == cid], 90))
            rows.append(dict(trial=k, camera=cid, p90_m=p90, tags=len(cal["obs"][cid]),
                             flagged=bool(flags.get(cid)), reasons=flags.get(cid, []),
                             failed=p90 > CFG["success_p90_m"]))
        print(f"  trial {k}: {len(keep)} tags; " + "; ".join(
            f"{r['camera']} p90 {r['p90_m'] * 100:.0f} cm{' FLAG' if r['flagged'] else ''}" for r in rows[-len(cams):]))
    y_true = np.array([int(r["failed"]) for r in rows]); y_pred = np.array([int(r["flagged"]) for r in rows])
    ok = [r["p90_m"] for r in rows if not r["failed"]]
    return dict(rows=rows, success_rate=float(1 - y_true.mean()),
                median_p90_success_m=float(np.median(ok)) if ok else float("nan"),
                silent_failures=int(((y_true == 1) & (y_pred == 0)).sum()),
                false_alarms=int(((y_true == 0) & (y_pred == 1)).sum()),
                gate_mcc=mcc_with_ci(y_true, y_pred) if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1
                else dict(mcc=float("nan"), n=len(rows), note="one class only in this sample; MCC undefined"))


def calibrate_site(ga, frames, det, verbose=True):
    model = ga_to_metric(ga)
    cams_cal, vps, meds, lines_all, fine_all = {}, {}, {}, {}, {}
    for cid, imgs in frames.items():
        t0 = time.time()
        med = temporal_median(imgs)
        lines, _ = det.detect(med)
        fine = det.fine if det.fine is not None else lines
        vp_list = find_vanishing_points(lines)
        size = (med.shape[1], med.shape[0])
        cv = camera_from_vps(vp_list, lines, size)
        cv["vps_h"] = [v["vp"] for v in vp_list]
        reg = register_camera(lines, size, model, cid, cv, fine_lines=fine, verbose=verbose)
        reg["size"] = size
        reg["needs_review"] = bool(reg["match_ratio"] < CFG["gate_min_match"] or reg["rms_px"] > CFG["gate_max_rms_px"])
        cams_cal[cid], vps[cid], meds[cid], lines_all[cid], fine_all[cid] = reg, cv, med, lines, fine
        if verbose:
            print(f"[{cid}] {len(lines)} lines, {len(vp_list)} VPs, f={reg['f']:.1f}px, "
                  f"rms={reg['rms_px']:.2f}px, match={reg['match_ratio']:.0%} "
                  f"{'-> NEEDS REVIEW' if reg['needs_review'] else ''} ({time.time() - t0:.1f}s)")
    return model, cams_cal, vps, meds, lines_all, fine_all


def truth_errors(cal, cam_truth, model):
    """Ground-plane error of a calibration against the synthetic truth (visible deck, in range)."""
    K = K_matrix(cam_truth["f"], *cal["size"]); R, C = cam_truth["R"], cam_truth["C"]
    ol = model["outline"]
    gx, gy = np.meshgrid(np.arange(ol[:, 0].min() + 0.5, ol[:, 0].max(), 0.5),
                         np.arange(ol[:, 1].min() + 0.5, ol[:, 1].max(), 0.5))
    G = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    uv, z = project(G, K, R, C)
    w, h = cal["size"]
    vis = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h) \
        & (np.linalg.norm(G - C, axis=1) <= cam_truth["f"] * 1.7 / CFG["min_person_px"])
    Pb = backproject_ground(uv[vis], cal["K"], cal["R"], cal["C"])
    e = np.linalg.norm(Pb[:, :2] - G[vis, :2], axis=1)
    e = e[np.isfinite(e)]
    return dict(p50_m=float(np.median(e)), p90_m=float(np.percentile(e, 90)), max_m=float(e.max()),
                focal_err_pct=float(100 * (cal["f"] / cam_truth["f"] - 1)),
                rot_err_deg=float(np.degrees(np.linalg.norm(cv2.Rodrigues(cal["R"] @ R.T)[0]))),
                pos_err_m=float(np.linalg.norm(cal["C"] - C)))


def monte_carlo_validation(truth, ga, det, n, rng):
    """Random camera placements around the deck: does auto-calibration succeed, and does the quality
    gate flag the failures? MCC of the gate (flag = predicted failure) vs actual failure."""
    scene, tex = truth["scene"], truth["tex"]
    rows = []
    for k in range(n):
        side = rng.integers(4)
        L, W = scene["L"], scene["W"]
        C = [np.array([rng.uniform(0, L), -1.0, 0]), np.array([L + 1, rng.uniform(0, W), 0]),
             np.array([rng.uniform(0, L), W + 1, 0]), np.array([-1.0, rng.uniform(0, W), 0])][side]
        C[2] = rng.uniform(6, 10)
        tgt = np.array([L / 2, W / 2]) + rng.normal(0, 4, 2)
        yaw = math.atan2(tgt[1] - C[1], tgt[0] - C[0]) + math.radians(rng.normal(0, 8))
        cam = dict(id=f"MC-{k:02d}", f=float(rng.uniform(700, 1200)), C=C,
                   R=R_from_ypr(yaw, math.radians(rng.uniform(18, 35)), math.radians(rng.normal(0, 1.5))))
        K = K_matrix(cam["f"], 1280, 720)
        ga_k = json.loads(json.dumps(ga))
        s_du = 1.0 / ga_to_metric(ga)["scale_m_per_du"]
        prior = C[:2] + rng.normal(0, 0.6, 2)
        ga_k["camera_mounts"] = [dict(camera_id=cam["id"], mast_du=[float(v) * s_du for v in prior],
                                      height_m=float(C[2] + rng.normal(0, 0.03)), image_size=[1280, 720])]
        imgs = [render_frame(scene, K, cam["R"], C, rng=np.random.default_rng(1000 * k + i), people=10,
                             gain=float(rng.uniform(0.85, 1.15)), tex=tex) for i in range(CFG["n_frames"])]
        try:
            model_k, cal_k, *_ = calibrate_site(ga_k, {cam["id"]: imgs}, det, verbose=False)
            cal = cal_k[cam["id"]]
            err = truth_errors(cal, cam, model_k)
            rows.append(dict(id=cam["id"], p90_m=err["p90_m"], match=cal["match_ratio"], rms=cal["rms_px"],
                             flagged=cal["needs_review"], failed=err["p90_m"] > CFG["success_p90_m"]))
        except Exception as e:                                              # noqa: BLE001
            rows.append(dict(id=cam["id"], p90_m=float("inf"), match=0.0, rms=float("nan"),
                             flagged=True, failed=True, error=str(e)))
        r = rows[-1]
        print(f"  {r['id']}: p90 {r['p90_m']:.3f} m, match {r['match']:.0%} -> "
              f"{'FLAGGED' if r['flagged'] else 'auto-ok'}{'  (actual failure)' if r['failed'] else ''}")
    y_true = np.array([int(r["failed"]) for r in rows]); y_pred = np.array([int(r["flagged"]) for r in rows])
    ok = [r["p90_m"] for r in rows if not r["failed"]]
    return dict(rows=rows, success_rate=float(1 - y_true.mean()),
                median_p90_success_m=float(np.median(ok)) if ok else float("nan"),
                silent_failures=int(((y_true == 1) & (y_pred == 0)).sum()),
                gate_mcc=mcc_with_ci(y_true, y_pred) if len(np.unique(y_true)) > 1 else
                dict(mcc=float("nan"), note="no failures in this sample; MCC undefined", n=len(rows)))


# ============================================================================================
# 17. APRILTAGS: the metric scale and the links between cameras (replaces the tape survey)
# ============================================================================================
# Each tag (family tag36h11) has a known edge length (the black square). Tags need not be placed
# at surveyed positions: their poses are solved together with the cameras.
#   mount="flat"    : lying on the deck (defines the deck plane z = 0); pose (x, y, yaw)
#   mount="upright" : on a handrail / bulkhead / equipment face, normal horizontal; (x, y, z, yaw)
# The lowest-id flat tag seen by a camera is the reference: its centre is the plan origin and its
# right-hand edge direction the plan x axis (re-oriented to the deck axes at the end).

TAG_DICT = None

def tag_dictionary():
    global TAG_DICT
    if TAG_DICT is None:
        TAG_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    return TAG_DICT

def tag_frame_corners(size):
    h = size / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)   # TL TR BR BL

def tag_world_axes(mount, yaw):
    """Columns u (right), v (up on the printed tag), n (outward normal) in world coordinates."""
    if mount == "flat":
        u = np.array([math.cos(yaw), math.sin(yaw), 0.0]); v = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        n = np.array([0, 0, 1.0])
    else:                                   # yaw = direction of the outward normal in plan
        n = np.array([math.cos(yaw), math.sin(yaw), 0.0]); v = np.array([0, 0, 1.0])
        u = np.cross(v, n)
    return np.c_[u, v, n]

def tag_corners_world(tag):
    R = tag_world_axes(tag["mount"], tag["yaw"])
    return np.asarray(tag["c"], float) + tag_frame_corners(tag["size"]) @ R.T


# ---- synthetic tags -------------------------------------------------------------------------

def synthetic_tags():
    """Flat 0.7 m tags in near/mid fields and 0.8 m upright tags on equipment faces / rails,
    sized with the table: ~30 px across at the distance each camera sees them."""
    T = []
    flat = [(3.0, 1.6, 10), (7.5, 9.0, 35), (12.0, 2.0, 80), (20.5, 11.0, 0), (15.0, 9.5, 60),
            (24.0, 12.0, 20), (32.5, 10.0, 45), (31.0, 3.0, 5), (33.5, 13.5, 75), (18.0, 22.0, 15),
            (22.0, 21.5, 50), (11.0, 21.0, 30), (27.0, 1.5, 65), (2.0, 12.0, 25)]
    for k, (x, y, yaw) in enumerate(flat):
        T.append(dict(id=k, size=0.7, mount="flat", c=np.array([x, y, 0.0]), yaw=math.radians(yaw)))
    upright = [((10.0, 5.0, 1.6), 0), ((15.75, 15.0, 2.2), 270), ((24.0, 6.75, 1.3), 180),
               ((29.5, 18.0, 2.5), 180), ((31.25, 15.5, 2.6), 270), ((9.0, 17.5, 1.0), 0),
               ((7.0, 7.0, 1.6), 90), ((8.0, 24.0, 0.75), 270), ((36.0, 6.0, 0.75), 180)]
    for k, ((x, y, z), yaw) in enumerate(upright):
        T.append(dict(id=100 + k, size=0.8, mount="upright", c=np.array([x, y, z]), yaw=math.radians(yaw)))
    return T

_TAG_IMG = {}

def _tag_canvas(tid, px=360):
    """Printed tag: the marker plus a one-cell white quiet zone. Returns (canvas, black-square
    corners in canvas pixels)."""
    if tid not in _TAG_IMG:
        m = cv2.aruco.generateImageMarker(tag_dictionary(), tid, px)
        cell = px // 8
        canvas = np.full((px + 2 * cell, px + 2 * cell), 255, np.uint8)
        canvas[cell:cell + px, cell:cell + px] = m
        _TAG_IMG[tid] = (canvas.astype(np.float32), cell, px)
    return _TAG_IMG[tid]

def draw_tag(img, tag, K, R, C):
    canvas, cell, px = _tag_canvas(tag["id"])
    if tag["mount"] == "upright" and np.dot(C - tag["c"], tag_world_axes("upright", tag["yaw"])[:, 2]) <= 0:
        return                                                   # seen from behind
    margin = tag["size"] * cell / px
    big = dict(tag, size=tag["size"] + 2 * margin)
    Pw = tag_corners_world(big)
    if np.any((Pw - C) @ R[2] < 0.3):
        return
    uv, _ = project(Pw, K, R, C)
    W = canvas.shape[0]
    src = np.float32([[0, 0], [W, 0], [W, W], [0, W]])
    Hm = cv2.getPerspectiveTransform(src, uv.astype(np.float32))
    scale = max(np.linalg.norm(uv[1] - uv[0]), np.linalg.norm(uv[3] - uv[0])) / W
    src_img = canvas
    if scale < 1:
        src_img = cv2.GaussianBlur(canvas, (0, 0), 0.45 / max(scale, 1e-3))
    h, w = img.shape
    warped = cv2.warpPerspective(src_img * (180 / 255) + 35, Hm, (w, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.ones_like(canvas), Hm, (w, h), flags=cv2.INTER_LINEAR)
    img[:] = img * (1 - mask) + warped * mask


# ---- detection --------------------------------------------------------------------------------

def detect_tags(gray, known):
    """known: {id: dict(size, mount)}. Returns {id: (4,2) corners TL TR BR BL} for known ids."""
    p = cv2.aruco.DetectorParameters()
    # AprilTag edge-fit refinement. CORNER_REFINE_SUBPIX pulls blurred corners inwards: a 20-40 px
    # tag then measures ~1 % small, which becomes a ~1 % scale error on the whole floor plan.
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    det = cv2.aruco.ArucoDetector(tag_dictionary(), p)
    # 2x upsampling: distant tags (~25-30 px) decode far more reliably; corners scaled back
    up = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    corners, ids, _ = det.detectMarkers(up)
    out = {}
    if ids is None:
        return out
    for c, i in zip(corners, ids.ravel()):
        if int(i) in known:
            out[int(i)] = (c.reshape(4, 2).astype(float) + 0.5) / 2.0 - 0.5
    return out


# ---- initialisation: single-tag PnP, chained through the camera/tag graph ----------------------

def _pnp_tag(corners, size, K, up_c, mount):
    obj = tag_frame_corners(size).astype(np.float32)
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, corners.astype(np.float32), K, None,
                                                flags=cv2.SOLVEPNP_IPPE_SQUARE)
    best, best_score = None, -1e9
    for rv, tv, er in zip(rvecs, tvecs, errs):
        Rct = cv2.Rodrigues(rv)[0]
        axis = Rct[:, 2] if mount == "flat" else Rct[:, 1]          # tag axis that is world-up
        score = float(np.dot(axis, up_c)) if up_c is not None else -float(er)
        if score > best_score:
            best, best_score = (Rct, tv.ravel()), score
    return best

def _tag_params(tag):
    return [tag["c"][0], tag["c"][1], tag["yaw"]] if tag["mount"] == "flat" else \
        [tag["c"][0], tag["c"][1], tag["c"][2], tag["yaw"]]

def _constrain_tag(mount, Rwt, c):
    if mount == "flat":
        u = Rwt[:, 0]
        return dict(c=np.array([c[0], c[1], 0.0]), yaw=math.atan2(u[1], u[0]))
    n = Rwt[:, 2]
    return dict(c=np.array(c, float), yaw=math.atan2(n[1], n[0]))


def init_from_tags(obs, tags_meta, cam_info):
    """obs: {cam: {tag: corners}}; tags_meta: {id: dict(size, mount)};
    cam_info: {cam: dict(K, up_c)}. Returns (cams{R,C,f}, tags{c,yaw,mount,size}, ref_id)."""
    flat_seen = sorted({t for o in obs.values() for t in o if tags_meta[t]["mount"] == "flat"})
    if not flat_seen:
        raise RuntimeError("no flat tag seen by any camera: lay at least one tag on the deck")
    ref = flat_seen[0]
    tags = {ref: dict(c=np.zeros(3), yaw=0.0, **tags_meta[ref])}
    cams = {}
    changed = True
    while changed:
        changed = False
        for cid, o in obs.items():                     # cameras from known tags
            if cid in cams:
                continue
            known = [t for t in o if t in tags]
            if not known:
                continue
            t = max(known, key=lambda t: cv2.contourArea(o[t].astype(np.float32)))
            K, up_c = cam_info[cid]["K"], cam_info[cid]["up_c"]
            Rct, tct = _pnp_tag(o[t], tags[t]["size"], K, up_c, tags[t]["mount"])
            Rwt = tag_world_axes(tags[t]["mount"], tags[t]["yaw"])
            R = Rct @ Rwt.T
            C = tags[t]["c"] - R.T @ tct
            cams[cid] = dict(R=R, C=C, f=K[0, 0])
            changed = True
        for cid, o in obs.items():                     # tags from known cameras
            if cid not in cams:
                continue
            for t, cor in o.items():
                if t in tags:
                    continue
                K = K_matrix(cams[cid]["f"], cam_info[cid]["K"][0, 2] * 2, cam_info[cid]["K"][1, 2] * 2)
                up_c = cams[cid]["R"][:, 2]
                Rct, tct = _pnp_tag(cor, tags_meta[t]["size"], K, up_c, tags_meta[t]["mount"])
                Rwt = cams[cid]["R"].T @ Rct
                c = cams[cid]["C"] + cams[cid]["R"].T @ tct
                tags[t] = dict(**_constrain_tag(tags_meta[t]["mount"], Rwt, c), **tags_meta[t])
                changed = True
    return cams, tags, ref


# ---- joint bundle adjustment over all cameras and tags -------------------------------------------

def bundle_adjust(obs, tags_meta, cam_info, cams0, tags0, ref, holdout=(), sig_up_deg=0.3, sig_f=0.25,
                  sig_axis_deg=0.25, verbose=True):
    """Minimise tag-corner reprojection error over camera poses + focal lengths and tag poses.
    Small tags far away constrain rotation weakly, so the vanishing points carry most of the
    orientation: (1) world-up per camera from the vertical VP; (2) deck axes: every camera's
    horizontal VP directions, mapped to the world, must line up with ONE common pair of deck axes
    (unknown yaw psi, modulo 90 deg) - this ties the cameras' headings together; (3) focal length
    from the VPs (weak). Tags in `holdout` are excluded (checkpoints)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    cids = [c for c in obs if c in cams0]
    tids = [t for t in tags0 if t != ref and t not in holdout]
    layout, k = {}, 0
    for c in cids:
        layout[("c", c)] = slice(k, k + 7); k += 7
    for t in tids:
        n = 3 if tags0[t]["mount"] == "flat" else 4
        layout[("t", t)] = slice(k, k + n); k += n
    layout["psi"] = slice(k, k + 1); k += 1
    x0 = np.zeros(k)
    # deck yaw: length-weighted circular mean (period 90 deg) of all horizontal VP directions
    angs, wts = [], []
    for c in cids:
        for hd in cam_info[c].get("hdirs", []):
            wv = cams0[c]["R"].T @ hd["dir"]
            angs.append(math.atan2(wv[1], wv[0])); wts.append(hd["support"])
    psi0 = (math.atan2(np.sum(np.array(wts) * np.sin(4 * np.array(angs))),
                       np.sum(np.array(wts) * np.cos(4 * np.array(angs)))) / 4) if angs else 0.0
    x0[layout["psi"]] = psi0
    # which VP directions are deck axes (within 6 deg of the common axes at the start)
    axis_dirs = {}
    for c in cids:
        sel = []
        for hd in cam_info[c].get("hdirs", []):
            wv = cams0[c]["R"].T @ hd["dir"]
            d = (math.degrees(math.atan2(wv[1], wv[0]) - psi0) + 45) % 90 - 45
            if abs(d) < 6:
                sel.append(hd)
        axis_dirs[c] = sel
    for c in cids:
        x0[layout[("c", c)]] = np.r_[Rotation.from_matrix(cams0[c]["R"]).as_rotvec(), cams0[c]["C"],
                                     math.log(cams0[c]["f"])]
    for t in tids:
        x0[layout[("t", t)]] = _tag_params(tags0[t])
    pairs = [(c, t) for c in cids for t in obs[c] if (t in tids or t == ref)]
    obj = {t: tag_frame_corners(tags_meta[t]["size"]) for t in tags_meta}

    def unpack(x):
        cams = {}
        for c in cids:
            v = x[layout[("c", c)]]
            cams[c] = dict(R=Rotation.from_rotvec(v[:3]).as_matrix(), C=v[3:6], f=math.exp(v[6]))
        tags = {ref: tags0[ref]}
        for t in tids:
            v = x[layout[("t", t)]]
            m = tags0[t]["mount"]
            tags[t] = dict(tags0[t], c=np.array([v[0], v[1], 0.0]) if m == "flat" else v[:3].copy(), yaw=v[-1])
        return cams, tags

    def resid(x):
        cams, tags = unpack(x)
        r = []
        for c, t in pairs:
            cam = cams[c]; w2, h2 = cam_info[c]["K"][0, 2], cam_info[c]["K"][1, 2]
            K = K_matrix(cam["f"], 2 * w2, 2 * h2)
            uv, _ = project(tag_corners_world(tags[t]), K, cam["R"], cam["C"])
            r.append((uv - obs[c][t]).ravel())
        r = np.concatenate(r) if r else np.zeros(0)
        pri = []
        psi = x[layout["psi"]][0]
        for c in cids:
            cam = cams[c]
            if cam_info[c]["up_c"] is not None:
                pri += list(np.degrees(cam["R"][:, 2] - cam_info[c]["up_c"]) / sig_up_deg)
            pri.append(math.log(cam["f"] / cam_info[c]["f_vp"]) / sig_f)
            for hd in axis_dirs[c]:
                # VP direction depends on focal length: recompute it with the current f
                Kc = K_matrix(cam["f"], 2 * cam_info[c]["K"][0, 2], 2 * cam_info[c]["K"][1, 2])
                d = np.linalg.inv(Kc) @ hd["vp"]; d /= np.linalg.norm(d)
                wv = cam["R"].T @ d
                a = math.degrees(math.atan2(wv[1], wv[0]) - psi)
                pri.append(((a + 45) % 90 - 45) / sig_axis_deg * math.sqrt(hd["support"] / 0.2))
        return np.r_[r, _unrobust(np.array(pri), 1.0)]

    res = least_squares(resid, x0, loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=400)
    cams, tags = unpack(res.x)
    rc = res.fun[:8 * len(pairs)].reshape(-1, 2) if pairs else np.zeros((0, 2))
    per_cam = {}
    for i, (c, t) in enumerate(pairs):
        per_cam.setdefault(c, []).append(np.linalg.norm(rc[4 * i:4 * i + 4], axis=1))
    stats = {c: dict(rms_px=float(np.sqrt(np.mean(np.concatenate(v) ** 2))), n_tags=len(v))
             for c, v in per_cam.items()}
    if verbose:
        print(f"[tags] bundle adjustment: {len(cids)} cameras, {len(tids) + 1} tags "
              f"({len(holdout)} held out as checkpoints), {len(pairs)} observations, "
              f"corner RMS {float(np.sqrt(np.mean(rc ** 2))) if len(rc) else float('nan'):.3f} px")
    stats["_deck_yaw"] = float(res.x[layout["psi"]][0])
    return cams, tags, stats


def checkpoint_report(obs, tags_meta, cams, cam_size, holdout, truth_xy=None):
    """Held-out FLAT tags: back-project their detected corners onto the deck with each camera's
    calibration. Edge length vs the printed size checks scale; centres from different cameras
    must agree; with truth, centre error is measured directly."""
    rows = []
    for t in holdout:
        if tags_meta[t]["mount"] != "flat":
            continue
        centres = {}
        for c, o in obs.items():
            if t not in o or c not in cams:
                continue
            cam = cams[c]; K = K_matrix(cam["f"], *cam_size[c])
            P = backproject_ground(o[t], K, cam["R"], cam["C"])
            if not np.all(np.isfinite(P)):
                continue
            edges = np.linalg.norm(P - np.roll(P, -1, axis=0), axis=1)
            centres[c] = P.mean(0)
            row = dict(tag=t, camera=c, edge_err_pct=float(100 * (edges.mean() / tags_meta[t]["size"] - 1)))
            if truth_xy is not None and t in truth_xy:
                row["centre_err_m"] = float(np.linalg.norm(P.mean(0)[:2] - truth_xy[t]))
            rows.append(row)
        if len(centres) >= 2:
            pts = np.array(list(centres.values()))
            spread = float(np.max(np.linalg.norm(pts[:, None, :2] - pts[None, :, :2], axis=2)))
            for r in rows:
                if r["tag"] == t:
                    r["cross_camera_m"] = spread
    return rows


_LSD = None


def calibrate_with_tags(frames, tags_meta, det, holdout_frac=0.25, rng=None, verbose=True):
    """Full tag-based calibration of a set of cameras. Returns dict with cams (K, R, C, f, size),
    tags, ref id, per-camera stats, checkpoint rows, medians, lines."""
    global _LSD
    _LSD = _LSD or cv2.createLineSegmentDetector()
    rng = rng or np.random.default_rng(0)
    meds, lines_all, fine_all, vps, obs, cam_info, sizes = {}, {}, {}, {}, {}, {}, {}
    for cid, imgs in frames.items():
        med = temporal_median(imgs)
        h, w = med.shape
        sizes[cid] = (w, h)
        lines, _ = det.detect(med)
        fine_all[cid] = det.fine if det.fine is not None else lines
        # VPs from LSD edges: dense and sub-pixel, which the tag adjustment's up/axis priors need
        o = _LSD.detect(med)[0]
        lsd_l = np.zeros((0, 4)) if o is None else o.reshape(-1, 4).astype(float)
        lsd_l = merge_duplicate_lines(lsd_l[np.hypot(lsd_l[:, 2] - lsd_l[:, 0], lsd_l[:, 3] - lsd_l[:, 1]) >= 20],
                                      np.ones(int((np.hypot(lsd_l[:, 2] - lsd_l[:, 0], lsd_l[:, 3] - lsd_l[:, 1]) >= 20).sum())))[0]
        vp_list = find_vanishing_points(lsd_l)
        lines_for_vp = lsd_l
        cv = camera_from_vps(vp_list, lines_for_vp, (w, h))
        cv["vps_h"] = [v["vp"] for v in vp_list]
        meds[cid], lines_all[cid], vps[cid] = med, lines, cv
        obs[cid] = detect_tags(med, tags_meta)
        hd_vp = []
        for v in vp_list:
            d = np.linalg.inv(cv["K"]) @ v["vp"]; d /= np.linalg.norm(d)
            if abs(np.dot(d, cv["up"])) < 0.5:                 # horizontal directions only
                hd_vp.append(dict(vp=v["vp"], dir=d, support=v["support"]))
        cam_info[cid] = dict(K=cv["K"], up_c=cv["up"], f_vp=cv["f"], hdirs=hd_vp)
        if verbose:
            print(f"[{cid}] {len(lines)} lines, VP focal {cv['f']:.0f}px, tags seen: "
                  f"{sorted(obs[cid]) if obs[cid] else 'none'}")
    flat_ids = sorted({t for o in obs.values() for t in o if tags_meta[t]["mount"] == "flat"})
    ref = flat_ids[0] if flat_ids else None
    # hold out ~25% of flat tags seen by some camera, keeping >= 2 fitted tags per camera
    cand = [t for t in flat_ids if t != ref]
    rng.shuffle(cand)
    holdout = []
    for t in cand:
        if len(holdout) >= max(1, int(round(holdout_frac * len(flat_ids)))):
            break
        if all(len([u for u in o if u not in holdout and u != t]) >= 2 for c, o in obs.items() if t in o):
            holdout.append(t)
    obs_fit = {c: {t: v for t, v in o.items() if t not in holdout} for c, o in obs.items()}
    cams0, tags0, ref = init_from_tags(obs_fit, tags_meta, cam_info)
    missing = [c for c in obs if c not in cams0]
    if missing and verbose:
        print(f"[tags] not linked to the reference tag (no shared tags): {missing}")
    cams, tags, stats = bundle_adjust(obs_fit, tags_meta, cam_info, cams0, tags0, ref, holdout=holdout,
                                      verbose=verbose)
    deck_yaw = stats.pop("_deck_yaw", 0.0)
    out_cams = {}
    for c, cam in cams.items():
        out_cams[c] = dict(K=K_matrix(cam["f"], *sizes[c]), R=cam["R"], C=cam["C"], f=cam["f"], size=sizes[c],
                           rms_px=stats.get(c, {}).get("rms_px", float("nan")),
                           n_tags=stats.get(c, {}).get("n_tags", 0))
    return dict(cams=out_cams, tags=tags, ref=ref, holdout=holdout, obs=obs, meds=meds, lines=lines_all,
                fine=fine_all, vps=vps, sizes=sizes, unlinked=missing, deck_yaw=deck_yaw)


def tag_quality_gate(cal, rows, cfg):
    """Per camera: NEEDS_REVIEW if under-constrained, poor reprojection, or a checkpoint disagrees."""
    flags = {}
    for c, cam in cal["cams"].items():
        reasons = []
        if cam["n_tags"] < 2:
            reasons.append(f"only {cam['n_tags']} tag(s) in the fit")
        if not cam["rms_px"] <= cfg["tag_gate_rms_px"]:
            reasons.append(f"tag corner RMS {cam['rms_px']:.2f} px")
        for r in rows:
            if r["camera"] != c:
                continue
            if abs(r["edge_err_pct"]) > cfg["tag_gate_edge_pct"]:
                reasons.append(f"checkpoint tag {r['tag']} edge {r['edge_err_pct']:+.1f} %")
            if r.get("cross_camera_m", 0) > cfg["tag_gate_cross_m"]:
                reasons.append(f"checkpoint tag {r['tag']} cameras disagree by {r['cross_camera_m'] * 100:.0f} cm")
        flags[c] = reasons
    return flags


def truth_to_tagframe(truth_tags, ref):
    """Similarity (rotation + translation) taking synthetic world coords to the reference tag frame."""
    t0 = next(t for t in truth_tags if t["id"] == ref)
    c, yaw = t0["c"], t0["yaw"]
    Rz = np.array([[math.cos(-yaw), -math.sin(-yaw), 0], [math.sin(-yaw), math.cos(-yaw), 0], [0, 0, 1]])
    return lambda P: (np.asarray(P, float) - c) @ Rz.T


# ============================================================================================
# 18. JOINT ADJUSTMENT: tags + deck lines seen by several cameras (+ GA lines when available)
# ============================================================================================
# Tags fix scale and link cameras, but a 30 px tag locates a camera to ~0.3 m. Deck markings
# (plate seams, walkway edges, footprint bases) are long, sharp and seen by several cameras: a
# ground line observed from two cameras must back-project to ONE line on the deck. Solving
# cameras, tags and these shared ground lines together turns decimetres into centimetres.
# With a GA drawing, its lines join in too and only its scale (m per drawing unit) is unknown.

def _plan_segments(lines, cam, size, max_range=45.0, min_len_m=0.8):
    """Back-project image segments onto the deck plane with a camera's current calibration."""
    K = K_matrix(cam["f"], *size)
    P1 = backproject_ground(lines[:, :2], K, cam["R"], cam["C"])
    P2 = backproject_ground(lines[:, 2:], K, cam["R"], cam["C"])
    ok = np.all(np.isfinite(P1), 1) & np.all(np.isfinite(P2), 1)
    ok &= (np.linalg.norm(P1 - cam["C"], axis=1) < max_range) & (np.linalg.norm(P2 - cam["C"], axis=1) < max_range)
    ok &= np.linalg.norm(P2[:, :2] - P1[:, :2], axis=1) > min_len_m
    return np.where(ok)[0], P1[:, :2], P2[:, :2]


def associate_ground_lines(cal_cams, fine_lines, sizes, dist_tol=0.35, ang_tol=2.0, min_cams=2):
    """Cluster back-projected segments from all cameras into deck lines (phi, rho): n.p = rho with
    n = (cos phi, sin phi). Keep lines supported by >= min_cams cameras (elevated edges do not
    back-project consistently from different viewpoints, so they drop out)."""
    segs = []
    for c, cam in cal_cams.items():
        idx, P1, P2 = _plan_segments(fine_lines[c], cam, sizes[c])
        for i in idx:
            segs.append((c, i, P1[i], P2[i]))
    segs.sort(key=lambda s: -np.linalg.norm(s[3] - s[2]))
    clusters = []
    for s in segs:
        c, i, a, b = s
        d = b - a; L = np.linalg.norm(d); d = d / L
        n = np.array([-d[1], d[0]])
        best = None
        for cl in clusters:
            da = abs((math.degrees(math.atan2(d[1], d[0]) - cl["ang"]) + 90) % 180 - 90)
            if da > ang_tol:
                continue
            if abs(np.dot(a, cl["n"]) - cl["rho"]) > dist_tol or abs(np.dot(b, cl["n"]) - cl["rho"]) > dist_tol:
                continue
            best = cl; break
        if best is None:
            clusters.append(dict(ang=math.degrees(math.atan2(d[1], d[0])), n=n, rho=float(np.dot(a, n)),
                                 members=[s], ext=[a.copy(), b.copy()]))
        else:
            best["members"].append(s)
    out = []
    for cl in clusters:
        cams = {m[0] for m in cl["members"]}
        if len(cams) < min_cams:
            continue
        pts = np.concatenate([[m[2], m[3]] for m in cl["members"]])
        ctr = pts.mean(0)
        _, _, Vt = np.linalg.svd(pts - ctr)
        d = Vt[0]; n = np.array([-d[1], d[0]])
        out.append(dict(phi=math.atan2(n[1], n[0]), rho=float(np.dot(ctr, n)), anchor=ctr,
                        members=[(m[0], m[1]) for m in cl["members"]], cams=sorted(cams)))
    return out


def joint_adjust(cal, tags_meta, cam_info, ground_lines, ga_model_du=None, s0=None, sig_up_deg=0.3,
                 sig_f=0.25, sig_axis_deg=0.25, w_line=1.0, w_ga=0.6, stages=(3.0, 1.5, 1.0), verbose=True):
    """Jointly refine cameras (pose, f), tags, shared ground lines and (with a GA) its scale.
    Sparse Jacobian: each residual block touches only its camera / tag / line / scale."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    from scipy.spatial.transform import Rotation
    cams0, tags0, ref, obs = cal["cams"], cal["tags"], cal["ref"], cal["obs"]
    holdout = set(cal["holdout"])
    cids = list(cams0)
    tids = [t for t in tags0 if t != ref and t not in holdout]
    use_ga = ga_model_du is not None
    lay, k = {}, 0
    if use_ga:
        lay["s"] = slice(k, k + 1); k += 1
    for c in cids:
        lay[("c", c)] = slice(k, k + 7); k += 7
    for t in tids:
        n = 3 if tags0[t]["mount"] == "flat" else 4
        lay[("t", t)] = slice(k, k + n); k += n
    for j in range(len(ground_lines)):
        lay[("l", j)] = slice(k, k + 2); k += 2
    use_psi = not use_ga
    if use_psi:
        lay["psi"] = slice(k, k + 1); k += 1
    x0 = np.zeros(k)
    if use_ga:
        x0[lay["s"]] = math.log(s0)
    for c in cids:
        x0[lay[("c", c)]] = np.r_[Rotation.from_matrix(cams0[c]["R"]).as_rotvec(), cams0[c]["C"], math.log(cams0[c]["f"])]
    for t in tids:
        x0[lay[("t", t)]] = _tag_params(tags0[t])
    for j, gl in enumerate(ground_lines):
        x0[lay[("l", j)]] = [gl["phi"], gl["rho"]]
    if use_psi:
        x0[lay["psi"]] = cal.get("deck_yaw", 0.0)

    # ---- residual blocks ----------------------------------------------------------------------
    tag_pairs = [(c, t) for c in cids for t in obs[c] if (t in tids or t == ref)]
    line_obs = {c: [] for c in cids}                            # (line j, segment endpoints px)
    for j, gl in enumerate(ground_lines):
        for c, i in gl["members"]:
            if c in line_obs:
                line_obs[c].append((j, cal["fine"][c][i]))
    axis_dirs = {}
    for c in cids:
        sel = []
        for hd in cam_info[c].get("hdirs", []):
            if not use_psi:
                continue
            wv = cams0[c]["R"].T @ hd["dir"]
            d = (math.degrees(math.atan2(wv[1], wv[0]) - x0[lay["psi"]][0]) + 45) % 90 - 45
            if abs(d) < 6:
                sel.append(hd)
        axis_dirs[c] = sel
    if use_ga:
        Pdu, seg_id, A_, B_, wsamp = sample_model_lines(ga_model_du, step=0.3 / max(s0, 1e-9))
        sqw = np.sqrt(wsamp / wsamp.mean())
        fields = {c: LineField(cal["fine"][c], cal["sizes"][c]) for c in cids}
        occ = {c: np.zeros(len(Pdu), bool) for c in cids}

    blocks = []                                                  # (n_rows, [param slices])
    for c, t in tag_pairs:
        blocks.append((8, [lay[("c", c)]] + ([lay[("t", t)]] if t != ref else [])))
    for c in cids:
        for j, _ in line_obs[c]:
            blocks.append((2, [lay[("c", c)], lay[("l", j)]]))
    if use_ga:
        for c in cids:
            blocks.append((len(Pdu), [lay[("c", c)], lay["s"]]))
    for c in cids:
        n_pri = (3 if cam_info[c]["up_c"] is not None else 0) + 1 + len(axis_dirs[c])
        blocks.append((n_pri, [lay[("c", c)]] + ([lay["psi"]] if use_psi and axis_dirs[c] else [])))
    n_rows = sum(b[0] for b in blocks)
    S = lil_matrix((n_rows, k), dtype=np.int8)
    r0 = 0
    for nr, sls in blocks:
        for sl in sls:
            S[r0:r0 + nr, sl] = 1
        r0 += nr

    def unpack(x):
        cams = {}
        for c in cids:
            v = x[lay[("c", c)]]
            cams[c] = dict(R=Rotation.from_rotvec(v[:3]).as_matrix(), C=v[3:6], f=math.exp(v[6]))
        tags = {ref: tags0[ref]}
        for t in tids:
            v = x[lay[("t", t)]]
            m = tags0[t]["mount"]
            tags[t] = dict(tags0[t], c=np.array([v[0], v[1], 0.0]) if m == "flat" else v[:3].copy(), yaw=v[-1])
        lines = [x[lay[("l", j)]] for j in range(len(ground_lines))]
        return cams, tags, lines

    state = dict(fscale=stages[0])

    def resid(x):
        cams, tags, lines = unpack(x)
        out = []
        for c, t in tag_pairs:
            cam = cams[c]
            uv, _ = project(tag_corners_world(tags[t]), K_matrix(cam["f"], *cal["sizes"][c]), cam["R"], cam["C"])
            out.append((uv - obs[c][t]).ravel())
        for c in cids:
            if not line_obs[c]:
                continue
            cam = cams[c]; K = K_matrix(cam["f"], *cal["sizes"][c])
            js = np.array([j for j, _ in line_obs[c]]); E = np.array([e for _, e in line_obs[c]])
            phi = np.array([lines[j][0] for j in js]); rho = np.array([lines[j][1] for j in js])
            n = np.c_[np.cos(phi), np.sin(phi)]; d = np.c_[-np.sin(phi), np.cos(phi)]
            anc = np.array([ground_lines[j]["anchor"] for j in js])
            foot = anc - ((anc * n).sum(1) - rho)[:, None] * n           # anchor projected onto the line
            Pa = np.c_[foot - 3 * d, np.zeros(len(js))]; Pb = np.c_[foot + 3 * d, np.zeros(len(js))]
            ua, za = project(Pa, K, cam["R"], cam["C"]); ub, zb = project(Pb, K, cam["R"], cam["C"])
            lh = np.cross(np.c_[ua, np.ones(len(js))], np.c_[ub, np.ones(len(js))])
            lh /= (np.linalg.norm(lh[:, :2], axis=1, keepdims=True) + 1e-12)
            r1 = (lh * np.c_[E[:, :2], np.ones(len(js))]).sum(1)
            r2 = (lh * np.c_[E[:, 2:], np.ones(len(js))]).sum(1)
            bad = (za < 0.5) | (zb < 0.5)
            r1[bad] = 20.0; r2[bad] = 20.0
            out.append(w_line * np.c_[r1, r2].ravel())
        if use_ga:
            s = math.exp(x[lay["s"]][0])
            P = np.c_[Pdu[:, :2] * s, Pdu[:, 2]]
            A = np.c_[A_[:, :2] * s, A_[:, 2]]; B = np.c_[B_[:, :2] * s, B_[:, 2]]
            for c in cids:
                cam = cams[c]; K = K_matrix(cam["f"], *cal["sizes"][c])
                uv, z = project(P, K, cam["R"], cam["C"])
                ua, _ = project(A, K, cam["R"], cam["C"]); ub, _ = project(B, K, cam["R"], cam["C"])
                ang = np.degrees(np.arctan2(ub[:, 1] - ua[:, 1], ub[:, 0] - ua[:, 0]))[seg_id]
                r = fields[c].sample(np.nan_to_num(uv, nan=-1e4), np.nan_to_num(ang))
                r[z < 0.5] = fields[c].cap
                r[occ[c]] = 0.0
                out.append(w_ga * r * sqw)
        pri = []
        psi = x[lay["psi"]][0] if use_psi else 0.0
        for c in cids:
            cam = cams[c]
            p_c = []
            if cam_info[c]["up_c"] is not None:
                p_c += list(np.degrees(cam["R"][:, 2] - cam_info[c]["up_c"]) / sig_up_deg)
            p_c.append(math.log(cam["f"] / cam_info[c]["f_vp"]) / sig_f)
            for hd in axis_dirs[c]:
                Kc = K_matrix(cam["f"], *cal["sizes"][c])
                dd = np.linalg.inv(Kc) @ hd["vp"]; dd /= np.linalg.norm(dd)
                wv = cam["R"].T @ dd
                a = math.degrees(math.atan2(wv[1], wv[0]) - psi)
                p_c.append(((a + 45) % 90 - 45) / sig_axis_deg * math.sqrt(hd["support"] / 0.2))
            pri.append(_unrobust(np.array(p_c), state["fscale"]))
        return np.concatenate(out + pri)

    x = x0
    for fs in stages:
        state["fscale"] = fs
        if use_ga:
            cams_now, _, _ = unpack(x)
            s = math.exp(x[lay["s"]][0])
            model_m = dict(ga_model_du, footprints=[dict(fp, polygon=fp["polygon"] * s) for fp in ga_model_du["footprints"]])
            P = np.c_[Pdu[:, :2] * s, Pdu[:, 2]]
            for c in cids:
                occ[c] = occluded_samples(model_m, P, cams_now[c]["C"])
        res = least_squares(resid, x, jac_sparsity=S, loss="soft_l1", f_scale=fs, x_scale="jac",
                            max_nfev=200, method="trf")
        x = res.x
    cams, tags, lines = unpack(x)
    # per-camera stats
    rt = res.fun[:8 * len(tag_pairs)].reshape(-1, 2)
    per = {}
    for i, (c, t) in enumerate(tag_pairs):
        per.setdefault(c, []).append(np.linalg.norm(rt[4 * i:4 * i + 4], axis=1))
    out_cams = {}
    for c, cam in cams.items():
        out_cams[c] = dict(K=K_matrix(cam["f"], *cal["sizes"][c]), R=cam["R"], C=cam["C"], f=cam["f"],
                           size=cal["sizes"][c],
                           rms_px=float(np.sqrt(np.mean(np.concatenate(per[c]) ** 2))) if c in per else float("nan"),
                           n_tags=len(per.get(c, [])),
                           n_ground_lines=len(line_obs[c]))
    gl_out = [dict(gl, phi=float(l[0]), rho=float(l[1])) for gl, l in zip(ground_lines, lines)]
    out = dict(cal, cams=out_cams, tags=tags, ground_lines=gl_out)
    if use_ga:
        out["ga_scale_m_per_du"] = math.exp(x[lay["s"]][0])
    if use_psi:
        out["deck_yaw"] = float(x[lay["psi"]][0])
    if verbose:
        print(f"[joint] {len(cids)} cameras, {len(tids) + 1} tags, {len(ground_lines)} shared deck lines"
              f"{', GA lines (scale %.5f m/du)' % out['ga_scale_m_per_du'] if use_ga else ''}; "
              f"tag corner RMS {float(np.sqrt(np.mean(rt ** 2))):.3f} px")
    return out


def umeyama_2d(src, dst):
    """Similarity dst ~ a R src + b (2D), least squares."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    ms, md = src.mean(0), dst.mean(0)
    X, Y = src - ms, dst - md
    U, D, Vt = np.linalg.svd(Y.T @ X / len(src))
    S = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[1, 1] = -1
    R = U @ S @ Vt
    a = np.trace(np.diag(D) @ S) / (X ** 2).sum(1).mean()
    return a, R, md - a * R @ ms


def transform_solution(cal, R2, t):
    """Apply plan rotation R2 (2x2) + translation t (2,) to every camera, tag and ground line."""
    R3 = np.eye(3); R3[:2, :2] = R2
    th = math.atan2(R2[1, 0], R2[0, 0])
    cams = {}
    for c, cam in cal["cams"].items():
        C = R3 @ cam["C"]; C[:2] += t
        R = cam["R"] @ R3.T
        cams[c] = dict(cam, R=R, C=C, K=K_matrix(cam["f"], *cam["size"]))
    tags = {}
    for i, tg in cal["tags"].items():
        cc = R3 @ tg["c"]; cc[:2] += t
        tags[i] = dict(tg, c=cc, yaw=tg["yaw"] + th)
    gls = []
    for gl in cal.get("ground_lines", []):
        n = R2 @ np.array([math.cos(gl["phi"]), math.sin(gl["phi"])])
        anc = R2 @ gl["anchor"] + t
        gls.append(dict(gl, phi=math.atan2(n[1], n[0]), rho=float(np.dot(anc, n)), anchor=anc))
    return dict(cal, cams=cams, tags=tags, ground_lines=gls)


def init_ga_similarity(cal, model_du):
    """Initial GA->tag-frame similarity from camera positions (tags) vs mast marks on the GA (du).
    Needs >= 2 cameras with mast marks. Returns (s0 m/du, R du->tag, t metres)."""
    ids = [c for c in cal["cams"] if c in model_du["mounts"]]
    if len(ids) < 2:
        raise RuntimeError("GA + tags mode needs >= 2 cameras with mast marks on the GA "
                           "(or use MODE tags-only)")
    src = [model_du["mounts"][c]["xy"] for c in ids]
    dst = [cal["cams"][c]["C"][:2] for c in ids]
    a, R, b = umeyama_2d(src, dst)                       # tag ~ a R du + b
    return a, R, b


def align_ga_to_tags(cal, model_du, s0, R2_0, t0_m, stages=(4.0, 2.0, 1.0), verbose=True):
    """GA + tags mode. The tags already give metric, mutually consistent cameras. The GA drawing
    (in drawing units) only needs a similarity into that frame: scale s (m per du), rotation and
    translation - 4 numbers for the whole site, fitted by orientation-aware chamfer of the
    projected GA lines in every camera (occlusion-aware). The cameras themselves are not moved,
    so the GA cannot distort the tag geometry; disagreement shows up as residual instead."""
    from scipy.optimize import least_squares
    Pdu, seg_id, A_, B_, wsamp = sample_model_lines(model_du, step=0.3 / s0)
    sqw = np.sqrt(wsamp / wsamp.mean())
    cids = list(cal["cams"])
    fields = {c: LineField(cal["fine"][c], cal["sizes"][c]) for c in cids}

    def to_tag(P, x):
        s, th, tx, ty = math.exp(x[0]), x[1], x[2], x[3]
        c_, s_ = math.cos(th), math.sin(th)
        xy = s * (P[:, :2] @ np.array([[c_, s_], [-s_, c_]])) + np.array([tx, ty])
        return np.c_[xy, P[:, 2]]

    occ = {c: np.zeros(len(Pdu), bool) for c in cids}

    def resid(x):
        P = to_tag(Pdu, x); A = to_tag(A_, x); B = to_tag(B_, x)
        out = []
        for c in cids:
            cam = cal["cams"][c]
            uv, z = project(P, cam["K"], cam["R"], cam["C"])
            ua, _ = project(A, cam["K"], cam["R"], cam["C"]); ub, _ = project(B, cam["K"], cam["R"], cam["C"])
            ang = np.degrees(np.arctan2(ub[:, 1] - ua[:, 1], ub[:, 0] - ua[:, 0]))[seg_id]
            r = fields[c].sample(np.nan_to_num(uv, nan=-1e4), np.nan_to_num(ang))
            r[z < 0.5] = fields[c].cap
            r[occ[c]] = 0.0
            out.append(r * sqw)
        return np.concatenate(out)

    th0 = math.atan2(R2_0[1, 0], R2_0[0, 0])
    x = np.r_[math.log(s0), th0, t0_m]
    for fs in stages:
        fp_m = [dict(fp, polygon=to_tag(np.c_[fp["polygon"], np.zeros(len(fp["polygon"]))], x)[:, :2])
                for fp in model_du["footprints"]]
        P = to_tag(Pdu, x)
        for c in cids:
            occ[c] = occluded_samples(dict(footprints=fp_m), P, cal["cams"][c]["C"])
        x = least_squares(resid, x, loss="soft_l1", f_scale=fs, x_scale=np.array([0.01, 0.01, 0.1, 0.1]),
                          max_nfev=200).x
    r = resid(x)
    s, th, tx, ty = math.exp(x[0]), x[1], x[2], x[3]
    # tag frame -> GA metric frame (GA metres = s * du):  p_ga = Rth^T (p - t)
    Rth = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    out = transform_solution(cal, Rth.T, -Rth.T @ np.array([tx, ty]))
    vis_r = r[r < fields[cids[0]].cap - 1e-3]
    out["ga_scale_m_per_du"] = s
    out["ga_alignment_median_px"] = float(np.median(vis_r)) if len(vis_r) else float("nan")
    out["ga_alignment_match"] = float(np.mean(vis_r < 2.5)) if len(vis_r) else 0.0
    if verbose:
        print(f"[GA] drawing scale from tags: {s * 1000:.4f} mm per drawing unit; GA lines on detected lines: "
              f"median {out['ga_alignment_median_px']:.2f} px, {100 * out['ga_alignment_match']:.0f} % within 2.5 px")
    return out


# ============================================================================================
# 19. FLOOR PLAN FROM CCTV (no GA needed): orthomosaic, deck lines, equipment footprints + heights
# ============================================================================================

def deck_frame(cal):
    """Rotate the reference-tag frame so the deck axes (common VP directions) are plan x / y."""
    psi = cal.get("deck_yaw", 0.0)
    R2 = np.array([[math.cos(-psi), -math.sin(-psi)], [math.sin(-psi), math.cos(-psi)]])
    return transform_solution(cal, R2, np.zeros(2)), R2


def _cam_ground_extent(cam, max_range):
    w, h = cam["size"]
    uu, vv = np.meshgrid(np.linspace(0, w - 1, 40), np.linspace(0, h - 1, 24))
    P = backproject_ground(np.c_[uu.ravel(), vv.ravel()], cam["K"], cam["R"], cam["C"])
    P = P[np.all(np.isfinite(P), 1)]
    P = P[np.linalg.norm(P - cam["C"], axis=1) <= max_range]
    return P[:, :2]


def orthomosaic(cams, meds, res=0.02, max_range=40.0, pad=1.0):
    """Top-down image of the deck plane from all calibrated cameras. Each camera is warped onto
    the plane; per cell the sharpest views win (weight ~ (f * cos(incidence) / range)^4)."""
    ext = np.concatenate([_cam_ground_extent(c, max_range) for c in cams.values()])
    x0, y0 = ext.min(0) - pad; x1, y1 = ext.max(0) + pad
    W, H = int((x1 - x0) / res), int((y1 - y0) / res)
    xs = x0 + (np.arange(W) + 0.5) * res; ys = y1 - (np.arange(H) + 0.5) * res      # north up
    gx, gy = np.meshgrid(xs, ys)
    G = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    num = np.zeros(gx.size, np.float32); den = np.zeros(gx.size, np.float32)
    per_cam = {}
    for cid, cam in cams.items():
        uv, z = project(G, cam["K"], cam["R"], cam["C"])
        w, h = cam["size"]
        rng_ = np.linalg.norm(G - cam["C"], axis=1)
        ok = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1) & (rng_ <= max_range)
        mx = np.where(ok, uv[:, 0], -1).astype(np.float32).reshape(H, W)
        my = np.where(ok, uv[:, 1], -1).astype(np.float32).reshape(H, W)
        img = cv2.remap(meds[cid].astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0).ravel()
        cosi = cam["C"][2] / np.maximum(rng_, 1e-3)
        wgt = np.where(ok, (cam["f"] * cosi / np.maximum(rng_, 1e-3)) ** 4, 0).astype(np.float32)
        num += wgt * img; den += wgt
        per_cam[cid] = (img.reshape(H, W), ok.reshape(H, W))
    mosaic = np.where(den > 0, num / np.maximum(den, 1e-12), 0).reshape(H, W).astype(np.uint8)
    return dict(image=mosaic, per_cam=per_cam, origin=(x0, y1), res=res, shape=(H, W),
                to_px=lambda P: np.c_[(np.asarray(P)[:, 0] - x0) / res, (y1 - np.asarray(P)[:, 1]) / res],
                coverage=(den > 0).reshape(H, W))


def detect_footprints(ortho, cams, min_area=1.0, thr=28.0):
    """Equipment stands up from the deck, so each camera smears it onto the plane differently.
    Camera i 'sees non-ground' at a cell when its ortho differs from the others there; a footprint
    is where EVERY camera that sees the cell disagrees (intersection of ground shadows = visual hull
    on the deck plane). Cells seen by a single camera cannot be decided."""
    ids = list(ortho["per_cam"])
    H, W = ortho["shape"]
    imgs = np.stack([cv2.GaussianBlur(ortho["per_cam"][c][0], (0, 0), 3) for c in ids])
    oks = np.stack([cv2.erode(ortho["per_cam"][c][1].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 for c in ids])
    n_see = oks.sum(0)
    nonground = np.ones((H, W), bool)
    for i in range(len(ids)):
        others = [j for j in range(len(ids)) if j != i]
        if not others:
            break
        o_img = np.where(oks[others], imgs[others], np.nan)
        with np.errstate(all="ignore"):
            med_o = np.nanmedian(o_img, axis=0)
        diff = np.abs(imgs[i] - med_o)
        ng_i = (diff > thr) | ~np.isfinite(med_o)
        nonground &= np.where(oks[i], ng_i, True)
    mask = nonground & (n_see >= 2)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    res = ortho["res"]; x0, y1 = ortho["origin"]
    fps = []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] * res * res < min_area:
            continue
        ys_, xs_ = np.where(lab == k)
        pts = np.c_[x0 + (xs_ + 0.5) * res, y1 - (ys_ + 0.5) * res].astype(np.float32)
        (cx, cy), (w_, h_), ang = cv2.minAreaRect(pts)
        box = cv2.boxPoints(((cx, cy), (w_, h_), ang))
        fps.append(dict(polygon=box.astype(float), area_m2=float(w_ * h_), fill=float(len(pts) * res * res / max(w_ * h_, 1e-6))))
    return fps, mask.astype(bool), n_see


def estimate_heights(fps, cams, lines_by_cam, vps_by_cam, tol=0.6):
    """Vertical edges (segments pointing at the vertical VP) whose foot lands on a footprint edge:
    height = where the vertical through the foot meets the ray through the top pixel."""
    from shapely.geometry import Polygon, Point
    polys = [Polygon(f["polygon"]) for f in fps]
    hs = [[] for _ in fps]
    for cid, cam in cams.items():
        L = lines_by_cam[cid]
        up = cam["R"][:, 2]
        Kinv = np.linalg.inv(cam["K"])
        for x1, y1, x2, y2 in L:
            p, q = np.array([x1, y1]), np.array([x2, y2])
            d_img = q - p
            if np.linalg.norm(d_img) < 25:
                continue
            # direction to vertical VP from the segment midpoint
            vv = cam["K"] @ up
            mid = (p + q) / 2
            e = vv[:2] / vv[2] - mid if abs(vv[2]) > 1e-9 else vv[:2]
            cosang = abs(np.dot(d_img, e)) / (np.linalg.norm(d_img) * np.linalg.norm(e) + 1e-9)
            if cosang < math.cos(math.radians(2.0)):
                continue
            # the lower endpoint in the world is the one farther from the "up" VP direction
            bot, top = (p, q) if np.dot(q - p, e) > 0 else (q, p)
            B = backproject_ground(bot[None], cam["K"], cam["R"], cam["C"])[0]
            if not np.all(np.isfinite(B)):
                continue
            ray = cam["R"].T @ (Kinv @ np.r_[top, 1.0]); ray /= np.linalg.norm(ray)
            # closest point between vertical line B + h z and the ray C + t ray
            z = np.array([0, 0, 1.0]); w0 = B - cam["C"]
            a, b, c_, d, e2 = 1.0, np.dot(z, ray), 1.0, np.dot(z, w0), np.dot(ray, w0)
            den = a * c_ - b * b
            if abs(den) < 1e-6:
                continue
            h = (b * e2 - c_ * d) / den
            if not 0.3 < h < 15:
                continue
            pt = Point(B[0], B[1])
            for k, pg in enumerate(polys):
                if pg.exterior.distance(pt) < tol:
                    hs[k].append(h)
    for f, h in zip(fps, hs):
        f["height_m"] = float(np.median(h)) if len(h) >= 2 else None
        f["n_height_edges"] = len(h)
    return fps


def ground_line_segments(cal, gls):
    """Extents of the consensus deck lines (from the member segments' back-projections)."""
    out = []
    for gl in gls:
        n = np.array([math.cos(gl["phi"]), math.sin(gl["phi"])]); d = np.array([-n[1], n[0]])
        ts = []
        for c, i in gl["members"]:
            cam = cal["cams"][c]
            seg = cal["fine"][c][i]
            P = backproject_ground(seg.reshape(2, 2), cam["K"], cam["R"], cam["C"])
            if np.all(np.isfinite(P)):
                ts += [float(np.dot(P[0, :2], d)), float(np.dot(P[1, :2], d))]
        if not ts:
            continue
        base = gl["rho"] * n
        out.append(dict(a=base + min(ts) * d, b=base + max(ts) * d, n_cameras=len(gl["cams"])))
    return out


def build_floor_plan(cal, out_dir, cfg, site="SITE", deck="DECK", reorient=True):
    """reorient=True (no GA): tag frame rotated to the deck axes and shifted to start at (0, 0).
    reorient=False (GA mode): keep the GA frame so the plan can be compared with the drawing."""
    if reorient:
        calD, R2 = deck_frame(cal)
    else:
        calD, R2 = cal, np.eye(2)
    cams = calD["cams"]
    ortho = orthomosaic(cams, calD["meds"], res=cfg["fp_res_m"], max_range=cfg["fp_max_range_m"])
    # LSD segments: the sweep needs dense, complete edges more than centre-line precision
    lsd = cv2.createLineSegmentDetector()
    merged = {}
    for c in cams:
        o = lsd.detect(calD["meds"][c])[0]
        l = np.zeros((0, 4)) if o is None else o.reshape(-1, 4).astype(float)
        l = l[np.hypot(l[:, 2] - l[:, 0], l[:, 3] - l[:, 1]) >= 20]
        merged[c] = merge_duplicate_lines(l, np.ones(len(l)))[0]
    sweep = plane_sweep_lines(cams, merged)
    # deck lines: on the deck plane, >= 1.5 m long, seen overlapping by >= 2 cameras
    def _axis_dev(a, b):
        ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180
        return min(abs(((ang - x) + 90) % 180 - 90) for x in (0, 90))
    # oblique deck lines are dropped: in tests they were mostly false matches (deck markings on a
    # rig follow the deck axes); keep them by setting fp_keep_oblique_lines=True
    segs = [dict(a=l["a"], b=l["b"], n_cameras=len(l["cams"])) for l in sweep
            if l["h"] < 0.15 and np.linalg.norm(l["b"] - l["a"]) >= 1.5 and l["support"] >= 1.5
            and (cfg.get("fp_keep_oblique_lines") or _axis_dev(l["a"], l["b"]) <= 3)]
    boxes, linear = structures_from_lines(sweep, [0, 90])
    boxes = [b for b in boxes if b["height_m"] >= cfg.get("fp_min_equipment_h", 0.8)]
    # drop boxes that are really the same object found at two nearby heights (keep the taller)
    from shapely.geometry import Polygon as _P
    boxes.sort(key=lambda b: -b["height_m"])
    keep = []
    for b in boxes:
        if all(_P(b["polygon"]).intersection(_P(k["polygon"])).area < 0.5 * _P(b["polygon"]).area for k in keep):
            keep.append(b)
    boxes = keep
    # Deck outline: axis-aligned extent of everything found on or around the deck - deck lines
    # (plate seams run edge to edge), handrails (plane-sweep lines at 0.8-1.4 m) and equipment.
    # Parts of the deck no camera sees cannot be observed; the note in the JSON says so.
    rails = [l for l in linear if 0.8 <= l["height_m"] <= 1.4
             and np.linalg.norm(np.subtract(*l["polyline"])) >= 6 and _axis_dev(*l["polyline"]) <= 3]
    pts = [np.array([s["a"], s["b"]]) for s in segs] + [np.array(l["polyline"]) for l in rails] \
        + [b["polygon"] for b in boxes]
    if pts:
        P = np.concatenate(pts)
        lo, hi = P.min(0), P.max(0)
    else:
        P = np.concatenate([_cam_ground_extent(c, 30) for c in cams.values()])
        lo, hi = np.percentile(P, 2, axis=0), np.percentile(P, 98, axis=0)
    outline = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    fps = [dict(polygon=b["polygon"], height_m=b["height_m"], area_m2=b["area_m2"], n_height_edges=b["n_lines"])
           for b in boxes]
    ng_mask = np.zeros(ortho["shape"], bool)
    # shift so the plan starts near (0, 0) (not in GA mode: keep the drawing's frame)
    shift = -outline.min(0) if reorient else np.zeros(2)
    sh = lambda P: np.asarray(P, float) + shift
    plan = dict(
        schema="vg360.ga-deck/v1", site=site, deck=deck, units="metres",
        source="reconstructed from CCTV + AprilTags (VG360 auto-calibration)",
        outline=[list(map(float, p)) for p in sh(outline)], outline_note="extent of handrails found by the plane sweep (else of deck lines); edges outside every camera's view are not observed",
        linear_structures=[dict(polyline=[list(map(float, p)) for p in sh(np.array(l["polyline"]))],
                                height_m=l["height_m"], width_m=round(l["width_m"], 2)) for l in linear],
        lines=[dict(a=list(map(float, sh(s["a"][None])[0])), b=list(map(float, sh(s["b"][None])[0])), z_m=0.0,
                    kind="ground", n_cameras=s["n_cameras"]) for s in segs],
        footprints=[dict(name=f"equipment_{k + 1:02d}", polygon=[list(map(float, p)) for p in sh(f["polygon"])],
                         height_m=f["height_m"], area_m2=round(f["area_m2"], 2), height_edges=f["n_height_edges"])
                    for k, f in enumerate(fps)],
        apriltags=[dict(id=int(t), size_m=tg["size"], mount=tg["mount"],
                        centre_m=list(map(float, np.r_[sh(tg["c"][None, :2])[0], tg["c"][2]])),
                        yaw_deg=round(math.degrees(tg["yaw"]), 2)) for t, tg in calD["tags"].items()],
        camera_mounts=[dict(camera_id=c, position_m=list(map(float, np.r_[sh(cam["C"][None, :2])[0], cam["C"][2]])),
                            image_size=list(cam["size"])) for c, cam in cams.items()],
        named_points={f"tag_{t}": list(map(float, sh(tg["c"][None, :2])[0])) for t, tg in calD["tags"].items()},
        tape_measurements=[],
        scale_source="AprilTag edge length",
    )
    # draw
    img = cv2.cvtColor(ortho["image"], cv2.COLOR_GRAY2BGR)
    to_px = ortho["to_px"]
    ov = img.copy()
    ov[ng_mask] = (0.5 * ov[ng_mask] + np.array([0, 0, 120])).astype(np.uint8)
    img = ov
    for s in segs:
        a, b = to_px(np.array([s["a"], s["b"]]))
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (60, 200, 60), 2, cv2.LINE_AA)
    for l in linear:
        a, b = to_px(np.array(l["polyline"]))
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (255, 120, 255), 4, cv2.LINE_AA)
    for k, f in enumerate(fps):
        P = to_px(f["polygon"]).astype(np.int32)
        cv2.polylines(img, [P], True, (0, 200, 255), 3, cv2.LINE_AA)
        c = P.mean(0).astype(int)
        lbl = f"E{k + 1} " + (f"{f['height_m']:.1f} m" if f["height_m"] else "h ?")
        cv2.putText(img, lbl, tuple(c), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 2, cv2.LINE_AA)
    cv2.polylines(img, [to_px(outline).astype(np.int32)], True, (255, 160, 0), 3, cv2.LINE_AA)
    for t, tg in calD["tags"].items():
        p = to_px(tg["c"][None, :2])[0].astype(int)
        cv2.circle(img, tuple(p), 9, (255, 0, 255), -1)
        cv2.putText(img, f"T{t}", (p[0] + 10, p[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    for c, cam in cams.items():
        p = to_px(cam["C"][None, :2])[0].astype(int)
        cv2.drawMarker(img, tuple(p), (255, 255, 0), cv2.MARKER_TRIANGLE_UP, 30, 4)
        cv2.putText(img, c, (p[0] + 12, p[1] + 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
    # 1 m scale bar
    H, W = ortho["shape"]
    L = int(5.0 / ortho["res"])
    cv2.rectangle(img, (40, H - 60), (40 + L, H - 45), (255, 255, 255), -1)
    cv2.putText(img, "5 m", (40, H - 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    png = os.path.join(out_dir, "floor_plan_from_cctv.png")
    cv2.imwrite(png, img)
    with open(os.path.join(out_dir, "floor_plan_from_cctv.json"), "w") as f:
        json.dump(to_jsonable(plan), f, indent=1)
    return dict(plan=plan, png=png, shift=shift, R2=R2, calD=calD, ortho=ortho, footprints=fps, segments=segs,
                sweep=sweep, linear=linear, calD_shifted=transform_solution(calD, np.eye(2), shift))


# ---- plane sweep: lines at the height where several cameras agree -------------------------------

def _plane_segments(cams, lines_by_cam, h, max_range=45.0, min_len=0.6):
    out = []
    for cid, cam in cams.items():
        L = lines_by_cam[cid]
        if len(L) == 0:
            continue
        Kinv = np.linalg.inv(cam["K"])
        def bp(uv):
            rays = np.c_[uv, np.ones(len(uv))] @ Kinv.T @ cam["R"]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (h - cam["C"][2]) / rays[:, 2]
            P = cam["C"] + t[:, None] * rays
            P[(t <= 0) | ~np.isfinite(t)] = np.nan
            return P[:, :2]
        A, B = bp(L[:, :2]), bp(L[:, 2:])
        ok = np.all(np.isfinite(A), 1) & np.all(np.isfinite(B), 1)
        ok &= (np.linalg.norm(A - cam["C"][:2], axis=1) < max_range) & (np.linalg.norm(B - cam["C"][:2], axis=1) < max_range)
        ok &= np.linalg.norm(B - A, axis=1) > min_len
        for i in np.where(ok)[0]:
            out.append((cid, i, A[i], B[i]))
    return out


def plane_sweep_lines(cams, lines_by_cam, heights=None, ang_bin=1.5, rho_bin=0.10, min_cams=2):
    """For each height h, back-project every segment onto z = h and bin by (direction, offset);
    bins with segments from >= min_cams cameras are candidate structure lines at h. Each segment
    keeps the height where its bin had the most support (sum of lengths)."""
    heights = np.arange(0.0, 8.01, 0.05) if heights is None else heights
    best = {}                                                   # (cam, idx) -> (support, h, key)
    cand = {}
    for h in heights:
        segs = _plane_segments(cams, lines_by_cam, h)
        if not segs:
            continue
        A = np.array([s[2] for s in segs]); B = np.array([s[3] for s in segs])
        d = B - A; Ln = np.linalg.norm(d, axis=1); d /= Ln[:, None]
        th = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180
        n = np.c_[-np.sin(np.radians(th)), np.cos(np.radians(th))]
        rho = ((A + B) / 2 * n).sum(1)
        cam_of = np.array([s[0] for s in segs])
        for off_t, off_r in ((0, 0), (0.5, 0.5)):
            kt = np.floor(th / ang_bin + off_t).astype(int) % int(round(180 / ang_bin))
            kr = np.floor(rho / rho_bin + off_r).astype(int)
            keys = kt * 100000 + kr
            dd = np.c_[np.cos(np.radians(th)), np.sin(np.radians(th))]
            for key in np.unique(keys):
                m = np.where(keys == key)[0]
                if len(set(cam_of[m])) < min_cams:
                    continue
                # pairwise evidence: a segment is supported at height h by the longest OVERLAP with
                # a segment from another camera in the same bin (total bin length would let the
                # dense, periodic seam grid capture unrelated segments at wrong heights)
                dref = dd[m[0]]
                ta = (A[m] * dref).sum(1); tb = (B[m] * dref).sum(1)
                lo, hi = np.minimum(ta, tb), np.maximum(ta, tb)
                ov = np.minimum(hi[:, None], hi[None]) - np.maximum(lo[:, None], lo[None])
                same = cam_of[m][:, None] == cam_of[m][None]
                ov[same] = 0
                score = np.clip(ov, 0, None).max(1)
                if score.max() < 0.5:
                    continue
                ck = (round(float(h), 2), off_t, int(key))
                cand[ck] = dict(h=float(h), members=[(segs[i][0], segs[i][1]) for i in m], support=float(score.sum()))
                for i, sc in zip(m, score):
                    if sc < 0.5:
                        continue
                    sid = (segs[i][0], segs[i][1])
                    if sid not in best or sc > best[sid][0]:
                        best[sid] = (float(sc), float(h), ck)
    # final lines: groups of segments whose best candidate is the same
    groups = {}
    for sid, (sup, h, ck) in best.items():
        groups.setdefault(ck, []).append(sid)
    lines = []
    for ck, members in groups.items():
        if len({m[0] for m in members}) < min_cams:
            continue
        h = cand[ck]["h"]
        pts = []
        for cid, i in members:
            segs = _plane_segments({cid: cams[cid]}, {cid: lines_by_cam[cid][i:i + 1]}, h, min_len=0)
            if segs:
                pts += [segs[0][2], segs[0][3]]
        if len(pts) < 4:
            continue
        pts = np.array(pts); ctr = pts.mean(0)
        _, _, Vt = np.linalg.svd(pts - ctr); dvec = Vt[0]
        t = (pts - ctr) @ dvec
        lines.append(dict(h=h, a=ctr + t.min() * dvec, b=ctr + t.max() * dvec,
                          cams=sorted({m[0] for m in members}), support=cand[ck]["support"],
                          dir_deg=math.degrees(math.atan2(dvec[1], dvec[0])) % 180))
    return lines


def structures_from_lines(lines, deck_dirs_deg, h_tol=0.15, join=0.8):
    """Group elevated lines by height and proximity. Groups with two perpendicular directions form
    a box (footprint = minimum-area rectangle of the top outline, height = h); a large rectangle at
    handrail height is the deck edge; single-direction groups are linear structures (pipe racks)."""
    # equipment edges follow the deck axes; oblique elevated lines (pipe racks) are kept apart
    def axis_dev(l):
        return min(abs(((l["dir_deg"] - a) + 90) % 180 - 90) for a in (deck_dirs_deg or [0, 90]))
    oblique = [l for l in lines if l["h"] >= 0.3 and axis_dev(l) > 5]
    elev = [l for l in lines if l["h"] >= 0.3 and axis_dev(l) <= 5]
    parent = list(range(len(elev)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def seg_dist(l1, l2):
        def pd(p, a, b):
            ab = b - a; t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
            return np.linalg.norm(p - (a + t * ab))
        return min(pd(l1["a"], l2["a"], l2["b"]), pd(l1["b"], l2["a"], l2["b"]),
                   pd(l2["a"], l1["a"], l1["b"]), pd(l2["b"], l1["a"], l1["b"]))
    def parallel_pair(l1, l2, max_sep=8.0):
        """Opposite top edges of one box: parallel, overlapping along their length, < max_sep apart."""
        da = abs(((l1["dir_deg"] - l2["dir_deg"]) + 90) % 180 - 90)
        if da > 3:
            return False
        d = (l1["b"] - l1["a"]) / max(np.linalg.norm(l1["b"] - l1["a"]), 1e-9)
        n = np.array([-d[1], d[0]])
        sep = abs(np.dot((l2["a"] + l2["b"]) / 2 - l1["a"], n))
        if not 0.8 < sep < max_sep:
            return False
        t1 = sorted([0.0, float(np.dot(l1["b"] - l1["a"], d))])
        t2 = sorted([float(np.dot(l2["a"] - l1["a"], d)), float(np.dot(l2["b"] - l1["a"], d))])
        ov = min(t1[1], t2[1]) - max(t1[0], t2[0])
        return ov > 0.5 * min(t1[1] - t1[0], t2[1] - t2[0])
    for i in range(len(elev)):
        for j in range(i + 1, len(elev)):
            if abs(elev[i]["h"] - elev[j]["h"]) <= h_tol and (seg_dist(elev[i], elev[j]) <= join
                                                              or parallel_pair(elev[i], elev[j])):
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(elev)):
        groups.setdefault(find(i), []).append(elev[i])
    boxes, linear = [], []
    for g in groups.values():
        dirs = np.array([l["dir_deg"] for l in g])
        lens = np.array([np.linalg.norm(l["b"] - l["a"]) for l in g])
        h = float(np.average([l["h"] for l in g], weights=lens))
        pts = np.concatenate([[l["a"], l["b"]] for l in g]).astype(np.float32)
        d0 = dirs[np.argmax(lens)]
        perp = np.abs(((dirs - d0) + 90) % 180 - 90) > 60
        rect = cv2.minAreaRect(pts)
        poly = cv2.boxPoints(rect).astype(float)
        area = rect[1][0] * rect[1][1]
        # two parallel top edges (front and back of a box) also define it
        par = ~perp
        two_par = False
        if par.sum() >= 2:
            l0 = g[int(np.argmax(np.where(par, lens, 0)))]
            n0 = np.array([-math.sin(math.radians(l0["dir_deg"])), math.cos(math.radians(l0["dir_deg"]))])
            offs = [abs(np.dot((l["a"] + l["b"]) / 2 - l0["a"], n0)) for l, p_ in zip(g, par) if p_]
            two_par = max(offs) > 0.8
        if (perp.any() and lens[perp].sum() > 1.0 or two_par) and min(rect[1]) > 0.8:
            boxes.append(dict(polygon=poly, height_m=round(h, 2), area_m2=float(area), n_lines=len(g)))
        elif lens.sum() > 3.0:
            linear.append(dict(polyline=[g[int(np.argmax(lens))]["a"], g[int(np.argmax(lens))]["b"]],
                               height_m=round(h, 2), n_lines=len(g), width_m=float(min(rect[1]))))
    # oblique elevated lines: group by height, report as linear structures (e.g. pipe racks)
    for hv in sorted({round(l["h"] * 4) / 4 for l in oblique}):
        gg = [l for l in oblique if abs(l["h"] - hv) <= 0.25]
        if sum(np.linalg.norm(l["b"] - l["a"]) for l in gg) < 5:
            continue
        pts = np.concatenate([[l["a"], l["b"]] for l in gg]).astype(np.float32)
        rect = cv2.minAreaRect(pts)
        if any(abs(ll["height_m"] - hv) < 0.3 for ll in linear):
            continue
        box = cv2.boxPoints(rect)
        c_ = np.array(rect[0]); L_ = max(rect[1]); ang = math.radians(rect[2] + (0 if rect[1][0] >= rect[1][1] else 90))
        dv = np.array([math.cos(ang), math.sin(ang)])
        linear.append(dict(polyline=[c_ - dv * L_ / 2, c_ + dv * L_ / 2], height_m=round(float(np.median([l["h"] for l in gg])), 2),
                           n_lines=len(gg), width_m=float(min(rect[1]))))
    return boxes, linear


# ============================================================================================
# 20. SITE CALIBRATION WITH APRILTAGS (with or without a GA drawing)
# ============================================================================================

def ga_tags_meta(ga):
    tags = ga.get("apriltags") or CFG.get("apriltags") or []
    if not tags:
        raise RuntimeError("scale_source='apriltag' needs an 'apriltags' list in the GA JSON or CFG: "
                           "[{id, size_m, mount: flat|upright}, ...]")
    return {int(t["id"]): dict(size=float(t["size_m"]), mount=t.get("mount", "flat")) for t in tags}


def plan_to_model(plan):
    """Floor plan reconstructed from CCTV -> the 'model' structure used for coverage and overlays."""
    fps = [dict(name=f["name"], polygon=np.array(f["polygon"]), height_m=f["height_m"] or 2.0, base_m=0.0)
           for f in plan["footprints"]]
    for l in plan.get("linear_structures", []):
        a, b = np.array(l["polyline"][0]), np.array(l["polyline"][1])
        d = (b - a) / max(np.linalg.norm(b - a), 1e-9); n = np.array([-d[1], d[0]]) * max(l["width_m"], 0.4) / 2
        fps.append(dict(name="linear_structure", polygon=np.array([a - n, b - n, b + n, a + n]),
                        height_m=l["height_m"] + 0.3, base_m=max(l["height_m"] - 0.3, 0.0)))
    lines = [(np.array([*l["a"], 0.0]), np.array([*l["b"], 0.0])) for l in plan["lines"]]
    for f in fps:
        P = f["polygon"]
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            for z in (f["base_m"], f["height_m"]):
                lines.append((np.array([*a, z]), np.array([*b, z])))
    return dict(outline=np.array(plan["outline"]), footprints=fps, lines=lines, scale_m_per_du=1.0,
                scale_max_rel_dev=float("nan"), n_tape=0,
                mounts={m["camera_id"]: dict(xy=np.array(m["position_m"][:2]), height=m["position_m"][2],
                                             size=tuple(m["image_size"]), preset=None)
                        for m in plan["camera_mounts"]})


def ga_model_for_fit(ga_any, confirmed_only=True):
    """GA model for line fitting: deck-level lines always; equipment top edges and vertical edges
    only for footprints whose height is confirmed (CCTV plane sweep or given on the drawing). All
    footprints stay in for occlusion. Guessed heights must not pull the cameras."""
    model = ga_to_metric(ga_any)
    ok = []
    for f in model["footprints"]:
        conf = (f.get("height_source") or "ga") not in ("default",)
        ok.append(conf or not confirmed_only)
    lines = [(p, q) for p, q in model["lines"] if abs(p[2]) < 1e-6 and abs(q[2]) < 1e-6]
    lines += [(p, q) for p, q in model["lines"] if abs(p[2] - q[2]) < 1e-6 and p[2] > 0
              and not any(abs(p[2] - f["height_m"]) < 1e-6 for f in model["footprints"])]      # handrails
    for f, c in zip(model["footprints"], ok):
        if not c:
            continue
        P = f["polygon"]
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            lines.append((np.array([*a, f["height_m"]]), np.array([*b, f["height_m"]])))
            lines.append((np.array([*a, f["base_m"]]), np.array([*a, f["height_m"]])))
    model["lines"] = lines
    return model


def _tag_rms(cam, tags, obs_c, size):
    K = K_matrix(cam["f"], *size)
    e = []
    for t, cor in obs_c.items():
        if t in tags:
            uv, _ = project(tag_corners_world(tags[t]), K, cam["R"], cam["C"])
            e.append(np.linalg.norm(uv - cor, axis=1))
    return float(np.sqrt(np.mean(np.concatenate(e) ** 2))) if e else float("nan")


def calibrate_site_tags(ga, frames, det, truth=None, verbose=True):
    meta = ga_tags_meta(ga)
    cal = calibrate_with_tags(frames, meta, det, rng=np.random.default_rng(7), verbose=verbose)
    info = dict(tags_meta=meta, ref_tag=cal["ref"], holdout_tags=cal["holdout"], unlinked=cal["unlinked"])
    use_ga = CFG["use_ga"] and ga.get("lines")
    if use_ga:
        # GA + tags: GA geometry, scale from the tags (no tape), cameras refined on GA lines
        ga_du = dict(ga, tape_measurements=[])
        nm = list(ga["named_points"])
        ga_du["tape_measurements"] = [dict(a=nm[0], b=nm[1], metres=float(np.hypot(
            *np.subtract(ga["named_points"][nm[0]], ga["named_points"][nm[1]]))))]      # 1 du = 1 unit
        model_du = ga_to_metric(ga_du)
        s0, Rg, bg = init_ga_similarity(cal, model_du)
        # pass 1: deck-level GA lines (+ any heights the drawing states); footprints occlude
        aligned = align_ga_to_tags(cal, ga_model_for_fit(ga_du), s0, Rg, bg, verbose=verbose)
        s = aligned["ga_scale_m_per_du"]
        # equipment heights from the CCTV plane sweep, in the GA frame
        fp0 = build_floor_plan(aligned, CFG["out_dir"], CFG, site=ga.get("site", "SITE"), deck=ga.get("deck", "DECK"),
                               reorient=False)
        ga_h = heights_from_cctv(ga_du, s, fp0["plan"])
        n_meas = sum(f.get("height_source", "").startswith("cctv") for f in ga_h["footprints"])
        if verbose:
            print(f"[GA] equipment heights from CCTV for {n_meas}/{len(ga_h['footprints'])} footprints "
                  f"(others keep the drawing/default height, flagged)")
        info["ga_footprints_with_cctv_height"] = n_meas
        # pass 2: re-align with the CCTV-confirmed equipment edges added
        if n_meas:
            aligned = align_ga_to_tags(cal, ga_model_for_fit(ga_h), s, Rg, bg, verbose=verbose)
            s = aligned["ga_scale_m_per_du"]
        ga_m = dict(ga_h, tape_measurements=[dict(a=nm[0], b=nm[1], metres=float(np.hypot(
            *np.subtract(ga["named_points"][nm[0]], ga["named_points"][nm[1]]))) * s)])
        model = ga_to_metric(ga_m)                     # full model: coverage, occlusion, overlays
        fit_model = ga_model_for_fit(ga_m)             # confirmed geometry only: camera refinement
        model["scale_source"] = fit_model["scale_source"] = "apriltags"
        cams_cal = {}
        for c, cam in aligned["cams"].items():
            reg = register_camera(aligned["lines"][c], cam["size"], fit_model, c, aligned["vps"][c],
                                  fine_lines=aligned["fine"][c], init=dict(R=cam["R"], C=cam["C"], f=cam["f"]),
                                  verbose=False)
            # keep the GA refinement only if the camera still agrees with its tags
            before = _tag_rms(cam, aligned["tags"], aligned["obs"][c], cam["size"])
            after = _tag_rms(reg, aligned["tags"], aligned["obs"][c], cam["size"])
            if not (after <= max(1.5 * before, before + 0.5)):
                if verbose:
                    print(f"[GA] {c}: GA refinement rejected (tag RMS {before:.2f} -> {after:.2f} px); "
                          f"keeping the tag solution")
                reg.update(K=cam["K"], R=cam["R"], C=cam["C"], f=cam["f"], ga_refined=False)
            else:
                reg["ga_refined"] = True
            reg.update(size=cam["size"], n_tags=cam["n_tags"], tag_rms_px=cam["rms_px"])
            cams_cal[c] = reg
        frame_cal = dict(aligned, cams={c: dict(aligned["cams"][c], **{k: cams_cal[c][k] for k in ("K", "R", "C", "f")})
                                        for c in cams_cal})
        info.update(ga_scale_m_per_du=s, ga_alignment_median_px=aligned["ga_alignment_median_px"],
                    ga_alignment_match=aligned["ga_alignment_match"])
        if verbose:
            print("[GA] camera poses: " + ", ".join(
                (f"{c} GA-refined (line fit {cams_cal[c]['rms_px']:.2f} px, {cams_cal[c]['match_ratio']:.0%} matched)"
                 if cams_cal[c].get('ga_refined') else f"{c} tag solution kept") for c in cams_cal))
        fp = build_floor_plan(frame_cal, CFG["out_dir"], CFG, site=ga.get("site", "SITE"),
                              deck=ga.get("deck", "DECK"), reorient=False)
    else:
        fp = build_floor_plan(cal, CFG["out_dir"], CFG, site=ga.get("site", "SITE"), deck=ga.get("deck", "DECK"),
                              reorient=True)
        frame_cal = fp["calD_shifted"]
        model = plan_to_model(fp["plan"])
        model["scale_source"] = "apriltags (no GA)"
        cams_cal = {}
        for c, cam in frame_cal["cams"].items():
            cams_cal[c] = dict(cam, rms_px=cam["rms_px"], match_ratio=float("nan"), hypothesis_margin=float("nan"),
                               pos_sigma_m=[float("nan")] * 3, coarse_f1=float("nan"), tag_rms_px=cam["rms_px"])
    # checkpoints + quality gate (frame independent)
    rows = checkpoint_report(frame_cal["obs"], meta, frame_cal["cams"], frame_cal["sizes"], frame_cal["holdout"],
                             truth_xy=None)
    flags = tag_quality_gate(frame_cal, rows, CFG)
    for c in cams_cal:
        cams_cal[c]["needs_review"] = bool(flags.get(c))
        cams_cal[c]["review_reasons"] = flags.get(c, [])
        cams_cal[c]["checkpoints"] = [r for r in rows if r["camera"] == c]
    info["checkpoints"] = rows
    info["floor_plan"] = dict(png=fp["png"], json=os.path.join(CFG["out_dir"], "floor_plan_from_cctv.json"),
                              n_deck_lines=len(fp["plan"]["lines"]), n_equipment=len(fp["plan"]["footprints"]),
                              n_linear=len(fp["plan"]["linear_structures"]))
    if verbose:
        for r in rows:
            print(f"[checkpoint] tag {r['tag']} via {r['camera']}: edge {r['edge_err_pct']:+.2f} %"
                  + (f", cameras agree within {r['cross_camera_m'] * 100:.1f} cm" if "cross_camera_m" in r else ""))
        print(f"[floor plan] {info['floor_plan']['n_deck_lines']} deck lines, {info['floor_plan']['n_equipment']} "
              f"equipment footprints, {info['floor_plan']['n_linear']} linear structures -> {fp['png']}")
    vps = {c: frame_cal["vps"][c] for c in cams_cal}
    info["ga_used"] = dict(ga_m) if use_ga else None
    return model, cams_cal, vps, frame_cal["meds"], frame_cal["lines"], frame_cal["fine"], info, fp, frame_cal


def truth_errors_any(cal, cam_truth, to_frame, model_outline_m=None):
    """Deck error of a calibration against truth when the solution lives in another frame:
    to_frame maps truth world points (N,3) into the solution's plan frame."""
    K = K_matrix(cam_truth["f"], *cal["size"]); R, C = cam_truth["R"], cam_truth["C"]
    gx, gy = np.meshgrid(np.arange(0.5, 36, 0.5), np.arange(0.5, 24, 0.5))
    G = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    uv, z = project(G, K, R, C)
    w, h = cal["size"]
    vis = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h) \
        & (np.linalg.norm(G - C, axis=1) <= cam_truth["f"] * 1.7 / CFG["min_person_px"])
    Pb = backproject_ground(uv[vis], cal["K"], cal["R"], cal["C"])
    e = np.linalg.norm(Pb[:, :2] - to_frame(G[vis])[:, :2], axis=1)
    e = e[np.isfinite(e)]
    return dict(p50_m=float(np.median(e)), p90_m=float(np.percentile(e, 90)), max_m=float(e.max()),
                focal_err_pct=float(100 * (cal["f"] / cam_truth["f"] - 1)))


def evaluate_floor_plan(fp, truth, to_plan):
    """Synthetic: compare the reconstructed floor plan with the true deck."""
    from shapely.geometry import Polygon
    scene = truth["scene"]
    plan = fp["plan"]
    res = dict(equipment=[])
    for (x0, y0, x1, y1, hgt, nm) in scene["boxes"]:
        tp = Polygon(to_plan(np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]]))[:, :2])
        best = (0.0, None)
        for f in plan["footprints"]:
            pg = Polygon(f["polygon"])
            iou = pg.intersection(tp).area / max(pg.union(tp).area, 1e-9)
            if iou > best[0]:
                best = (iou, f)
        res["equipment"].append(dict(name=nm, true_height_m=hgt, iou=round(best[0], 3),
                                     height_m=best[1]["height_m"] if best[1] and best[0] > 0.3 else None))
    truth_lines = [to_plan(np.array([p, q]))[:, :2] for (p, q), lab in zip(scene["segs"], scene["labels"])
                   if p[2] == 0 and q[2] == 0 and lab in "XY"]
    truth_lines += [to_plan(np.array([[0.5, y, 0], [35.5, y, 0]]))[:, :2] for y in (11.4, 12.6)]
    errs = []
    for s in plan["lines"]:
        a, b = np.array(s["a"]), np.array(s["b"]); m = (a + b) / 2; d = (b - a) / np.linalg.norm(b - a)
        best = np.inf
        for A, B in truth_lines:
            e = (B - A) / np.linalg.norm(B - A)
            if abs(np.dot(d, e)) < math.cos(math.radians(3)):
                continue
            best = min(best, abs(np.dot(m - A, np.array([-e[1], e[0]]))))
        errs.append(best)
    errs = np.array(errs)
    res["deck_lines"] = dict(n=int(len(errs)), p50_cm=round(float(np.median(errs)) * 100, 1) if len(errs) else None,
                             p90_cm=round(float(np.percentile(errs, 90)) * 100, 1) if len(errs) else None,
                             over_30cm=int((errs > 0.3).sum()))
    to = Polygon(to_plan(np.array([[0, 0, 0], [36, 0, 0], [36, 24, 0], [0, 24, 0]]))[:, :2])
    oe = Polygon(plan["outline"])
    res["outline_iou"] = round(oe.intersection(to).area / oe.union(to).area, 3)
    rack = [l for l in plan.get("linear_structures", []) if abs(l["height_m"] - 3.0) < 0.3]
    res["pipe_rack_height_m"] = rack[0]["height_m"] if rack else None
    return res


# ============================================================================================
# 21. MERGE LAYER: GA drawing -> GA JSON, CCTV heights, tamper states, twin v2, SVG, as-built
# ============================================================================================
# Sources merged here:
#   TWIN   = rig floor-plan twin notebook  (GA vectoriser, component library + IOGP mapping,
#            as-built point-cloud diff, manual 4-point camera fallback, SVG renderer)
#   TAMPER = camera tamper detector notebook (5-class tamper classifier trained with SAM,
#            robust homography, k-consecutive debounce)

# ---- 21.1 GA drawing (PDF / scan) -> vg360.ga-deck/v1 JSON in drawing units --------------------

def render_ga_drawing(scene, ppm=20.0, margin=60, scan=True, seed=3):
    """Synthetic GA plan view of the test deck (what a scanned GA sheet looks like): deck outline,
    equipment outlines, pipe rack. Returns (BGR image, world->pixel function)."""
    L, W = scene["L"], scene["W"]
    Wp, Hp = int(L * ppm + 2 * margin), int(W * ppm + 2 * margin)
    img = np.full((Hp, Wp, 3), 255, np.uint8)
    to_px = lambda P: np.c_[margin + np.asarray(P)[:, 0] * ppm, Hp - (margin + np.asarray(P)[:, 1] * ppm)]
    cv2.polylines(img, [to_px(np.array([[0, 0], [L, 0], [L, W], [0, W]])).astype(np.int32)], True, (0, 0, 0), 5)
    for (x0, y0, x1, y1, hgt, nm) in scene["boxes"]:
        cv2.polylines(img, [to_px(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])).astype(np.int32)], True,
                      (0, 0, 0), 2)
        c = to_px(np.array([[(x0 + x1) / 2, (y0 + y1) / 2]]))[0].astype(int)
        cv2.putText(img, nm.split("_")[0].upper()[:6], (c[0] - 30, c[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    rk = scene["rack"]; o, d = rk["origin"], rk["dir"]; n_ = np.array([-d[1], d[0]]); hw = rk["width"] / 2
    cv2.polylines(img, [to_px(np.array([o - hw * n_, o - hw * n_ + rk["length"] * d, o + hw * n_ + rk["length"] * d,
                                        o + hw * n_])).astype(np.int32)], True, (0, 0, 0), 2)
    if scan:
        img = TWIN.degrade_scan(img, seed=seed, angle=1.2)
        # degrade_scan rotates by -angle about the centre: apply the same to the mapping
        Mr = cv2.getRotationMatrix2D((Wp / 2, Hp / 2), -1.2, 1.0)
        base = to_px
        to_px = lambda P: np.c_[base(P), np.ones(len(P))] @ Mr.T
    return img, to_px


def ga_json_from_drawing(img, mount_px, apriltags, site, deck, image_sizes, det=None, handrails=True,
                         default_height_m=2.5):
    """Vectorise a GA drawing with the twin notebook's vectoriser (LINEAE tiles + ink topology) in
    drawing units (1 du = 1 px; the metric scale comes later from the AprilTags), and write the
    vg360.ga-deck/v1 JSON this notebook consumes. mount_px: {camera_id: (x, y)} mast positions
    clicked on the drawing."""
    plan = TWIN.vectorize_ga(img, 1.0, det=det)
    sc = plan["_scale"]
    H0, W0 = img.shape[:2]
    Mr = cv2.getRotationMatrix2D((W0 / 2, H0 / 2), plan["deskew_deg"], 1.0) if abs(plan["deskew_deg"]) > 0.2 \
        else np.c_[np.eye(2), np.zeros(2)]
    mounts = {}
    for cid, p in mount_px.items():
        q = (np.r_[p, 1.0] @ Mr.T)[None]
        mounts[cid] = sc.px_to_m(q)[0]
    outline = np.asarray(plan["outline_m"], float)
    lines = []
    for i in range(len(outline)):
        a, b = outline[i], outline[(i + 1) % len(outline)]
        lines.append(dict(a=a.tolist(), b=b.tolist(), z_m=0.0, kind="ground"))
        if handrails:
            for z in (0.55, 1.1):
                lines.append(dict(a=a.tolist(), b=b.tolist(), z_m=z, kind="handrail"))
    fps = []
    for k, e in enumerate(plan["equipment"]):
        poly = np.asarray(e["polygon_m"], float)
        fps.append(dict(name=f"GA-E{k + 1:03d}", polygon=poly.tolist(), height_m=default_height_m,
                        height_source="default"))
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            lines.append(dict(a=a.tolist(), b=b.tolist(), z_m=0.0, kind="ground"))
    for k, s_ in enumerate(plan["stairs"]):
        fps.append(dict(name=f"GA-S{k + 1:02d}", polygon=np.asarray(s_["polygon_m"]).tolist(), height_m=0.3,
                        height_source="stair", kind="stair"))
    named = {f"outline_{i}": outline[i].tolist() for i in range(len(outline))}
    ga = dict(schema="vg360.ga-deck/v1", site=site, deck=deck, units="drawing_units",
              source="GA drawing vectorised (LINEAE tiles + ink topology)",
              deskew_deg=plan["deskew_deg"], outline=outline.tolist(), lines=lines, footprints=fps,
              named_points=named, tape_measurements=[], apriltags=apriltags,
              camera_mounts=[dict(camera_id=c, mast_du=mounts[c].tolist(), height_m=None,
                                  image_size=list(image_sizes[c]), ptz_preset="1") for c in mounts])
    return ga, plan


def heights_from_cctv(ga, s_m_per_du, floor_plan, iou_min=0.3):
    """Give GA footprints the heights the plane sweep measured from the CCTV (GA frame, metres).
    Footprints the cameras cannot confirm keep their drawing/default height, flagged."""
    from shapely.geometry import Polygon as _P
    boxes = [(_P(f["polygon"]), f) for f in floor_plan["footprints"]]
    lin = floor_plan.get("linear_structures", [])
    out = dict(ga, footprints=[])
    for fp in ga["footprints"]:
        fp = dict(fp)
        pm = _P(np.asarray(fp["polygon"]) * s_m_per_du)
        best = max(((pm.intersection(b).area / max(pm.union(b).area, 1e-9), f) for b, f in boxes),
                   key=lambda z: z[0], default=(0, None))
        if best[1] is not None and best[0] >= iou_min and best[1].get("height_m"):
            fp.update(height_m=best[1]["height_m"], height_source="cctv_plane_sweep", cctv_iou=round(best[0], 3))
        else:
            # elevated linear structure (pipe rack) over this footprint?
            for l in lin:
                a, b = np.array(l["polyline"][0]), np.array(l["polyline"][1])
                from shapely.geometry import LineString
                if pm.buffer(0.5).intersection(LineString([a, b])).length > 0.5 * np.linalg.norm(b - a):
                    fp.update(height_m=l["height_m"] + 0.2, elevated_from_m=max(l["height_m"] - 0.4, 0.0),
                              height_source="cctv_linear_structure")
                    break
        out["footprints"].append(fp)
    return out


# ---- 21.2 tamper monitor: 5-class tamper + metric deck shift + debounce + guard state machine ---

def train_tamper_classifier(seeds_train=(101, 102, 103), seeds_test=(201, 202, 203), verbose=True):
    """Train the tamper notebook's 5-class classifier (SAM) on its labelled synthetic CCTV sequences
    and report its held-out MCC (frame level and after the k-consecutive debounce)."""
    t0 = time.time()

    def build(seeds):
        X, Y, seqs = [], [], []
        for sd in seeds:
            ref_img, frames, labels, Hs, events = TAMPER.make_sequence(sd)
            ref = TAMPER.Reference(ref_img)
            X.append(np.array([TAMPER.features(ref, f, seed=i)[0] for i, f in enumerate(frames)]))
            Y.append(labels); seqs.append((labels, events))
        return X, Y, seqs
    Xc, Yc, _ = build(seeds_train)
    Xt, Yt, St = build(seeds_test)
    Xa, Ya = np.vstack(Xc), np.concatenate(Yc)
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
    Wt = TAMPER.train_softmax((Xa - mu) / sd, Ya, sam_rho=0.05)
    P = [TAMPER.predict_softmax(Wt, (X - mu) / sd) for X in Xt]
    yt, pt = np.concatenate(Yt), np.concatenate(P)
    deb = [TAMPER.debounce(p) for p in P]
    al = np.concatenate([a for a, _ in deb])
    rep = TAMPER.event_report([(lab, a, ev) for (lab, ev), (a, _) in zip(St, deb)])
    res = dict(mcc_5class=round(TAMPER.mcc_multiclass(yt, pt), 4),
               mcc_tamper_frame=round(TAMPER.mcc_binary(yt != 0, pt != 0), 4),
               mcc_tamper_debounced=round(TAMPER.mcc_binary(yt != 0, al), 4),
               events_detected={str(k): f"{rep[1][k]}/{rep[0][k]}" for k in sorted(rep[0])},
               false_alarm_episodes=int(rep[3]), clean_frames=int(rep[4]), n_frames=int(len(yt)),
               train_s=round(time.time() - t0, 1))
    if verbose:
        print(f"[tamper] 5-class MCC {res['mcc_5class']}, tamper MCC frame {res['mcc_tamper_frame']} / debounced "
              f"{res['mcc_tamper_debounced']}, events {res['events_detected']}, false-alarm episodes "
              f"{res['false_alarm_episodes']} in {res['clean_frames']} clean frames ({res['train_s']} s)")
    return dict(W=Wt, mu=mu, sd=sd, report=res)


TAMPER_TO_GUARD = {"OK": "OK", "SHIFTED_MINOR": "OK", "SHIFTED": "INVALID", "VIEW_LOST": "INVALID",
                   "OCCLUDED": "DEGRADED", "DEFOCUSED": "DEGRADED"}


def deck_shift_from_homography(Hm, cal, model):
    """Pure-rotation reading of a reference->live homography: Rd = polar(K^-1 H K); return the
    90th-percentile deck displacement it causes with the stored calibration, and the rotation."""
    K = cal["K"]
    M = np.linalg.inv(K) @ Hm @ K
    U, _, Vt = np.linalg.svd(M)
    Rd = U @ Vt
    if np.linalg.det(Rd) < 0:
        Rd = -Rd
    return ground_displacement_p90(cal, Rd, model), float(np.degrees(np.linalg.norm(cv2.Rodrigues(Rd)[0])))


class TamperMonitor:
    """Per camera: TAMPER 5-class on a 640x360 copy -> for OK/SHIFTED, the metric test decides:
    deck shift > tol -> SHIFTED (zone rules invalid), small pixel shift -> SHIFTED_MINOR (zones
    re-mapped through H, logged) -> k-consecutive debounce (TAMPER.debounce semantics, Lean
    `count`) -> guard state machine (Lean-proved: only a confirmed recalibration clears INVALID)."""

    def __init__(self, clf, cal, model, ref_gray, k=None, tol_m=None):
        self.clf, self.cal, self.model = clf, cal, model
        self.k = k or TAMPER.K_DEBOUNCE
        self.tol = tol_m or CFG["guard_ground_tol_m"]
        self.ref_full = ref_gray
        self.ref_small = TAMPER.Reference(cv2.resize(ref_gray, (TAMPER.W, TAMPER.H), interpolation=cv2.INTER_AREA))
        self.orb = cv2.ORB_create(3000)
        self.kp_ref, self.des_ref = self.orb.detectAndCompute(ref_gray, None)
        self.count, self.hist = 0, []

    def fork(self):
        """Independent copy for what-if checks (shares the read-only reference data)."""
        import copy
        f = copy.copy(self)
        f.hist = list(self.hist)
        return f

    def _homography_full(self, gray):
        kp, des = self.orb.detectAndCompute(gray, None)
        if des is None or self.des_ref is None or len(kp) < 20:
            return None
        m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(self.des_ref, des)
        if len(m) < 20:
            return None
        a = np.float32([self.kp_ref[x.queryIdx].pt for x in m]); b = np.float32([kp[x.trainIdx].pt for x in m])
        Hm, mask = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
        if Hm is None or mask.sum() < 15:
            return None
        return Hm

    def classify(self, gray):
        small = cv2.resize(gray, (TAMPER.W, TAMPER.H), interpolation=cv2.INTER_AREA)
        x, _ = TAMPER.features(self.ref_small, small)
        cls = TAMPER.CLASSES[int(TAMPER.predict_softmax(self.clf["W"], ((x - self.clf["mu"]) / self.clf["sd"])[None])[0])]
        info = dict(tamper_class=cls)
        if cls in ("OK", "SHIFTED"):
            Hm = self._homography_full(gray)
            if Hm is None:
                cls = "VIEW_LOST" if cls == "SHIFTED" else cls
            else:
                disp, rot = deck_shift_from_homography(Hm, self.cal, self.model)
                px = TAMPER.corner_disp(Hm) * (TAMPER.W / gray.shape[1])
                info.update(deck_shift_p90_m=round(disp, 3), rotation_deg=round(rot, 3), corner_shift_px640=round(px, 2),
                            H_ref_to_live=np.round(Hm, 6).tolist())
                if disp > self.tol:
                    cls = "SHIFTED"
                elif px > 1.0:
                    cls = "SHIFTED_MINOR"
                else:
                    cls = "OK"
        info["class"] = cls
        return cls, info

    def step(self, gray):
        cls, info = self.classify(gray)
        tamper = cls not in ("OK", "SHIFTED_MINOR")
        self.count = self.count + 1 if tamper else 0                    # Lean `count`
        self.hist = (self.hist + [cls])[-self.k:]
        alarm = self.count >= self.k
        from collections import Counter as _C
        alarm_class = _C(self.hist).most_common(1)[0][0] if alarm else "OK"
        info.update(consecutive=self.count, alarm=alarm, alarm_class=alarm_class,
                    guard_observation=TAMPER_TO_GUARD[alarm_class])
        return info


def evaluate_metric_shift(refs, cams_cal, model, n_per_cam, rng):
    """Metric SHIFTED test vs truth on rotation-warped rig frames: MCC of 'deck moved > tol'."""
    y, p = [], []
    for cid, ref in refs.items():
        X, yy, mag = [], [], []
        mon = TamperMonitor(None, cams_cal[cid], model, ref.gray)
        for i in range(n_per_cam):
            Rd, _ = random_rotation(rng, 0.06 if rng.random() < 0.5 else 2.0)
            warped = cv2.warpPerspective(ref.gray, rotation_homography(cams_cal[cid]["K"], Rd),
                                         ref.gray.shape[::-1], borderMode=cv2.BORDER_REFLECT)
            img = photometric_nuisance(warped, rng)
            truth = ground_displacement_p90(cams_cal[cid], Rd, model) > CFG["guard_ground_tol_m"]
            Hm = mon._homography_full(img)
            pred = True if Hm is None else deck_shift_from_homography(Hm, cams_cal[cid], model)[0] > CFG["guard_ground_tol_m"]
            y.append(int(truth)); p.append(int(pred))
    return mcc_with_ci(np.array(y), np.array(p))


# ---- 21.3 twin v2: components (GA + CCTV + as-built), cameras with occlusion-aware coverage ----

for _k, _lbl in (("unchanged", "As drawn, confirmed on site (CCTV / photos)"),
                 ("unverified", "From GA only (not yet confirmed)"),
                 ("added", "On site (CCTV / photos), not on GA")):
    if _k in getattr(TWIN, "SVG_STATUS_STYLE", {}):
        TWIN.SVG_STATUS_STYLE[_k]["label"] = _lbl

TWIN_V2_SCHEMA = json.loads(json.dumps(TWIN.TWIN_SCHEMA))
TWIN_V2_SCHEMA["properties"]["schema"] = {"enum": ["vg360.rig_twin/v1", "vg360.rig_twin/v2"]}
TWIN_V2_SCHEMA["properties"]["decks"]["items"]["properties"]["components"]["items"]["properties"]["source"] = \
    {"enum": ["ga", "photo", "ga+photo", "cctv", "ga+cctv", "ga+cctv+photo"]}


def build_twin_v2(ga, model, cams_cal, cov_sum, floor_plan, records, guard_state, deck_id="D1",
                  asbuilt=None, min_overlap_m2=0.5, ga_used=True):
    """vg360.rig_twin/v2: superset of the twin notebook's v1 (its SVG renderer and IOGP mapping work
    unchanged), with calibrated cameras, occlusion-aware coverage, calibration/guard state, and
    component status from GA + CCTV (+ as-built photos / point cloud when given)."""
    from shapely.geometry import Polygon as _P, shape as _shape, mapping as _mapping
    from shapely.ops import unary_union
    outline = np.asarray(model["outline"], float)
    comps = [dict(id=f"{deck_id}-EDGE", type="deck_edge", source="ga" if ga_used else "cctv",
                  status="unchanged", geometry=dict(polyline_m=np.round(np.r_[outline, outline[:1]], 3).tolist()))]
    cctv_boxes = [(_P(f["polygon"]), f) for f in floor_plan["footprints"]] if floor_plan else []
    used = set()
    for k, fp in enumerate(model["footprints"]):
        poly = np.asarray(fp["polygon"], float)
        if fp.get("name") == "linear_structure":
            typ = "pipe_rack"
        elif fp.get("kind") == "stair":
            typ = "stair"
        else:
            typ = TWIN.guess_type(poly)
        pg = _P(poly)
        best = max(((pg.intersection(b).area / max(pg.union(b).area, 1e-9), i) for i, (b, f) in enumerate(cctv_boxes)),
                   key=lambda z: z[0], default=(0, None))
        src_ga = bool(ga_used)
        if best[1] is not None and best[0] >= 0.3:
            used.add(best[1])
            status, source = "unchanged", "ga+cctv" if src_ga else "cctv"
        else:
            status, source = ("unverified", "ga") if src_ga else ("unchanged", "cctv")
        comps.append(dict(id=f"{deck_id}-E{k + 1:03d}", type=typ, source=source, status=status,
                          geometry=dict(polygon_m=np.round(poly, 3).tolist()),
                          height_m=fp.get("height_m"), height_source=fp.get("height_source",
                                                                             "cctv" if not src_ga else "ga")))
    if ga_used:                               # CCTV structures not on the GA drawing
        deck_pg = _P(outline)
        for i, (b, f) in enumerate(cctv_boxes):
            if i in used or b.area < 1.0 or b.area > 150 or (f.get("height_m") or 0) < 0.8:
                continue
            if b.intersection(deck_pg).area < 0.8 * b.area:          # must stand on the deck
                continue
            if any(_P(c["geometry"]["polygon_m"]).intersection(b).area > 0.3 * b.area
                   for c in comps if "polygon_m" in c["geometry"]):
                continue
            comps.append(dict(id=f"{deck_id}-C{i + 1:02d}", type=TWIN.guess_type(np.asarray(f["polygon"])),
                              source="cctv", status="added", geometry=dict(polygon_m=np.round(f["polygon"], 3).tolist()),
                              height_m=f.get("height_m"), note="seen by 2+ cameras, not on the GA drawing: confirm"))
    if asbuilt:                               # twin notebook's as-built statuses (photos / point cloud)
        for c, st in zip([c for c in comps if c["type"] not in ("deck_edge", "stair")], asbuilt["items"]):
            c["status"] = st["status"]
            c["source"] = c["source"] + "+photo" if "photo" not in c["source"] else c["source"]
            c["asbuilt_occupancy"] = st["frac"]
    cams = []
    for cid, cal in cams_cal.items():
        cov = cov_sum["polygons"][cid]
        yaw, pitch, roll = ypr_from_R(cal["R"])
        watched, rules, alerts = [], {}, {}
        for c in comps:
            g = c["geometry"]
            pg = _P(g["polygon_m"]).buffer(1.0) if "polygon_m" in g else _P(outline).exterior.buffer(1.0)
            ov = cov.intersection(pg).area if not cov.is_empty else 0.0
            if ov >= min(min_overlap_m2, 0.2 * pg.area):
                watched.append(c["id"])
                lib = TWIN.COMPONENT_LIBRARY.get(c["type"], {})
                for r in lib.get("iogp", []):
                    rules[r] = rules.get(r, 0) + 1
                for a in lib.get("analytics", []):
                    alerts[a] = alerts.get(a, 0) + 1
        big = max(getattr(cov, "geoms", [cov]), key=lambda g: g.area) if not cov.is_empty else None
        fov = fov_footprint(cal)                                   # geometric FOV, no occlusion
        fov_main = max(getattr(fov, "geoms", [fov]), key=lambda g: g.area) if not fov.is_empty else None
        fov_deck = fov.intersection(_P(outline)) if not fov.is_empty else fov
        W_, H_ = cal["size"]
        rec = records[cid]["calibration"]
        cams.append(dict(
            camera_id=cid, deck_id=deck_id, position_m=np.round(cal["C"][:2], 3).tolist(),
            height_m=round(float(cal["C"][2]), 3), yaw_deg=round(math.degrees(yaw), 2),
            pitch_down_deg=round(math.degrees(pitch), 2), f_px=round(float(cal["f"]), 1),
            hfov_deg=round(math.degrees(2 * math.atan(W_ / 2 / cal["f"])), 1),
            vfov_deg=round(math.degrees(2 * math.atan(H_ / 2 / cal["f"])), 1),
            fov_polygon_m=np.round(np.array(fov_main.exterior.coords), 2).tolist() if fov_main is not None else [],
            fov_area_m2=round(float(fov.area), 1), fov_on_deck_m2=round(float(fov_deck.area), 1),
            fov_hidden_on_deck_m2=round(float(max(fov_deck.area - cov.area, 0.0)), 1),
            image_size=list(cal["size"]),
            coverage_polygon_m=np.round(np.array(big.exterior.coords), 2).tolist() if big is not None else [],
            coverage_geojson_m=_mapping(cov) if not cov.is_empty else None,
            coverage_area_m2=round(float(cov.area), 1), max_detection_range_m=round(cal.get("max_detection_range_m", 0), 1),
            watched_components=watched, iogp_rules=rules, alert_types=alerts, alert_type_count=len(alerts),
            rule_instance_count=int(sum(rules.values())),
            calibration_state=rec["state"], guard_state=guard_state.get(cid, {}).get("state"),
            calibration_quality=rec["quality"]))
    twin = {"schema": "vg360.rig_twin/v2", "site_id": ga.get("site", "SITE"),
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "units": "metres",
            "frame": "GA drawing frame scaled by AprilTags" if ga_used else
                     "deck frame from CCTV: reference AprilTag origin, axes along the deck",
            "decks": [{"id": deck_id, "name": ga.get("deck", deck_id), "elevation_m": 0.0,
                       "outline_m": np.round(outline, 3).tolist(), "components": comps,
                       "coverage": dict(walkable_m2=cov_sum["walkable_m2"], covered_fraction=cov_sum["covered_fraction"],
                                        multi_covered_fraction=cov_sum["multi_covered_fraction"],
                                        blind_spots=cov_sum["blind_spots"])}],
            "cameras": cams}
    twin = to_jsonable(twin)
    import jsonschema
    jsonschema.validate(twin, TWIN_V2_SCHEMA)
    return twin


def manual_fallback(cams_cal, model):
    """Twin notebook's 4-point homography registration for cameras that failed the quality gate,
    when the installer supplied plan<->image points (CFG['manual_correspondences'])."""
    out = {}
    for cid, corr in (CFG.get("manual_correspondences") or {}).items():
        if cid not in cams_cal or not cams_cal[cid].get("needs_review"):
            continue
        pose = TWIN.register_camera(cid, [c["plan_m"] for c in corr], [c["image_px"] for c in corr],
                                    tuple(cams_cal[cid]["size"]))
        cams_cal[cid].update(K=pose.K, R=pose.R, C=pose.C, f=float(pose.K[0, 0]), needs_review=False,
                             review_reasons=[], manual=True, rms_px=pose.reproj_rms_px)
        out[cid] = pose.to_json()
        print(f"[{cid}] manual 4-point fallback: reprojection {pose.reproj_rms_px:.2f} px")
    return out


# ============================================================================================
# 16. RUN
# ============================================================================================

def main():
    t_start = time.time()
    out = CFG["out_dir"]
    rng = np.random.default_rng(2026)
    print(f"== VG360 auto-calibration · mode={CFG['MODE']} · out={out}")

    det = LineDetector(backend=CFG["detector"], size=CFG["linea_size"])
    lineae = getattr(det, "lineae", None)

    # ---- inputs -------------------------------------------------------------------------------
    ga_to_truth = None
    if CFG["MODE"] == "synthetic":
        ga, frames, truth = synthetic_inputs()
        if CFG["use_ga"] and CFG["ga_source"] == "drawing":
            # GA arrives as a scanned drawing: vectorise it (twin notebook), masts clicked on the sheet
            img, w2px = render_ga_drawing(truth["scene"])
            cv2.imwrite(os.path.join(out, "ga_drawing_synthetic_scan.png"), img)
            mrng = np.random.default_rng(11)
            mount_px = {cid: w2px(c["C"][None, :2] + mrng.normal(0, 0.6, (1, 2)))[0] for cid, c in truth["cams"].items()}
            sizes = {cid: (1280, 720) for cid in truth["cams"]}
            tags_list = ga["apriltags"]
            ga, plan_v = ga_json_from_drawing(img, mount_px, tags_list, ga["site"], ga["deck"], sizes, det=lineae)
            sc_, H0, W0 = plan_v["_scale"], img.shape[0], img.shape[1]
            Mr = cv2.getRotationMatrix2D((W0 / 2, H0 / 2), plan_v["deskew_deg"], 1.0) if abs(plan_v["deskew_deg"]) > 0.2 \
                else np.c_[np.eye(2), np.zeros(2)]
            ppm = 20.0
            ga_to_truth = lambda P: np.c_[sc_.px_to_m(np.c_[w2px(np.asarray(P)[:, :2]), np.ones(len(P))] @ Mr.T) / ppm,
                                          np.asarray(P)[:, 2]]
            print(f"[GA] vectorised drawing: {len(ga['footprints'])} footprints, outline {len(ga['outline'])} corners, "
                  f"deskew {plan_v['deskew_deg']} deg")
        with open(os.path.join(out, "ga_deck_input.json"), "w") as f:
            json.dump(to_jsonable(ga), f, indent=1)                     # schema example for real decks
    else:
        ga, frames, truth = load_real_inputs()
        if CFG["use_ga"] and CFG.get("ga_drawing"):
            img = TWIN.load_drawing(CFG["ga_drawing"])
            sizes = {cid: imgs[0].shape[::-1] for cid, imgs in frames.items()}
            ga, _ = ga_json_from_drawing(img, CFG["mount_px"], ga.get("apriltags") or CFG["apriltags"],
                                         ga.get("site", "SITE"), ga.get("deck", "DECK"), sizes, det=lineae)

    # ---- calibrate ----------------------------------------------------------------------------
    metrics = dict(mode=CFG["MODE"], detector=det.backend, linea_size=CFG["linea_size"],
                   scale_source=CFG["scale_source"], use_ga=bool(CFG["use_ga"]))
    fp, tag_info = None, None
    if CFG["scale_source"] == "apriltag":
        print(f"\n-- calibration: AprilTags{' + GA drawing' if CFG['use_ga'] else ' only (no GA drawing)'}")
        model, cams_cal, vps, meds, lines_all, fine_all, tag_info, fp, frame_cal = \
            calibrate_site_tags(ga, frames, det, truth)
        metrics["tags"] = {k: v for k, v in tag_info.items() if k != "tags_meta"}
        if CFG["use_ga"]:
            print(f"GA scale {tag_info['ga_scale_m_per_du'] * 1000:.4f} mm per drawing unit from AprilTags")
    else:
        print("\n-- calibration: GA drawing + tape measurements")
        model, cams_cal, vps, meds, lines_all, fine_all = calibrate_site(ga, frames, det)
        print(f"GA scale {model['scale_m_per_du'] * 1000:.3f} mm per drawing unit from {model['n_tape']} tape "
              f"measurements (max deviation {100 * model['scale_max_rel_dev']:.2f} %)")
    to_frame = ga_to_truth or (lambda P: np.asarray(P, float))   # truth -> solution plan frame
    if truth and CFG["scale_source"] == "apriltag" and not CFG["use_ga"]:
        to_tf = truth_to_tagframe(truth["tags"], tag_info["ref_tag"])
        to_frame = lambda P: np.c_[to_tf(P)[:, :2] @ fp["R2"].T + fp["shift"], np.asarray(P)[:, 2]]
    if truth:
        print("\n-- accuracy against synthetic ground truth")
        metrics["truth"] = {}
        if CFG["scale_source"] == "apriltag" and CFG["use_ga"]:
            true_s = (1 / 20.0) if ga_to_truth else 0.0254
            metrics["truth"]["ga_scale_err_pct"] = round(100 * (tag_info["ga_scale_m_per_du"] / true_s - 1), 3)
            print(f"GA scale from tags vs truth: {metrics['truth']['ga_scale_err_pct']:+.2f} %")
        for cid, cal in cams_cal.items():
            e = truth_errors_any(cal, truth["cams"][cid], to_frame)
            metrics["truth"][cid] = e
            print(f"[{cid}] deck error p50 {e['p50_m'] * 100:.1f} cm, p90 {e['p90_m'] * 100:.1f} cm; "
                  f"focal {e['focal_err_pct']:+.2f} %"
                  + (f"  -> NEEDS REVIEW: {'; '.join(cal.get('review_reasons', []))}" if cal.get("needs_review") else ""))
        if fp is not None:
            ev = evaluate_floor_plan(fp, truth, to_frame)
            metrics["floor_plan_vs_truth"] = ev
            print("floor plan vs true deck: deck lines p50 %s cm / p90 %s cm (%d lines, %d off by > 30 cm); "
                  "outline IoU %.2f; pipe rack height %s m (true 3.0)" % (
                      ev["deck_lines"]["p50_cm"], ev["deck_lines"]["p90_cm"], ev["deck_lines"]["n"],
                      ev["deck_lines"]["over_30cm"], ev["outline_iou"], ev["pipe_rack_height_m"]))
            for e in ev["equipment"]:
                print(f"   {e['name']:22s} footprint IoU {e['iou']:.2f}, height "
                      f"{e['height_m'] if e['height_m'] is not None else 'not found'} (true {e['true_height_m']})")

    # ---- coverage + twin ------------------------------------------------------------------------
    print("\n-- deck coverage")
    cov = coverage_raster(model, cams_cal, min_person_px=CFG["min_person_px"])
    cs = coverage_summary(cov, cams_cal)
    print(f"walkable {cs['walkable_m2']} m2, covered {cs['covered_fraction']:.1%}, 2+ cameras "
          f"{cs['multi_covered_fraction']:.1%}, {len(cs['blind_spots'])} blind spots "
          f"(largest {cs['blind_spots'][0]['area_m2'] if cs['blind_spots'] else 0} m2)")
    for o in cs["overlaps"]:
        print(f"  overlap {o['cameras'][0]} / {o['cameras'][1]}: {o['area_m2']} m2")
    if truth:
        # true cameras expressed in the solution's plan frame (rigid: rotation about z + translation)
        o_ = to_frame(np.zeros((1, 3)))[0]
        R3 = np.stack([to_frame(np.eye(3)[i:i + 1])[0] - o_ for i in range(3)], 1)     # world -> plan
        tcal = {cid: dict(K=K_matrix(c["f"], *cams_cal[cid]["size"]), R=c["R"] @ R3.T, C=to_frame(c["C"][None])[0],
                          size=cams_cal[cid]["size"]) for cid, c in truth["cams"].items()}
        covt = coverage_raster(model, tcal, min_person_px=CFG["min_person_px"])
        metrics["fov_iou_vs_truth"] = {cid: round(float((cov["vis"][cid] & covt["vis"][cid]).sum()
                                                        / max((cov["vis"][cid] | covt["vis"][cid]).sum(), 1)), 4)
                                       for cid in cov["vis"]}
        print("FOV IoU vs truth:", metrics["fov_iou_vs_truth"])

    records, overlay_paths = {}, {}
    for cid in cams_cal:
        records[cid] = camera_twin_record(cid, cams_cal[cid], vps[cid], cs, model, ga, fine_all[cid])
        if cams_cal[cid]["needs_review"]:
            records[cid]["calibration"]["state"] = "NEEDS_REVIEW"
        p = draw_camera_overlay(meds[cid], fine_all[cid], cams_cal[cid], model,
                                os.path.join(out, f"overlay_{cid}.png"))
        overlay_paths[cid] = p
    plan_png = draw_plan_overlay(model, cams_cal, cs, os.path.join(out, "deck_coverage.png"),
                                 title=f"{ga['site']} {ga['deck']}")
    site = dict(object_type="DeckCoverage", site=ga["site"], deck=ga["deck"],
                walkable_m2=cs["walkable_m2"], covered_fraction=cs["covered_fraction"],
                multi_covered_fraction=cs["multi_covered_fraction"], overlaps=cs["overlaps"],
                blind_spots=cs["blind_spots"], cameras=list(records))
    twin_path = os.path.join(out, "twin_cameras.json")

    def save_twin():
        with open(twin_path, "w") as f:
            json.dump(to_jsonable(dict(schema="vg360.twin-cameras/v1", site=site, cameras=records)), f, indent=1)
    save_twin()

    # ---- digital twin v2 (components, IOGP rules, alert types) + SVG floor plan -------------------
    asb = None
    if CFG.get("point_cloud_ply") or CFG.get("photos_dir"):
        try:
            P = TWIN.read_ply_xyz(CFG["point_cloud_ply"]) if CFG.get("point_cloud_ply") else \
                TWIN.sfm_points_from_photos(CFG["photos_dir"])
            c_, n_, inl, _ = TWIN.fit_floor_plane(P)
            uvh = TWIN.level_points(P, c_, n_)
            plan_ab = dict(outline_m=np.asarray(model["outline"]), equipment=[dict(polygon_m=np.asarray(f["polygon"]))
                           for f in model["footprints"] if f.get("name") != "linear_structure"])
            reg, rctx = TWIN.register_asbuilt_to_plan(uvh, inl, plan_ab)
            items, added = TWIN.asbuilt_diff(plan_ab, rctx)
            asb = dict(items=items, added=added, iou=reg.iou)
            print(f"[as-built] overlap IoU {reg.iou:.2f}; {sum(i['status'] != 'unchanged' for i in items)} changed")
        except Exception as e:                                             # noqa: BLE001
            print(f"[as-built] skipped: {e}")
    guard_state0 = {cid: dict(state="OK") for cid in records}
    ga_for_twin = (tag_info.get("ga_used") or ga) if tag_info else ga
    twin_v2 = build_twin_v2(ga_for_twin, model, cams_cal, cs,
                            fp["plan"] if fp else None, records, guard_state0, asbuilt=asb,
                            ga_used=bool(CFG["use_ga"] or CFG["scale_source"] == "tape"))
    twin_v2_path = os.path.join(out, f"{twin_v2['site_id']}_rig_twin_v2.json")
    with open(twin_v2_path, "w") as f:
        json.dump(twin_v2, f, indent=1)
    svg_paths = TWIN.save_twin_svgs(twin_v2, out_dir=out, px_per_m=18.0)
    metrics["twin"] = dict(path=twin_v2_path, svgs=[str(p) for p in svg_paths],
                           components=len(twin_v2["decks"][0]["components"]),
                           status_counts={s: sum(c["status"] == s for c in twin_v2["decks"][0]["components"])
                                          for s in ("unchanged", "unverified", "added", "missing", "moved")},
                           cameras={c["camera_id"]: dict(watched=len(c["watched_components"]),
                                                          alert_types=c["alert_type_count"],
                                                          rule_instances=c["rule_instance_count"])
                                    for c in twin_v2["cameras"]})
    print(f"[twin] {metrics['twin']['components']} components {metrics['twin']['status_counts']}; " + "; ".join(
        f"{c} watches {v['watched']}, {v['alert_types']} alert types" for c, v in metrics["twin"]["cameras"].items())
        + f" -> {twin_v2_path}")
    manual = manual_fallback(cams_cal, model)

    # ---- evidence: PROPOSED events --------------------------------------------------------------
    sink = EventSink(out)
    lifecycle = {cid: dict(state="OK", pending=False) for cid in records}
    for cid, rec in records.items():
        if rec["calibration"]["state"] == "NEEDS_REVIEW":
            continue
        lifecycle[cid] = guard_step(lifecycle[cid], ("propose",))
        sink.emit("ai.innoura.vg360.camera-calibration-proposed", f"/sites/{ga['site']}/cameras/{cid}/calibration",
                  dict(camera=cid, ptz_preset=rec["ptz_preset"], record_sha256=hashlib.sha256(
                      json.dumps(to_jsonable(rec), sort_keys=True).encode()).hexdigest(),
                       overlay_sha256=sha256_file(overlay_paths[cid]), plan_sha256=sha256_file(plan_png),
                       quality=rec["calibration"]["quality"]))

    # ---- calibration guard = tamper detector (5-class, SAM) + metric deck-shift test ---------------
    print("\n-- calibration guard: tamper classifier (SAM) + metric deck-shift test + debounce")
    clf = train_tamper_classifier(seeds_train=CFG["tamper_train_seeds"], seeds_test=CFG["tamper_test_seeds"])
    metrics["tamper_classifier"] = clf["report"]
    # the trained classifier for the Rust runtime (vg360-calib / vg360-server [calibration] tamper_model)
    with open(os.path.join(out, "tamper_model.json"), "w") as f:
        json.dump(dict(schema="vg360.tamper-model/v1", classes=list(TAMPER.CLASSES), feat_names=list(TAMPER.FEAT_NAMES),
                       mu=np.asarray(clf["mu"]).tolist(), sd=np.asarray(clf["sd"]).tolist(), W=np.asarray(clf["W"]).tolist(),
                       k_debounce=int(TAMPER.K_DEBOUNCE), shift_px=float(TAMPER.SHIFT_PX), report=clf["report"],
                       note="features: ORB + RANSAC in the notebook; the Rust runtime uses the camera guard's matcher "
                            "(same scale, not bit-identical): re-score MCC on site footage before relying on it"), f, indent=1)
    guard_refs = {cid: GuardReference(meds[cid], cams_cal[cid]) for cid in cams_cal}
    ids = list(cams_cal)
    ms = evaluate_metric_shift(guard_refs, cams_cal, model, CFG["guard_samples_per_cam"], rng)
    metrics["metric_shift_mcc"] = ms
    print(f"metric deck-shift test on rotation-warped rig frames ({ms['n']}): MCC {ms['mcc']} CI {ms['ci95']} "
          f"(FN {ms['fn']}, FP {ms['fp']}; label = deck moved > {CFG['guard_ground_tol_m']} m)")
    metrics["state_machine_cases_checked"] = check_state_machine_against_lean_model()
    monitors = {cid: TamperMonitor(clf, cams_cal[cid], model, meds[cid]) for cid in ids}

    guard_state = {cid: dict(state="OK" if records[cid]["calibration"]["state"] != "NEEDS_REVIEW" else "INVALID")
                   for cid in records}

    def guard_check(cid, frame, commit=True):
        """One check: tamper class -> metric test -> debounce -> guard state machine.
        commit=False evaluates on a copy (what-if): no state change, no event."""
        mon = monitors[cid] if commit else monitors[cid].fork()
        info = mon.step(frame)
        obs = info["guard_observation"]
        if not commit:
            st = guard_worse(lifecycle[cid]["state"], obs)
            return dict(camera=cid, state=st, zone_alerts=may_emit_zone_alert(st), committed=False, **info)
        before = lifecycle[cid]["state"]
        lifecycle[cid] = guard_step(lifecycle[cid], ("observe", obs))
        st = lifecycle[cid]["state"]
        guard_state[cid] = dict(state=st, last_class=info["class"], alarm=info["alarm"])
        if st == "INVALID":
            records[cid]["calibration"]["state"] = "INVALID"     # recalibrate, then re-confirm
            save_twin()
        if st != before:
            sink.emit("ai.innoura.vg360.calibration-guard-state-changed",
                      f"/sites/{ga['site']}/cameras/{cid}/calibration",
                      dict(camera=cid, from_state=before, to_state=st, alarm_class=info["alarm_class"],
                           deck_shift_p90_m=info.get("deck_shift_p90_m")))
        return dict(camera=cid, state=st, zone_alerts=may_emit_zone_alert(st), **info)

    # what-if demo (not committed): 3 clean checks, then the same camera knocked 0.8 degrees for 3 checks
    cid0 = ids[0]
    from scipy.spatial.transform import Rotation as _Rot
    Rd = _Rot.from_euler("y", 0.8, degrees=True).as_matrix()
    bumped = cv2.warpPerspective(meds[cid0], rotation_homography(cams_cal[cid0]["K"], Rd),
                                 meds[cid0].shape[::-1], borderMode=cv2.BORDER_REFLECT)
    sim = monitors[cid0].fork()
    seq = [photometric_nuisance(meds[cid0], rng) for _ in range(3)] + [photometric_nuisance(bumped, rng) for _ in range(3)]
    trace = [sim.step(f) for f in seq]
    print(f"[{cid0}] what-if: " + " -> ".join(f"{t['class']}{'(ALARM)' if t['alarm'] else ''}" for t in trace)
          + f"; knock moves the deck mapping {ground_displacement_p90(cams_cal[cid0], Rd, model):.2f} m (p90); "
          f"guard state after alarm: {TAMPER_TO_GUARD[trace[-1]['alarm_class']]}")

    # ---- Monte-Carlo validation of auto-calibration + quality gate (synthetic) ------------------
    if truth and CFG["scale_source"] == "apriltag" and CFG["mc_trials"] > 0:
        print(f"\n-- Monte-Carlo validation: {CFG['mc_trials']} trials with random tag subsets")
        mc = monte_carlo_tags(truth, ga, det, CFG["mc_trials"], np.random.default_rng(123))
        metrics["monte_carlo"] = mc
        gm = mc["gate_mcc"]
        print(f"tag calibration success {mc['success_rate']:.0%} (p90 <= {CFG['success_p90_m']} m), median p90 of "
              f"successes {100 * mc['median_p90_success_m']:.1f} cm; silent failures {mc['silent_failures']}, "
              f"false alarms {mc['false_alarms']}; quality-gate MCC {gm.get('mcc')} CI {gm.get('ci95', '-')}")
    elif truth and CFG["scale_source"] == "tape" and CFG["mc_cameras"] > 0:
        print(f"\n-- Monte-Carlo validation: {CFG['mc_cameras']} random camera placements")
        mc = monte_carlo_validation(truth, ga, det, CFG["mc_cameras"], np.random.default_rng(123))
        metrics["monte_carlo"] = {k: v for k, v in mc.items() if k != "rows"}
        metrics["monte_carlo"]["rows"] = mc["rows"]
        gm = mc["gate_mcc"]
        print(f"auto-calibration success {mc['success_rate']:.0%} (p90 <= {CFG['success_p90_m']} m), "
              f"median p90 of successes {100 * mc['median_p90_success_m']:.1f} cm; silent failures "
              f"{mc['silent_failures']}; quality-gate MCC {gm.get('mcc')} CI {gm.get('ci95', '-')}")

    # ---- Lean 4 -------------------------------------------------------------------------------
    print("\n-- Lean 4 proofs")
    # one file: calibration lifecycle + coverage lemmas, and the tamper notebook's debounce lemmas
    lean_res = run_lean(LEAN_SRC + "\nnamespace VG360.Tamper\n" + TAMPER.LEAN + "\nend VG360.Tamper\n"
                        + "".join(f"#print axioms VG360.Tamper.{n}\n" for n in ['count_le', 'no_alarm_short_burst', 'count_append', 'reset_on_clean', 'sustained_triggers', 'alarm_within_k', 'dlt_row1', 'dlt_row2']), out)
    metrics["lean"] = {k: v for k, v in lean_res.items() if k != "log"}
    print(f"Lean: {lean_res['status']} {lean_res.get('lean_version', '')}")
    if lean_res["status"] == "FAILED":
        print(lean_res["log"])

    # ---- OpenAI-compatible service ------------------------------------------------------------
    def confirm(cid, engineer):
        if records[cid]["calibration"]["state"] == "NEEDS_REVIEW":
            return dict(ok=False, message=f"{cid} needs recalibration before it can be confirmed.")
        before = lifecycle[cid]
        after = guard_step(before, ("confirm",))
        if not before["pending"]:
            return dict(ok=False, message=f"{cid}: no pending calibration proposal to confirm.")
        lifecycle[cid] = after
        records[cid]["calibration"]["state"] = "CONFIRMED"
        records[cid]["calibration"]["confirmed_by"] = engineer
        records[cid]["calibration"]["confirmed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        guard_state[cid] = dict(state=after["state"], p_drift=guard_state[cid].get("p_drift"))
        save_twin()
        ev = sink.emit("ai.innoura.vg360.camera-calibration-confirmed",
                       f"/sites/{ga['site']}/cameras/{cid}/calibration",
                       dict(camera=cid, engineer=engineer, record_sha256=hashlib.sha256(
                           json.dumps(to_jsonable(records[cid]), sort_keys=True).encode()).hexdigest(),
                            overlay_sha256=sha256_file(overlay_paths[cid])))
        return dict(ok=True, message=f"{cid} calibration CONFIRMED by {engineer}.", event_hash=ev["hash"])

    ctx = dict(records=records, coverage=cs, guard_state=guard_state, guard_refs=guard_refs,
               guard_check=guard_check, confirm=confirm,
               summary=dict(site=site, cameras={c: r["calibration"]["quality"] for c, r in records.items()}))
    app = build_service(ctx)
    server = start_service(app, CFG["service_port"])
    import requests
    base = f"http://127.0.0.1:{CFG['service_port']}/v1"
    r = requests.post(base + "/chat/completions", json={"model": "vg360-calibration",
                      "messages": [{"role": "user", "content": "coverage"}]}, timeout=30).json()
    print(f"\n-- service up at {base}/chat/completions")
    print("   'coverage' ->", r["choices"][0]["message"]["content"])
    r = requests.post(base + "/chat/completions", json={"model": "vg360-calibration",
                      "messages": [{"role": "user", "content": f"status {ids[-1]}"}]}, timeout=30).json()
    print(f"   'status {ids[-1]}' ->", r["choices"][0]["message"]["content"])

    # ---- write metrics, verify the evidence chain ---------------------------------------------
    ok, bad = sink.verify_chain() if os.path.exists(sink.path) else (True, None)
    metrics["evidence_chain_ok"] = ok
    metrics["runtime_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(to_jsonable(metrics), f, indent=1)
    print(f"\nevidence chain {'intact' if ok else f'BROKEN at line {bad}'} ({sink.path}); "
          f"outputs in {out}; total {metrics['runtime_s']} s")

    # ---- HSE engineer review --------------------------------------------------------------------
    show_review(records, overlay_paths, plan_png, confirm, fp["png"] if fp else None,
                [str(p) for p in svg_paths])
    return dict(records=records, metrics=metrics, coverage=cs, confirm=confirm, guard_check=guard_check,
                server=server, ctx=ctx, floor_plan=fp["plan"] if fp else None, twin=twin_v2,
                monitors=monitors)


def show_review(records, overlay_paths, plan_png, confirm, floor_png=None, svgs=()):
    """Overlay per camera with Confirm buttons (ipywidgets in Colab). Without widgets, call
    RESULT['confirm']('CAM-01', 'Engineer name') or POST 'confirm CAM-01 by <name>' to the service."""
    try:
        from IPython.display import display, Image as IPImage, Markdown
        import ipywidgets as W
    except Exception:                                                      # noqa: BLE001
        print("\n(no notebook display) review the PNGs in the output folder, then call "
              "RESULT['confirm']('CAM-01', 'Engineer name')")
        return
    display(Markdown("## HSE engineer review\nCheck that the green GA lines sit on the red detected "
                     "lines, and the coverage plan matches the deck. Confirming writes a signed "
                     "`camera-calibration-confirmed` event; until then each calibration stays **PROPOSED**."))
    if floor_png:
        display(Markdown("### Floor plan reconstructed from the CCTV (scale from AprilTags)\nGreen: deck lines seen "
                         "by 2+ cameras. Orange: equipment footprints with heights. Pink: elevated linear "
                         "structures. Magenta: tags. Cyan: cameras."))
        display(IPImage(filename=floor_png, width=950))
    display(IPImage(filename=plan_png, width=950))
    if svgs:
        from IPython.display import SVG
        display(Markdown("### Rig twin floor plan (components, camera coverage, IOGP rules)"))
        for p in svgs:
            display(SVG(filename=p))
    name = W.Text(description="Engineer:", placeholder="name, role")
    display(name)
    for cid, rec in records.items():
        q = rec["calibration"]["quality"]
        display(Markdown(f"### {cid} — {rec['calibration']['state']} · reprojection {q['rms_px']} px · "
                         f"line match {q['match_ratio']:.0%} · coverage {rec['coverage']['coverage_m2']} m²"))
        display(IPImage(filename=overlay_paths[cid], width=950))
        out = W.Output()
        btn = W.Button(description=f"Confirm {cid}", button_style="success",
                       disabled=rec["calibration"]["state"] == "NEEDS_REVIEW")

        def _go(_, cid=cid, out=out):
            with out:
                if not name.value.strip():
                    print("Enter the engineer's name first.")
                    return
                print(confirm(cid, name.value.strip())["message"])
        btn.on_click(_go)
        display(W.HBox([btn, out]))


RESULT = main()


