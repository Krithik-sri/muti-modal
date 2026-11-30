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
    metrics=dict(precision=PREC, bench=BENCH, ppe_crop_mcc_test=MREP.get("ppe_crop_mcc_test"),
                 rules=MREP.get("rules"), lean=dict(ns=LEAN_REPORT.get("status"), routing=MREP["routing_lean"]["status"])))
json.dump(sanitize(BUNDLE_JSON), open(os.path.join(BUNDLE_DIR, "bundle.json"), "w"), indent=1)
# ---- validation.json: per-rule MCC on the held-out test (12g), for the Rust approval + MCC gate. A rule
# raises alarms only when approved in iogp-editor (four-eyes) AND its MCC clears the floor of its severity
# (critical 0.85 / high 0.75 / else 0.60). Deck-only rules (EDGE, LIFT, FALL) are not scored here.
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
