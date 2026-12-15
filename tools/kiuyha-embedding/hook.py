"""Install embedding merge/suppress into a KiuyhaTextDetector instance.

Wraps det._run_raw_boxes: main-session calls go through the exposed-neck
session, decode pre-NMS candidates, embed, merge/suppress, then app-identical
NMS. Aux-session calls (NEW5 overview/native) pass through untouched.
Modes: "on" (embedding), "off" (identity decode+NMS, must equal production),
"shuffle" (embeddings permuted per canvas, control). Stats accumulate on
det._emb_stats; per-call detail appended to det._emb_log when log=True.
"""
import json
import time
from pathlib import Path

import numpy as np

import emb_common as ec


def install_hook(det, kd_module, exposed_onnx, emb_onnx, meta, mode="on", seed=2, log=False):
    import onnxruntime as ort

    assert mode in ("on", "off", "shuffle")
    exp_sess = ort.InferenceSession(str(exposed_onnx), providers=["CPUExecutionProvider"])
    exp_in = exp_sess.get_inputs()[0].name
    out_names = [o.name for o in exp_sess.get_outputs()]
    neck_idx = [out_names.index(n) for n in ec.NECK_TENSORS]
    emb_sess = None
    null_proto = None
    if mode != "off":
        emb_sess = ort.InferenceSession(str(emb_onnx), providers=["CPUExecutionProvider"])
        null_proto = np.array(meta["null_proto"], np.float32)
        null_proto /= max(1e-9, float(np.linalg.norm(null_proto)))
    tau_aff = float(meta.get("tau_aff", 0.7))
    tau_sup = float(meta.get("tau_sup", 0.7))
    orig_run = det._run_raw_boxes
    main_session = det.session
    rng = np.random.default_rng(seed)
    stats = {"calls": 0, "cand": 0, "suppressed": 0, "merge_groups": 0,
             "emb_secs": 0.0, "fallback_e2e": 0, "mode": mode}
    det._emb_stats = stats
    det._emb_log = [] if log else None

    def wrapped(session, input_name, fixed, image, conf_threshold):
        if session is not main_session:
            return orig_run(session, input_name, fixed, image, conf_threshold)
        h, w = image.shape[:2]
        blob, scale, pad_x, pad_y = ec.letterbox(image, fixed)
        outs = exp_sess.run(None, {exp_in: blob})
        cand = ec.decode_pre_nms(outs[0], conf_threshold)
        if cand is None:
            stats["fallback_e2e"] += 1
            return orig_run(session, input_name, fixed, image, conf_threshold)
        stats["calls"] += 1
        stats["cand"] += int(len(cand))
        if mode != "off" and len(cand):
            t0 = time.perf_counter()
            neck = [outs[i][0] for i in neck_idx]
            feats = ec.roi_features(neck, cand)
            emb = emb_sess.run(None, {"feats": feats})[0].astype(np.float32)
            emb /= np.maximum(1e-9, np.linalg.norm(emb, axis=1, keepdims=True))
            if mode == "shuffle" and len(emb) > 1:
                emb = emb[rng.permutation(len(emb))]
            cand, mstats = ec.merge_suppress(cand, emb, null_proto, tau_aff, tau_sup)
            stats["suppressed"] += len(mstats["suppressed"])
            stats["merge_groups"] += len(mstats["merge_groups"])
            stats["emb_secs"] += time.perf_counter() - t0
            if det._emb_log is not None and (mstats["suppressed"] or mstats["merge_groups"]):
                det._emb_log.append({"img_wh": [w, h], "scale": round(float(scale), 4),
                                     "pad": [pad_x, pad_y], **mstats})
        kept = ec.nms_boxes(cand, conf_threshold, kd_module.NMS_IOU)
        return ec.canvas_to_image(kept, scale, pad_x, pad_y, w, h)

    det._run_raw_boxes = wrapped
    return det


def load_meta(path):
    return json.loads(Path(path).read_text())
