#!/usr/bin/env python3
"""LaMa ghost-glow weight-surgery experiment.

Builds one candidate per process from the deployed winner construction
(step4500 alpha1.25 + B-combo) and the stack_ref construction
(ORIG + 1.25*(BASE-ORIG) + B-combo), measures the raw gate, and exports
opset18 ONNX. No training and no production writes.

Candidates:
  arith_k025/k050/k100/k150/k200:
      W = W_winner - k * (W_stack - W_winner)
  flip25/flip50/flip100:
      negate the final-conv input-channel slices for the top 25/50/100%
      of penultimate channels ranked by positive luminance contribution
      inside eval masks.
  flip100_neg05:
      multiply all 64 final-conv input-channel slices by -0.5.
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eval_gate as eg
import export_winner as ew


def log(*a):
    print(f"[glow-surgery {time.strftime('%H:%M:%S')}]", *a, flush=True)


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True,
                    choices=["arith_k025", "arith_k050", "arith_k100",
                             "arith_k150", "arith_k200", "flip25",
                             "flip50", "flip100", "flip100_neg05"])
    ap.add_argument("--onnx", default="lama-manga-dynamic.onnx")
    ap.add_argument("--mapping", default=os.path.join(HERE, "anon_mapping.json"))
    ap.add_argument("--lama-repo", default="lama-repo")
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cases", default=os.path.join(HERE, "eval_cases"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    synth, lo09, wudang = eg.load_cases(args.cases)
    bmap = eg.bcombo_map(os.path.join(args.cases, "bcombo_selectivity.csv"))
    log(f"bcombo modules={len(bmap)} chans={sum(len(v) for v in bmap.values())}")

    log("build model (production manga weights)")
    model = eg.build_manga_torch_lean(args.onnx, args.mapping, args.lama_repo)
    model.eval()
    msd0 = model.state_dict()
    model_keys = set(msd0)

    # --- reproduce export_winner.py weight construction exactly ---
    base_sd, base_step = ew.load_sd(args.base_ckpt)
    BASE, ORIG = {}, {}
    for k, t in base_sd.items():
        if k not in model_keys or "num_batches_tracked" in k:
            continue
        if ew.max_diff(t, msd0[k]) > 0:
            BASE[k] = t.detach().clone().float()
            ORIG[k] = msd0[k].detach().clone().float()
    del base_sd
    gc.collect()

    def base_of(k):
        return BASE.get(k, ORIG[k])

    ck_sd, ck_step = ew.load_sd(args.ckpt)
    CK = {}
    for k, t in ck_sd.items():
        if k not in model_keys or "num_batches_tracked" in k:
            continue
        ref = BASE.get(k, msd0[k])
        if k in BASE or ew.max_diff(t, ref) > 0:
            CK[k] = t.detach().clone().float()
            if k not in ORIG:
                ORIG[k] = msd0[k].detach().clone().float()
    del ck_sd
    gc.collect()

    tensors = sorted(set(BASE) | set(CK))
    for k in tensors:
        CK.setdefault(k, base_of(k))
    log(f"base_step={base_step} ckpt_step={ck_step} BASE={len(BASE)} "
        f"union={len(tensors)}")

    def stack_w(k):
        return ORIG[k] + 1.25 * (base_of(k) - ORIG[k])

    def winner_w(k):
        return base_of(k) + 1.25 * (CK[k] - base_of(k))

    def set_weights(fn):
        msd = model.state_dict()
        with torch.no_grad():
            for k in tensors:
                msd[k].copy_(fn(k))

    ev = eg.Evaluator(model, synth, lo09, wudang, bmap, args.out)
    ev.set_hook(True)

    # --- construction sanity: stack 25.58 / winner 24.33 on s40 ---
    set_weights(stack_w)
    _, s_stack = ev.synth_case("screentone_s40")
    log(f"stack_ref s40={s_stack['mae']} expect 25.58")
    assert abs(s_stack["mae"] - 25.58) <= 0.15, s_stack

    set_weights(winner_w)
    _, s_win = ev.synth_case("screentone_s40")
    log(f"winner s40={s_win['mae']} expect 24.33")
    assert abs(s_win["mae"] - 24.33) <= 0.15, s_win

    result = {
        "candidate": args.candidate,
        "base_step": base_step,
        "ckpt_step": ck_step,
        "base_tensors": len(BASE),
        "union_tensors": len(tensors),
        "control_s40": {"stack": s_stack["mae"], "winner": s_win["mae"]},
    }

    # --- apply surgery ---
    if args.candidate.startswith("arith_"):
        k = {"arith_k025": 0.25, "arith_k050": 0.5, "arith_k100": 1.0,
             "arith_k150": 1.5, "arith_k200": 2.0}[args.candidate]
        set_weights(lambda t: winner_w(t) - k * (stack_w(t) - winner_w(t)))
        result["surgery"] = {"kind": "weight_arithmetic", "k": k,
                             "formula": "W_winner - k*(W_stack - W_winner)",
                             "tensors": len(tensors)}
        log(f"arithmetic k={k} applied on {len(tensors)} tensors")
    else:
        # Rank penultimate channels by positive luminance contribution
        # inside masks: mean_activation_c * sum_rgb,k coeff_rgb*W[rgb,c,k].
        final_conv = model.model[34]
        assert isinstance(final_conv, torch.nn.Conv2d), type(final_conv)
        assert tuple(final_conv.weight.shape) == (3, 64, 7, 7), \
            tuple(final_conv.weight.shape)
        captured = {}

        def cap_hook(mod, inp, out):
            captured["act"] = inp[0].detach()

        handle = final_conv.register_forward_hook(cap_hook)
        act_sum = np.zeros(64, dtype=np.float64)
        act_px = 0
        cases = []
        for cid in ("screentone_s40", "screentone_s80", "gradient_s40",
                    "busy_s40"):
            cases.append(synth[cid][:2])
        cases.append(lo09[:2])
        for pid in eg.WUDANG_IDS:
            cases.append(wudang[pid][:2])
        with torch.inference_mode():
            for bgr, mask in cases:
                canvas, mcanvas, _geom = eg.prep_canvas(bgr, mask)
                img_np, mm_np = ew.canvas_tensors(canvas, mcanvas)
                x = torch.cat([torch.from_numpy(img_np) *
                               (1.0 - torch.from_numpy(mm_np)),
                               torch.from_numpy(mm_np)], dim=1)
                model(x)
                act = captured["act"][0].numpy()  # 64,H,W (post-ReLU)
                m = (mcanvas > 127)
                if m.shape != act.shape[1:]:
                    import torch.nn.functional as F
                    mt = torch.from_numpy(m.astype(np.float32))[None, None]
                    m = F.interpolate(mt, size=act.shape[1:],
                                      mode="nearest")[0, 0].numpy() > 0.5
                if m.sum() == 0:
                    continue
                act_sum += act[:, m].sum(axis=1)
                act_px += int(m.sum())
        handle.remove()
        assert act_px > 0
        mean_act = act_sum / act_px
        w = final_conv.weight.detach().numpy().astype(np.float64)
        coeff = np.array([0.299, 0.587, 0.114])  # RGB Rec601
        lum_w = np.einsum("r,rckl->c", coeff, w)
        contrib = mean_act * lum_w
        ranking = np.argsort(-contrib)  # most positive (brightening) first
        frac = {"flip25": 0.25, "flip50": 0.5, "flip100": 1.0,
                "flip100_neg05": 1.0}[args.candidate]
        nsel = int(round(64 * frac))
        selected = sorted(int(c) for c in ranking[:nsel])
        factor = -0.5 if args.candidate == "flip100_neg05" else -1.0
        with torch.no_grad():
            final_conv.weight[:, selected, :, :] *= factor
        result["surgery"] = {
            "kind": "final_conv_input_channel_scale",
            "module": "model.34",
            "weight_shape": list(final_conv.weight.shape),
            "fraction": frac,
            "factor": factor,
            "selected_channels": selected,
            "ranking_desc_contrib": [int(c) for c in ranking],
            "contrib": [round(float(x), 6) for x in contrib],
            "mean_act": [round(float(x), 6) for x in mean_act],
            "lum_w": [round(float(x), 6) for x in lum_w],
            "mask_pixels_ranked": act_px,
        }
        log(f"flip frac={frac} factor={factor} channels={selected}")

    # --- raw gate ---
    raw = {}
    for cid in ("screentone_s40", "screentone_s80", "gradient_s40",
                "busy_s40"):
        out, s = ev.synth_case(cid)
        raw[cid] = s
        if cid == "screentone_s40":
            eg.save_bgr(os.path.join(args.out, "s40_out.png"), out)
        log(cid, s)
    out, m = ev.lo09_case()
    raw["LO09"] = m
    eg.save_bgr(os.path.join(args.out, "lo09_out.png"), out)
    log("LO09", m)
    result["raw"] = raw
    result["raw_gate"] = {
        "s40": raw["screentone_s40"]["mae"],
        "s80": raw["screentone_s80"]["mae"],
        "lo09_abs_t": m["abs_template_corr"],
        "s40_delta_vs_winner": round(raw["screentone_s40"]["mae"] - 24.33, 2),
    }

    # --- export opset18 (folds B-combo) ---
    ev.set_hook(False)
    onnx_path = os.path.join(args.out, "candidate.onnx")
    ew.export_onnx(model, bmap, onnx_path, opset=18)
    log(f"exported {onnx_path} {os.path.getsize(onnx_path)/1e6:.1f}MB")

    import onnx
    onnx.checker.check_model(onnx_path)
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    bgr = ew.load_bgr(os.path.join(args.cases, "synth", "screentone_s40.png"))
    mask = ew.load_gray(os.path.join(args.cases, "synth",
                                     "screentone_s40_mask_tight.png"))
    gt = ew.load_bgr(os.path.join(args.cases, "synth", "screentone.png"))
    canvas, mcanvas, geom = ew.prep_canvas(bgr, mask)
    img_np, mm_np = ew.canvas_tensors(canvas, mcanvas)
    ort_raw = sess.run(None, {"image": img_np, "mask": mm_np})[0]
    ort_mae = ew.synth_mae(ew.painted_from_raw(ort_raw, geom), gt, mask)
    rng = np.random.default_rng(0)
    img2 = rng.random((1, 3, 256, 320), dtype=np.float32)
    mm2 = (rng.random((1, 1, 256, 320)) > 0.7).astype(np.float32)
    out2 = sess.run(None, {"image": img2, "mask": mm2})[0]
    assert out2.shape == (1, 3, 256, 320), out2.shape
    result["onnx"] = {
        "file": "candidate.onnx",
        "bytes": os.path.getsize(onnx_path),
        "md5": md5_file(onnx_path),
        "s40_ort": ort_mae,
        "s40_torch": raw["screentone_s40"]["mae"],
        "dynamic_smoke": "pass",
        "ort_version": ort.__version__,
    }
    log(f"ONNX s40={ort_mae} torch s40={raw['screentone_s40']['mae']}")
    assert abs(ort_mae - raw["screentone_s40"]["mae"]) <= 0.5

    with open(os.path.join(args.out, "candidate.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    log("ALL DONE", json.dumps(result["raw_gate"]))


if __name__ == "__main__":
    main()
