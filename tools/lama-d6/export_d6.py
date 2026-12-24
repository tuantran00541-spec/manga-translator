#!/usr/bin/env python3
"""Export a LaMa-D6 fine-tuned checkpoint to opset-18 ONNX.

Reuses export_winner.py's B-combo fold + FFT symbolics. Parity gates:
folded torch vs hooked torch maxdiff < 1e-5; ONNX vs folded torch
raw maxdiff < 0.02 (s40 case + dynamic 256x320 smoke). s40 MAE is
reported (no expected value -- the D6 arm is not the winner).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GT_DIR = os.path.join(os.path.dirname(HERE), "lama-github-train")
sys.path.insert(0, GT_DIR)


def log(*a):
    print(f"[export-d6 {time.strftime('%H:%M:%S')}]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="lama-manga-dynamic.onnx")
    ap.add_argument("--mapping", default=os.path.join(GT_DIR, "anon_mapping.json"))
    ap.add_argument("--lama-repo", default="lama-repo")
    ap.add_argument("--ckpt", required=True, help="lama-d6 checkpoint_latest.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="lama-d6-export")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    from train_lama import build_manga_torch
    from export_winner import (bcombo_map, canvas_tensors, export_onnx,
                               load_bgr, load_gray, load_sd, painted_from_raw,
                               prep_canvas, set_bcombo_hook, synth_mae)
    model = build_manga_torch(args.onnx, args.mapping, args.lama_repo)
    model.eval()
    raw_ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ck_config = raw_ck.get("config", {}) if isinstance(raw_ck, dict) else {}
    del raw_ck
    sd, step = load_sd(args.ckpt)
    # Learnable B-combo (roadmap stage 3): train installs a
    # LearnableChannelScale as act_g[1], so learned full-width vecs
    # live in the state_dict as "<ffc>.act_g.1.scale". They are not
    # in the fresh model's state_dict and would be dropped below --
    # collect them for the hooked parity run + ONNX fold.
    bcombo_vecs = {}
    for k, t in sd.items():
        if k.endswith(".act_g.1.scale"):
            bcombo_vecs[k[:-len(".act_g.1.scale")]] = \
                [float(x) for x in t.float().flatten()]
    if bcombo_vecs:
        log(f"learned bcombo vecs in ckpt: {len(bcombo_vecs)} blocks")
    msd = model.state_dict()
    n = 0
    with torch.no_grad():
        for k, t in sd.items():
            if k in msd and "num_batches_tracked" not in k:
                msd[k].copy_(t.float())
                n += 1
    log(f"loaded {n} tensors from {args.ckpt} (step={step})")
    del sd

    cases = os.path.join(GT_DIR, "eval_cases")
    bgr = load_bgr(os.path.join(cases, "synth", "screentone_s40.png"))
    mask = load_gray(os.path.join(cases, "synth", "screentone_s40_mask_tight.png"))
    gt = load_bgr(os.path.join(cases, "synth", "screentone.png"))
    canvas, mcanvas, geom = prep_canvas(bgr, mask)
    img_np, mm_np = canvas_tensors(canvas, mcanvas)
    img_t, mm_t = torch.from_numpy(img_np), torch.from_numpy(mm_np)
    x_t = torch.cat([img_t * (1.0 - mm_t), mm_t], dim=1)
    bmap = bcombo_map(os.path.join(cases, "bcombo_selectivity.csv"))
    handles = []
    if bcombo_vecs:
        sys.path.insert(0, HERE)
        from train_lama_d6 import install_learnable_bcombo
        params = install_learnable_bcombo(model, bmap, handles)
        mods = dict(model.named_modules())
        keys = [k for k in bmap if k in mods and hasattr(mods[k], "act_g")]
        assert len(keys) == len(params), "bcombo install/order mismatch"
        with torch.no_grad():
            for k, p in zip(keys, params):
                if k in bcombo_vecs:
                    p.copy_(torch.tensor(bcombo_vecs[k], dtype=torch.float32))
    else:
        set_bcombo_hook(model, bmap, True, handles)
    with torch.inference_mode():
        hooked_raw = model(x_t).numpy()
    torch_mae = synth_mae(painted_from_raw(hooked_raw, geom), gt, mask)
    log(f"torch(hooked) s40={torch_mae}")
    set_bcombo_hook(model, bmap, False, handles)
    if bcombo_vecs:
        # undo the Sequential wrap so export_onnx folds exactly once
        import torch.nn as nn
        for k in bmap:
            mod = model.get_submodule(k)
            if isinstance(mod.act_g, nn.Sequential) and len(mod.act_g) == 2:
                mod.act_g = mod.act_g[0]

    onnx_path = os.path.join(args.out, f"lama-d6-s{args.seed}-opset18.onnx")
    wrapper = export_onnx(model, bmap, onnx_path, opset=18,
                          bcombo_vecs=bcombo_vecs or None)
    log(f"exported {onnx_path} {os.path.getsize(onnx_path)/1e6:.1f}MB")
    with torch.inference_mode():
        folded_raw = wrapper(img_t, mm_t).numpy()
    fold_diff = float(np.abs(folded_raw - hooked_raw).max())
    log(f"folded vs hooked maxdiff={fold_diff:.3e}")
    assert fold_diff < 1e-5, "B-combo fold mismatch"

    import onnx
    onnx.checker.check_model(onnx_path)
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_raw = sess.run(None, {"image": img_np, "mask": mm_np})[0]
    ort_mae = synth_mae(painted_from_raw(ort_raw, geom), gt, mask)
    raw_max = float(np.abs(ort_raw - folded_raw).max())
    rng = np.random.default_rng(0)
    img2 = rng.random((1, 3, 256, 320), dtype=np.float32)
    mm2 = (rng.random((1, 1, 256, 320)) > 0.7).astype(np.float32)
    out2 = sess.run(None, {"image": img2, "mask": mm2})[0]
    with torch.inference_mode():
        ref2 = wrapper(torch.from_numpy(img2), torch.from_numpy(mm2)).numpy()
    dyn_max = float(np.abs(out2 - ref2).max())
    md5 = hashlib.md5(open(onnx_path, "rb").read()).hexdigest()
    parity = {"seed": args.seed, "ckpt_step": step, "torch_s40": torch_mae,
              "train_config": ck_config,
              "bcombo_vecs": bcombo_vecs or None,
              "onnx_s40": ort_mae, "fold_maxdiff": fold_diff,
              "onnx_vs_torch_raw_maxdiff": raw_max,
              "dynamic_256x320_maxdiff": dyn_max,
              "onnx_file": os.path.basename(onnx_path), "onnx_md5": md5}
    ok = raw_max < 0.02 and dyn_max < 0.02 and abs(ort_mae - torch_mae) <= 0.5
    parity["parity_pass"] = bool(ok)
    json.dump(parity, open(os.path.join(args.out, "parity.json"), "w"), indent=1)
    log(f"onnx s40={ort_mae} raw_max={raw_max:.3e} dyn={dyn_max:.3e} md5={md5}")
    log(f"PARITY {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
