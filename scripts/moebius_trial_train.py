#!/usr/bin/env python3
"""Moebius trial train — CPU speed probe (GitHub Actions runner).

DRAFT — prepared 2026-11-29, NOT yet pushed (blocked on execution-risk approval).

What it measures: seconds per optimizer step for a MINIMAL plain-diffusion
fine-tune of the Moebius student UNet on 512x512 (image, mask) pairs.
This is the loop a real manga-cleaning fine-tune would use — NOT the paper's
16-GPU multi-granularity distillation (train_distillation.py, which needs the
frozen PixelHacker teacher + DDP + GPU-oriented deps). The official script is
only INSPECTED here (its config + imports are printed); it is not executed.

Design: defensive probe. Every phase is timed and logged; a phase that fails
records the exact error and the script moves on. The script exits 0 whenever
timings were written, so the artifact always uploads.

Phases:
  0. Environment (CPUs, RAM, torch/diffusers versions, bf16 probe).
  1. Weights: snapshot_download hustvl/Moebius (pretrained UNet); VAE looked
     for inside that snapshot first, else stabilityai/sdxl-vae.
  2. Official-script inspection: print config/train_demo.sh + the import
     block of train_distillation.py (no execution).
  3. Minimal student-only loop (PRIMARY measurement): discover the UNet class
     from the cloned upstream tree, load VAE + UNet, random free-form masks,
     epsilon-prediction loss, AdamW, N steps, batch B. Per-phase timers
     (VAE encode / UNet forward / backward / optimizer step) + peak RSS.
"""
import argparse
import glob
import importlib
import importlib.util
import json
import os
import re
import resource
import sys
import time
import traceback
import types

import numpy as np


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 / 1024.0


def random_free_form_mask(rng, h=512, w=512):
    """One random free-form mask: a few overlapping ellipses/rects, like LaMa-style masks."""
    from PIL import Image, ImageDraw

    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    for _ in range(rng.integers(2, 6)):
        x0, y0 = int(rng.integers(0, w - 200)), int(rng.integers(0, h - 200))
        x1, y1 = x0 + int(rng.integers(60, 220)), y0 + int(rng.integers(60, 220))
        if rng.random() < 0.5:
            d.ellipse([x0, y0, x1, y1], fill=255)
        else:
            d.rectangle([x0, y0, x1, y1], fill=255)
    return np.asarray(m) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    timings = {"phases": {}, "step_times": [], "notes": []}
    t_all = time.time()

    import torch

    # ---- Phase 0: environment ----
    t0 = time.time()
    ncpu = os.cpu_count()
    with open("/proc/meminfo") as f:
        mem_kb = int([l for l in f if l.startswith("MemTotal")][0].split()[1])
    try:
        import diffusers

        diff_ver = diffusers.__version__
    except Exception as e:
        diff_ver = f"IMPORT FAILED: {e}"
    # bf16 probe on CPU
    try:
        a = torch.randn(64, 64, dtype=torch.bfloat16)
        b = torch.randn(64, 64, dtype=torch.bfloat16)
        _ = a @ b
        bf16_ok = True
    except Exception as e:
        bf16_ok = False
        timings["notes"].append(f"bf16 probe failed: {e}")
    dtype = torch.bfloat16 if bf16_ok else torch.float32
    timings["phases"]["env"] = {
        "seconds": round(time.time() - t0, 2),
        "cpu_count": ncpu,
        "mem_total_gb": round(mem_kb / 1024.0 / 1024.0, 2),
        "torch": torch.__version__,
        "diffusers": diff_ver,
        "bf16_ok": bf16_ok,
        "dtype": str(dtype),
    }
    log(f"ENV cpus={ncpu} mem={mem_kb / 1024 / 1024:.1f}GB torch={torch.__version__} "
        f"diffusers={diff_ver} bf16={bf16_ok} dtype={dtype}")

    # ---- Phase 1: weights ----
    t0 = time.time()
    try:
        from huggingface_hub import snapshot_download

        moebius_dir = snapshot_download("hustvl/Moebius")
        log(f"Moebius snapshot: {moebius_dir}")
        for root, _, files in os.walk(moebius_dir):
            for fn in files:
                log(f"  file: {os.path.relpath(os.path.join(root, fn), moebius_dir)} "
                    f"({os.path.getsize(os.path.join(root, fn))} bytes)")
        timings["phases"]["weights_moebius"] = {"seconds": round(time.time() - t0, 2), "dir": moebius_dir}
    except Exception:
        timings["phases"]["weights_moebius"] = {"seconds": round(time.time() - t0, 2), "error": traceback.format_exc()}
        log("Moebius weights download FAILED:\n" + traceback.format_exc())
        moebius_dir = None

    vae_dir = None
    if moebius_dir:
        t0 = time.time()
        # VAE may ship inside the Moebius snapshot or as a separate repo.
        cands = [os.path.join(moebius_dir, "vae"),
                 os.path.join(moebius_dir, "weight", "vae")]
        vae_dir = next((c for c in cands if os.path.exists(os.path.join(c, "config.json"))), None)
        if vae_dir is None:
            try:
                from huggingface_hub import snapshot_download

                vae_dir = snapshot_download("stabilityai/sdxl-vae")
                log(f"VAE from stabilityai/sdxl-vae: {vae_dir}")
            except Exception:
                timings["notes"].append("VAE download failed: " + traceback.format_exc()[-500:])
                vae_dir = None
        timings["phases"]["weights_vae"] = {"seconds": round(time.time() - t0, 2), "dir": vae_dir}
        log(f"VAE dir: {vae_dir}")

    # ---- Phase 2: official-script inspection (no execution) ----
    t0 = time.time()
    info = {}
    try:
        cfg = os.path.join(args.upstream, "config", "train_demo.sh")
        info["train_demo_sh"] = open(cfg).read()[:2000] if os.path.exists(cfg) else "MISSING"
        td = os.path.join(args.upstream, "train_distillation.py")
        if os.path.exists(td):
            src = open(td).read()
            imports = [l for l in src.splitlines() if l.startswith(("import ", "from "))][:30]
            info["train_distillation_imports"] = imports
            info["train_distillation_lines"] = len(src.splitlines())
        else:
            info["train_distillation.py"] = "MISSING"
        log("Official training script EXISTS (inspected, not executed). "
            "It needs DDP + the frozen PixelHacker teacher + GPU-oriented deps; "
            "the trial measures the minimal student-only loop instead.")
    except Exception:
        info["error"] = traceback.format_exc()
    timings["phases"]["official_inspection"] = {"seconds": round(time.time() - t0, 2), "info": info}

    # ---- Phase 3: minimal student-only loop (PRIMARY) ----
    t0 = time.time()
    phase3 = {"seconds": None, "steps_done": 0, "per_step": []}
    try:
        sys.path.insert(0, args.upstream)
        from diffusers import AutoencoderKL, DDPMScheduler

        # Discover the UNet class from the upstream tree.
        candidates = []
        for root, _, files in os.walk(args.upstream):
            if ".git" in root:
                continue
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                p = os.path.join(root, fn)
                src = open(p, errors="ignore").read()
                for m in re.finditer(r"^class\s+(\w+)\s*\(", src, re.M):
                    candidates.append((m.group(1), p))
        log(f"UNet-ish classes found: {candidates[:20]}")
        phase3["class_candidates"] = [c for c, _ in candidates[:20]]

        # VAE (Moebius uses scaling 0.13025, not SD's 0.18215).
        # FP32, not BF16: the VAE is frozen and only encodes (the official
        # mixed-precision setup keeps it FP32); BF16 VAE encode on this CPU
        # runner never returned in 90 min (run 8). UNet stays BF16.
        vae = AutoencoderKL.from_pretrained(vae_dir, torch_dtype=torch.float32)
        vae.config.scaling_factor = 0.13025
        vae.eval()
        for p in vae.parameters():
            p.requires_grad_(False)
        log("VAE loaded.")

        # UNet: try diffusers-style load from the pretrained dir first.
        unet_dir = None
        for cand in [os.path.join(moebius_dir, "pretrained"),
                     os.path.join(moebius_dir, "weight", "Moebius", "pretrained"),
                     moebius_dir]:
            if os.path.exists(os.path.join(cand, "diffusion_pytorch_model.bin")) or \
               os.path.exists(os.path.join(cand, "diffusion_pytorch_model.safetensors")):
                unet_dir = cand
                break
        log(f"UNet weight dir: {unet_dir}")
        unet = None
        last_err = None
        if unet_dir:
            # Try the repo's own model class (import by discovered module).
            # Run 46252708767: plain __import__ of the dotted path failed with
            # KeyError: 'model_lib' on the second candidate even though the
            # first one resolved the parent fine, so the loader now (a)
            # imports the parent packages explicitly first, and (b) falls back
            # to loading the file directly with the parent packages
            # synthesized in sys.modules. The lambda class is tried first
            # (its only blocker in run 46252708767 was missing einops).
            def _load_unet_class(rel, mod_path, cls_name):
                parts = rel.split(".")
                try:
                    for i in range(1, len(parts)):
                        importlib.import_module(".".join(parts[:i]))
                    return getattr(importlib.import_module(rel), cls_name)
                except Exception:
                    pass
                cur = args.upstream
                for i, part in enumerate(parts[:-1]):
                    cur = os.path.join(cur, part)
                    pkg = ".".join(parts[: i + 1])
                    if pkg not in sys.modules:
                        m = types.ModuleType(pkg)
                        m.__path__ = [cur]
                        sys.modules[pkg] = m
                spec = importlib.util.spec_from_file_location(rel, mod_path)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[rel] = mod
                spec.loader.exec_module(mod)
                return getattr(mod, cls_name)

            def _load_unet_manual(cls, unet_dir):
                # Moebius snapshot ships no config.json, so from_pretrained
                # cannot work: build the UNet from the upstream yaml config
                # (model_type must match the class) and load the state dict.
                import yaml

                cfg = None
                for yf in ("config/model_cfg/moebius.yaml",
                           "config/model_cfg/pixelhacker.yaml"):
                    yp = os.path.join(args.upstream, yf)
                    if not os.path.exists(yp):
                        continue
                    with open(yp) as f:
                        y = yaml.safe_load(f) or {}
                    m = y.get("model") or {}
                    if m.get("model_type") == cls.__name__:
                        cfg = {k: v for k, v in m.items() if k != "model_type"}
                        break
                if cfg is None:
                    raise RuntimeError(
                        f"no yaml config with model_type={cls.__name__} found")
                # The yaml does not set sample_size, but the lambda
                # cross-attention needs n=sample_size (latent 64x64 for a
                # 512x512 input); without it the lambda module asserts.
                cfg.setdefault("sample_size", 64)
                bin_path = next(
                    (os.path.join(unet_dir, fn) for fn in
                     ("diffusion_pytorch_model.bin",
                      "diffusion_pytorch_model.safetensors")
                     if os.path.exists(os.path.join(unet_dir, fn))),
                    None,
                )
                if bin_path is None:
                    raise RuntimeError("no diffusion_pytorch_model.* in " + unet_dir)
                inst = cls(**cfg)
                if bin_path.endswith(".safetensors"):
                    from safetensors.torch import load_file
                    sd = load_file(bin_path)
                else:
                    sd = torch.load(bin_path, map_location="cpu")
                # The checkpoint keys are wrapped: everything is prefixed
                # with "diff_model." (training-wrapper naming). Strip it.
                # "embedding_layer.weight" has no such prefix: it is the
                # RemovalModel wrapper's nn.Embedding(20, 3072) — the
                # source of encoder_hidden_states (see removal_model.py).
                sd = {k.removeprefix("diff_model."): v for k, v in sd.items()}
                missing, unexpected = inst.load_state_dict(sd, strict=False)
                log(f"manual load: missing={len(missing)} unexpected={len(unexpected)}")
                if missing:
                    log(f"  missing sample: {missing[:5]}")
                if unexpected:
                    log(f"  unexpected sample: {unexpected[:5]}")
                emb = None
                if "embedding_layer.weight" in sd:
                    n_emb = int(getattr(inst.config, "num_embeddings", 20))
                    e_dim = int(getattr(inst.config, "encoder_hid_dim", 3072))
                    emb = torch.nn.Embedding(n_emb, e_dim)
                    emb.load_state_dict({"weight": sd["embedding_layer.weight"]})
                    emb = emb.to(dtype)
                    log(f"embedding layer loaded: {tuple(emb.weight.shape)}")
                inst._trial_embedding = emb
                return inst.to(dtype)

            def _unet_priority(item):
                name = item[0].lower()
                if "lambda" in name:
                    return 0
                if "gla" in name:
                    return 1
                return 2

            unet_cands = sorted(
                [c for c in candidates
                 if "unet" in c[0].lower() or "moebius" in c[0].lower()],
                key=_unet_priority,
            )
            for cls_name, mod_path in unet_cands:
                try:
                    rel = os.path.relpath(mod_path, args.upstream).replace("/", ".").removesuffix(".py")
                    cls = _load_unet_class(rel, mod_path, cls_name)
                    log(f"Trying UNet class {rel}.{cls_name} ...")
                    # Try from_pretrained if it is a diffusers ModelMixin, else manual.
                    if hasattr(cls, "from_pretrained"):
                        try:
                            unet = cls.from_pretrained(unet_dir, torch_dtype=dtype)
                        except Exception as e:
                            # Moebius snapshot ships no config.json, so
                            # from_pretrained cannot work: build from the
                            # upstream yaml config and load the state dict.
                            log(f"  from_pretrained failed ({e}); trying manual load ...")
                            unet = _load_unet_manual(cls, unet_dir)
                    else:
                        raise RuntimeError("no from_pretrained; manual load not attempted for this class")
                    log(f"UNet loaded via {rel}.{cls_name}")
                    phase3["unet_class"] = f"{rel}.{cls_name}"
                    break
                except Exception as e:
                    last_err = traceback.format_exc()
                    phase3.setdefault("unet_class_errors", {})[cls_name] = str(e)[:300]
                    log(f"  {cls_name} failed: {e}")
            if unet is None:
                phase3["unet_load_error"] = (last_err or "no UNet class candidate worked")[-2000:]
                raise RuntimeError("Could not load Moebius UNet from discovered classes; see unet_load_error")
        else:
            raise RuntimeError("No diffusion_pytorch_model.* found under the Moebius snapshot")

        unet.train()
        opt = torch.optim.AdamW(unet.parameters(), lr=1e-4)
        sched = DDPMScheduler(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
                              beta_schedule="scaled_linear")

        from PIL import Image

        imgs = sorted(glob.glob(os.path.join(args.data, "*.jpg")))
        assert imgs, "no dataset images"
        log(f"Dataset: {imgs}")
        rng = np.random.default_rng(0)
        to_t = lambda arr: torch.from_numpy(np.asarray(arr, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)

        for step in range(args.steps):
            ts = {}
            t_step = time.time()
            batch_imgs, batch_masks = [], []
            for _ in range(args.batch):
                im = Image.open(imgs[step % len(imgs)]).convert("RGB")
                mask = random_free_form_mask(rng)
                batch_imgs.append(to_t(im))
                batch_masks.append(torch.from_numpy(mask.astype(np.float32)))
            x = torch.stack(batch_imgs)
            m = torch.stack(batch_masks)
            t1 = time.time()
            with torch.no_grad():
                t_enc = time.time()
                lat = vae.encode(x).latent_dist.sample() * 0.13025
                log(f"step {step + 1}: vae.encode#1 {round(time.time() - t_enc, 3)}s")
                lat = lat.to(dtype)
                masked = x * (1 - m[:, None])
                t_enc = time.time()
                masked_lat = vae.encode(masked).latent_dist.sample() * 0.13025
                log(f"step {step + 1}: vae.encode#2 {round(time.time() - t_enc, 3)}s")
                masked_lat = masked_lat.to(dtype)
                m_small = torch.nn.functional.interpolate(m[:, None], size=(64, 64), mode="nearest")
            ts["vae_encode"] = round(time.time() - t1, 3)
            log(f"step {step + 1}: vae_encode {ts['vae_encode']}s")
            t1 = time.time()
            noise = torch.randn_like(lat)
            timesteps = torch.randint(0, 1000, (args.batch,))
            noisy = sched.add_noise(lat, noise, timesteps)
            model_in = torch.cat([noisy, m_small.to(dtype), masked_lat], dim=1)
            # Official conditioning (removal_model.py + dataset.py): the
            # RemovalModel wrapper embeds input_ids range(num_embeddings//2)
            # (background task) into encoder_hidden_states (batch, 10, 3072);
            # the UNet forward REQUIRES it (cross-attention conditioning).
            emb = getattr(unet, "_trial_embedding", None)
            if emb is not None:
                ids = torch.arange(emb.num_embeddings // 2, dtype=torch.long)
                ehs = emb(ids).unsqueeze(0).expand(args.batch, -1, -1).to(dtype)
            else:
                ehs = torch.zeros(args.batch, 10, 3072, dtype=dtype)
            pred = unet(model_in, timesteps, encoder_hidden_states=ehs).sample
            loss = torch.nn.functional.mse_loss(pred.float(), noise.float())
            ts["unet_forward"] = round(time.time() - t1, 3)
            log(f"step {step + 1}: unet_forward {ts['unet_forward']}s")
            t1 = time.time()
            opt.zero_grad()
            loss.backward()
            ts["backward"] = round(time.time() - t1, 3)
            log(f"step {step + 1}: backward {ts['backward']}s")
            t1 = time.time()
            opt.step()
            ts["optimizer"] = round(time.time() - t1, 3)
            ts["total"] = round(time.time() - t_step, 3)
            ts["loss"] = round(float(loss), 4)
            ts["peak_rss_gb"] = round(peak_rss_gb(), 2)
            phase3["per_step"].append(ts)
            phase3["steps_done"] += 1
            log(f"step {step + 1}/{args.steps}: " + json.dumps(ts))
            # Incremental write: a timeout kill must not lose the steps
            # already measured. Overwritten again at the end.
            timings["phases"]["minimal_loop"] = phase3
            timings["total_seconds"] = round(time.time() - t_all, 2)
            with open(os.path.join(args.out, "timings.json"), "w") as f:
                json.dump(timings, f, indent=2)
    except Exception:
        phase3["error"] = traceback.format_exc()
        log("Minimal loop FAILED:\n" + traceback.format_exc())
    phase3["seconds"] = round(time.time() - t0, 2)
    timings["phases"]["minimal_loop"] = phase3

    timings["total_seconds"] = round(time.time() - t_all, 2)
    with open(os.path.join(args.out, "timings.json"), "w") as f:
        json.dump(timings, f, indent=2)
    log(f"DONE. timings written. total={timings['total_seconds']}s "
        f"steps_done={phase3.get('steps_done', 0)}")


if __name__ == "__main__":
    main()
