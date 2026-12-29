#!/usr/bin/env python3
"""Moji RF-DETR light fine-tune (GitHub runner only, candidate only).

User order 2026-12-29: fine-tune Moji a little. Design (parent brief):
- 1-class `text` merged TIGHT labels: base kiuyha-sfx-hard-v4-geo-clean
  old positives + delta v3 added tight boxes (run 52334016600). Never
  5-class added-only (poison: unlabeled text everywhere), never raw Moji
  container boxes.
- Head surgery: Moji 5-class+bg head -> 1-class+bg. Text row = mean of the
  5 class rows, bg row = original bg row (class_embed + every
  enc_out_class_embed group). The rfdetr package's own head trim truncates
  rows [0:2] = bubble+box and loses bg, so surgery is done on the
  checkpoint file BEFORE train(); pretrain_weights then matches exactly.
  (train() restarts from pretrain_weights and discards in-memory weights,
  so in-memory surgery alone would silently not train Moji at all.)
- Encoder frozen truly: freeze_encoder=True (requires_grad=False, excluded
  from optimizer param groups) + lr_encoder=0. Projector/decoder/heads
  train at lr / lr*lr_component_decay.
- Smoke gate before train: strict load into 5-class, epoch0 parity vs the
  released ONNX on a known image, surgery tensor audit, category/head
  semantics, measured train-step timing batch2 @704/576/512, aug list
  (aug_config={} = no flips, no albumentations; multi_scale/scale_jitter
  off = direct square resize, same geometry as Moji inference).
- Recipe chosen deterministically from measured step time against a
  train-time budget; projected times for every arm are logged. No arm is
  dispatched projected to blow the 360m job cap.
- Eval same rig candidate vs original: val234 threshold sweep
  (pre-registered, before audit), audit371 whole+sliced, Wudang gate
  whole+sliced, CPU ms/page, val AP approx. Audit is diagnostic.

Subcommands: convert | smoke | train | export | eval | selftest
"""
import argparse, hashlib, json, math, os, random, shutil, statistics, sys, time
from collections import Counter, defaultdict
from pathlib import Path

LABELS5 = ["bubble", "box", "diegetic", "free", "sfx"]
BANNED_TOKENS = ("audit", "wudang", "7031f67e", "68c64ed5")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
# Recipe preference order: (dataset, resolution, epochs). Full first only if
# it truly fits; subset keeps native 704 geometry before any downscale.
ARMS = [("full", 704, 1), ("subset", 704, 2), ("subset", 704, 1),
        ("full", 576, 1), ("subset", 576, 2), ("subset", 512, 2),
        ("subset", 512, 1)]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1.0, ua)


def cover(inner, outer):
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1) / max(1.0, (inner[2] - inner[0]) * (inner[3] - inner[1]))


def chapter_of(name):
    return Path(name).stem.split("_")[0]


def size_bucket(box):
    m = max(box[2] - box[0], box[3] - box[1])
    return ("single_small" if m <= 64 else "small" if m <= 128
            else "medium" if m <= 256 else "large")


def list_images(data_dir, split):
    d = Path(data_dir) / "images" / split
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)


def read_yolo_labels(data_dir, split, stem, w, h):
    p = Path(data_dir) / "labels" / split / (stem + ".txt")
    boxes = []
    if p.exists():
        for line in p.read_text().splitlines():
            t = line.split()
            if len(t) >= 5:
                cx, cy, bw, bh = (float(x) for x in t[1:5])
                boxes.append([max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h),
                              min(float(w), (cx + bw / 2) * w), min(float(h), (cy + bh / 2) * h)])
    return boxes


def md5_of(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ convert
def cmd_convert(a):
    """YOLO base + delta -> COCO roboflow layout, full + touched-subset.

    full:   train = all base train crops (old+added labels) + HN crops
            (zero ann); valid = base val untouched (old labels only).
    subset: train = crops touched by delta added (ALL old+added labels on
            those crops, no unlabeled text) + HN crops; valid same.
    Images are symlinked (runner-local), HN crops copied from delta.
    """
    from PIL import Image
    data, delta, out = Path(a.data_dir), Path(a.delta), Path(a.out)
    d = json.loads((delta / "delta.json").read_text())
    added_by_image = defaultdict(list)
    for r in d["added"]:
        added_by_image[r["image"]].append(r)
    train_imgs, val_imgs = list_images(data, "train"), list_images(data, "val")
    train_names = {p.name for p in train_imgs}
    # Leak / provenance guards.
    assert all(n in train_names for n in added_by_image), "added image not in train"
    for p in train_imgs + val_imgs:
        assert not any(t in p.name.lower() for t in BANNED_TOKENS), p.name
    train_ch = {chapter_of(p.name) for p in train_imgs}
    val_ch = {chapter_of(p.name) for p in val_imgs}
    assert not (train_ch & val_ch), f"chapter leak {train_ch & val_ch}"
    assert not ({p.name for p in train_imgs} & {p.name for p in val_imgs})
    assert not ({md5_of(p) for p in train_imgs} & {md5_of(p) for p in val_imgs}), "hash leak"

    # Census: sizes + old labels per image (PIL header only).
    info = {}
    for split, imgs in (("train", train_imgs), ("val", val_imgs)):
        for p in imgs:
            with Image.open(p) as im:
                w, h = im.size
            info[p.name] = {"path": p, "split": split, "w": w, "h": h,
                            "old": read_yolo_labels(data, split, p.stem, w, h)}
    old_train = sum(len(info[p.name]["old"]) for p in train_imgs)
    old_val = sum(len(info[p.name]["old"]) for p in val_imgs)
    touched = sorted(added_by_image)
    hn = d["hn"]
    for r in hn:
        assert (delta / "hn" / r["file"]).exists(), r["file"]
        assert r["source_image"] in train_names

    def write_coco(root, split_name, entries):
        """entries: list of (src_path, file_name, w, h, [(box, origin)])."""
        sdir = root / split_name
        sdir.mkdir(parents=True, exist_ok=True)
        images, anns, aid = [], [], 1
        for iid, (src, fname, w, h, boxes) in enumerate(entries, 1):
            dst = sdir / fname
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            try:
                dst.symlink_to(Path(src).resolve())
            except OSError:
                shutil.copy(src, dst)
            images.append({"id": iid, "file_name": fname, "width": w, "height": h})
            for box, _origin in boxes:
                x1, y1, x2, y2 = box
                bw, bh = x2 - x1, y2 - y1
                assert bw >= 2 and bh >= 2 and 0 <= x1 < x2 <= w + 1 and 0 <= y1 < y2 <= h + 1, (fname, box, w, h)
                anns.append({"id": aid, "image_id": iid, "category_id": 1,
                             "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                             "area": round(bw * bh, 2), "iscrowd": 0})
                aid += 1
        coco = {"images": images, "annotations": anns,
                "categories": [{"id": 1, "name": "text", "supercategory": "text"}]}
        (sdir / "_annotations.coco.json").write_text(json.dumps(coco))
        return len(images), len(anns)

    def entries_for(names, with_added=True):
        out_e = []
        for name in names:
            inf = info[name]
            boxes = [(b, "old") for b in inf["old"]]
            if with_added:
                boxes += [(r["box"], "added:" + r["label"]) for r in added_by_image.get(name, [])]
            out_e.append((inf["path"], name, inf["w"], inf["h"], boxes))
        return out_e

    def hn_entries():
        out_e = []
        for r in hn:
            p = delta / "hn" / r["file"]
            with Image.open(p) as im:
                w, h = im.size
            out_e.append((p, r["file"], w, h, []))  # zero ann, by design
        return out_e

    val_entries = entries_for([p.name for p in val_imgs], with_added=False)
    full_train = entries_for([p.name for p in train_imgs]) + hn_entries()
    subset_train = entries_for(touched) + hn_entries()
    counts = {}
    for ds_name, tr in (("full", full_train), ("subset", subset_train)):
        root = out / ds_name
        counts[ds_name] = {"train": write_coco(root, "train", tr),
                           "valid": write_coco(root, "valid", val_entries)}
        # rfdetr roboflow layout also probes test/ in some paths; mirror valid
        # is NOT done (would fake a test set). Only train+valid written.

    # Stats: counts / class-origin / size / aspect.
    def box_stats(boxes):
        if not boxes:
            return {}
        ws = [b[2] - b[0] for b in boxes]; hs = [b[3] - b[1] for b in boxes]
        ars = [w / max(1.0, h) for w, h in zip(ws, hs)]
        return {"n": len(boxes), "w_med": round(statistics.median(ws), 1),
                "h_med": round(statistics.median(hs), 1),
                "aspect_med": round(statistics.median(ars), 3),
                "by_size": dict(Counter(size_bucket(b) for b in boxes)),
                "single_small": sum(1 for b in boxes if size_bucket(b) == "single_small")}

    old_boxes_all = [b for p in train_imgs for b in info[p.name]["old"]]
    added_boxes_all = [r["box"] for r in d["added"]]
    subset_old = [b for n in touched for b in info[n]["old"]]
    img_aspects = [info[p.name]["h"] / max(1, info[p.name]["w"]) for p in train_imgs]
    stats = {
        "base": {"train_images": len(train_imgs), "val_images": len(val_imgs),
                 "old_positives_train": old_train, "old_positives_val": old_val,
                 "train_chapters": len(train_ch), "val_chapters": len(val_ch)},
        "delta": {"added": len(d["added"]), "touched_images": len(touched),
                  "hn": len(hn),
                  "added_by_moji_class": dict(Counter(r["label"] for r in d["added"])),
                  "hn_by_moji_class": dict(Counter(r["label"] for r in hn))},
        "coco": {k: {"train_images": v["train"][0], "train_anns": v["train"][1],
                     "valid_images": v["valid"][0], "valid_anns": v["valid"][1]}
                 for k, v in counts.items()},
        "boxes_old_train": box_stats(old_boxes_all),
        "boxes_added": box_stats(added_boxes_all),
        "boxes_subset_old_on_touched": box_stats(subset_old),
        "train_image_h_over_w_median": round(statistics.median(img_aspects), 3),
        "leak": {"chapter_overlap": sorted(train_ch & val_ch), "filename_overlap": 0,
                 "content_hash_overlap": 0, "val_modified": False,
                 "banned_token_images": 0},
        "category": {"id": 1, "name": "text", "label_index_expected": 0},
    }
    # Hard gates against the brief's facts.
    assert len(train_imgs) == 4574 and len(val_imgs) == 234, stats["base"]
    assert old_train == 8309 and old_val == 347, stats["base"]
    assert len(d["added"]) == 1466 and len(touched) == 1188 and len(hn) == 128, stats["delta"]
    assert counts["full"]["train"] == (4574 + 128, 8309 + 1466), counts
    assert counts["valid" if False else "full"]["valid"] == (234, 347), counts
    assert counts["subset"]["train"][0] == 1188 + 128, counts
    assert counts["subset"]["train"][1] == len(subset_old) + 1466, counts

    # Overlay contact sheet: 12 touched crops, old=green added=red, + 4 HN.
    try:
        import cv2, numpy as np
        rng = random.Random(0)
        sample = rng.sample(touched, min(12, len(touched)))
        tiles = []
        for name in sample:
            inf = info[name]
            img = cv2.imread(str(inf["path"]))
            if img is None:
                continue
            for b in inf["old"]:
                cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), 3)
            for r in added_by_image[name]:
                b = r["box"]
                cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 3)
                cv2.putText(img, r["label"], (int(b[0]), max(16, int(b[1]) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            tiles.append(cv2.resize(img, (400, 400)))
        for r in hn[:4]:
            img = cv2.imread(str(delta / "hn" / r["file"]))
            if img is not None:
                cv2.putText(img, "HN " + r["label"], (8, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 220), 2)
                tiles.append(cv2.resize(img, (400, 400)))
        if tiles:
            cols = 4
            rows = math.ceil(len(tiles) / cols)
            sheet = np.zeros((rows * 400, cols * 400, 3), np.uint8)
            for i, t in enumerate(tiles):
                sheet[(i // cols) * 400:(i // cols + 1) * 400,
                      (i % cols) * 400:(i % cols + 1) * 400] = t
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "overlay_contact.jpg"), sheet,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            stats["overlay_tiles"] = len(tiles)
    except Exception as e:  # overlay is evidence, not a gate
        stats["overlay_error"] = repr(e)

    out.mkdir(parents=True, exist_ok=True)
    (out / "convert_stats.json").write_text(json.dumps(stats, indent=1))
    md = ["## Moji finetune converter stats (gate before train)", "",
          f"- base train/val {len(train_imgs)}/{len(val_imgs)}, old positives "
          f"{old_train}/{old_val}, chapters {len(train_ch)}/{len(val_ch)} overlap []",
          f"- delta added {len(d['added'])} over {len(touched)} touched crops, "
          f"HN {len(hn)} (zero ann); added by Moji class {stats['delta']['added_by_moji_class']}",
          f"- COCO full train {counts['full']['train']} valid {counts['full']['valid']}; "
          f"subset train {counts['subset']['train']} valid {counts['subset']['valid']}",
          f"- boxes old {stats['boxes_old_train']}",
          f"- boxes added {stats['boxes_added']}",
          f"- boxes subset-old-on-touched {stats['boxes_subset_old_on_touched']}",
          f"- train image h/w median {stats['train_image_h_over_w_median']} "
          f"(direct square resize, same as Moji inference geometry)",
          "- leak: chapter/filename/hash overlap 0, val untouched, banned tokens 0",
          "- category id=1 name=text -> label index 0 (rfdetr enumerate order)", ""]
    (out / "convert_stats.md").write_text("\n".join(md))
    print("\n".join(md), flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a").write("\n".join(md) + "\n")
    print("CONVERT GATE PASS", flush=True)


# -------------------------------------------------------------------- smoke
def _load_moji_state(path):
    import torch
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert isinstance(ckpt, dict) and "model" in ckpt, f"ckpt keys {list(ckpt) if isinstance(ckpt, dict) else type(ckpt)}"
    return ckpt["model"]


def _preprocess_bgr(img_bgr, res):
    import cv2, numpy as np
    rgb = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (res, res),
                     interpolation=cv2.INTER_LINEAR)
    x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    mean = np.array(MEAN, np.float32).reshape(1, 3, 1, 1)
    std = np.array(STD, np.float32).reshape(1, 3, 1, 1)
    return ((x - mean) / std).astype(np.float32)


def surgery_state(state):
    """5-class+bg -> 1-class+bg for class_embed + enc_out_class_embed.*.

    Text row = mean of 5 class rows; bg row = original last row. Every
    other tensor passed through untouched (audited by caller).
    """
    import torch
    out, changed = {}, []
    for k, v in state.items():
        if (k in ("class_embed.weight", "class_embed.bias")
                or (k.startswith("transformer.enc_out_class_embed.")
                    and k.rsplit(".", 1)[-1] in ("weight", "bias"))):
            assert v.shape[0] == 6, (k, v.shape)
            text_row = v[:5].mean(dim=0, keepdim=True)
            out[k] = torch.cat([text_row, v[5:6]], dim=0).contiguous()
            changed.append(k)
        else:
            out[k] = v
    assert "class_embed.weight" in changed and "class_embed.bias" in changed
    return out, changed


def cmd_smoke(a):
    import cv2, numpy as np, torch
    torch.set_num_threads(os.cpu_count() or 4)
    report = {"torch": torch.__version__, "cpus": os.cpu_count()}
    import rfdetr
    report["rfdetr"] = getattr(rfdetr, "__version__", "unknown")
    from rfdetr import RFDETRLarge

    state = _load_moji_state(a.ckpt)
    report["ckpt_tensors"] = len(state)
    report["class_embed_shape"] = list(state["class_embed.weight"].shape)
    report["enc_out_groups"] = len({k.split(".")[2] for k in state
                                    if k.startswith("transformer.enc_out_class_embed.")})
    report["query_rows"] = int(state["query_feat.weight"].shape[0])
    assert state["class_embed.weight"].shape[0] == 6

    # 1) Strict load into 5-class (pretrain_weights=None: no COCO download).
    m5 = RFDETRLarge(num_classes=5, pretrain_weights=None, resolution=704)
    inner5 = m5.model.model
    missing_unexpected = inner5.load_state_dict(state, strict=True)
    report["strict_load_5class"] = "PASS"
    n_params = sum(p.numel() for p in inner5.parameters())
    report["params"] = n_params
    print(f"SMOKE strict load PASS params={n_params/1e6:.2f}M "
          f"enc_groups={report['enc_out_groups']} query_rows={report['query_rows']}",
          flush=True)

    # 2) Epoch0 parity vs released ONNX on a known image (first val crop).
    import onnxruntime as ort
    img = cv2.imread(a.parity_image)
    assert img is not None, a.parity_image
    x = _preprocess_bgr(img, 704)
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(a.onnx, sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    t0 = time.perf_counter()
    onnx_out = sess.run(None, {in_name: x})
    report["onnx_forward_s"] = round(time.perf_counter() - t0, 3)
    dets_o = [o for o in onnx_out if o.shape[-1] == 4][0][0]
    logits_o = [o for o in onnx_out if o.shape[-1] == 6][0][0]
    inner5.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        out_t = inner5(torch.from_numpy(x))
        report["torch_forward_s"] = round(time.perf_counter() - t0, 3)
    dets_t = out_t["pred_boxes"][0].numpy()
    logits_t = out_t["pred_logits"][0].numpy()
    assert dets_t.shape == dets_o.shape and logits_t.shape == logits_o.shape, \
        (dets_t.shape, dets_o.shape, logits_t.shape, logits_o.shape)
    box_diff = float(np.abs(dets_t - dets_o).max())
    logit_diff = float(np.abs(logits_t - logits_o).max())
    probs_o = 1 / (1 + np.exp(-np.clip(logits_o[:, :5], -60, 60)))
    probs_t = 1 / (1 + np.exp(-np.clip(logits_t[:, :5], -60, 60)))
    top_o = np.argsort(-probs_o.max(1))[:10]
    report["parity"] = {"image": a.parity_image, "max_box_diff": box_diff,
                        "max_logit_diff": logit_diff,
                        "top10_score_onnx": [round(float(probs_o[i].max()), 4) for i in top_o],
                        "top10_score_torch": [round(float(probs_t[i].max()), 4) for i in top_o]}
    print(f"SMOKE parity max_box_diff={box_diff:.2e} max_logit_diff={logit_diff:.2e} "
          f"onnx_fwd={report['onnx_forward_s']}s torch_fwd={report['torch_forward_s']}s",
          flush=True)
    assert box_diff < 1e-3 and logit_diff < 1e-2, report["parity"]
    del m5, inner5

    # 3) Head surgery -> 1-class checkpoint file + tensor audit.
    new_state, changed = surgery_state(state)
    for k, v in state.items():
        if k not in changed:
            assert new_state[k] is v or torch.equal(new_state[k], v), k
    for k in changed:
        assert torch.equal(new_state[k][1], state[k][5]), k  # bg preserved
        assert torch.allclose(new_state[k][0], state[k][:5].mean(0)), k
    report["surgery_changed_tensors"] = changed
    Path(a.surgery_out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": new_state}, a.surgery_out)
    # Strict load surgery into 1-class frozen-encoder model.
    m1 = RFDETRLarge(num_classes=1, pretrain_weights=None, resolution=704,
                     freeze_encoder=True)
    inner1 = m1.model.model
    inner1.load_state_dict(new_state, strict=True)
    report["strict_load_1class_surgery"] = "PASS"
    enc = [(n, p) for n, p in inner1.named_parameters() if ".encoder." in n]
    proj = [(n, p) for n, p in inner1.named_parameters() if "projector" in n]
    report["encoder_params"] = sum(p.numel() for _, p in enc)
    report["encoder_trainable"] = sum(p.numel() for _, p in enc if p.requires_grad)
    report["projector_params"] = sum(p.numel() for _, p in proj)
    report["projector_trainable"] = sum(p.numel() for _, p in proj if p.requires_grad)
    report["trainable_total"] = sum(p.numel() for p in inner1.parameters() if p.requires_grad)
    assert report["encoder_trainable"] == 0, "encoder not truly frozen"
    print(f"SMOKE surgery PASS changed={len(changed)} tensors; encoder "
          f"{report['encoder_params']/1e6:.1f}M frozen, projector "
          f"{report['projector_trainable']/1e6:.2f}M trainable, total trainable "
          f"{report['trainable_total']/1e6:.2f}M", flush=True)

    # 4) Category/head semantics: COCO id1 -> label0; head rows [text, bg].
    report["head_semantics"] = {"num_classes": 1, "class_embed_rows": 2,
                                "row0": "text (mean of bubble/box/diegetic/free/sfx)",
                                "row1": "background (original bg row)",
                                "coco_category_id": 1, "label_index": 0}
    report["aug"] = {"aug_config": {}, "flips": "none (aug_config={} disables "
                     "default flips + albumentations)", "multi_scale": False,
                     "scale_jitter": False,
                     "resize": "direct square to resolution (Moji inference geometry)"}

    # 5) Measured train-step timing batch2 @704/576/512 (real criterion,
    #    train mode = group_detr query groups, frozen encoder).
    from rfdetr.config import TrainConfig
    from rfdetr.models.lwdetr import build_criterion_from_config
    timings = {}
    for res in (704, 576, 512):
        # positional_encoding_size pinned to Moji's 44 so strict load works
        # at every timing resolution (train() itself interpolates PE when
        # resolution<704 via load_pretrain_weights; step cost is the same).
        m = RFDETRLarge(num_classes=1, pretrain_weights=None, resolution=res,
                        positional_encoding_size=44, freeze_encoder=True)
        inner = m.model.model
        inner.load_state_dict(new_state, strict=True)
        inner.train()
        tc = TrainConfig(dataset_dir=".", epochs=1, batch_size=2,
                         lr=a.lr, lr_encoder=0.0)
        criterion, _ = build_criterion_from_config(m.model_config, tc)
        criterion.train()
        opt = torch.optim.AdamW([p for p in inner.parameters() if p.requires_grad],
                                lr=a.lr)
        rng = torch.Generator().manual_seed(0)
        steps = []
        for step in range(4):  # step0 = warmup, discarded
            x = torch.randn(2, 3, res, res, generator=rng)
            targets = [{"labels": torch.zeros(3, dtype=torch.int64),
                        "boxes": torch.rand(3, 4, generator=rng).clamp(0.05, 0.95)}
                       for _ in range(2)]
            t0 = time.perf_counter()
            out = inner(x)
            losses = criterion(out, targets)
            loss = sum(losses[k] for k in losses if k.startswith("loss_"))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            dt = time.perf_counter() - t0
            if step > 0:
                steps.append(dt)
            print(f"SMOKE timing res={res} step={step} {dt:.2f}s "
                  f"loss={float(loss):.3f}", flush=True)
        timings[res] = {"step_s_median": round(statistics.median(steps), 3),
                        "steps_s": [round(s, 3) for s in steps]}
        del m, inner, criterion, opt
    report["timing_batch2"] = timings

    # 6) Deterministic recipe choice vs train budget.
    stats = json.loads(Path(a.convert_stats).read_text())
    n_full = stats["coco"]["full"]["train_images"]
    n_subset = stats["coco"]["subset"]["train_images"]
    n_val = stats["coco"]["full"]["valid_images"]
    projections = []
    for ds, res, epochs in ARMS:
        n = n_full if ds == "full" else n_subset
        steps_per_epoch = math.ceil(n / 2)
        # +25% overhead: dataloader/aug-less resize, EMA, val eval per epoch
        # (val fwd ~ n_val/2 steps at ~0.4x train step), checkpoint writes.
        proj_min = steps_per_epoch * epochs * timings[res]["step_s_median"] * 1.25 / 60
        projections.append({"dataset": ds, "resolution": res, "epochs": epochs,
                            "train_images": n, "steps_per_epoch": steps_per_epoch,
                            "projected_train_min": round(proj_min, 1),
                            "fits_budget": proj_min <= a.budget_min})
    chosen = next((p for p in projections if p["fits_budget"]), None)
    report["projections"] = projections
    report["budget_min"] = a.budget_min
    report["chosen"] = chosen
    for p in projections:
        print(f"SMOKE projection {p['dataset']}@{p['resolution']}x{p['epochs']}ep "
              f"steps/ep={p['steps_per_epoch']} projected={p['projected_train_min']}m "
              f"fits={p['fits_budget']}", flush=True)
    assert chosen is not None, "no arm fits budget; refusing to dispatch a timeout"
    print(f"SMOKE CHOSEN {chosen['dataset']}@{chosen['resolution']} "
          f"x{chosen['epochs']}ep projected {chosen['projected_train_min']}m "
          f"(budget {a.budget_min}m)", flush=True)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, indent=1))
    # Machine-readable choice for the workflow shell.
    Path(a.report).with_suffix(".env").write_text(
        f"CHOSEN_DATASET={chosen['dataset']}\nCHOSEN_RES={chosen['resolution']}\n"
        f"CHOSEN_EPOCHS={chosen['epochs']}\n")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a").write(
            f"\n## Moji finetune smoke\n- strict load 5-class + surgery 1-class PASS; "
            f"parity box_diff {box_diff:.2e} logit_diff {logit_diff:.2e}\n"
            f"- timing batch2 step median: " +
            ", ".join(f"{r}px {timings[r]['step_s_median']}s" for r in timings) +
            f"\n- chosen: {chosen['dataset']}@{chosen['resolution']} "
            f"x{chosen['epochs']}ep projected {chosen['projected_train_min']}m "
            f"/ budget {a.budget_min}m\n")
    print("SMOKE GATE PASS", flush=True)


# -------------------------------------------------------------------- train
def cmd_train(a):
    import torch
    torch.set_num_threads(os.cpu_count() or 4)
    from rfdetr import RFDETRLarge
    # pretrain_weights = surgery checkpoint: train() rebuilds from this file,
    # so Moji weights (not COCO, not random) are the start. freeze_encoder
    # is a model-config field and survives the rebuild.
    # absolute: rfdetr resolves relative pretrain paths into its cache dir
    model = RFDETRLarge(num_classes=1, pretrain_weights=str(Path(a.surgery_ckpt).resolve()),
                        resolution=a.resolution, freeze_encoder=True)
    t0 = time.perf_counter()
    model.train(
        resolution=a.resolution,
        dataset_dir=a.dataset_dir,
        dataset_file="roboflow",
        output_dir=a.output_dir,
        epochs=a.epochs,
        batch_size=2,
        grad_accum_steps=4,          # effective batch 8
        lr=a.lr,
        lr_encoder=0.0,              # encoder frozen anyway; belt+braces
        lr_component_decay=0.7,      # decoder lr = 0.7*lr (package default)
        lr_vit_layer_decay=0.8,
        weight_decay=1e-4,
        warmup_epochs=0.25,
        checkpoint_interval=1,       # checkpoint each epoch
        eval_interval=1,
        use_ema=True,
        ema_decay=0.993,
        aug_config={},               # no flips, no albumentations
        multi_scale=False,
        scale_jitter=False,
        square_resize_div_64=True,
        num_workers=2,
        class_names=["text"],
        progress_bar=None,
        tensorboard=False,
        run_test=False,
        notes={"experiment": "moji-finetune-20261229", "candidate_only": True,
               "dataset": a.dataset_dir, "resolution": a.resolution,
               "epochs": a.epochs, "lr": a.lr, "freeze_encoder": True},
    )
    dt = (time.perf_counter() - t0) / 60
    print(f"TRAIN DONE in {dt:.1f}m; output_dir contents:", flush=True)
    for p in sorted(Path(a.output_dir).rglob("*")):
        if p.is_file():
            print(f"  {p} {p.stat().st_size/1e6:.1f}MB", flush=True)


def cmd_export(a):
    """Export a trained checkpoint to ONNX (fp16 off) + parity vs torch."""
    import cv2, numpy as np, torch
    torch.set_num_threads(os.cpu_count() or 4)
    from rfdetr import RFDETRLarge
    state = _load_moji_state(a.ckpt) if a.ckpt.endswith(".pth") else None
    if state is None:  # PTL .ckpt
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", {})
        state = {k.removeprefix("model."): v for k, v in sd.items()
                 if k.startswith("model.")}
    assert state and state["class_embed.weight"].shape[0] == 2, \
        state["class_embed.weight"].shape if state else None
    # Save normalized {"model":...} so pretrain load is exact-shape.
    norm = Path(a.out_onnx).with_suffix(".norm.pth")
    norm.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state}, norm)
    model = RFDETRLarge(num_classes=1, pretrain_weights=str(norm.resolve()),
                        resolution=a.resolution)
    out_dir = Path(a.out_onnx).parent / ("export_" + Path(a.out_onnx).stem)
    exported = model.export(output_dir=str(out_dir), format="onnx",
                            opset_version=17, fp16=False,
                            shape=(a.resolution, a.resolution),
                            output_name=Path(a.out_onnx).name)
    exported = Path(exported)
    if not exported.exists():  # find whatever it wrote
        cands = sorted(out_dir.rglob("*.onnx"))
        assert cands, f"export wrote nothing under {out_dir}"
        exported = cands[0]
    shutil.copy(exported, a.out_onnx)
    print(f"EXPORT {a.ckpt} -> {a.out_onnx} ({Path(a.out_onnx).stat().st_size/1e6:.1f}MB)",
          flush=True)
    # ONNX vs torch parity on parity image.
    import onnxruntime as ort
    img = cv2.imread(a.parity_image)
    x = _preprocess_bgr(img, a.resolution)
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(a.out_onnx, sess_options=so,
                                providers=["CPUExecutionProvider"])
    outs = sess.run(None, {sess.get_inputs()[0].name: x})
    print("EXPORT onnx outputs:", [(o.name, list(o.shape)) for o in sess.get_outputs()],
          flush=True)
    dets_o = [o for o in outs if o.shape[-1] == 4][0][0]
    logits_o = [o for o in outs if o.shape[-1] != 4][0][0]
    inner = model.model.model
    inner.eval()
    with torch.no_grad():
        out_t = inner(torch.from_numpy(x))
    dets_t, logits_t = out_t["pred_boxes"][0].numpy(), out_t["pred_logits"][0].numpy()
    print(f"EXPORT parity shapes dets {dets_o.shape} vs {dets_t.shape}, "
          f"logits {logits_o.shape} vs {logits_t.shape}; "
          f"max_box_diff={float(np.abs(dets_o-dets_t).max()):.2e} "
          f"max_logit_diff={float(np.abs(logits_o-logits_t).max()):.2e}", flush=True)
    assert dets_o.shape == dets_t.shape and logits_o.shape == logits_t.shape
    assert float(np.abs(dets_o - dets_t).max()) < 1e-3


# --------------------------------------------------------------------- eval
class OnnxDetector:
    """Moji-style ONNX: input [1,3,R,R], dets cxcywh-norm, logits [300,C+1].

    Score = max sigmoid over non-bg columns. Direct square resize,
    ImageNet norm (Moji preprocessing contract).
    """

    def __init__(self, path):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), sess_options=so,
                                         providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.res = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 704
        self.path = str(path)
        self.forward_s = []

    def raw(self, img_bgr, thresh):
        import numpy as np
        h, w = img_bgr.shape[:2]
        x = _preprocess_bgr(img_bgr, self.res)
        t0 = time.perf_counter()
        outs = self.sess.run(None, {self.input_name: x})
        self.forward_s.append(time.perf_counter() - t0)
        dets = [o for o in outs if o.shape[-1] == 4][0][0]
        logits = [o for o in outs if o.shape[-1] != 4][0][0]
        probs = 1 / (1 + np.exp(-np.clip(logits[:, :-1], -60, 60)))
        scores = probs.max(axis=1)
        out = []
        for i in range(dets.shape[0]):
            s = float(scores[i])
            if s < thresh:
                continue
            cx, cy, bw, bh = (float(v) for v in dets[i])
            box = [max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h),
                   min(float(w), (cx + bw / 2) * w), min(float(h), (cy + bh / 2) * h)]
            if box[2] - box[0] >= 4 and box[3] - box[1] >= 4:
                out.append({"box": box, "score": s})
        return out

    def whole(self, img_bgr, thresh):
        return self._nms(self.raw(img_bgr, thresh))

    def sliced(self, img_bgr, thresh):
        """Prior rig geometry: window max(900, W*4/3), 25% overlap, NMS 0.60."""
        h, w = img_bgr.shape[:2]
        win = max(900, w * 4 // 3); step = int(win * 0.75)
        if h <= win:
            spans = [(0, h)]
        else:
            ys = list(range(0, h - win + 1, step))
            if ys[-1] != h - win:
                ys.append(h - win)
            spans = [(y, y + win) for y in ys]
        cand = []
        for y1, y2 in spans:
            for d in self.raw(img_bgr[y1:y2], thresh):
                b = d["box"]
                cand.append({"box": [b[0], b[1] + y1, b[2], b[3] + y1],
                             "score": d["score"]})
        return self._nms(cand), len(spans)

    @staticmethod
    def _nms(cand, thresh=0.60):
        cand = sorted(cand, key=lambda d: -d["score"])
        kept = []
        for d in cand:
            if all(iou(d["box"], k["box"]) < thresh for k in kept):
                kept.append(d)
        return kept


def match_metrics(pages):
    """pages: list of {gt:[{box,type}], preds:[{box,score}]} (one mode).

    matched GT: greedy by pred score, IoU>=0.5, one-to-one.
    covered GT: any pred covers >=50% of GT area (container metric).
    precision: matched preds / total preds. area_ratio: pred/GT on matches.
    """
    gt_total = matched = covered = pred_total = matched_preds = 0
    by_type = defaultdict(lambda: [0, 0, 0])  # type -> [gt, matched, covered]
    ratios = []
    for pg in pages:
        gt, preds = pg["gt"], sorted(pg["preds"], key=lambda d: -d["score"])
        gt_total += len(gt); pred_total += len(preds)
        used = set()
        for p in preds:
            best, best_iou = None, 0.5
            for gi, g in enumerate(gt):
                if gi in used:
                    continue
                v = iou(p["box"], g["box"])
                if v >= best_iou:
                    best, best_iou = gi, v
            if best is not None:
                used.add(best); matched_preds += 1
                g = gt[best]
                ratios.append(((p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1]))
                              / max(1.0, (g["box"][2] - g["box"][0]) * (g["box"][3] - g["box"][1])))
        for gi, g in enumerate(gt):
            t = g.get("type", "other")
            by_type[t][0] += 1
            if gi in used:
                matched += 1; by_type[t][1] += 1
            if any(cover(g["box"], p["box"]) >= 0.5 for p in preds):
                covered += 1; by_type[t][2] += 1
    ss = [by_type[t] for t in ("single", "small") if t in by_type]
    return {
        "gt": gt_total, "matched": matched, "covered": covered,
        "preds": pred_total, "matched_preds": matched_preds,
        "precision": round(matched_preds / max(1, pred_total), 4),
        "recall_matched": round(matched / max(1, gt_total), 4),
        "area_ratio_median": round(statistics.median(ratios), 3) if ratios else None,
        "by_type": {t: {"gt": v[0], "matched": v[1], "covered": v[2]}
                    for t, v in sorted(by_type.items())},
        "sfx": by_type.get("sfx", [0, 0, 0])[1:],
        "sfx_gt": by_type.get("sfx", [0, 0, 0])[0],
        "dialogue": by_type.get("dialogue", [0, 0, 0])[1:],
        "dialogue_gt": by_type.get("dialogue", [0, 0, 0])[0],
        "single_small_matched": sum(v[1] for v in ss),
        "single_small_gt": sum(v[0] for v in ss),
        "unseen_fp": pred_total - matched_preds,
    }


def ap_at_iou(pages, iou_thresh):
    """COCO-style 101-point interpolated AP, single class, greedy matching."""
    ranked = []
    gt_total = 0
    for pi, pg in enumerate(pages):
        gt_total += len(pg["gt"])
        for p in pg["preds"]:
            ranked.append((p["score"], pi, p["box"]))
    ranked.sort(key=lambda r: -r[0])
    used = [set() for _ in pages]
    tp, fp = [], []
    for _s, pi, box in ranked:
        best, best_iou = None, iou_thresh
        for gi, g in enumerate(pages[pi]["gt"]):
            if gi in used[pi]:
                continue
            v = iou(box, g["box"])
            if v >= best_iou:
                best, best_iou = gi, v
        if best is not None:
            used[pi].add(best); tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)
    if gt_total == 0 or not ranked:
        return 0.0
    rec, prec, ctp, cfp = [], [], 0, 0
    for t, f in zip(tp, fp):
        ctp += t; cfp += f
        rec.append(ctp / gt_total); prec.append(ctp / (ctp + cfp))
    ap = 0.0
    for r in [i / 100 for i in range(101)]:
        ap += max([p for rr, p in zip(rec, prec) if rr >= r], default=0.0) / 101
    return round(ap, 4)


def cmd_eval(a):
    import cv2
    pack = Path(a.pack)
    cand = OnnxDetector(a.candidate_onnx)
    orig = OnnxDetector(a.orig_onnx)
    models = {"candidate": cand, "orig": orig}
    report = {"candidate_onnx": a.candidate_onnx, "orig_onnx": a.orig_onnx,
              "candidate_res": cand.res, "orig_res": orig.res}

    # ---- val234: threshold sweep (pre-registered BEFORE audit) + AP.
    val_coco = json.loads((Path(a.val_coco_dir) / "_annotations.coco.json").read_text())
    anns_by_img = defaultdict(list)
    for ann in val_coco["annotations"]:
        x, y, w, h = ann["bbox"]
        anns_by_img[ann["image_id"]].append({"box": [x, y, x + w, y + h], "type": "text"})
    val_pages = []
    for im in val_coco["images"]:
        img = cv2.imread(str(Path(a.val_coco_dir) / im["file_name"]))
        assert img is not None, im["file_name"]
        val_pages.append({"img": img, "gt": anns_by_img[im["id"]]})
    assert len(val_pages) == 234 and sum(len(p["gt"]) for p in val_pages) == 347
    thresholds = {}
    for name, det in models.items():
        # cache low-threshold preds once, sweep by filtering
        cache = [det.whole(p["img"], 0.05) for p in val_pages]
        sweep = []
        for th in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
            pages = [{"gt": p["gt"],
                      "preds": [d for d in c if d["score"] >= th]}
                     for p, c in zip(val_pages, cache)]
            m = match_metrics(pages)
            prec, rec = m["precision"], m["recall_matched"]
            f1 = 2 * prec * rec / max(1e-9, prec + rec)
            sweep.append({"thresh": th, "precision": prec, "recall": rec,
                          "f1": round(f1, 4), "matched": m["matched"],
                          "preds": m["preds"]})
        best = max(sweep, key=lambda s: s["f1"])
        thresholds[name] = best["thresh"]
        pages05 = [{"gt": p["gt"], "preds": c} for p, c in zip(val_pages, cache)]
        report[f"val_{name}"] = {
            "sweep": sweep, "chosen_thresh": best["thresh"],
            "ap50_approx": ap_at_iou(pages05, 0.5),
            "ap50_95_approx": round(statistics.mean(
                [ap_at_iou(pages05, t) for t in
                 [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]]), 4)}
        print(f"EVAL val {name}: thresh={best['thresh']} F1={best['f1']} "
              f"AP50~{report[f'val_{name}']['ap50_approx']} "
              f"AP50:95~{report[f'val_{name}']['ap50_95_approx']}", flush=True)
    report["thresholds_preregistered_from_val"] = thresholds

    # ---- audit371 whole + sliced, both models, val-chosen thresholds.
    audit = []
    for gf in sorted((pack / "audit" / "gt").glob("*.json")):
        g = json.loads(gf.read_text())
        img = cv2.imread(str(pack / "audit" / "pages" / g["page"]))
        assert img is not None, g["page"]
        gt = [{"box": [b["x1"], b["y1"], b["x2"], b["y2"]], "type": b.get("type", "other")}
              for b in g["boxes"]]
        audit.append({"page": g["page"], "img": img, "gt": gt})
    assert sum(len(p["gt"]) for p in audit) == 371
    for name, det in models.items():
        th = thresholds[name]
        for mode in ("whole", "sliced"):
            pages, t0 = [], time.perf_counter()
            for p in audit:
                if mode == "whole":
                    preds = det.whole(p["img"], th)
                else:
                    preds, _ = det.sliced(p["img"], th)
                pages.append({"gt": p["gt"], "preds": preds})
            dt = time.perf_counter() - t0
            m = match_metrics(pages)
            m["cpu_ms_per_page"] = round(dt * 1000 / len(audit), 1)
            m["thresh"] = th
            report[f"audit_{mode}_{name}"] = m
            print(f"EVAL audit {mode} {name}: matched {m['matched']}/371 "
                  f"covered {m['covered']} precision {m['precision']} "
                  f"sfx {m['sfx']}/{m['sfx_gt']} dialogue {m['dialogue']}/{m['dialogue_gt']} "
                  f"single_small {m['single_small_matched']}/{m['single_small_gt']} "
                  f"area_med {m['area_ratio_median']} unseen_fp {m['unseen_fp']} "
                  f"{m['cpu_ms_per_page']}ms/page", flush=True)

    # ---- Wudang gate 6, whole + sliced on gate slices.
    instances = json.loads((pack / "wudang" / "wudang_instances.json").read_text())
    gate = [x for x in instances if x["split"] == "gate"]
    assert len(gate) == 6
    slices = {}
    for x in gate:
        if x["slice"] not in slices:
            img = cv2.imread(str(pack / "wudang" / "slices" / (x["slice"] + ".png")))
            assert img is not None, x["slice"]
            slices[x["slice"]] = img
    for name, det in models.items():
        th = thresholds[name]
        for mode in ("whole", "sliced"):
            pages = []
            for sl, img in slices.items():
                gt = [{"box": x["box"], "type": x["disease"]}
                      for x in gate if x["slice"] == sl]
                preds = det.whole(img, th) if mode == "whole" else det.sliced(img, th)[0]
                pages.append({"gt": gt, "preds": preds})
            m = match_metrics(pages)
            report[f"wudang_{mode}_{name}"] = m
            print(f"EVAL wudang {mode} {name}: matched {m['matched']}/6 "
                  f"covered {m['covered']}/6 preds {m['preds']} "
                  f"precision {m['precision']}", flush=True)

    for name, det in models.items():
        report[f"forward_ms_median_{name}"] = round(
            statistics.median(det.forward_s) * 1000, 1) if det.forward_s else None

    # ---- Bars (brief): Wudang>=4/6, single/small>0, precision>0.174 at
    # matched>=orig (sliced audit, same rig), area median near 1.
    cs, os_ = report["audit_sliced_candidate"], report["audit_sliced_orig"]
    bars = {
        "wudang_sliced_ge_4of6": report["wudang_sliced_candidate"]["matched"] >= 4,
        "wudang_whole_ge_4of6": report["wudang_whole_candidate"]["matched"] >= 4,
        "single_small_gt_0": cs["single_small_matched"] > 0,
        "precision_gt_0.174": cs["precision"] > 0.174,
        "matched_ge_orig_sliced": cs["matched"] >= os_["matched"],
        "area_median_near_1_0.7_1.4": bool(cs["area_ratio_median"]
                                           and 0.7 <= cs["area_ratio_median"] <= 1.4),
    }
    bars["all"] = all(bars.values())
    report["bars"] = bars
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, indent=1))
    md = ["## Moji finetune eval (candidate vs orig, same rig)", "",
          f"- thresholds from val234 sweep (pre-registered): {thresholds}; "
          f"val AP50~ cand {report['val_candidate']['ap50_approx']} vs orig "
          f"{report['val_orig']['ap50_approx']}; AP50:95~ cand "
          f"{report['val_candidate']['ap50_95_approx']} vs orig "
          f"{report['val_orig']['ap50_95_approx']}",
          f"- audit371 sliced cand: matched {cs['matched']} covered {cs['covered']} "
          f"precision {cs['precision']} sfx {cs['sfx']}/{cs['sfx_gt']} dialogue "
          f"{cs['dialogue']}/{cs['dialogue_gt']} single/small "
          f"{cs['single_small_matched']}/{cs['single_small_gt']} area_med "
          f"{cs['area_ratio_median']} unseen_fp {cs['unseen_fp']} "
          f"{cs['cpu_ms_per_page']}ms/page",
          f"- audit371 sliced orig: matched {os_['matched']} covered {os_['covered']} "
          f"precision {os_['precision']} sfx {os_['sfx']}/{os_['sfx_gt']} dialogue "
          f"{os_['dialogue']}/{os_['dialogue_gt']} single/small "
          f"{os_['single_small_matched']}/{os_['single_small_gt']} area_med "
          f"{os_['area_ratio_median']} unseen_fp {os_['unseen_fp']} "
          f"{os_['cpu_ms_per_page']}ms/page",
          f"- audit371 whole cand matched {report['audit_whole_candidate']['matched']} "
          f"precision {report['audit_whole_candidate']['precision']}; orig matched "
          f"{report['audit_whole_orig']['matched']} precision "
          f"{report['audit_whole_orig']['precision']}",
          f"- Wudang gate cand sliced {report['wudang_sliced_candidate']['matched']}/6 "
          f"(covered {report['wudang_sliced_candidate']['covered']}/6) whole "
          f"{report['wudang_whole_candidate']['matched']}/6; orig sliced "
          f"{report['wudang_sliced_orig']['matched']}/6 whole "
          f"{report['wudang_whole_orig']['matched']}/6",
          f"- bars: {bars}", ""]
    Path(a.report).with_suffix(".md").write_text("\n".join(md))
    print("\n".join(md), flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a").write("\n".join(md) + "\n")
    print("EVAL DONE (bars are diagnostic, candidate only)", flush=True)


# ----------------------------------------------------------------- selftest
def cmd_selftest(a):
    assert abs(iou([0, 0, 10, 10], [0, 0, 10, 10]) - 1) < 1e-9
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0
    assert cover([2, 2, 8, 8], [0, 0, 10, 10]) == 1
    assert cover([0, 0, 10, 10], [0, 0, 20, 20]) == 1  # container covers GT
    assert size_bucket([0, 0, 40, 20]) == "single_small"
    assert chapter_of("abc123_001_box_x_1_2.jpg") == "abc123"
    # match_metrics: container pred covers but does not match (IoU<0.5)
    pages = [{"gt": [{"box": [40, 40, 60, 60], "type": "sfx"}],
              "preds": [{"box": [0, 0, 100, 100], "score": 0.9}]}]
    m = match_metrics(pages)
    assert m["matched"] == 0 and m["covered"] == 1 and m["precision"] == 0
    pages[0]["preds"] = [{"box": [41, 41, 61, 61], "score": 0.9}]
    m = match_metrics(pages)
    assert m["matched"] == 1 and m["precision"] == 1 and m["sfx"] == [1, 1]
    assert ap_at_iou(pages, 0.5) == 1.0
    # surgery math on synthetic state (torch optional locally)
    try:
        import torch
        state = {"class_embed.weight": torch.arange(6 * 4, dtype=torch.float32).reshape(6, 4),
                 "class_embed.bias": torch.arange(6, dtype=torch.float32),
                 "transformer.enc_out_class_embed.0.weight":
                     torch.ones(6, 4), "transformer.enc_out_class_embed.0.bias":
                     torch.zeros(6),
                 "backbone.0.encoder.x": torch.ones(3)}
        new, changed = surgery_state(state)
        assert new["class_embed.weight"].shape == (2, 4)
        assert torch.equal(new["class_embed.weight"][1], state["class_embed.weight"][5])
        assert torch.allclose(new["class_embed.bias"][0],
                              state["class_embed.bias"][:5].mean().reshape(1)[0]
                              if False else state["class_embed.bias"][:5].mean())
        assert new["backbone.0.encoder.x"] is state["backbone.0.encoder.x"]
        assert len(changed) == 4
        print("SELFTEST PASS (pure + surgery)")
    except ImportError:
        print("SELFTEST PASS (pure; torch absent, surgery not exercised)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--data-dir", required=True); c.add_argument("--delta", required=True)
    c.add_argument("--out", required=True); c.set_defaults(fn=cmd_convert)
    s = sub.add_parser("smoke")
    s.add_argument("--ckpt", required=True); s.add_argument("--onnx", required=True)
    s.add_argument("--parity-image", required=True)
    s.add_argument("--convert-stats", required=True)
    s.add_argument("--surgery-out", required=True); s.add_argument("--report", required=True)
    s.add_argument("--budget-min", type=float, default=270)
    s.add_argument("--lr", type=float, default=1e-4); s.set_defaults(fn=cmd_smoke)
    t = sub.add_parser("train")
    t.add_argument("--dataset-dir", required=True)
    t.add_argument("--surgery-ckpt", required=True)
    t.add_argument("--output-dir", required=True)
    t.add_argument("--resolution", type=int, required=True)
    t.add_argument("--epochs", type=int, required=True)
    t.add_argument("--lr", type=float, default=1e-4); t.set_defaults(fn=cmd_train)
    e = sub.add_parser("export")
    e.add_argument("--ckpt", required=True); e.add_argument("--out-onnx", required=True)
    e.add_argument("--resolution", type=int, required=True)
    e.add_argument("--parity-image", required=True); e.set_defaults(fn=cmd_export)
    v = sub.add_parser("eval")
    v.add_argument("--candidate-onnx", required=True)
    v.add_argument("--orig-onnx", required=True)
    v.add_argument("--pack", required=True)
    v.add_argument("--val-coco-dir", required=True)
    v.add_argument("--report", required=True); v.set_defaults(fn=cmd_eval)
    st = sub.add_parser("selftest"); st.set_defaults(fn=cmd_selftest)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
