#!/usr/bin/env python3
"""CTD engram-continue: streaming pixel-corpus extract (GitHub runner).

Adapted from DS1214 ctd_stream_train.py (ENGRAM-DS1214). One pass over a
dataset split: frozen candidate ONNX prob per crop + 49-d pixel features
(ctd_features) sampled per crop (50% uniform + 50% ambiguous 0.05<p<0.95
at fit time; extract stores uniform+ambiguous 0.02<p<0.98 halves).
Writes part_XXX.npz per chunk of crops; resume-safe (skips existing parts).
No VM training: this runs on GitHub Actions only.
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, cv2, onnxruntime as ort
from ctd_features import FNAMES, feats


def prob_map(sess, img):
    h, w = img.shape[:2]
    im = cv2.copyMakeBorder(img, 0, (-h) % 64, 0, (-w) % 64, cv2.BORDER_REPLICATE)
    x = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
    name = sess.get_inputs()[0].name
    out = sess.run(None, {name: x})[0]
    return out[0, 0][:h, :w].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset dir containing dataset.json")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--nsamp", type=int, default=600)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    man = json.load(open(os.path.join(args.data, "dataset.json")))
    entries = [e for e in man["entries"] if e["split"] == args.split]
    print(f"split={args.split} entries={len(entries)} chunk={args.chunk} nsamp={args.nsamp}", flush=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    nch = (len(entries) + args.chunk - 1) // args.chunk
    for ci in range(nch):
        part = os.path.join(args.out, f"part_{ci:03d}.npz")
        if os.path.exists(part):
            print("skip", part, flush=True)
            continue
        t0 = time.time()
        ents = entries[ci * args.chunk:(ci + 1) * args.chunk]
        Xs, ys, cidx, ids, types, shapes = [], [], [], [], [], []
        for k, e in enumerate(ents):
            im = cv2.imread(os.path.join(args.data, e["crop"]), cv2.IMREAD_COLOR)
            gt = cv2.imread(os.path.join(args.data, e["mask"]), cv2.IMREAD_GRAYSCALE) > 0
            if im is None or gt is None:
                raise RuntimeError(f"missing crop/mask for {e['id']}")
            H, W = gt.shape
            p = prob_map(sess, im)
            F = feats(im, p)
            n = H * W
            flat_p = p.ravel()
            amb = np.flatnonzero((flat_p > 0.02) & (flat_p < 0.98))
            nu = min(args.nsamp // 2, n)
            idx_u = rng.choice(n, size=nu, replace=False)
            if len(amb) > 0:
                na = min(args.nsamp - nu, len(amb))
                idx = np.concatenate([idx_u, rng.choice(amb, size=na, replace=False)])
            else:
                idx = idx_u
            Xs.append(F.reshape(-1, F.shape[-1])[idx].astype(np.float16))
            ys.append(gt.ravel()[idx].astype(np.uint8))
            cidx.append(np.full(len(idx), len(ids), np.int32))
            ids.append(e["id"]); types.append(e["type"]); shapes.append([H, W])
            if (k + 1) % 100 == 0:
                print(f"chunk {ci} {k+1}/{len(ents)} {time.time()-t0:.0f}s", flush=True)
        np.savez(part, X=np.concatenate(Xs), gt=np.concatenate(ys),
                 crop_idx=np.concatenate(cidx), ids=np.array(ids),
                 types=np.array(types), shapes=np.array(shapes, np.int32),
                 fnames=np.array(FNAMES))
        print("wrote", part, round(time.time() - t0, 1), "s", flush=True)
    print(f"DONE parts={nch}", flush=True)


if __name__ == "__main__":
    main()
