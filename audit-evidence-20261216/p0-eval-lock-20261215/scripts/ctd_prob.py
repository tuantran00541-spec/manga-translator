"""CTD prob helper: run packaged CTD ONNX on an image (tiled), return prob map float32 HxW."""
import numpy as np
from PIL import Image
import onnxruntime as ort

_sess = {}

def get_sess(model_path):
    if model_path not in _sess:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        _sess[model_path] = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
    return _sess[model_path]

def ctd_prob(img_rgb, model_path, tile=1024, overlap=128):
    """img_rgb: PIL RGB or np HxWx3 uint8. Returns prob HxW float32 in [0,1] (sigmoid if logits)."""
    if isinstance(img_rgb, Image.Image):
        arr = np.asarray(img_rgb.convert("RGB"))
    else:
        arr = img_rgb
    h, w = arr.shape[:2]
    sess = get_sess(model_path)
    prob = np.zeros((h, w), dtype=np.float32)
    wsum = np.zeros((h, w), dtype=np.float32)
    step = tile - overlap
    ys = list(range(0, max(h - overlap, 1), step)) or [0]
    xs = list(range(0, max(w - overlap, 1), step)) or [0]
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            patch = arr[y0:y1, x0:x1]
            ph, pw = patch.shape[:2]
            # pad to multiple of 64 (model concat needs stride-32 alignment)
            ph2 = int(np.ceil(ph / 64) * 64); pw2 = int(np.ceil(pw / 64) * 64)
            canvas = np.zeros((ph2, pw2, 3), dtype=np.float32)
            canvas[:ph, :pw] = patch.astype(np.float32) / 255.0
            inp = canvas.transpose(2, 0, 1)[None]
            out = sess.run(None, {"images": inp})[0][0, 0]
            out = out[:ph, :pw].astype(np.float32)
            if out.min() < 0 or out.max() > 1.0001:
                out = 1.0 / (1.0 + np.exp(-out))
            prob[y0:y1, x0:x1] += out
            wsum[y0:y1, x0:x1] += 1.0
    return prob / np.maximum(wsum, 1e-6)

def components(prob, thr=0.35, min_area=40):
    """Connected components on prob>thr. Returns list of dicts with bbox+area+mask(bool crop)."""
    from scipy import ndimage
    mask = prob > thr
    lab, n = ndimage.label(mask)
    out = []
    objs = ndimage.find_objects(lab)
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        ys, xs = sl
        area = int((lab[sl] == i).sum())
        if area < min_area:
            continue
        out.append({"x1": int(xs.start), "y1": int(ys.start), "x2": int(xs.stop), "y2": int(ys.stop),
                    "area": area, "label": i})
    return out, lab
