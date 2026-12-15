"""Raw Kiuyha ONNX detector ruler (D6 leg).

Single-model raw inference used as the P0 ruler for every arm and for the
production control, so numbers are comparable across candidates:
letterbox to the app export size (1280), decode, confidence filter, NMS.
This intentionally does NOT replicate the app S0 multi-pass ensemble or
F2 post-filters; app-stage continuity is measured separately by the
371-GT audit (tools/kiuyha-retrain/embedded_eval.py) and chapter
usability by the F2 e2e gate (lost/331).

Handles both Ultralytics ONNX output layouts:
  - end-to-end (YOLO26 default export): (1, N, 6) xyxy, conf, cls
  - classic head: (1, 4+nc, A) cxcywh + class scores -> decode + NMS
"""
import numpy as np


def letterbox(img, size=1280, color=(114, 114, 114)):
    """Resize+pad an HxWx3 uint8 image to size x size. Returns (canvas, scale, pad_x, pad_y)."""
    import cv2

    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), color, dtype=np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas[py:py + nh, px:px + nw] = resized
    return canvas, scale, px, py


def nms(boxes, scores, iou_thr=0.45):
    """Greedy NMS. boxes: (N,4) xyxy float array. Returns kept indices."""
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order) > 0:
        i = order[0]
        keep.append(int(i))
        if len(order) == 1:
            break
        rest = order[1:]
        ix1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        iy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        ix2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        iy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
        iou = inter / np.maximum(1e-9, areas[i] + areas[rest] - inter)
        order = rest[iou < iou_thr]
    return keep


def decode_output(out, conf_thr=0.25):
    """Decode one ONNX output array to (boxes xyxy in 1280-space, scores).

    Pure function (unit-tested on dummy arrays)."""
    arr = np.asarray(out, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"unexpected detector output shape {arr.shape}")
    # end-to-end layout: rows of (x1,y1,x2,y2,conf,cls), N usually 300
    if arr.shape[1] == 6 and arr.shape[0] <= 1000:
        boxes = arr[:, :4]
        scores = arr[:, 4]
        m = scores >= conf_thr
        return boxes[m], scores[m]
    # classic layout: (4+nc, A) channels-first
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T
    cx, cy, w, h = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    cls_scores = arr[:, 4:]
    scores = cls_scores.max(axis=1)
    m = scores >= conf_thr
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    boxes, scores = boxes[m], scores[m]
    keep = nms(boxes, scores)
    return boxes[keep], scores[keep]


class RawDetector:
    def __init__(self, onnx_path, size=1280, conf=0.25):
        import onnxruntime as ort

        self.size = size
        self.conf = conf
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def detect(self, img):
        """img: HxWx3 uint8 BGR or RGB (channel order irrelevant for a
        grayscale-robust detector ruler; app feeds RGB-converted slices,
        we convert BGR->RGB when the caller passes cv2-loaded images via
        detect_bgr). Returns list of (x1,y1,x2,y2,score) in image coords."""
        canvas, scale, px, py = letterbox(img, self.size)
        blob = canvas[:, :, ::-1].astype(np.float32) / 255.0  # to RGB
        blob = np.transpose(blob, (2, 0, 1))[None]
        out = self.sess.run(None, {self.input_name: blob})[0]
        boxes, scores = decode_output(out, self.conf)
        h, w = img.shape[:2]
        res = []
        for (x1, y1, x2, y2), s in zip(boxes, scores):
            ox1 = min(max((x1 - px) / scale, 0.0), w)
            oy1 = min(max((y1 - py) / scale, 0.0), h)
            ox2 = min(max((x2 - px) / scale, 0.0), w)
            oy2 = min(max((y2 - py) / scale, 0.0), h)
            if ox2 > ox1 and oy2 > oy1:
                res.append((float(ox1), float(oy1), float(ox2), float(oy2), float(s)))
        return res

    def detect_bgr(self, img_bgr):
        return self.detect(img_bgr[:, :, ::-1].copy())


def _selftest():
    # end-to-end layout
    e2e = np.zeros((1, 300, 6), dtype=np.float32)
    e2e[0, 0] = [10, 20, 110, 60, 0.9, 0]
    e2e[0, 1] = [200, 200, 260, 240, 0.1, 0]  # below conf
    b, s = decode_output(e2e, 0.25)
    assert len(b) == 1 and abs(float(s[0]) - 0.9) < 1e-6, (b, s)
    # classic layout: (5, A)
    A = 50
    classic = np.zeros((1, 5, A), dtype=np.float32)
    classic[0, :, 0] = [100, 100, 80, 40, 0.8]   # cx cy w h score
    classic[0, :, 1] = [102, 101, 80, 40, 0.7]   # near-duplicate -> NMS drops
    classic[0, :, 2] = [400, 400, 50, 50, 0.6]
    b, s = decode_output(classic, 0.25)
    assert len(b) == 2, b
    assert abs(float(b[0][0]) - 60) < 1e-4
    print("detector_onnx selftest: PASS")


if __name__ == "__main__":
    _selftest()
