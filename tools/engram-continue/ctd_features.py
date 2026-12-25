"""Shared CTD 49-d pixel feature extractor (must match ctd_stream_train.FNAMES)."""
import numpy as np, cv2

FNAMES = ["p", "lp", "p5", "p15", "pstd", "pmax",
          "gray", "g_g15", "g_g41", "abs_g_g15", "g_border",
          "R_b15", "R_bm", "R_abs15", "G_b15", "G_bm", "G_abs15",
          "B_b15", "B_bm", "B_abs15",
          "S", "S_s15", "S_sm", "V", "V_v15", "gstd", "edge",
          "abs_p_p5", "abs_p_p15",
          "xn", "yn", "cx", "cy", "dborder",
          "log_aspect", "log_area", "mean_p", "frac_p02", "mean_S", "mean_edge",
          "bg_gray", "mean_gray", "fracp_x_meanp",
          "lp_x", "lp_y", "p_gg", "p_S", "lp_fracp", "gg_lp"]
IDX = {n: i for i, n in enumerate(FNAMES)}


def blur(x, k):
    return cv2.boxFilter(x, cv2.CV_32F, (k, k), normalize=True, borderType=cv2.BORDER_REFLECT)


def border_med(x):
    b = np.concatenate([x[0], x[-1], x[:, 0], x[:, -1]])
    return float(np.median(b))


def feats(im, p):
    H, W = p.shape
    imf = im.astype(np.float32) / 255.0
    B, G, R = imf[..., 0], imf[..., 1], imf[..., 2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32) / 255.0
    S, V = hsv[..., 1], hsv[..., 2]
    p = p.astype(np.float32)
    pc = np.clip(p, 1e-4, 1 - 1e-4)
    lp = np.log(pc / (1 - pc))
    p5 = blur(p, 5); p15 = blur(p, 15)
    p2 = blur(p * p, 15)
    pstd = np.sqrt(np.maximum(p2 - p15 * p15, 0))
    pmax = blur(cv2.dilate(p, np.ones((9, 9), np.uint8)), 9)
    g15 = blur(gray, 15); g41 = blur(gray, 41)
    g2 = blur(gray * gray, 15); gstd = np.sqrt(np.maximum(g2 - g15 * g15, 0))
    bg_gray = border_med(gray)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, 3); gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, 3)
    edge = np.sqrt(gx * gx + gy * gy)
    def relchan(c):
        bc = blur(c, 15); bm = border_med(c)
        return c - bc, c - bm, np.abs(c - bc)
    Rb = relchan(R); Gb = relchan(G); Bb = relchan(B)
    S15 = S - blur(S, 15); Sm = S - border_med(S); V15 = V - blur(V, 15)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn = xx / max(W - 1, 1); yn = yy / max(H - 1, 1)
    cx = np.abs(xn - 0.5); cy = np.abs(yn - 0.5)
    dborder = np.minimum.reduce([xn, 1 - xn, yn, 1 - yn]) * min(H, W) / 32.0
    dborder = np.minimum(dborder, 1.0)
    gl = [np.log(max(W, 1) / max(H, 1)) / 3.0, np.log(W * H / 30000.0) / 4.0,
          float(p.mean()), float((p > 0.2).mean()), float(S.mean()), float(edge.mean()),
          bg_gray, float(gray.mean()), float((p > 0.3).mean() * p.mean())]
    G = [np.full((H, W), v, np.float32) for v in gl]
    F = [p, lp, p5, p15, pstd, pmax,
         gray, gray - g15, gray - g41, np.abs(gray - g15), gray - bg_gray,
         *Rb, *Gb, *Bb,
         S, S15, Sm, V, V15, gstd, edge,
         np.abs(p - p5), np.abs(p - p15),
         xn, yn, cx, cy, dborder,
         *G,
         lp * (xn - 0.5), lp * (yn - 0.5), p * (gray - bg_gray), p * S,
         lp * float((p > 0.3).mean()), (gray - g15) * lp]
    return np.stack(F, -1).astype(np.float32)
