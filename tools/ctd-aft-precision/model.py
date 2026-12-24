"""CTD seg model reimplemented in PyTorch from the ONNX graph.

Source of truth: ~/workspace/ctd-deep-weights/work/b-intervention/rig/graph_dump2.txt
(214 nodes, opset 17, model = dmMaze/comic-text-detector seg head, local copy
md5 aaa8af9ae07709082f54794b3d7a9918).

Structure
---------
Encoder (SiLU = x*sigmoid(x), YOLOv5-CSP):
  stem  Conv0 6x6 s2 3->32, Conv3 3x3 s2 32->64            -> e1 = Mul5 (64ch @H/4)
  E1 CSP: c6(64->32) -> bottleneck c9,c12 -> Add15; c16(64->32); concat -> c20 -> Mul22 (64ch)
  E2: Conv23 s2 64->128 -> Mul25 (skip D3); CSP c26,c29,c32,c36,c39 + c43 -> c47 -> Mul49
  E3: Conv50 s2 128->256 -> Mul52 (skip D2); CSP c53..c73 (3 bottlenecks) + c77 -> c81 -> Mul83
  E4: Conv84 s2 256->512 -> Mul86 (skip D1); CSP c87,c90,c93 + c97 -> c101 -> Mul103
  SPP: c104 512->256, 3 chained MaxPool 5x5, concat 1024 -> c111 -> Mul113 (512ch @H/32)
Neck (LeakyReLU 0.1):
  AvgPool 2x2 -> H/64; CTXa c355/c357/c359 + shortcut c362 -> c365; CTXb c367/c369/c371
  + shortcut c374 -> c377  (512ch @H/64)
Decoder (LeakyReLU 0.1, BN+ReLU after each pixel-shuffle upsample):
  up1 c379 512->1024 -> DepthToSpace x2 -> 256ch @H/32, BN380, ReLU; concat Mul86 (512)
    -> c383 1x1 ->256; res c385/c387 (D1res); shortcut c390; concat -> c393 ->512
  up2 c395 -> 256ch @H/16, concat Mul52 (256) -> c399; res c401/c403 (D2res);
    shortcut c406; concat -> c409 ->512
  up3 c411 -> 256ch @H/8, concat Mul25 (128) -> c415 ->128; res c417/c419 (D3res);
    shortcut c422; concat -> c425 ->256
  up4 c427 -> 128ch @H/4, concat Mul5 (64) -> c431 ->64; res c433/c435 (D4res);
    shortcut c438; concat -> c441 ->128
  up5 c443 128->256 -> DepthToSpace x2 -> 64ch @H/2, BN444, ReLU
  head c446 64->4 3x3 -> DepthToSpace x2 -> 1ch @H, Sigmoid -> seg

PyTorch PixelShuffle == ONNX DepthToSpace mode CRD (verified by parity check).
ONNX ConvTranspose_*/conv nodes are plain Conv + DepthToSpace (Poly rewrite).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def silu(x):
    return x * torch.sigmoid(x)


class CSiLU(nn.Module):
    """Conv + SiLU (encoder)."""

    def __init__(self, cin, cout, k, s=1, p=0):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=s, padding=p, bias=True)

    def forward(self, x):
        return silu(self.conv(x))


class CLReLU(nn.Module):
    """Conv + LeakyReLU(0.1) (neck / decoder)."""

    def __init__(self, cin, cout, k, s=1, p=0):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=s, padding=p, bias=True)

    def forward(self, x):
        return F.leaky_relu(self.conv(x), 0.1)


class UpConv(nn.Module):
    """Poly upsample: Conv 3x3 -> DepthToSpace x2 -> BN -> ReLU.

    `cin` in-channels, `cout4` = conv out-channels (= 4 * pixel-shuffle out).
    """

    def __init__(self, cin, cout4):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout4, 3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(cout4 // 4, eps=1e-5, momentum=0.9)

    def forward(self, x):
        x = F.pixel_shuffle(self.conv(x), 2)
        return F.relu(self.bn(x))


# Neck/decoder/head output widths. Encoder widths are fixed (the exact-zero
# prune on main, 5d367ec46, only cut neck/decoder/head channels). Every
# in-channel count is derived from these + the fixed encoder skip widths
# (e1=64, e2=128, e3=256, e4=512), so a pruned architecture is fully
# described by this dict. Keys are module names; up1..up5 are the
# post-pixel-shuffle widths.
DEFAULT_WIDTHS = {
    "c355": 256, "c357": 256, "c362": 256, "c365": 512,
    "c367": 256, "c369": 256, "c374": 256, "c377": 512,
    "up1": 256, "c383": 256, "c385": 256, "c390": 256, "c393": 512,
    "up2": 256, "c399": 256, "c401": 256, "c406": 256, "c409": 512,
    "up3": 256, "c415": 128, "c417": 128, "c422": 128, "c425": 256,
    "up4": 128, "c431": 64, "c433": 64, "c438": 64, "c441": 128,
    "up5": 64,
}


def widths_from_onnx(onnx_path: str):
    """Derive (widths, d4res) from ONNX initializer shapes.

    Accepts both namings: V1/pruned (Conv_355.weight, ConvTranspose_379...)
    and torch-exported state_dict names (c355.conv.weight, up1.conv...).
    """
    import onnx

    m = onnx.load(onnx_path)
    shapes = {t.name: list(t.dims) for t in m.graph.initializer}

    def out_ch(*names):
        for n in names:
            if n in shapes:
                return shapes[n][0]
        raise KeyError(f"none of {names} in {onnx_path}")

    widths = {}
    for mod, num in [("c355", 355), ("c357", 357), ("c362", 362),
                     ("c365", 365), ("c367", 367), ("c369", 369),
                     ("c374", 374), ("c377", 377), ("c383", 383),
                     ("c385", 385), ("c390", 390), ("c393", 393),
                     ("c399", 399), ("c401", 401), ("c406", 406),
                     ("c409", 409), ("c415", 415), ("c417", 417),
                     ("c422", 422), ("c425", 425), ("c431", 431),
                     ("c438", 438), ("c441", 441)]:
        widths[mod] = out_ch(f"Conv_{num}.weight", f"{mod}.conv.weight")
    d4res = "Conv_433.weight" in shapes or "c433.conv.weight" in shapes
    widths["c433"] = (out_ch("Conv_433.weight", "c433.conv.weight")
                      if d4res else DEFAULT_WIDTHS["c433"])
    for mod, num in [("up1", 379), ("up2", 395), ("up3", 411),
                     ("up4", 427), ("up5", 443)]:
        # ConvTranspose weight is [4*up_width, cin, 3, 3]; BN is [up_width].
        if f"BatchNormalization_{num + 1}.weight" in shapes:
            widths[mod] = shapes[f"BatchNormalization_{num + 1}.weight"][0]
        elif f"{mod}.bn.weight" in shapes:
            widths[mod] = shapes[f"{mod}.bn.weight"][0]
        else:
            widths[mod] = out_ch(f"ConvTranspose_{num}.conv.weight",
                                 f"{mod}.conv.weight") // 4
    return widths, d4res


class CTDSeg(nn.Module):
    def __init__(self, d4res=True, e1_gate=False, up_widths=None, widths=None):
        """d4res=False: D4 residual branch (c433/c435) structurally removed.
        e1_gate=True: learnable per-channel gate on the E1res bottleneck output
        (replaces the fixed Add15 with Mul8 + gate*Mul14).
        up_widths: legacy post-pixel-shuffle widths of up1/up2/up3 (variant e
        prune; default 256 = original). Merge convs shrink accordingly.
        widths: full neck/decoder/head width dict (see DEFAULT_WIDTHS), e.g.
        from widths_from_onnx() for the pruned 17MB architecture. Takes
        precedence over up_widths."""
        super().__init__()
        self.d4res = d4res
        self.e1_gate = e1_gate
        w = dict(DEFAULT_WIDTHS)
        if widths:
            unknown = set(widths) - set(DEFAULT_WIDTHS)
            assert not unknown, f"unknown width keys: {sorted(unknown)}"
            w.update({k: int(v) for k, v in widths.items()})
        elif up_widths is not None:
            w["up1"], w["up2"], w["up3"] = (int(v) for v in up_widths)
        self.widths = w
        self.up_widths = (w["up1"], w["up2"], w["up3"])
        # --- encoder ---
        self.c0 = CSiLU(3, 32, 6, s=2, p=2)
        self.c3 = CSiLU(32, 64, 3, s=2, p=1)
        self.c6 = CSiLU(64, 32, 1)
        self.c9 = CSiLU(32, 32, 1)
        self.c12 = CSiLU(32, 32, 3, p=1)
        self.c16 = CSiLU(64, 32, 1)
        self.c20 = CSiLU(64, 64, 1)
        self.c23 = CSiLU(64, 128, 3, s=2, p=1)
        self.c26 = CSiLU(128, 64, 1)
        self.c29 = CSiLU(64, 64, 1)
        self.c32 = CSiLU(64, 64, 3, p=1)
        self.c36 = CSiLU(64, 64, 1)
        self.c39 = CSiLU(64, 64, 3, p=1)
        self.c43 = CSiLU(128, 64, 1)
        self.c47 = CSiLU(128, 128, 1)
        self.c50 = CSiLU(128, 256, 3, s=2, p=1)
        self.c53 = CSiLU(256, 128, 1)
        self.c56 = CSiLU(128, 128, 1)
        self.c59 = CSiLU(128, 128, 3, p=1)
        self.c63 = CSiLU(128, 128, 1)
        self.c66 = CSiLU(128, 128, 3, p=1)
        self.c70 = CSiLU(128, 128, 1)
        self.c73 = CSiLU(128, 128, 3, p=1)
        self.c77 = CSiLU(256, 128, 1)
        self.c81 = CSiLU(256, 256, 1)
        self.c84 = CSiLU(256, 512, 3, s=2, p=1)
        self.c87 = CSiLU(512, 256, 1)
        self.c90 = CSiLU(256, 256, 1)
        self.c93 = CSiLU(256, 256, 3, p=1)
        self.c97 = CSiLU(512, 256, 1)
        self.c101 = CSiLU(512, 512, 1)
        self.c104 = CSiLU(512, 256, 1)
        self.c111 = CSiLU(1024, 512, 1)
        # --- neck (LeakyReLU) ---
        self.c355 = CLReLU(512, w["c355"], 1)
        self.c357 = CLReLU(w["c355"], w["c357"], 1)
        self.c359 = CLReLU(w["c357"], w["c355"], 3, p=1)
        self.c362 = CLReLU(512, w["c362"], 1)
        self.c365 = CLReLU(w["c355"] + w["c362"], w["c365"], 1)
        self.c367 = CLReLU(w["c365"], w["c367"], 1)
        self.c369 = CLReLU(w["c367"], w["c369"], 1)
        self.c371 = CLReLU(w["c369"], w["c367"], 3, p=1)
        self.c374 = CLReLU(w["c365"], w["c374"], 1)
        self.c377 = CLReLU(w["c367"] + w["c374"], w["c377"], 1)
        # --- decoder ---
        self.up1 = UpConv(w["c377"], 4 * w["up1"])
        self.c383 = CLReLU(512 + w["up1"], w["c383"], 1)
        self.c385 = CLReLU(w["c383"], w["c385"], 1)
        self.c387 = CLReLU(w["c385"], w["c383"], 3, p=1)
        self.c390 = CLReLU(512 + w["up1"], w["c390"], 1)
        self.c393 = CLReLU(w["c383"] + w["c390"], w["c393"], 1)
        self.up2 = UpConv(w["c393"], 4 * w["up2"])
        self.c399 = CLReLU(256 + w["up2"], w["c399"], 1)
        self.c401 = CLReLU(w["c399"], w["c401"], 1)
        self.c403 = CLReLU(w["c401"], w["c399"], 3, p=1)
        self.c406 = CLReLU(256 + w["up2"], w["c406"], 1)
        self.c409 = CLReLU(w["c399"] + w["c406"], w["c409"], 1)
        self.up3 = UpConv(w["c409"], 4 * w["up3"])
        self.c415 = CLReLU(128 + w["up3"], w["c415"], 1)
        self.c417 = CLReLU(w["c415"], w["c417"], 1)
        self.c419 = CLReLU(w["c417"], w["c415"], 3, p=1)
        self.c422 = CLReLU(128 + w["up3"], w["c422"], 1)
        self.c425 = CLReLU(w["c415"] + w["c422"], w["c425"], 1)
        self.up4 = UpConv(w["c425"], 4 * w["up4"])
        self.c431 = CLReLU(64 + w["up4"], w["c431"], 1)
        if d4res:
            self.c433 = CLReLU(w["c431"], w["c433"], 1)
            self.c435 = CLReLU(w["c433"], w["c431"], 3, p=1)
        self.c438 = CLReLU(64 + w["up4"], w["c438"], 1)
        self.c441 = CLReLU(w["c431"] + w["c438"], w["c441"], 1)
        self.up5 = UpConv(w["c441"], 4 * w["up5"])
        self.c446 = nn.Conv2d(w["up5"], 4, 3, stride=1, padding=1, bias=False)
        if e1_gate:
            self.e1_gate_w = nn.Parameter(torch.ones(32))

    # ---- encoder, returns skips + spp output ----
    def encode(self, x):
        e1 = self.c3(self.c0(x))                    # 64ch @H/4 (Mul5)
        a = self.c6(e1)
        r = self.c12(self.c9(a))
        if self.e1_gate:
            r = r * self.e1_gate_w.view(1, -1, 1, 1)
        a = a + r                                    # Add15
        e1c = self.c20(torch.cat([a, self.c16(e1)], dim=1))  # Mul22, 64ch @H/4
        e2 = self.c23(e1c)                           # 128ch @H/8 (Mul25)
        a = self.c26(e2)
        a = a + self.c32(self.c29(a))                # Add35
        a = a + self.c39(self.c36(a))                # Add42
        e2c = self.c47(torch.cat([a, self.c43(e2)], dim=1))  # Mul49
        e3 = self.c50(e2c)                           # 256ch @H/16 (Mul52)
        a = self.c53(e3)
        a = a + self.c59(self.c56(a))                # Add62
        a = a + self.c66(self.c63(a))                # Add69
        a = a + self.c73(self.c70(a))                # Add76
        e3c = self.c81(torch.cat([a, self.c77(e3)], dim=1))  # Mul83
        e4 = self.c84(e3c)                           # 512ch @H/32 (Mul86)
        a = self.c87(e4)
        a = a + self.c93(self.c90(a))                # Add96
        e4c = self.c101(torch.cat([a, self.c97(e4)], dim=1))  # Mul103
        s = self.c104(e4c)                           # Mul106, 256ch @H/32
        p1 = F.max_pool2d(s, 5, stride=1, padding=2)
        p2 = F.max_pool2d(p1, 5, stride=1, padding=2)
        p3 = F.max_pool2d(p2, 5, stride=1, padding=2)
        spp = self.c111(torch.cat([s, p1, p2, p3], dim=1))   # Mul113, 512ch @H/32
        return {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "spp": spp}

    def neck(self, spp):
        x = F.avg_pool2d(spp, 2, stride=2)           # 512ch @H/64
        a = self.c355(x)
        a = a + self.c359(self.c357(a))              # Add361
        a = self.c365(torch.cat([a, self.c362(x)], dim=1))   # Mul366
        b = self.c367(a)
        b = b + self.c371(self.c369(b))              # Add373
        return self.c377(torch.cat([b, self.c374(a)], dim=1))  # Mul378

    def decode(self, feats, return_logits=False):
        x = self.up1(self.neck(feats["spp"]))        # 256ch @H/32
        m = torch.cat([feats["e4"], x], dim=1)       # 768
        a = self.c383(m)
        a = a + self.c387(self.c385(a))              # Add389 (D1res)
        x = self.c393(torch.cat([a, self.c390(m)], dim=1))
        x = self.up2(x)                              # 256ch @H/16
        m = torch.cat([feats["e3"], x], dim=1)       # 512
        a = self.c399(m)
        a = a + self.c403(self.c401(a))              # Add405 (D2res)
        x = self.c409(torch.cat([a, self.c406(m)], dim=1))
        x = self.up3(x)                              # 256ch @H/8
        m = torch.cat([feats["e2"], x], dim=1)       # 384
        a = self.c415(m)
        a = a + self.c419(self.c417(a))              # Add421 (D3res)
        x = self.c425(torch.cat([a, self.c422(m)], dim=1))
        x = self.up4(x)                              # 128ch @H/4
        m = torch.cat([feats["e1"], x], dim=1)       # 192
        a = self.c431(m)
        if self.d4res:
            a = a + self.c435(self.c433(a))          # Add437 (D4res)
        x = self.c441(torch.cat([a, self.c438(m)], dim=1))
        x = self.up5(x)                              # 64ch @H/2
        logits = F.pixel_shuffle(self.c446(x), 2)
        return logits if return_logits else torch.sigmoid(logits)

    def forward(self, x, return_logits=False):
        return self.decode(self.encode(x), return_logits=return_logits)


# ONNX initializer name -> (module attribute, kind)
_ONNX_MAP = {}
for _n in [0, 3, 6, 9, 12, 16, 20, 23, 26, 29, 32, 36, 39, 43, 47, 50, 53, 56, 59,
           63, 66, 70, 73, 77, 81, 84, 87, 90, 93, 97, 101, 104, 111,
           355, 357, 359, 362, 365, 367, 369, 371, 374, 377,
           383, 385, 387, 390, 393, 399, 401, 403, 406, 409,
           415, 417, 419, 422, 425, 431, 433, 435, 438, 441]:
    _ONNX_MAP[f"Conv_{_n}.weight"] = (f"c{_n}", "weight")
    _ONNX_MAP[f"Conv_{_n}.bias"] = (f"c{_n}", "bias")
for _n, _m in [(379, "up1"), (395, "up2"), (411, "up3"), (427, "up4"), (443, "up5")]:
    _ONNX_MAP[f"ConvTranspose_{_n}.conv.weight"] = (_m, "weight")
    _ONNX_MAP[f"BatchNormalization_{_n + 1}.weight"] = (_m, "bn_weight")
    _ONNX_MAP[f"BatchNormalization_{_n + 1}.bias"] = (_m, "bn_bias")
    _ONNX_MAP[f"BatchNormalization_{_n + 1}.running_mean"] = (_m, "bn_mean")
    _ONNX_MAP[f"BatchNormalization_{_n + 1}.running_var"] = (_m, "bn_var")
_ONNX_MAP["ConvTranspose_446.conv.weight"] = ("c446", "weight")


def build_from_onnx(onnx_path: str, e1_gate=False) -> CTDSeg:
    """CTDSeg with the architecture (widths + d4res) of an ONNX file,
    weights not yet loaded. Works for the pruned 17MB model on main."""
    widths, d4res = widths_from_onnx(onnx_path)
    return CTDSeg(d4res=d4res, e1_gate=e1_gate, widths=widths)


def load_onnx_weights(model: CTDSeg, onnx_path: str, strict=True):
    """Copy ONNX initializer tensors into the PyTorch model. Returns (loaded, missing, skipped)."""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(onnx_path)
    loaded, missing, skipped = [], [], []
    for t in m.graph.initializer:
        if t.name not in _ONNX_MAP:
            skipped.append(t.name)
            continue
        attr, kind = _ONNX_MAP[t.name]
        if attr in ("c433", "c435") and not model.d4res:
            skipped.append(t.name)  # structurally removed in d4res=False
            continue
        mod = getattr(model, attr)
        arr = numpy_helper.to_array(t)
        ten = torch.from_numpy(arr)
        with torch.no_grad():
            if kind == "weight":
                mod.conv.weight.copy_(ten) if hasattr(mod, "conv") else mod.weight.copy_(ten)
            elif kind == "bias":
                mod.conv.bias.copy_(ten)
            elif kind == "bn_weight":
                mod.bn.weight.copy_(ten)
            elif kind == "bn_bias":
                mod.bn.bias.copy_(ten)
            elif kind == "bn_mean":
                mod.bn.running_mean.copy_(ten)
            elif kind == "bn_var":
                mod.bn.running_var.copy_(ten)
        loaded.append(t.name)
    if strict:
        expected = set(_ONNX_MAP) - ({"Conv_433.weight", "Conv_433.bias", "Conv_435.weight", "Conv_435.bias"} if not model.d4res else set())
        missing = sorted(expected - set(loaded))
        assert not missing, f"missing ONNX tensors: {missing}"
    return loaded, missing, skipped
