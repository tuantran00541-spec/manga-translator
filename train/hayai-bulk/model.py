"""Hayai Inpaint Nano — PyTorch reimplementation from the ONNX graph + model card.

Reconstructed WITHOUT the author's training code (never published) by tracing the
exported ONNX graph (``hayai_inpaint_nano_512.onnx``, opset 17, 1521 nodes) and the
model card at https://huggingface.co/JustANormalTinkerer/hayai-inpaint-nano.

Verified facts (see ../work/onnx_trace.txt, ../work/extract_consts.py):
- Input: img [B,3,H,W] float32 [0,1], hole_mask [B,1,H,W] binary (1=inpaint).
  Trained at 512x512; the net is fully convolutional + size-agnostic (DCT/freq
  buffers are built lazily per spatial size), so smaller crops work too.
- Front end: img -> [-1,1] -> reversible signed YCoCg
  (Y=(R+2G+B)/4, Co=(R-B)/2, Cg=(-R+2G-B)/4), masked by (1-hole_mask),
  then 2D Haar DWT with analysis scale 0.25 -> 12 bands @ H/2.
  Mask side-inputs: 2x2 space-to-depth phases (4ch), 2x2 mean (1ch),
  9x9 avg-pool (1ch), 17x17 avg-pool (1ch) -> stem input 18ch @ H/2.
- Stem: 3x3 conv 18->c0, BN, SiLU.
- Gated depthwise-separable block (enc/dec): dw 5x5, BN, pw1 1x1 (c->2c), BN,
  channel split (a, b) -> silu(a)*sigmoid(b), pw2 1x1 (c->c), BN, residual add.
- Down block: dw 3x3 stride 2, pw 1x1 (c_in -> 2*c_out), BN, same gate -> c_out.
  (down1: 48->96 @H/4; down2: 96->256 @H/8.)
- FFC-DCT ResBlock (bottleneck 8x @H/8, C=256; dec1 1x @H/4, C=96):
  input split into local/global halves (C/2 each). Each of 2 layers:
    local:  l2l_in (C/2->C/4) + BN + SiLU; split -> d1 3x3 dil=dil1 + BN + SiLU,
            d2 3x3 dil=dil2 + BN + SiLU; concat -> l2l_out (C/4->C/2, no BN/bias).
            Dilations vary per bottleneck block ("dense multi-dilation"):
            blocks 0,1,6,7 use (1,2); blocks 2,3 use (1,4); blocks 4,5 use
            (2,4); the dec1 block uses (1,2). Padding always equals dilation.
    global: g2g.pre (C/2->C/4) + BN + SiLU; DCT-II (F = D @ x @ D^T);
            concat 3ch frequency grid (fy, fx, sqrt(fx^2+fy^2)/sqrt(2));
            f_conv1 (C/4+3->C/4) + BN + SiLU; f_conv2 (C/4->C/4) + BN;
            IDCT (x = D^T @ F @ D); residual add of pre-SiLU output;
            post (C/4->C/2, no BN/bias).
    merge:  local_out  = bn_l(l2l_out + g2l(x_g))   (+SiLU unless last layer)
            global_out = bn_g(l2g(x_l) + post)      (+SiLU unless last layer)
  block residual per stream, concat back to C.
  NOTE the layer1/layer2 asymmetry is real (read off the graph): layer1 applies
  SiLU after the bn_l/bn_g merges, layer2 does not.
- Mask-gated skip fusion (up1 @H/4, up0 @H/2): up_proj 1x1, bilinear x2
  (half_pixel == align_corners=False), gate_net on concat[up, skip, mask]:
  1x1 -> SiLU -> 1x1 -> sigmoid; skip*gated; concat[up, gated skip] ->
  fuse_conv 1x1 + BN + SiLU. gate_net mid channels = ch_skip // 3.
- Head: 3x3 conv 48->12 (no BN, no activation), added to the ORIGINAL DWT bands
  (exact residual), Haar IDWT (synthesis scale 1.0), inverse YCoCg,
  (rgb+1)/2, clip [0,1], composite: out = rec*hole_mask + img*(1-hole_mask)
  (bit-exact outside the mask).

Two execution modes:
- Unfolded (training): BN modules active, convs mostly bias-free, exactly the
  `hayai_inpaint_nano_latest_ema.pt` layout (1054 tensors; keys match this
  module's state_dict 1:1, see ../worker-a.md mapping table).
- Fused (inference / ONNX parity): call ``fuse_for_export()`` to fold every BN
  into its conv(s) (incl. the two-conv-sum BN_l/BN_g case), then BN becomes
  Identity. Loading BN-folded weights (ONNX initializers, or the fused .pt)
  after fusing reproduces the ONNX graph op-for-op.

License: Apache-2.0 (model card front-matter + HF API tag). Fine-tuning and
redistribution of modified weights are permitted under Apache-2.0 terms
(keep notices, state changes). See ../worker-a.md §1.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def dct2_matrix(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Orthonormal DCT-II matrix D (n x n): F = D @ x @ D^T.

    Matches the ONNX constants to ~3e-6 (see work/extract_consts.py).
    """
    k = torch.arange(n, dtype=torch.float64).unsqueeze(1)
    j = torch.arange(n, dtype=torch.float64).unsqueeze(0)
    d = torch.cos(math.pi * (2 * j + 1) * k / (2 * n))
    d[0, :] *= math.sqrt(1.0 / n)
    d[1:, :] *= math.sqrt(2.0 / n)
    return d.to(device=device, dtype=dtype)


def freq_grid(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """[1, 3, n, n] frequency-conditioning grid (matches ONNX constants).

    ch0 = fy (row index / (n-1)), ch1 = fx (col index / (n-1)),
    ch2 = sqrt(fx^2 + fy^2) / sqrt(2)  (normalised radial frequency).
    """
    t = torch.linspace(0, 1, n, dtype=torch.float64)
    fy = t.unsqueeze(1).expand(n, n)
    fx = t.unsqueeze(0).expand(n, n)
    r = torch.sqrt(fx * fx + fy * fy) / math.sqrt(2.0)
    g = torch.stack([fy, fx, r], dim=0).unsqueeze(0)
    return g.to(device=device, dtype=dtype)


def rgb_to_ycocg(x: torch.Tensor) -> torch.Tensor:
    """x in [-1, 1], returns (Y, Co, Cg) in the same range."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = 0.25 * r + 0.5 * g + 0.25 * b
    co = 0.5 * (r - b)
    cg = -0.25 * r + 0.5 * g - 0.25 * b
    return torch.cat([y, co, cg], dim=1)


def ycocg_to_rgb(x: torch.Tensor) -> torch.Tensor:
    y, co, cg = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    r = y + co - cg
    g = y + cg
    b = y - co - cg
    return torch.cat([r, g, b], dim=1)


def haar_dwt2(x: torch.Tensor) -> torch.Tensor:
    """2D Haar DWT, analysis scale 0.25. [B,C,H,W] -> [B,4C,H/2,W/2] (LL,HL,LH,HH)."""
    a = x[:, :, 0::2, 0::2]
    b = x[:, :, 0::2, 1::2]
    c = x[:, :, 1::2, 0::2]
    d = x[:, :, 1::2, 1::2]
    ll = (a + b + c + d) * 0.25
    hl = (a + b - c - d) * 0.25
    lh = (a - b + c - d) * 0.25
    hh = (a - b - c + d) * 0.25
    return torch.cat([ll, hl, lh, hh], dim=1)


def haar_idwt2(x: torch.Tensor) -> torch.Tensor:
    """Inverse of haar_dwt2 (synthesis scale 1.0). [B,4C,H,W] -> [B,C,2H,2W]."""
    c = x.shape[1] // 4
    b0, b1, b2, b3 = x[:, 0 * c:1 * c], x[:, 1 * c:2 * c], x[:, 2 * c:3 * c], x[:, 3 * c:4 * c]
    a = b0 + b1 + b2 + b3
    b = b0 + b1 - b2 - b3
    cc = b0 - b1 + b2 - b3
    d = b0 - b1 - b2 + b3
    bsz, h, w = x.shape[0], x.shape[2], x.shape[3]
    out = torch.empty((bsz, c, 2 * h, 2 * w), dtype=x.dtype, device=x.device)
    out[:, :, 0::2, 0::2] = a
    out[:, :, 0::2, 1::2] = b
    out[:, :, 1::2, 0::2] = cc
    out[:, :, 1::2, 1::2] = d
    return out


# --------------------------------------------------------------------------- #
# Blocks
# --------------------------------------------------------------------------- #
class GatedDSBlock(nn.Module):
    """Gated depthwise-separable block: dw 5x5, pw1 (c->2c), split-gate, pw2, residual.

    Attribute order matches the EMA state-dict order:
    dw, bn1, pw1, bn2, pw2, bn3.
    """

    def __init__(self, ch: int):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, 5, padding=2, groups=ch, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.pw1 = nn.Conv2d(ch, 2 * ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(2 * ch)
        self.pw2 = nn.Conv2d(ch, ch, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn1(self.dw(x))
        h = self.bn2(self.pw1(h))
        a, b = h.chunk(2, dim=1)
        h = silu(a) * torch.sigmoid(b)
        h = self.bn3(self.pw2(h))
        return x + h


class DownBlock(nn.Module):
    """Downsample block: dw 3x3 stride 2, pw 1x1 (c_in -> 2*c_out), gate -> c_out.

    Attribute order matches the EMA state-dict order: dw, pw, bn.
    (No BN after dw; a single BN follows pw, before the gate.)
    """

    def __init__(self, ch_in: int, ch_out: int):
        super().__init__()
        self.dw = nn.Conv2d(ch_in, ch_in, 3, stride=2, padding=1, groups=ch_in, bias=False)
        self.pw = nn.Conv2d(ch_in, 2 * ch_out, 1, bias=False)
        self.bn = nn.BatchNorm2d(2 * ch_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn(self.pw(self.dw(x)))
        a, b = h.chunk(2, dim=1)
        return silu(a) * torch.sigmoid(b)


class FFCLayer(nn.Module):
    """One Dual-Branch FFC-DCT layer on (local, global) halves of C channels.

    Attribute order matches the EMA state-dict order:
    l2l_in, l2l_bn_in, l2l_d1, l2l_bn_d1, l2l_d2, l2l_bn_d2, l2l_out,
    g2l, l2g, g2g.{pre, pre_bn, f_conv1, f_bn1, f_conv2, f_bn2, post},
    bn_l, bn_g.
    ``last=True``: no SiLU after the bn_l/bn_g merges (graph-verified).
    Dilations (dil1, dil2) are per-block hyperparameters read off the ONNX
    graph; padding always equals dilation.
    """

    def __init__(self, ch: int, last: bool = False, dil1: int = 1, dil2: int = 2):
        super().__init__()
        self.ch = ch
        self.mid = ch // 2
        self.d = self.mid // 2
        self.last = last
        self.l2l_in = nn.Conv2d(ch, self.mid, 1, bias=False)
        self.l2l_bn_in = nn.BatchNorm2d(self.mid)
        self.l2l_d1 = nn.Conv2d(self.d, self.d, 3, padding=dil1, dilation=dil1, bias=False)
        self.l2l_bn_d1 = nn.BatchNorm2d(self.d)
        self.l2l_d2 = nn.Conv2d(self.d, self.d, 3, padding=dil2, dilation=dil2, bias=False)
        self.l2l_bn_d2 = nn.BatchNorm2d(self.d)
        self.l2l_out = nn.Conv2d(self.mid, ch, 1, bias=False)
        self.g2l = nn.Conv2d(ch, ch, 1, bias=False)
        self.l2g = nn.Conv2d(ch, ch, 1, bias=False)
        self.g2g = nn.ModuleDict({
            "pre": nn.Conv2d(ch, self.mid, 1, bias=False),
            "pre_bn": nn.BatchNorm2d(self.mid),
            "f_conv1": nn.Conv2d(self.mid + 3, self.mid, 1, bias=False),
            "f_bn1": nn.BatchNorm2d(self.mid),
            "f_conv2": nn.Conv2d(self.mid, self.mid, 1, bias=False),
            "f_bn2": nn.BatchNorm2d(self.mid),
            "post": nn.Conv2d(self.mid, ch, 1, bias=False),
        })
        self.bn_l = nn.BatchNorm2d(ch)
        self.bn_g = nn.BatchNorm2d(ch)
        self._dct_cache: Dict[int, torch.Tensor] = {}
        self._grid_cache: Dict[int, torch.Tensor] = {}

    def _dct(self, n: int, device, dtype) -> torch.Tensor:
        key = (n, str(device), dtype)
        if key not in self._dct_cache:
            self._dct_cache[key] = dct2_matrix(n, device=device, dtype=dtype)
        return self._dct_cache[key]

    def _grid(self, n: int, device, dtype) -> torch.Tensor:
        key = (n, str(device), dtype)
        if key not in self._grid_cache:
            self._grid_cache[key] = freq_grid(n, device=device, dtype=dtype)
        return self._grid_cache[key]

    def forward(self, x_l: torch.Tensor, x_g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # --- local branch ---
        h = silu(self.l2l_bn_in(self.l2l_in(x_l)))
        a, b = h.chunk(2, dim=1)
        d1 = silu(self.l2l_bn_d1(self.l2l_d1(a)))
        d2 = silu(self.l2l_bn_d2(self.l2l_d2(b)))
        l_out = self.l2l_out(torch.cat([d1, d2], dim=1))
        # --- global branch ---
        g = silu(self.g2g["pre_bn"](self.g2g["pre"](x_g)))
        n = g.shape[-1]
        dmat = self._dct(n, g.device, g.dtype)
        f = torch.matmul(dmat, torch.matmul(g, dmat.t()))  # DCT-II: D @ x @ D^T
        f = torch.cat([f, self._grid(n, g.device, g.dtype).expand(g.shape[0], -1, -1, -1)], dim=1)
        f = silu(self.g2g["f_bn1"](self.g2g["f_conv1"](f)))
        f = self.g2g["f_bn2"](self.g2g["f_conv2"](f))
        f = torch.matmul(dmat.t(), torch.matmul(f, dmat))  # IDCT: D^T @ F @ D
        g_out = self.g2g["post"](g + f)
        # --- merge ---
        l_m = self.bn_l(l_out + self.g2l(x_g))
        g_m = self.bn_g(self.l2g(x_l) + g_out)
        if not self.last:
            l_m = silu(l_m)
            g_m = silu(g_m)
        return l_m, g_m


class FFCResBlock(nn.Module):
    """Two FFCLayers with per-stream residuals. C = channels per stream * 2."""

    def __init__(self, ch_total: int, dilations: Tuple[int, int] = (1, 2)):
        super().__init__()
        half = ch_total // 2
        self.layer1 = FFCLayer(half, last=False, dil1=dilations[0], dil2=dilations[1])
        self.layer2 = FFCLayer(half, last=True, dil1=dilations[0], dil2=dilations[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_l, x_g = x.chunk(2, dim=1)
        l1, g1 = self.layer1(x_l, x_g)
        l2, g2 = self.layer2(l1, g1)
        return torch.cat([x_l + l2, x_g + g2], dim=1)


class MaskGateFusion(nn.Module):
    """Upsample + mask-gated skip fusion.

    Attribute order matches the EMA state-dict order:
    up_proj, gate_net (Sequential: 0 conv, 1 SiLU, 2 conv), fuse_conv, fuse_bn.
    """

    def __init__(self, ch_in: int, ch_skip: int):
        super().__init__()
        self.up_proj = nn.Conv2d(ch_in, ch_skip, 1, bias=True)
        self.gate_net = nn.Sequential(
            nn.Conv2d(ch_skip + ch_skip + 1, ch_skip // 3, 1, bias=True),
            nn.SiLU(),
            nn.Conv2d(ch_skip // 3, ch_skip, 1, bias=True),
        )
        self.fuse_conv = nn.Conv2d(2 * ch_skip, ch_skip, 1, bias=False)
        self.fuse_bn = nn.BatchNorm2d(ch_skip)

    def forward(self, x: torch.Tensor, skip: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(self.up_proj(x), scale_factor=2, mode="bilinear", align_corners=False)
        gate_in = torch.cat([up, skip, mask], dim=1)
        gate = torch.sigmoid(self.gate_net(gate_in))
        fused = torch.cat([up, skip * gate], dim=1)
        return silu(self.fuse_bn(self.fuse_conv(fused)))


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #
class HayaiInpaintNano(nn.Module):
    """Hayai Inpaint Nano. ``forward(img, hole_mask)`` -> {"rgb_comp": ...}.

    Module registration order matches the EMA checkpoint's key order:
    stem, enc0, down1, enc1, down2, bottleneck, up1, dec1, up0, dec0,
    wavelet_head.
    """

    def __init__(self, c0: int = 48, c1: int = 96, c2: int = 256,
                 num_ffc_blocks: int = 8, default_img_hw: int = 512,
                 dilations=None):
        super().__init__()
        self.c0, self.c1, self.c2 = c0, c1, c2
        self.num_ffc_blocks = num_ffc_blocks
        self.default_img_hw = default_img_hw
        # Per-block (dil1, dil2) schedule read off the ONNX graph. Default is
        # the author's 8-block schedule; a shorter list is cycled if
        # num_ffc_blocks differs.
        if dilations is None:
            dilations = [(1, 2), (1, 2), (1, 4), (1, 4), (2, 4), (2, 4), (1, 2), (1, 2)]
        self.dilations = [tuple(dilations[i % len(dilations)]) for i in range(num_ffc_blocks)]
        self.fused = False
        self.stem = nn.ModuleDict({
            "conv": nn.Conv2d(18, c0, 3, padding=1, bias=False),
            "bn": nn.BatchNorm2d(c0),
        })
        self.enc0 = GatedDSBlock(c0)
        self.down1 = DownBlock(c0, c1)
        self.enc1 = nn.ModuleList([GatedDSBlock(c1), GatedDSBlock(c1)])
        self.down2 = DownBlock(c1, c2)
        self.bottleneck = nn.ModuleList(
            [FFCResBlock(c2, dilations=d) for d in self.dilations])
        self.up1 = MaskGateFusion(c2, c1)
        self.dec1 = nn.ModuleList([FFCResBlock(c1, dilations=(1, 2)), GatedDSBlock(c1)])
        self.up0 = MaskGateFusion(c1, c0)
        self.dec0 = nn.ModuleList([GatedDSBlock(c0), GatedDSBlock(c0)])
        self.wavelet_head = nn.Conv2d(c0, 12, 3, padding=1, bias=True)

    # -- forward ------------------------------------------------------------ #
    def forward(self, img: torch.Tensor, hole_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        keep = 1.0 - hole_mask
        ycocg = rgb_to_ycocg(img * 2.0 - 1.0) * keep
        dwt = haar_dwt2(ycocg)  # [B,12,H/2,W/2]
        mask_ph = F.pixel_unshuffle(hole_mask, 2)  # [B,4,H/2,W/2]
        mask_mean = mask_ph.mean(dim=1, keepdim=True)  # [B,1,H/2,W/2]
        mask_s1 = F.avg_pool2d(mask_mean, 9, stride=1, padding=4)
        mask_s2 = F.avg_pool2d(mask_s1, 17, stride=1, padding=8)
        mask128 = F.avg_pool2d(mask_mean, 2, stride=2)
        x = torch.cat([dwt, mask_ph, mask_s1, mask_s2], dim=1)  # 18ch
        x = silu(self.stem["bn"](self.stem["conv"](x)))
        s0 = self.enc0(x)
        e1 = self.enc1[1](self.enc1[0](self.down1(s0)))
        s1 = e1
        b = self.down2(e1)
        for blk in self.bottleneck:
            b = blk(b)
        d = self.dec1[1](self.dec1[0](self.up1(b, s1, mask128)))
        o = self.dec0[1](self.dec0[0](self.up0(d, s0, mask_mean)))
        resid = dwt + self.wavelet_head(o)
        rec = ycocg_to_rgb(haar_idwt2(resid))
        rec01 = torch.clamp((rec + 1.0) * 0.5, 0.0, 1.0)
        rgb_comp = rec01 * hole_mask + img * keep
        return {"rgb_comp": rgb_comp, "rgb_raw": rec01}

    # -- BN folding --------------------------------------------------------- #
    def fuse_for_export(self) -> "HayaiInpaintNano":
        """Fold every BatchNorm2d into its preceding conv(s), in place.

        Standard case: y = bn(conv(x)) -> conv' with
            W' = W * s,  b' = beta + (b - mu) * s,  s = gamma / sqrt(var + eps).
        Sum case (bn_l after l2l_out + g2l; bn_g after l2g + post):
            the scale folds into BOTH convs' weights, the full bias term
            goes into ONE of them (g2l / post — matching the exported ONNX,
            where l2l_out / l2g are bias-free and g2l / post carry a bias).
        After folding, BN modules are replaced by Identity and self.fused=True.
        """
        def fold_single(conv: nn.Conv2d, bn: nn.BatchNorm2d, bias_target: nn.Conv2d | None = None):
            with torch.no_grad():
                w = conv.weight.data
                b = conv.bias.data if conv.bias is not None else torch.zeros(
                    w.shape[0], dtype=w.dtype, device=w.device)
                s = bn.weight.data / torch.sqrt(bn.running_var.data + bn.eps)
                w.mul_(s.reshape(-1, 1, 1, 1))
                new_b = bn.bias.data + (b - bn.running_mean.data) * s
                tgt = bias_target if bias_target is not None else conv
                if tgt.bias is None:
                    tgt.bias = nn.Parameter(new_b.clone())
                else:
                    tgt.bias.data.copy_(new_b)
                if tgt is not conv:
                    conv.bias = None
        with torch.no_grad():
            # stem / gated blocks / down blocks: standard single-conv folds
            fold_single(self.stem["conv"], self.stem["bn"])
            self.stem["bn"] = nn.Identity()
            for blk in [self.enc0, *self.enc1, *self.dec0, self.dec1[1]]:
                fold_single(blk.dw, blk.bn1)
                fold_single(blk.pw1, blk.bn2)
                fold_single(blk.pw2, blk.bn3)
                blk.bn1, blk.bn2, blk.bn3 = nn.Identity(), nn.Identity(), nn.Identity()
            for blk in [self.down1, self.down2]:
                fold_single(blk.pw, blk.bn)  # dw has no BN
                blk.bn = nn.Identity()
            # FFC layers
            for res in [*self.bottleneck, self.dec1[0]]:
                for layer in [res.layer1, res.layer2]:
                    fold_single(layer.l2l_in, layer.l2l_bn_in)
                    fold_single(layer.l2l_d1, layer.l2l_bn_d1)
                    fold_single(layer.l2l_d2, layer.l2l_bn_d2)
                    fold_single(layer.g2g["pre"], layer.g2g["pre_bn"])
                    fold_single(layer.g2g["f_conv1"], layer.g2g["f_bn1"])
                    fold_single(layer.g2g["f_conv2"], layer.g2g["f_bn2"])
                    # sum BNs: scale into both convs, bias into one (g2l / post)
                    for bn, conv_a, conv_b in (
                        (layer.bn_l, layer.l2l_out, layer.g2l),
                        (layer.bn_g, layer.l2g, layer.g2g["post"]),
                    ):
                        s = bn.weight.data / torch.sqrt(bn.running_var.data + bn.eps)
                        new_b = bn.bias.data + (0.0 - bn.running_mean.data) * s
                        for conv in (conv_a, conv_b):
                            conv.weight.data.mul_(s.reshape(-1, 1, 1, 1))
                        conv_b.bias = nn.Parameter(new_b.clone())
                    layer.l2l_bn_in, layer.l2l_bn_d1, layer.l2l_bn_d2 = (
                        nn.Identity(), nn.Identity(), nn.Identity())
                    layer.g2g["pre_bn"], layer.g2g["f_bn1"], layer.g2g["f_bn2"] = (
                        nn.Identity(), nn.Identity(), nn.Identity())
                    layer.bn_l, layer.bn_g = nn.Identity(), nn.Identity()
            # fusion blocks: only fuse_conv has a BN
            for up in [self.up1, self.up0]:
                fold_single(up.fuse_conv, up.fuse_bn)
                up.fuse_bn = nn.Identity()
        self.fused = True
        return self


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_from_fused_onnx(onnx_path: str, **kwargs) -> HayaiInpaintNano:
    """Build a fused-mode model whose weights come from the ONNX initializers.

    Pure protobuf data read — no pickle involved. Keys are ``net.<name>``;
    the ``net.`` prefix is stripped to match this module's names.
    """
    import onnx as _onnx
    from onnx import numpy_helper as _nh
    m = _onnx.load(onnx_path)
    sd = {}
    for init in m.graph.initializer:
        name = init.name
        if name.startswith("net."):
            name = name[4:]
        sd[name] = torch.from_numpy(_nh.to_array(init).copy())
    model = HayaiInpaintNano(**kwargs)
    model.fuse_for_export()  # BN -> Identity; convs get (dummy) folded params
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing, f"missing keys when loading fused ONNX weights: {missing[:10]}"
    assert not unexpected, f"unexpected keys: {unexpected[:10]}"
    model.eval()
    return model
