"""CTD Engram-analog: denoising associative memory at the c425 fusion point.

Design (advisor session 6, 2026-12-15 — mandatory constraints):
  * Key on GLOW-INVARIANT features only: high-pass trunk features
    (f - local blur; the glow halo is low-frequency luminance) plus
    image edge/contrast channels pooled to stride 8. Never key on the
    raw patch appearance — a glowing patch would retrieve glow.
  * Denoising associative memory: keys come from the (possibly
    glow-corrupted) patch, values learn the CLEAN glyph-core prior;
    training pairs synth-glow inputs with clean GT masks.
  * Gate conditioned on a scalar glowness map (luminance minus local
    background), zero-init value projection -> at init the model is
    EXACTLY the champion (parity asserted in the train self-test).
  * ONNX-clean retrieval: MatMul (key x codebook) + TopK (static k)
    + Gather. No in-graph hashing. Stride 8 (c425 output). Table
    2048 x 128 fp32 = 1 MB per table.
  * Ablation: buffer `gate_scale`; export with gate_scale=0 gives the
    memory-off twin (same weights, gate forced to zero).

Insertion point: after c425 (256ch @H/8), before the up4 stage — the
e1-fusion interference point identified by the v4 two-heads leg.

Arms sharing this file:
  memory  : EngramBlock (codebook retrieval)
  convctl : ConvCtlBlock — equal-parameter conv stack, same key branch,
            same glowness gate, NO table (capacity control)
  glowaug : no block (block=None) — glow-augmentation + boundary-loss
            baseline lives in the train rig, shared by all arms.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ctd-aft-precision"))
from model import CTDSeg  # noqa: E402
from train_precision import load_any_onnx  # noqa: E402

TRUNK_CH = 256          # c425 output channels @H/8
KEY_DIM = 128
HP_DIM = 96             # high-pass trunk projection
EDGE_DIM = 32           # image edge/contrast projection
CODEBOOK_K = 2048
TOPK = 4
TAU = 0.10              # retrieval softmax temperature

FREEZE_SHALLOW = ["c0", "c3", "c6", "c9", "c12", "c16", "c20"]
TRUNK_MODULES = (
    [f"c{n}" for n in (23, 26, 29, 32, 36, 39, 43, 47, 50, 53, 56, 59, 63, 66,
                       70, 73, 77, 81, 84, 87, 90, 93, 97, 101, 104, 111,
                       355, 357, 359, 362, 365, 367, 369, 371, 374, 377,
                       383, 385, 387, 390, 393, 399, 401, 403, 406, 409,
                       415, 417, 419, 422, 425)]
    + ["up1", "up2", "up3"]
)
TAIL_MODULES = ["up4", "c431", "c433", "c435", "c438", "c441", "up5", "c446"]


def _luminance(img: torch.Tensor) -> torch.Tensor:
    """img: [B,3,H,W] RGB in [0,1] -> [B,1,H,W] luminance."""
    w = img.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (img * w).sum(dim=1, keepdim=True)


def _sobel_mag(lum: torch.Tensor) -> torch.Tensor:
    kx = lum.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0],
                         [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    ky = lum.new_tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0],
                         [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
    gx = F.conv2d(lum, kx, padding=1)
    gy = F.conv2d(lum, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-12)


def glowness_map(img: torch.Tensor, out_hw) -> torch.Tensor:
    """Scalar glowness in [0,1] at stride-8 resolution.

    glowness = clamp((lum - local_background) / 0.25, 0, 1) where the
    background is a wide blur of the stride-8 luminance. A glyph core
    under glow sits in a locally bright neighbourhood; plain white
    paper has lum ~= background and scores ~0.
    """
    lum = _luminance(img)
    # H,W divisible by 64 -> stride-8 pool is exact (static, ONNX-clean;
    # adaptive pooling with dynamic output size is avoided on purpose)
    lum8 = F.avg_pool2d(lum, kernel_size=8, stride=8)
    bg8 = F.avg_pool2d(F.pad(lum8, (4, 4, 4, 4), mode="reflect"),
                       kernel_size=9, stride=1)
    return ((lum8 - bg8) / 0.25).clamp(0.0, 1.0)


class KeyBranch(nn.Module):
    """Glow-invariant key: high-pass trunk features + image edges."""

    def __init__(self):
        super().__init__()
        self.hp_proj = nn.Conv2d(TRUNK_CH, HP_DIM, 1, bias=True)
        self.edge_proj = nn.Conv2d(2, EDGE_DIM, 1, bias=True)

    def forward(self, x: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        # high-pass: glow halo is low-frequency; stroke cores are not
        blur = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"),
                            kernel_size=3, stride=1)
        hp = self.hp_proj(x - blur)
        lum = _luminance(img)
        edge = _sobel_mag(lum) / 4.0
        contrast = lum - F.avg_pool2d(
            F.pad(lum, (4, 4, 4, 4), mode="reflect"), kernel_size=9, stride=1)
        e = torch.cat([edge, contrast], dim=1)
        e = F.avg_pool2d(e, kernel_size=8, stride=8)  # static stride-8
        key = torch.cat([hp, self.edge_proj(e)], dim=1)  # [B,128,h,w]
        return F.normalize(key, dim=1)


class _GatedResidual(nn.Module):
    """Shared tail: value projection (zero-init) + glowness gate."""

    def __init__(self):
        super().__init__()
        self.value_proj = nn.Conv2d(KEY_DIM, TRUNK_CH, 1, bias=True)
        nn.init.zeros_(self.value_proj.weight)
        nn.init.zeros_(self.value_proj.bias)
        self.gate_conv = nn.Conv2d(TRUNK_CH + KEY_DIM, 1, 1, bias=True)
        nn.init.normal_(self.gate_conv.weight, std=0.01)
        nn.init.constant_(self.gate_conv.bias, -3.0)
        self.gate_a = nn.Parameter(torch.tensor(2.0))  # glowness slope
        self.register_buffer("gate_scale", torch.tensor(1.0))

    def fuse(self, x, m, img):
        gmap = glowness_map(img, x.shape[-2:])
        logit = self.gate_a * gmap + self.gate_conv(torch.cat([x, m], dim=1))
        gate = torch.sigmoid(logit) * self.gate_scale
        return x + gate * self.value_proj(m), gate


class EngramBlock(_GatedResidual):
    """Sparse codebook memory: MatMul + TopK + Gather retrieval."""

    def __init__(self, k_slots: int = CODEBOOK_K, topk: int = TOPK):
        super().__init__()
        self.k_slots = k_slots
        self.topk = topk
        self.key_branch = KeyBranch()
        self.codebook_keys = nn.Parameter(
            torch.randn(k_slots, KEY_DIM) * 0.5)
        self.codebook_values = nn.Parameter(
            torch.randn(k_slots, KEY_DIM) * 0.05)
        self.last_diag = {}

    def forward(self, x, img):
        key = self.key_branch(x, img)                       # [B,128,h,w]
        b, d, h, w = key.shape
        kf = key.permute(0, 2, 3, 1).reshape(b * h * w, d)
        kk = F.normalize(self.codebook_keys, dim=1)
        sim = kf @ kk.t()                                   # [N,K]
        topv, topi = torch.topk(sim, self.topk, dim=1)      # static k
        weights = torch.softmax(topv / TAU, dim=1)
        vals = self.codebook_values[topi]                   # Gather [N,k,D]
        m = (weights.unsqueeze(-1) * vals).sum(dim=1)       # [N,D]
        m = m.view(b, h, w, d).permute(0, 3, 1, 2)
        out, gate = self.fuse(x, m, img)
        # NOTE: the train rig keeps the model in eval() (frozen BN), so
        # aux/diag must key on grad-enabled, not self.training. ONNX
        # export runs under no_grad+eval, keeping this out of the graph.
        if torch.is_grad_enabled():
            with torch.no_grad():
                usage = torch.zeros(self.k_slots, device=x.device)
                usage.index_add_(0, topi.reshape(-1),
                                 weights.reshape(-1))
                usage = usage / usage.sum().clamp(min=1e-9)
                ent = -(weights.clamp(min=1e-9).log() * weights).sum(1).mean()
                self.last_diag = {
                    "slot_usage_top10_share": float(
                        usage.topk(10).values.sum()),
                    "slot_usage_active": int((usage > 1e-5).sum()),
                    "retrieval_entropy": float(ent),
                    "gate_mean": float(gate.mean()),
                }
            # load-balance + commitment (differentiable, small weights
            # applied by the train rig via aux_loss())
            p_bar = torch.zeros(self.k_slots, device=x.device)
            p_bar.index_add_(0, topi.reshape(-1), weights.reshape(-1))
            p_bar = p_bar / p_bar.sum().clamp(min=1e-9)
            self._lb = self.k_slots * (p_bar * p_bar).sum()
            retrieved_key = (weights.unsqueeze(-1) * kk[topi]).sum(dim=1)
            self._commit = ((kf - retrieved_key.detach()) ** 2).sum(1).mean()
        return out

    def aux_loss(self):
        lb = getattr(self, "_lb", torch.zeros((), device=self.codebook_keys.device))
        cm = getattr(self, "_commit", torch.zeros((), device=self.codebook_keys.device))
        return lb, cm

    def table_params(self) -> int:
        return int(self.codebook_keys.numel() + self.codebook_values.numel())


class ConvCtlBlock(_GatedResidual):
    """Equal-parameter conv control: same key branch + gate, no table.

    Conv stack sized to match the memory tables (2 x 2048 x 128 =
    524,288 params) within a few percent; exact counts asserted in
    the train self-test.
    """

    def __init__(self):
        super().__init__()
        self.key_branch = KeyBranch()
        self.conv1 = nn.Conv2d(KEY_DIM, 176, 3, padding=1)
        self.conv2 = nn.Conv2d(176, 176, 3, padding=1)
        self.conv3 = nn.Conv2d(176, KEY_DIM, 1)
        self.last_diag = {}

    def forward(self, x, img):
        key = self.key_branch(x, img)
        m = self.conv3(F.leaky_relu(
            self.conv2(F.leaky_relu(self.conv1(key), 0.1)), 0.1))
        out, gate = self.fuse(x, m, img)
        if torch.is_grad_enabled():
            with torch.no_grad():
                self.last_diag = {"gate_mean": float(gate.mean())}
        return out

    def aux_loss(self):
        z = torch.zeros((), device=self.conv1.weight.device)
        return z, z

    def table_params(self) -> int:
        return int(sum(p.numel() for p in
                       (self.conv1.weight, self.conv1.bias,
                        self.conv2.weight, self.conv2.bias,
                        self.conv3.weight, self.conv3.bias)))


class CTDSegEngram(CTDSeg):
    """CTDSeg + optional Engram/control block after c425."""

    def __init__(self, arm: str = "memory", k_slots: int = CODEBOOK_K,
                 topk: int = TOPK):
        super().__init__(d4res=True, e1_gate=False)
        assert arm in ("memory", "convctl", "glowaug"), arm
        self.arm = arm
        if arm == "memory":
            self.block = EngramBlock(k_slots=k_slots, topk=topk)
        elif arm == "convctl":
            self.block = ConvCtlBlock()
        else:
            self.block = None

    def decode_trunk(self, feats):
        """CTDSeg.decode() up to and including c425 (256ch @H/8)."""
        x = self.up1(self.neck(feats["spp"]))
        m = torch.cat([feats["e4"], x], dim=1)
        a = self.c383(m)
        a = a + self.c387(self.c385(a))
        x = self.c393(torch.cat([a, self.c390(m)], dim=1))
        x = self.up2(x)
        m = torch.cat([feats["e3"], x], dim=1)
        a = self.c399(m)
        a = a + self.c403(self.c401(a))
        x = self.c409(torch.cat([a, self.c406(m)], dim=1))
        x = self.up3(x)
        m = torch.cat([feats["e2"], x], dim=1)
        a = self.c415(m)
        a = a + self.c419(self.c417(a))
        return self.c425(torch.cat([a, self.c422(m)], dim=1))

    def decode_tail(self, x, e1):
        x = self.up4(x)
        m = torch.cat([e1, x], dim=1)
        a = self.c431(m)
        a = a + self.c435(self.c433(a))
        x = self.c441(torch.cat([a, self.c438(m)], dim=1))
        x = self.up5(x)
        return F.pixel_shuffle(self.c446(x), 2)

    def forward(self, x, return_logits=False):
        feats = self.encode(x)
        t = self.decode_trunk(feats)
        if self.block is not None:
            t = self.block(t, x)
        logits = self.decode_tail(t, feats["e1"])
        return logits if return_logits else torch.sigmoid(logits)

    def param_groups(self):
        def params_of(names):
            out = []
            for n in names:
                mod = getattr(self, n, None)
                if mod is not None:
                    out.extend(mod.parameters())
            return out
        return {
            "frozen_shallow": params_of(FREEZE_SHALLOW),
            "trunk": params_of(TRUNK_MODULES),
            "tail": params_of(TAIL_MODULES),
            "block": list(self.block.parameters()) if self.block else [],
        }

    def config_dict(self):
        d = {"arch": "ctd-engram-v1", "arm": self.arm,
             "insert_after": "c425", "stride": 8,
             "key": "highpass_trunk+image_edge (glow-invariant)",
             "gate": "sigmoid(a*glowness + conv1x1([x,m])), value zero-init",
             "d4res": True, "e1_gate": False,
             "up_widths": list(self.up_widths)}
        if self.arm == "memory":
            d.update({"codebook_k": self.block.k_slots,
                      "key_dim": KEY_DIM, "topk": self.block.topk,
                      "tau": TAU,
                      "table_bytes_fp32": self.block.table_params() * 4})
        if self.block is not None:
            d["block_table_params"] = self.block.table_params()
            d["block_total_params"] = int(
                sum(p.numel() for p in self.block.parameters()))
        return d


def load_champion_engram(model: CTDSegEngram, path: str) -> dict:
    """Load champion weights into the trunk/tail; block keeps its init
    (value projection zero -> exact champion parity at init)."""
    tmp = CTDSeg(d4res=True, e1_gate=False)
    how = load_any_onnx(tmp, path)
    sd = tmp.state_dict()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    block_missing = [k for k in missing if k.startswith("block.")]
    other_missing = [k for k in missing if not k.startswith("block.")]
    assert not other_missing, f"non-block tensors missing: {other_missing}"
    assert not unexpected, f"unexpected tensors: {unexpected}"
    return {"loader": how, "block_tensors_fresh": len(block_missing)}
