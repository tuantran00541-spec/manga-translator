"""CTD-Embedding probe: continuous glyph-ness embedding head at c425.

Mechanism (DIFFERENT from the killed Engram codebook — no discrete
slots, no retrieval): every stride-8 cell gets a continuous,
L2-normalized embedding (dim 24) from a small conv head on the c425
features. Two learnable prototypes (glyph / background) live in the
same space. The per-cell glyph-ness score is

    s = cos(e, p_glyph) - cos(e, p_bg)          in [-2, 2]

Training pulls glyph-core cells toward p_glyph and glow/art/negative
cells toward p_bg with a 2-prototype cross-entropy (temperature
0.1). Glow augmentation corrupts positives during training, so the
contrastive loss is what must teach glow-invariance: a glowing core
cell is still pulled to p_glyph.

Fusion (DECLARED BEFORE TRAINING, fixed for all arms):
    logits_final = logits_base + fusion_scale * fusion_w * up8(s)
where up8 is bilinear upsampling by exactly 8 (c425 stride), and
fusion_w is a learnable scalar initialized at 0.0 -> at init every
arm is EXACTLY the champion (parity asserted in the self-test).
fusion_scale is a buffer (1.0); exporting with fusion_scale=0 gives
the same-weights fusion-off twin.

Arms:
  emb   : EmbHead + contrastive prototype loss (train rig).
  noemb : EmbHead identical, contrastive weight 0 — prototypes and
          embedding train ONLY through the task loss via fusion.
          Isolates whether the contrastive objective itself matters.
  ctl   : CtlHead — equal-parameter conv stack producing a stride-8
          logit map directly (no embedding, no prototypes), same
          fusion. Capacity control.

Freeze policy (lesson from the Engram 3-arm run, where the shared
recipe drifted the trunk and every arm failed hard gates): trunk AND
tail are frozen for the whole probe; only the head trains. Any gain
is therefore attributable to the head mechanism, and champion
behaviour elsewhere cannot drift.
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
HID = 64
EMB_DIM = 24
TAU = 0.10              # prototype CE temperature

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


class EmbHead(nn.Module):
    """Continuous embedding + 2 learnable prototypes -> glyph-ness."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(TRUNK_CH, HID, 3, padding=1)
        self.conv2 = nn.Conv2d(HID, EMB_DIM, 1)
        self.p_glyph = nn.Parameter(torch.randn(EMB_DIM) * 0.5)
        self.p_bg = nn.Parameter(torch.randn(EMB_DIM) * 0.5)
        self.fusion_w = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("fusion_scale", torch.tensor(1.0))
        self.last_diag = {}
        self._emb = None  # stashed for the contrastive loss (train)

    def forward(self, x):
        e = self.conv2(F.leaky_relu(self.conv1(x), 0.1))
        e = F.normalize(e, dim=1)                       # [B,D,h,w]
        pg = F.normalize(self.p_glyph, dim=0)
        pb = F.normalize(self.p_bg, dim=0)
        cg = (e * pg.view(1, -1, 1, 1)).sum(dim=1, keepdim=True)
        cb = (e * pb.view(1, -1, 1, 1)).sum(dim=1, keepdim=True)
        s = cg - cb                                     # [B,1,h,w]
        if torch.is_grad_enabled():
            self._emb = e
            with torch.no_grad():
                self.last_diag = {
                    "proto_cos": float((pg * pb).sum()),
                    "fusion_w": float(self.fusion_w),
                    "s_mean": float(s.mean()),
                    "s_std": float(s.std()),
                }
        return s

    def contrastive_loss(self, y, valid):
        """2-prototype CE on stride-8 cells.

        y: [B,1,H,W] GT mask (0/1); valid: [B,1,H,W] valid-pixel mask.
        Core cells: GT fraction >= 0.6 in the 8x8 cell.
        Neg cells: no GT in the cell AND no GT within ~8px (dilated
        GT fraction == 0) — glow rims / art near glyphs count as
        negatives only when clearly outside the glyph neighbourhood.
        Boundary cells are ignored. Returns (loss, diag dict).
        """
        e = self._emb
        assert e is not None, "forward must run before contrastive_loss"
        with torch.no_grad():
            frac = F.avg_pool2d(y, 8, stride=8)
            dil = F.max_pool2d(y, 17, stride=1, padding=8)
            dil_frac = F.avg_pool2d(dil, 8, stride=8)
            vfrac = F.avg_pool2d(valid, 8, stride=8)
            core = (frac >= 0.6) & (vfrac > 0.99)
            neg = (frac == 0) & (dil_frac == 0) & (vfrac > 0.99)
        pg = F.normalize(self.p_glyph, dim=0)
        pb = F.normalize(self.p_bg, dim=0)
        cg = (e * pg.view(1, -1, 1, 1)).sum(dim=1)
        cb = (e * pb.view(1, -1, 1, 1)).sum(dim=1)
        logits2 = torch.stack([cg, cb], dim=1) / TAU   # [B,2,h,w]
        sel = core | neg
        if int(sel.sum()) < 1:
            return e.sum() * 0.0, {"n_core": 0, "n_neg": 0}
        target = torch.where(core, torch.zeros_like(frac, dtype=torch.long),
                             torch.ones_like(frac, dtype=torch.long))
        loss = F.cross_entropy(logits2.permute(0, 2, 3, 1)[sel[:, 0]],
                               target[:, 0][sel[:, 0]])
        with torch.no_grad():
            diag = {
                "n_core": int(core.sum()),
                "n_neg": int(neg.sum()),
                "cos_core_pg": float(cg[core[:, 0]].mean()) if core.any() else None,
                "cos_neg_pg": float(cg[neg[:, 0]].mean()) if neg.any() else None,
                "cos_core_pb": float(cb[core[:, 0]].mean()) if core.any() else None,
                "cos_neg_pb": float(cb[neg[:, 0]].mean()) if neg.any() else None,
            }
            if diag["cos_core_pg"] is not None and diag["cos_neg_pg"] is not None:
                diag["sep_pg"] = diag["cos_core_pg"] - diag["cos_neg_pg"]
        return loss, diag

    def head_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


class CtlHead(nn.Module):
    """Equal-parameter conv control: direct stride-8 logit map."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(TRUNK_CH, HID, 3, padding=1)
        self.conv2 = nn.Conv2d(HID, EMB_DIM, 1)
        self.conv3 = nn.Conv2d(EMB_DIM, 1, 1)
        self.fusion_w = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("fusion_scale", torch.tensor(1.0))
        self.last_diag = {}

    def forward(self, x):
        s = self.conv3(F.leaky_relu(
            self.conv2(F.leaky_relu(self.conv1(x), 0.1)), 0.1))
        if torch.is_grad_enabled():
            with torch.no_grad():
                self.last_diag = {"fusion_w": float(self.fusion_w),
                                  "s_mean": float(s.mean()),
                                  "s_std": float(s.std())}
        return s

    def head_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


class CTDSegEmb(CTDSeg):
    """CTDSeg + embedding/control head fused at the output logits."""

    def __init__(self, arm: str = "emb"):
        super().__init__(d4res=True, e1_gate=False)
        assert arm in ("emb", "noemb", "ctl"), arm
        self.arm = arm
        self.head = CtlHead() if arm == "ctl" else EmbHead()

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
        s = self.head(t)                                # [B,1,H/8,W/8]
        logits = self.decode_tail(t, feats["e1"])
        up = F.interpolate(s, scale_factor=8.0, mode="bilinear",
                           align_corners=False)
        logits = logits + self.head.fusion_scale * self.head.fusion_w * up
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
            "head": list(self.head.parameters()),
        }

    def config_dict(self):
        return {"arch": "ctd-embedding-probe-v1", "arm": self.arm,
                "insert_after": "c425", "stride": 8,
                "emb_dim": EMB_DIM, "hid": HID, "tau": TAU,
                "score": "cos(e,p_glyph)-cos(e,p_bg)" if self.arm != "ctl"
                         else "conv logit map",
                "fusion": "logits + fusion_scale*fusion_w*up8(s); "
                          "fusion_w init 0 (champion parity)",
                "freeze": "trunk+tail frozen whole run; head only trains",
                "d4res": True, "e1_gate": False,
                "up_widths": list(self.up_widths),
                "head_params": self.head.head_params()}


def load_champion_emb(model: CTDSegEmb, path: str) -> dict:
    """Load champion weights into trunk/tail; head keeps its init
    (fusion_w=0 -> exact champion parity at init)."""
    tmp = CTDSeg(d4res=True, e1_gate=False)
    how = load_any_onnx(tmp, path)
    sd = tmp.state_dict()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    head_missing = [k for k in missing if k.startswith("head.")]
    other_missing = [k for k in missing if not k.startswith("head.")]
    assert not other_missing, f"non-head tensors missing: {other_missing}"
    assert not unexpected, f"unexpected tensors: {unexpected}"
    return {"loader": how, "head_tensors_fresh": len(head_missing)}
