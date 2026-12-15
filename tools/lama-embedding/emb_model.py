"""LaMa-Embedding probe: continuous patch-embedding retrieval (learned
PatchMatch) injected at the LaMa bottleneck (stride 8, C=512).

Mechanism under test (vs the failed discrete Engram codebook, where
MEM ~= shuffled and retrieval contributed 0): every hole position gets a
learned patch embedding (1x1 conv on high-pass features, glow-invariant
by construction); candidate patches are 16px valid-region patches from
the SAME crop (2x2-pooled bottleneck features); continuous softmax
attention over embedding similarity mixes candidate value features into
the hole. No slots, no TopK: weights are dense and differentiable.

Arms share ONE module class and identical parameter counts:
  EMB  attn_mode="sim"     scores = Q.K / sqrt(d) (+ valid mask bias)
  CTL  attn_mode="flip"    K candidate axis reversed before scoring:
                           same params/FLOPs, all params trainable, but
                           Q-K-V correspondence is destroyed (1x1 convs
                           carry no position info, so the flip cannot be
                           unlearned). Retrieval-by-similarity is off.
  ABL  attn_mode="uniform" eval/export-time ablation of the trained EMB
                           weights: attention = uniform over valid
                           candidates. Must fall back to CTL if the EMB
                           gain really comes from similarity retrieval.

Identity at init: out_proj and wloc are zero-init, so on == winner
bit-exactly before training (asserted in emb_train.py). ONNX opset18:
Conv / AvgPool / MatMul / Softmax / Add broadcast; spatial reshapes go
through reshape_as so dynamic H/W survive TorchScript export.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

BOTTLENECK_SPLIT = 24  # model.model[:24] ends at ConcatTupleLayer (512ch)


def _pool8(x):
    """Exact /8 downsample matching the 3 FFC downsamplers (shape-safe)."""
    x = F.avg_pool2d(x, 2)
    x = F.avg_pool2d(x, 2)
    x = F.avg_pool2d(x, 2)
    return x


def glow_map8(image, mask):
    lum = image.mean(dim=1, keepdim=True)
    sat = image.amax(dim=1, keepdim=True) - image.amin(dim=1, keepdim=True)
    glow = torch.clamp((lum - 0.70) * 5.0, 0.0, 1.0) * \
        torch.clamp(1.0 - sat * 3.0, 0.0, 1.0)
    return _pool8(glow)


def context_query(feat, image, mask):
    """Glow-invariant pooled context for the gate (engram plumbing)."""
    hole8 = _pool8(mask.clamp(0.0, 1.0))
    glow8 = glow_map8(image, mask)
    hp = feat - F.avg_pool2d(feat, 3, stride=1, padding=1)
    dil = F.max_pool2d(hole8, 3, stride=1, padding=1)
    ring_raw = torch.clamp(dil - hole8, 0.0, 1.0)
    ring = ring_raw * (1.0 - glow8)
    valid = (1.0 - hole8) * (1.0 - glow8)

    def wavg(w):
        denom = w.sum(dim=(2, 3)).clamp(min=1.0)
        return (hp * w).sum(dim=(2, 3)) / denom

    q_ring = wavg(ring)
    q_val = wavg(valid)
    glow_frac = (glow8 * ring_raw).sum(dim=(2, 3)) / \
        ring_raw.sum(dim=(2, 3)).clamp(min=1.0)
    return torch.cat([q_ring, q_val], dim=1), hole8, glow_frac


class PatchRetrieval(nn.Module):
    def __init__(self, channels=512, emb_dim=128, v_dim=256, q_dim=256):
        super().__init__()
        self.channels = channels
        self.emb_dim = emb_dim
        self.q_conv = nn.Conv2d(channels, emb_dim, 1)
        self.k_conv = nn.Conv2d(channels, emb_dim, 1)
        self.v_conv = nn.Conv2d(channels, v_dim, 1)
        self.out_proj = nn.Conv2d(v_dim, channels, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.wloc = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.wloc.weight)
        nn.init.zeros_(self.wloc.bias)
        self.q_proj = nn.Linear(2 * channels, q_dim)
        self.gate = nn.Linear(q_dim + channels + 1, channels)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)
        self.enabled = True
        self.attn_mode = "sim"  # sim | flip | uniform
        self.last_stats = {}

    def forward(self, feat, image, mask):
        if not self.enabled:
            return feat
        hole8 = _pool8(mask.clamp(0.0, 1.0))
        valid8 = 1.0 - hole8
        hp = feat - F.avg_pool2d(feat, 3, stride=1, padding=1)

        q = self.q_conv(hp).flatten(2).transpose(1, 2)          # B,HW,d
        kc = F.avg_pool2d(self.k_conv(hp), 2)                   # 16px patches
        vc = F.avg_pool2d(self.v_conv(feat), 2)
        v_full = self.v_conv(feat)                              # shape anchor
        k = kc.flatten(2).transpose(1, 2)                       # B,Nc,d
        v = vc.flatten(2).transpose(1, 2)                       # B,Nc,v_dim
        valid_c = F.avg_pool2d(valid8, 2).flatten(2)            # B,1,Nc
        bias = torch.where(valid_c > 0.5,
                           torch.zeros_like(valid_c),
                           torch.full_like(valid_c, -1e4))

        if self.attn_mode == "uniform":
            attn = torch.softmax(bias, dim=-1)                  # B,1,Nc
            r = torch.matmul(attn, v)                           # B,1,v_dim
            r_map = r.transpose(1, 2).unsqueeze(-1)             # B,v_dim,1,1
        else:
            kk = k.flip(1) if self.attn_mode == "flip" else k
            scores = torch.matmul(q, kk.transpose(1, 2)) / \
                (self.emb_dim ** 0.5) + bias
            attn = torch.softmax(scores, dim=-1)                # B,HW,Nc
            r = torch.matmul(attn, v)                           # B,HW,v_dim
            r_map = r.transpose(1, 2).reshape_as(v_full)
        with torch.no_grad():
            ent = -(attn.clamp(min=1e-9).log() * attn).sum(dim=-1).mean()
            nvalid = (valid_c > 0.5).float().sum(dim=-1).mean()
            self.last_stats = {
                "attn_entropy": float(ent),
                "attn_top1": float(attn.amax(dim=-1).mean()),
                "nvalid": float(nvalid),
            }
        r_full = self.out_proj(r_map)                           # B,C,h,w|1,1

        q_in, _, glow_frac = context_query(feat, image, mask)
        qg = self.q_proj(q_in)
        denom = hole8.sum(dim=(2, 3)).clamp(min=1.0)
        r_pool = (r_full * hole8).sum(dim=(2, 3)) / denom
        g = torch.sigmoid(self.gate(
            torch.cat([qg, r_pool, glow_frac], dim=1))).unsqueeze(-1).unsqueeze(-1)
        with torch.no_grad():
            self.last_stats["gate_mean"] = float(g.mean())
            self.last_stats["gate_max"] = float(g.amax())
            self.last_stats["glow_frac"] = float(glow_frac.mean())
        return feat + hole8 * g * (r_full + self.wloc(feat))


def count_params(module):
    return sum(p.numel() for p in module.parameters())


class EmbLaMa(nn.Module):
    """Winner generator + patch retrieval after ConcatTupleLayer."""

    def __init__(self, generator, module):
        super().__init__()
        self.model = generator.model
        self.memory = module  # name kept so export paths match engram rig

    def forward(self, x):
        image = x[:, :3]
        mask = x[:, 3:4]
        feat = x
        for i in range(BOTTLENECK_SPLIT):
            feat = self.model[i](feat)
        feat = self.memory(feat, image, mask)
        for i in range(BOTTLENECK_SPLIT, len(self.model)):
            feat = self.model[i](feat)
        return feat
