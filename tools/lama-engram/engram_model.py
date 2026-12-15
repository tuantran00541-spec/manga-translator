"""Clean-key Engram-analog memory for LaMa (Engram-transfer Phase 2b).

Advisor constraints (session6-engram-claudecode, LaMa section):
- Retrieval keyed on context AMPLIFIES ghost-glow -> key/query must be
  glow-invariant and glow pixels excluded from context pooling.
- Retrieve CLEAN texture: high-pass feature key (glow is low-frequency
  luminance, suppressed by F - avgpool(F)), ring/valid pooling weights
  multiplied by (1 - glow_map).
- ONNX: MatMul distances + static TopK(k=4) + Gather, stride 8
  (bottleneck), table 512x(128+512) fp32 ~= 1.3MB, zero-init gate path
  (r_proj and Wloc zero-init -> identity at init; gate=0 ablation is
  bit-exact winner).
- Equal-parameter control: same query/gate/local plumbing, codebook
  replaced by an MLP sized to match parameter count.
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
    """Glow estimate at bottleneck scale from the (masked) input image.

    Glow = high luminance with low saturation (halo around glowing SFX).
    Computed on valid pixels only in effect (hole is zeroed upstream).
    """
    lum = image.mean(dim=1, keepdim=True)
    sat = image.amax(dim=1, keepdim=True) - image.amin(dim=1, keepdim=True)
    glow = torch.clamp((lum - 0.70) * 5.0, 0.0, 1.0) * \
        torch.clamp(1.0 - sat * 3.0, 0.0, 1.0)
    return _pool8(glow)


def context_query(feat, image, mask):
    """Glow-invariant context descriptor + spatial weights.

    Returns (q_in [B,2C], hole8 [B,1,h,w], glow_frac [B,1]).
    Pooling excludes glow pixels; features are high-passed so the key
    cannot encode raw halo luminance.
    """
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


class CleanKeyMemory(nn.Module):
    def __init__(self, channels=512, slots=512, key_dim=128, q_dim=256,
                 topk=4):
        super().__init__()
        self.channels = channels
        self.slots = slots
        self.key_dim = key_dim
        self.topk = topk
        self.q_proj = nn.Linear(2 * channels, q_dim)
        self.key_proj = nn.Linear(q_dim, key_dim)
        self.keys = nn.Parameter(torch.randn(slots, key_dim) * 0.02)
        self.values = nn.Parameter(torch.randn(slots, channels) * 0.02)
        self.r_proj = nn.Linear(channels, channels)
        nn.init.zeros_(self.r_proj.weight)
        nn.init.zeros_(self.r_proj.bias)
        self.gate = nn.Linear(q_dim + channels + 1, channels)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)
        self.wloc = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.wloc.weight)
        nn.init.zeros_(self.wloc.bias)
        self.enabled = True
        self.shuffled = False
        self._perm = None
        self.last_stats = {}

    def set_shuffled(self, on, seed=1234):
        self.shuffled = on
        if on:
            g = torch.Generator().manual_seed(seed)
            self._perm = torch.randperm(self.slots, generator=g)
        else:
            self._perm = None

    def forward(self, feat, image, mask):
        if not self.enabled:
            return feat
        q_in, hole8, glow_frac = context_query(feat, image, mask)
        q = self.q_proj(q_in)
        qk = self.key_proj(q)
        scores = torch.matmul(qk, self.keys.t()) / (self.key_dim ** 0.5)
        top_scores, idx = torch.topk(scores, self.topk, dim=1)
        values = self.values
        if self.shuffled and self._perm is not None:
            values = values[self._perm.to(values.device)]
        gathered = values[idx]  # [B, topk, C] (Gather)
        w = torch.softmax(top_scores, dim=1)
        r = (gathered * w.unsqueeze(-1)).sum(dim=1)
        with torch.no_grad():
            ent = -(w.clamp(min=1e-9).log() * w).sum(dim=1).mean()
            self.last_stats = {
                "attn_entropy": float(ent),
                "attn_top1": float(w[:, 0].mean()),
                "glow_frac": float(glow_frac.mean()),
            }
        r = self.r_proj(r)
        g = torch.sigmoid(self.gate(
            torch.cat([q, r, glow_frac], dim=1))).unsqueeze(-1).unsqueeze(-1)
        with torch.no_grad():
            self.last_stats["gate_mean"] = float(g.mean())
            self.last_stats["gate_max"] = float(g.amax())
        return feat + hole8 * g * (r.unsqueeze(-1).unsqueeze(-1)
                                    + self.wloc(feat))


class EqualParamControl(nn.Module):
    """Same plumbing as CleanKeyMemory; codebook -> MLP (matched params)."""

    def __init__(self, channels=512, q_dim=256, hidden=424):
        super().__init__()
        self.channels = channels
        self.q_proj = nn.Linear(2 * channels, q_dim)
        self.mlp1 = nn.Linear(q_dim, hidden)
        self.mlp2 = nn.Linear(hidden, channels)
        nn.init.zeros_(self.mlp2.weight)
        nn.init.zeros_(self.mlp2.bias)
        self.gate = nn.Linear(q_dim + channels + 1, channels)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)
        self.wloc = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.wloc.weight)
        nn.init.zeros_(self.wloc.bias)
        self.enabled = True
        self.last_stats = {}

    def forward(self, feat, image, mask):
        if not self.enabled:
            return feat
        q_in, hole8, glow_frac = context_query(feat, image, mask)
        q = self.q_proj(q_in)
        r = self.mlp2(F.gelu(self.mlp1(q)))
        g = torch.sigmoid(self.gate(
            torch.cat([q, r, glow_frac], dim=1))).unsqueeze(-1).unsqueeze(-1)
        with torch.no_grad():
            self.last_stats = {"gate_mean": float(g.mean()),
                               "gate_max": float(g.amax()),
                               "glow_frac": float(glow_frac.mean())}
        return feat + hole8 * g * (r.unsqueeze(-1).unsqueeze(-1)
                                    + self.wloc(feat))


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def matched_control(channels=512, slots=512, key_dim=128, q_dim=256):
    """Build control whose retrieval params match the codebook's."""
    mem = CleanKeyMemory(channels, slots, key_dim, q_dim)
    # retrieval params: keys+values+key_proj+r_proj vs mlp1+mlp2
    target = (slots * key_dim + slots * channels
              + q_dim * key_dim + key_dim
              + channels * channels + channels)
    # mlp params: q_dim*h + h + h*channels + channels
    h = max(16, round((target - channels) / (q_dim + 1 + channels)))
    ctl = EqualParamControl(channels, q_dim, hidden=h)
    pm, pc = count_params(mem), count_params(ctl)
    assert abs(pm - pc) / pm < 0.02, f"param mismatch mem={pm} ctl={pc}"
    return mem, ctl, h


class EngramLaMa(nn.Module):
    """Winner generator + memory injected after ConcatTupleLayer.

    self.model is the generator's Sequential directly, so B-combo
    get_submodule paths ("model.10.conv1") and
    export_winner.export_onnx resolve exactly as on the bare generator.
    """

    def __init__(self, generator, memory):
        super().__init__()
        self.model = generator.model
        self.memory = memory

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
