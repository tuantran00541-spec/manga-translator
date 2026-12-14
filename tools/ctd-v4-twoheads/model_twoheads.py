"""CTD v4 two-heads model: shared trunk + two duplicated decoder tails.

Branch point: AFTER c425 (256ch @H/8, output of the up3 decoder stage).
Each branch duplicates the whole up4 stage (up4, c431, c433/c435 D4res,
c438, c441, up5, c446) — the only stage that fuses the finest skip
(e1, 64ch @H/4). Rationale: glow/SFX vs dialogue interference lives
exactly in that e1 fusion (thin stroke cores vs halo suppression);
branching after c441 would leave the fusion shared, branching one stage
deeper (up3 stage, 512ch) would duplicate ~3x more params/compute for
a stage whose e2 skip is far less style-specific.

Heads: A = dialogue/narration (bubble/box typeset text),
       B = display/SFX/glow/free text. Routing lives in head_routing.py.

Init: load a single-head champion ONNX (torch-names or V1 names) into a
temporary CTDSeg, copy trunk tensors 1:1, duplicate the up4-stage
tensors into both branches. At init both channels therefore reproduce
the champion output exactly (asserted in the smoke test).

Output: sigmoid probabilities, 2 channels [A, B], dynamic H/W
(H and W must be divisible by 64 — same constraint as CTDSeg).
Inference contract (Worker C): mask = max(A, B) with per-head
thresholds thrA/thrB swept on val/raw gates.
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
from model import CTDSeg, CLReLU, UpConv, load_onnx_weights  # noqa: E402

BRANCH_POINT = "after_c425"
# modules of the duplicated up4 stage (names inside CTDSeg / Branch)
BRANCH_MODULES = ["up4", "c431", "c433", "c435", "c438", "c441", "up5", "c446"]
# shared-trunk modules that stay frozen for the first N steps (train rig)
TRUNK_MODULES = (
    [f"c{n}" for n in (23, 26, 29, 32, 36, 39, 43, 47, 50, 53, 56, 59, 63, 66,
                       70, 73, 77, 81, 84, 87, 90, 93, 97, 101, 104, 111,
                       355, 357, 359, 362, 365, 367, 369, 371, 374, 377,
                       383, 385, 387, 390, 393, 399, 401, 403, 406, 409,
                       415, 417, 419, 422, 425)]
    + ["up1", "up2", "up3"]
)
FREEZE_SHALLOW = ["c0", "c3", "c6", "c9", "c12", "c16", "c20"]  # stem+E1, always frozen


class Branch(nn.Module):
    """Duplicated up4 stage: 256ch @H/8 + e1 skip -> 1ch logits @H."""

    def __init__(self):
        super().__init__()
        self.up4 = UpConv(256, 512)
        self.c431 = CLReLU(192, 64, 1)
        self.c433 = CLReLU(64, 64, 1)
        self.c435 = CLReLU(64, 64, 3, p=1)
        self.c438 = CLReLU(192, 64, 1)
        self.c441 = CLReLU(128, 128, 1)
        self.up5 = UpConv(128, 256)
        self.c446 = nn.Conv2d(64, 4, 3, stride=1, padding=1, bias=False)

    def forward(self, x, e1):
        x = self.up4(x)                              # 128ch @H/4
        m = torch.cat([e1, x], dim=1)                # 192
        a = self.c431(m)
        a = a + self.c435(self.c433(a))              # D4res
        x = self.c441(torch.cat([a, self.c438(m)], dim=1))
        x = self.up5(x)                              # 64ch @H/2
        return F.pixel_shuffle(self.c446(x), 2)      # logits @H


class CTDSegTwoHeads(CTDSeg):
    """CTDSeg trunk (encoder+neck+up1..up3 stages) + branch_a/branch_b."""

    def __init__(self):
        super().__init__(d4res=True, e1_gate=False)
        self.branch_a = Branch()
        self.branch_b = Branch()
        # drop the single-head up4 stage inherited from CTDSeg
        for name in BRANCH_MODULES:
            delattr(self, name)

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

    def forward(self, x, return_logits=False):
        feats = self.encode(x)
        t = self.decode_trunk(feats)
        logits = torch.cat([self.branch_a(t, feats["e1"]),
                            self.branch_b(t, feats["e1"])], dim=1)
        return logits if return_logits else torch.sigmoid(logits)

    # ---- parameter groups for the train rig ----
    def param_groups(self):
        def params_of(names):
            out = []
            for n in names:
                out.extend(getattr(self, n).parameters())
            return out
        return {
            "frozen_shallow": params_of(FREEZE_SHALLOW),
            "trunk": params_of(TRUNK_MODULES),
            "branch_a": list(self.branch_a.parameters()),
            "branch_b": list(self.branch_b.parameters()),
        }

    def config_dict(self):
        return {"arch": "ctd-twoheads-v1", "branch_point": BRANCH_POINT,
                "heads": ["A_dialogue_narration", "B_display_sfx_glow_free"],
                "d4res": True, "e1_gate": False,
                "up_widths": list(self.up_widths)}


def _load_single_head_onnx(tmp: CTDSeg, path: str) -> str:
    """load_any_onnx from train_precision.py, kept local to avoid a cycle."""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(path)
    names = [t.name for t in m.graph.initializer]
    sd_keys = set(tmp.state_dict().keys())
    if names and all(n in sd_keys for n in names):
        sd = {t.name: torch.from_numpy(numpy_helper.to_array(t).copy())
              for t in m.graph.initializer}
        missing = {k for k in sd_keys - set(sd)
                   if not k.endswith("num_batches_tracked")}
        assert not missing, f"missing tensors in {path}: {sorted(missing)}"
        tmp.load_state_dict(sd, strict=False)
        return f"torch-names ({len(sd)} tensors)"
    loaded, missing, skipped = load_onnx_weights(tmp, path)
    return f"v1-names ({len(loaded)} tensors, skipped={skipped})"


def load_champion_twoheads(model: CTDSegTwoHeads, path: str) -> dict:
    """Init two-heads from a single-head champion ONNX.

    Trunk tensors copy 1:1; up4-stage tensors duplicate into branch_a
    and branch_b. Asserts every champion tensor is consumed exactly
    once (trunk) or twice (branch stage) and every two-heads tensor is
    filled. Returns an init report dict (stored in the checkpoint).
    """
    tmp = CTDSeg()
    how = _load_single_head_onnx(tmp, path)
    src = tmp.state_dict()
    dst = model.state_dict()
    branch_prefixes = tuple(f"{n}." for n in BRANCH_MODULES)
    new_sd, consumed = {}, {}
    for k, v in dst.items():
        if k.startswith("branch_a.") or k.startswith("branch_b."):
            sk = k.split(".", 1)[1]
            assert sk in src, f"branch key {k} has no champion source {sk}"
            new_sd[k] = src[sk].clone()
            consumed[sk] = consumed.get(sk, 0) + 1
        else:
            assert k in src, f"trunk key {k} missing in champion"
            new_sd[k] = src[k].clone()
            consumed[k] = consumed.get(k, 0) + 1
    unused = sorted(set(src) - set(consumed))
    wrong_dup = sorted(k for k, c in consumed.items()
                       if c != (2 if k.startswith(branch_prefixes) else 1))
    assert not unused, f"champion tensors not consumed: {unused}"
    assert not wrong_dup, f"tensors consumed wrong #times: {wrong_dup}"
    model.load_state_dict(new_sd, strict=True)
    n_branch = sum(1 for k in consumed if k.startswith(branch_prefixes))
    return {"init_path": path, "loader": how,
            "champion_tensors": len(src),
            "trunk_tensors": len(consumed) - n_branch,
            "branch_tensors_duplicated": n_branch,
            "missing": [], "extra_unused": []}
