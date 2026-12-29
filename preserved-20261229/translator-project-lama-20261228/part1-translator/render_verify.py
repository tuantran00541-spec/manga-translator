"""Render page 8 via the app tool in translator mode; pixel-diff before/after."""
import json, pathlib, shutil, sys
WT = pathlib.Path("/home/hatch/workspace/translator-project-lama-20261228/wt")
PART = pathlib.Path("/home/hatch/workspace/translator-project-lama-20261228/part1-translator")
sys.path.insert(0, str(WT))
from app.agent.session import AgentSessionManager
from app.agent.tools import Workspace
from app.ai_providers import PROVIDERS
from PIL import Image
import numpy as np

mgr = AgentSessionManager(PART / "store2", home=PART / "home-e2e")
def complete(provider, key, model, messages, *, tools):
    return {"text": "ok", "calls": [], "reasoning": "",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
s = mgr.create(PROVIDERS["openai"], "k", "gpt-4o", Workspace(WT), complete=complete)
print(s.command("/translator on")["message"])
out, ok = s._run_call({"id": "r1", "name": "app_render_page",
                       "args": {"chapter_id": "8c74c0cd", "page_index": 8}})
print("RENDER ok=", ok, out[:600])
shutil.copy(WT / "data/output/8c74c0cd/page_008.png", PART / "page8-after.png")
a = np.asarray(Image.open(PART / "page8-before.png").convert("RGB")).astype(int)
b = np.asarray(Image.open(PART / "page8-after.png").convert("RGB")).astype(int)
print("shapes", a.shape, b.shape)
diff = np.abs(a - b).max(axis=2) > 16
ys, xs = np.where(diff)
print("changed_pixels", int(diff.sum()), "bbox x", int(xs.min()), int(xs.max()),
      "y", int(ys.min()), int(ys.max()))
region = diff[621:687, 400:509]
print("changed_in_object_region", int(region.sum()), "of", region.size)
m = json.loads((WT / "data/processed/8c74c0cd/manifest.json").read_text())
pg = m["pages"][8]
print("manifest rendered:", pg.get("rendered"), "render_skipped:", pg.get("render_skipped_objects"))
for o in pg.get("text_objects") or []:
    if o["id"] == "text_ace1ba761a754a27":
        print("manifest translation:", o.get("translation"))
# crop for eye-check
for name in ("before", "after"):
    Image.open(PART / f"page8-{name}.png").crop((330, 540, 560, 760)).resize((460, 440)).save(PART / f"page8-crop-{name}.png")
print("DONE")
