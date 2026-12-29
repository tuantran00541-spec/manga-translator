"""Control: same cases with a real TTF vs missing-default zero-font.
Also glyph-advance check at size 22."""
import sys
sys.path.insert(0, "/home/hatch/workspace/translator-project-lama-20261228/wt")
from PIL import Image, ImageDraw
from app.render.text_renderer import render_text_in_box
from app.render.font_metrics import get_font_object, measure_line_ink

for label, spec in [("zero(missing default)", "app/static/fonts/default.ttf"),
                    ("dejavu", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]:
    from app.config import DEFAULT_FONT
    f = get_font_object(str(DEFAULT_FONT) if "zero" in label else spec, 22)
    d = ImageDraw.Draw(Image.new("RGB", (400, 60)))
    for t in ["NHÌN KIA,", "KHÔNG CÓ G--", "OA, MƯA TO"]:
        m = measure_line_ink(d, t, f, stroke_w=2)
        print(label, t, "ink_w", m[4], "per_char", round(m[4] / len(t), 1))

CASES = [
    ("rot_wow", "OA, MƯA TO QUÁ.", (149, 660, 194, 741), 14),
    ("ant_wet", "TỚ ƯỚT HẾT RỒI.", (133, 818, 209, 958), 14),
    ("overlap", "NHÌN KIA, KHÔNG CÓ G--", (309, 1019, 436, 1106), 20),
    ("seeme", "Cậu có thấy tớ không?", (546, 875, 606, 1035), 21),
]
for name, text, box, cap in CASES:
    for label, fp in [("zero", None),
                      ("dejavu", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]:
        img = Image.new("RGB", (975, 1400), "white")
        stats = {}
        kw = dict(stats=stats, container="bubble", source_cap_px=cap,
                  source_letter_box=box, letter_block=box, compose_layout=True,
                  keep_compounds=True,
                  anchor_center=((box[0] + box[2]) / 2, (box[1] + box[3]) / 2),
                  wrap_width=box[2] - box[0], typography_role="dialogue")
        if fp:
            kw["font_path"] = fp
        try:
            render_text_in_box(img, text, box, **kw)
            print(name, label, "size", stats.get("size"), "lines", stats.get("lines"),
                  "vert", stats.get("vertical_rotated"), "ink", stats.get("ink_box"))
        except Exception as e:  # noqa: BLE001
            print(name, label, "ERR", type(e).__name__, e)
