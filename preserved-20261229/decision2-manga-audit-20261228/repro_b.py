"""Worker B minimal repro: real Mieruko geometry (metrics-ch1/ch2) through
current-tip render_text_in_box, caller-like style (bubble, compose_layout,
anchor_center=frame centre, wrap_width=frame width, letter_block=region).
No server, no translation. Run from wt/: python3 repro_b.py
"""
import sys
sys.path.insert(0, "/home/hatch/workspace/translator-project-lama-20261228/wt")
from PIL import Image, ImageDraw
from app.render.text_renderer import render_text_in_box

CASES = [
    # name, text, box(region from metrics), cap
    ("rot_wow_ch1p1", "OA, MƯA TO QUÁ.", (149, 660, 194, 741), 14),
    ("rot_skirt_ch1p1", "VÁY TỚ CŨNG ƯỚT SẠCH.", (17, 1089, 61, 1167), None),
    ("rot_seeme_ch1p3", "Cậu có thấy tớ không?", (546, 875, 606, 1035), 21),
    ("ant_wet_ch1p1", "TỚ ƯỚT HẾT RỒI.", (133, 818, 209, 958), 14),
    ("ant_salt_ch1p5", "Hay là để ít muối trước khi ngủ đi.", (761, 688, 848, 805), 9),
    ("ant_rosary_ch1p11", "Một chuỗi hạt...", (186, 588, 242, 635), 9),
    ("overlap_ch2p9", "NHÌN KIA, KHÔNG CÓ G--", (309, 1019, 436, 1106), 20),
    ("ctrl_wide", "Cậu có thấy tớ không?", (300, 600, 560, 760), 21),
]

crops = []
for name, text, box, cap in CASES:
    img = Image.new("RGB", (975, 1400), "white")
    stats = {}
    try:
        out = render_text_in_box(
            img, text, box, stats=stats, container="bubble",
            source_cap_px=cap, source_letter_box=box, letter_block=box,
            compose_layout=True, keep_compounds=True,
            anchor_center=((box[0] + box[2]) / 2, (box[1] + box[3]) / 2),
            wrap_width=box[2] - box[0], typography_role="dialogue",
        )
        err = ""
    except Exception as e:  # noqa: BLE001
        out, err = img, f"{type(e).__name__}: {e}"
    keys = ("size", "lines", "vertical_rotated", "angle_deg", "writing_mode",
            "lines_source", "frame", "frame_source", "ink_box", "draw_box",
            "floor_px", "preferred_size", "layout_score")
    print(name, f"box={box[2]-box[0]}x{box[3]-box[1]} cap={cap}", err,
          {k: stats.get(k) for k in keys if stats.get(k) is not None})
    pad = 30
    crop = out.crop((max(0, box[0] - pad), max(0, box[1] - pad),
                     min(975, box[2] + pad), min(1400, box[3] + pad)))
    d = ImageDraw.Draw(crop)
    d.rectangle([pad, pad, pad + box[2] - box[0], pad + box[3] - box[1]], outline="red")
    crops.append((name, crop))

W = max(c.width for _, c in crops)
H = sum(c.height + 18 for _, c in crops)
sheet = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(sheet)
y = 0
for name, c in crops:
    d.text((2, y + 2), name, fill="blue")
    sheet.paste(c, (0, y + 18))
    y += c.height + 18
sheet.save("/home/hatch/workspace/decision2-manga-audit-20261228/repro_b_sheet.jpg", quality=80)
print("sheet", sheet.size)
