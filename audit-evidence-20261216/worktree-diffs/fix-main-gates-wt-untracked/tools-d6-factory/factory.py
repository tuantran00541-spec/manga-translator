#!/usr/bin/env python3
"""D6 exact-alpha factory (leg D6, 2026-12-15).

Generates exact-alpha text samples: I = a*F + (1-a)*B with layered
alpha (halo under glyph), a_core / a_halo stored separately.
Exactness gate verifies from stored files per batch.
"""
import argparse, hashlib, io, json, math, os, random, sys, tarfile, time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import binary_dilation, gaussian_filter

CANVAS = 320
SS = 2  # supersample factor for glyph rendering

# ---------------------------------------------------------------- fonts
FONT_CANDIDATES = [
    # (key, [paths], ttc_index, scripts, style)
    ("dejavu", ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"], 0, "latin vi", "sans"),
    ("dejavu_b", ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"], 0, "latin vi", "bold"),
    ("dejavu_i", ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Oblique.ttf"], 0, "latin vi", "italic"),
    ("dejavu_serif", ["/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"], 0, "latin vi", "serif"),
    ("dejavu_serif_b", ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"], 0, "latin vi", "serif_bold"),
    ("dejavu_serif_i", ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf"], 0, "latin vi", "serif_italic"),
    ("liberation", ["/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"], 0, "latin vi", "sans"),
    ("liberation_b", ["/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"], 0, "latin vi", "bold"),
    ("liberation_i", ["/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf"], 0, "latin vi", "italic"),
    ("liberation_serif_i", ["/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"], 0, "latin vi", "serif_italic"),
    ("noto", ["/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"], 0, "latin vi", "sans"),
    ("noto_b", ["/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"], 0, "latin vi", "bold"),
    ("noto_serif_i", ["/usr/share/fonts/truetype/noto/NotoSerif-Italic.ttf"], 0, "latin vi", "serif_italic"),
    ("noto_serif_b", ["/usr/share/fonts/truetype/noto/NotoSerif-Bold.ttf"], 0, "latin vi", "serif_bold"),
    ("anime_ace", ["FONTS/anime_ace.ttf"], 0, "latin", "display"),
    ("anime_ace3", ["FONTS/anime_ace_3.ttf"], 0, "latin", "display"),
    ("comic_shanns", ["FONTS/comic shanns 2.ttf"], 0, "latin", "display"),
    ("cjk_kr", ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"], 1, "hangul cjk", "sans"),
    ("cjk_kr_b", ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"], 1, "hangul cjk", "bold"),
    ("cjk_sc", ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"], 2, "cjk", "sans"),
    ("cjk_serif_kr", ["/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"], 1, "hangul cjk", "serif"),
]
TEST_STR = {"latin": "AgRz", "vi": "ếữộ", "hangul": "한글", "cjk": "漢字"}

def load_fonts(fonts_dir):
    fonts = {}
    for key, paths, idx, scripts, style in FONT_CANDIDATES:
        for p in paths:
            pp = p.replace("FONTS", fonts_dir)
            if not os.path.exists(pp):
                continue
            ok_scripts = []
            for sc in scripts.split():
                try:
                    f = ImageFont.truetype(pp, 40, index=idx)
                    im = Image.new("L", (160, 60), 0)
                    ImageDraw.Draw(im).text((4, 4), TEST_STR[sc], font=f, fill=255)
                    a = np.asarray(im)
                    im2 = Image.new("L", (160, 60), 0)
                    ImageDraw.Draw(im2).text((4, 4), TEST_STR[sc][::-1], font=f, fill=255)
                    if (a > 0).sum() > 40 and not np.array_equal(a, np.asarray(im2)):
                        ok_scripts.append(sc)
                except Exception:
                    pass
            if ok_scripts:
                fonts[key] = {"path": pp, "index": idx, "scripts": ok_scripts, "style": style}
            break
    return fonts

def get_font(fonts, key, size):
    f = fonts[key]
    return ImageFont.truetype(f["path"], int(size), index=f["index"])

# ---------------------------------------------------------------- text
EN_WORDS = """the of and a to in is you that it he was for on are as with his they i at be this have from or one had by word but not what all were we when your can said there use an each which she do how their if will up other about out many then them these so some her would make like him into time has look two more write go see number no way could people my than first water been call who oil its now find long down day did get come made may part over new sound take only little work know place year live me back give most very after thing our just name good sentence man think say great where help through much before line right too mean old any same tell boy follow came want show also around form three small set put end does another well large must big even such because turn here why ask went men read need land different home us move try kind hand picture again change off play spell air away animal house point page letter mother answer found study still learn should world high every near add food between own below country plant last school father keep tree never start city earth eye light thought head under story saw left few while along might close something seem next hard open example begin life always those both paper together got group often run watch hold fear sword night blood fire wind shadow king queen heart soul blade storm thunder silent crimson azure golden fallen eternal broken hidden secret ancient whisper scream tremble vanish awaken descend ascend burn freeze shatter pierce devour summon seal curse blessing fate destiny heaven hell abyss void chaos order light darkness dawn dusk moon star sun dragon phoenix tiger wolf serpent eagle lion bear fox rabbit deer horse snake turtle""".split()
VI_WORDS = """ngươi ta hắn nàng kiếm pháp tu luyện linh khí thiên địa nhân gian võ lâm giang hồ môn phái sư phụ đệ tử huynh đệ tỷ muội bằng hữu kẻ thù trận chiến sinh tử luân hồi định mệnh thiên cơ bí mật cổ xưa truyền thuyết anh hùng hào kiệt cao thủ tuyệt chiêu nội công chân khí đan điền kinh mạch huyệt đạo thần binh lợi khí bảo vật linh dược tiên đan ma đạo chính đạo tà đạo yêu ma quỷ quái thần tiên phật tổ đạo sĩ hòa thượng ni cô thư sinh tiểu thư công tử vương gia hoàng đế triều đình giang sơn xã tắc bách tính thiên hạ vạn vật chúng sinh khổ đau hạnh phúc bi thương vui mừng giận dữ sợ hãi kinh ngạc nghi ngờ tin tưởng phản bội trung thành hiếu nghĩa nhân từ tàn nhẫn lạnh lùng ấm áp dịu dàng mạnh mẽ yếu đuối thông minh ngu ngốc dũng cảm hèn nhát kiêu ngạo khiêm tốn tham lam hào phóng""".split()
SFX_EN = "BOOM BANG CRASH SLASH STAB WHAM THUD CRACK SMASH WHOOSH SWISH CLANG RUMBLE ROAR SCREAM GASP TREMBLE SHIVER GLOW FLASH BURST SHATTER PIERCE DASH LEAP STRIKE BLOCK DODGE COUNTER BLAZE FREEZE SHOCK WAVE PULSE SURGE ECHO WHISPER MURMUR CHUCKLE SOB GULP PANT HUFF GRAB TAP KNOCK RATTLE CREAK SIZZLE DRIP SPLASH BUBBLE SPARK FLARE GLIMMER TWINKLE".split()
SFX_KR = "쾅 쿵 쾅쾅 우르릉 번쩍 반짝 휘익 휙 착 척 턱 쿵쿵 두근 두근두근 덜덜 부들부들 스르륵 사삭 파삭 와르르 쩌억 쩍 갈라짐 번쩍번쩍 우웅 웅웅 지직 지지직 파지직 활활 타오름 얼음 쨍그랑 와장창 우당탕 쿵쾅 삐걱 삐걱삐걱 덜컹 철컥 철컥철컥".split()
SFX_CJK = "ドン バン ガン ズドン バキッ ギャア ドカン バーン ズン ガシャン バリバリ ゴゴゴ ザワザワ ドキドキ バクバク ギラッ ピカッ ズズン ドーン ガーン バサッ ヒュッ シュッ ザッ バッ ドッ ガッ ズッ バリッ ガリッ ズズッ ドドド バババ ガガガ".split()
HANGUL_SYL = "한글사람마음하늘땅바다산강별달해구름바람비눈꽃나무풀돌길집문창방책글말소리빛그림자꿈사랑미움기쁨슬픔분노공포놀람희망절망용기힘약함빠름느림크다작다높다낮다깊다얕다밝다어둡다뜨겁다차갑다강하다부드럽다거칠다조용하다시끄럽다아름답다추하다새롭다오래되다젊다늙다살다죽다오다간다보다듣다말하다웃다울다싸우다이기다지다잡다놓다열다닫다찾다잃다만나다헤어지다기다리다서두르다"
CJK_CHARS = "漢字日本語中国韓国山川田中小大上下左右前後内外高低長短強弱明暗新旧生死愛憎喜怒哀楽夢幻影光闇天地震雷風雨雪花月星太陽海空雲霧森林石金銀銅鉄剣刀弓矢槍盾鎧城村町国王女王子姫騎士魔法呪文封印結界召喚破壊創造再生転生輪廻運命宿命因縁業報"

def make_text(rng, stratum):
    if stratum in ("glow", "sfx_nonglow"):
        r = rng.random()
        if r < 0.5:
            n = rng.choice([1, 1, 2, 2, 3])
            return " ".join(rng.choice(SFX_EN) for _ in range(n)), "latin"
        elif r < 0.8:
            n = rng.choice([1, 1, 2])
            return " ".join(rng.choice(SFX_KR) for _ in range(n)), "hangul"
        else:
            return rng.choice(SFX_CJK), "cjk"
    # dialogue-like
    r = rng.random()
    if r < 0.45:
        n = rng.randint(3, 12)
        t = " ".join(rng.choice(EN_WORDS) for _ in range(n))
        return t[0].upper() + t[1:] + rng.choice([".", "!", "?", "...", ""]), "latin"
    elif r < 0.65:
        n = rng.randint(3, 10)
        t = " ".join(rng.choice(VI_WORDS) for _ in range(n))
        return t[0].upper() + t[1:] + rng.choice([".", "!", "?", "..."]), "vi"
    elif r < 0.85:
        n = rng.randint(4, 14)
        return "".join(rng.choice(HANGUL_SYL) for _ in range(n)), "hangul"
    else:
        n = rng.randint(4, 12)
        return "".join(rng.choice(CJK_CHARS) for _ in range(n)), "cjk"

# ---------------------------------------------------------------- canvases
def synth_tone(rng, w, h, dark=False):
    freq = rng.uniform(3.5, 9)
    ang = rng.uniform(0, math.pi)
    dot = rng.uniform(0.25, 0.55)
    base = rng.uniform(30, 90) if dark else rng.uniform(150, 235)
    amp = rng.uniform(50, 110)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xx * math.cos(ang) + yy * math.sin(ang)) / freq
    v = (-xx * math.sin(ang) + yy * math.cos(ang)) / freq
    d = np.sqrt((u % 1 - 0.5) ** 2 + (v % 1 - 0.5) ** 2)
    img = np.where(d < dot, base - amp, base + rng.uniform(0, 25))
    img = gaussian_filter(img, 0.6)
    return np.stack([img] * 3, -1)

def synth_gradient(rng, w, h):
    c1 = np.array([rng.uniform(20, 240) for _ in range(3)])
    c2 = np.array([rng.uniform(20, 240) for _ in range(3)])
    ang = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx * math.cos(ang) + yy * math.sin(ang))
    t = (t - t.min()) / (t.max() - t.min() + 1e-6)
    return c1[None, None, :] * (1 - t[..., None]) + c2[None, None, :] * t[..., None]

def synth_artnoise(rng, w, h):
    nrng = np.random.default_rng(rng.getrandbits(32))
    gray = nrng.random((h // 24 + 2, w // 24 + 2, 1)).astype(np.float32)
    tint = nrng.random((h // 24 + 2, w // 24 + 2, 3)).astype(np.float32)
    small = np.clip(gray * 0.82 + tint * 0.22, 0, 1)
    im = Image.fromarray((small * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    a = np.asarray(im).astype(np.float32)
    a = gaussian_filter(a, (1.2, 1.2, 0))
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    # add sketch lines
    d = ImageDraw.Draw(im)
    for _ in range(rng.randint(4, 14)):
        x0, y0 = rng.randint(0, w), rng.randint(0, h)
        x1, y1 = x0 + rng.randint(-120, 120), y0 + rng.randint(-120, 120)
        col = tuple(int(v) for v in [rng.uniform(0, 255)] * 3)
        d.line([x0, y0, x1, y1], fill=col, width=rng.randint(1, 3))
    return np.asarray(im).astype(np.float32)

def synth_speedlines(rng, w, h):
    base = rng.uniform(180, 250)
    img = np.full((h, w, 3), base, np.float32)
    im = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(im)
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    for _ in range(rng.randint(30, 90)):
        ang = rng.uniform(0, 2 * math.pi)
        r0 = rng.uniform(10, 60)
        r1 = r0 + rng.uniform(40, 220)
        d.line([cx + r0 * math.cos(ang), cy + r0 * math.sin(ang),
                cx + r1 * math.cos(ang), cy + r1 * math.sin(ang)],
               fill=(30, 30, 30), width=rng.randint(1, 2))
    return np.asarray(im).astype(np.float32)

def draw_bubble(B, rng, cx, cy, bw, bh, style=None):
    im = Image.fromarray(np.clip(B, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    style = style or rng.choice(["ellipse", "roundrect", "rect", "spiky"])
    fill = (255, 255, 255) if rng.random() < 0.85 else (rng.randint(230, 255),) * 3
    if rng.random() < 0.12:
        fill = (rng.randint(10, 60),) * 3
    x0, y0, x1, y1 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
    if style == "ellipse":
        d.ellipse([x0, y0, x1, y1], fill=fill, outline=(20, 20, 20), width=2)
        if rng.random() < 0.6:  # tail
            tx = cx + rng.uniform(-0.3, 0.3) * bw
            d.polygon([(tx - 8, y1 - 6), (tx + 8, y1 - 6), (tx + rng.uniform(-20, 20), y1 + rng.uniform(18, 44))],
                      fill=fill, outline=(20, 20, 20))
    elif style == "roundrect":
        d.rounded_rectangle([x0, y0, x1, y1], radius=int(min(bw, bh) * 0.22), fill=fill, outline=(20, 20, 20), width=2)
    elif style == "rect":
        d.rectangle([x0, y0, x1, y1], fill=fill, outline=(20, 20, 20), width=2)
    else:
        pts = []
        n = 16
        for i in range(n * 2):
            ang = i * math.pi / n
            rr = 1.0 if i % 2 == 0 else rng.uniform(0.72, 0.86)
            pts.append((cx + rr * bw / 2 * math.cos(ang), cy + rr * bh / 2 * math.sin(ang)))
        d.polygon(pts, fill=fill, outline=(20, 20, 20))
    return np.asarray(im).astype(np.float32), (x0, y0, x1, y1), fill

# ---------------------------------------------------------------- plate canvas
class Plates:
    def __init__(self, packdir):
        self.recs = json.load(open(os.path.join(packdir, "plates.json")))
        self.dir = packdir
        self.cache = {}

    def luminance(self, rec):
        if not hasattr(self, "_lum"):
            self._lum = {}
        if rec["id"] not in self._lum:
            im = Image.open(os.path.join(self.dir, f"{rec['id']}_clean.jpg")).convert("L").resize((32, 32))
            self._lum[rec["id"]] = float(np.asarray(im).mean())
        return self._lum[rec["id"]]

    def load(self, rec):
        pid = rec["id"]
        if pid not in self.cache:
            clean = Image.open(os.path.join(self.dir, f"{pid}_clean.jpg")).convert("RGB")
            mask = np.asarray(Image.open(os.path.join(self.dir, f"{pid}_masknew.png")).convert("L")) > 127
            g = np.asarray(clean).astype(np.float32).mean(axis=2)
            ink = np.abs(g - gaussian_filter(g, 5)) > 48
            ink_out = ink & ~binary_dilation(mask, iterations=5)
            self.cache[pid] = (clean, mask, ink_out)
            if len(self.cache) > 60:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[pid]

    def crop(self, rec, rng, desat=False):
        clean, mask, ink_out = self.load(rec)
        W, H = clean.size
        bx0, by0, bx1, by1 = rec["box_rel"]
        bw, bh = bx1 - bx0, by1 - by0
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        side = float(np.clip(max(bw, bh) * rng.uniform(1.9, 2.6), 150, min(W, H)))
        for _ in range(4):
            x0 = int(np.clip(cx - side / 2 + rng.uniform(-0.08, 0.08) * side, 0, W - side))
            y0 = int(np.clip(cy - side / 2 + rng.uniform(-0.08, 0.08) * side, 0, H - side))
            x1, y1 = x0 + int(side), y0 + int(side)
            # guard: ink (possible stray glyphs) inside window but outside box zone
            zone = np.zeros((H, W), bool)
            zx0, zy0 = int(max(0, bx0 - 0.18 * bw)), int(max(0, by0 - 0.18 * bh))
            zx1, zy1 = int(min(W, bx1 + 0.18 * bw)), int(min(H, by1 + 0.18 * bh))
            zone[zy0:zy1, zx0:zx1] = True
            stray = int((ink_out[y0:y1, x0:x1] & ~zone[y0:y1, x0:x1]).sum())
            if stray <= 260 or side <= 165:
                break
            side *= 0.78
        else:
            stray = int((ink_out[y0:y1, x0:x1] & ~zone[y0:y1, x0:x1]).sum())
        win = clean.crop((x0, y0, x1, y1)).resize((CANVAS, CANVAS), Image.LANCZOS)
        B = np.asarray(win).astype(np.float32)
        if desat:
            g = B.mean(axis=2, keepdims=True)
            B = np.concatenate([g] * 3, 2)
        s = CANVAS / side
        box = [(bx0 - x0) * s, (by0 - y0) * s, (bx1 - x0) * s, (by1 - y0) * s]
        return B, box, {"plate_id": rec["id"], "plate_hash": rec["hash"], "window": [x0, y0, x1, y1],
                        "stray_ink_px": stray, "desat": desat}

    def art_crop(self, rec, rng):
        """Hard-negative canvas: window minimizing stray ink, away from text box."""
        clean, mask, ink_out = self.load(rec)
        W, H = clean.size
        side = int(min(W, H) * rng.uniform(0.55, 0.9))
        best = None
        for _ in range(10):
            x0 = rng.randint(0, W - side); y0 = rng.randint(0, H - side)
            stray = int(ink_out[y0:y0 + side, x0:x0 + side].sum())
            if best is None or stray < best[0]:
                best = (stray, x0, y0)
        stray, x0, y0 = best
        win = clean.crop((x0, y0, x0 + side, y0 + side)).resize((CANVAS, CANVAS), Image.LANCZOS)
        return np.asarray(win).astype(np.float32), {"plate_id": rec["id"], "plate_hash": rec["hash"],
                                                    "window": [x0, y0, x0 + side, y0 + side], "stray_ink_px": stray}

# ---------------------------------------------------------------- text render
CORE_COLORS = [(15, 15, 15), (240, 240, 240), (200, 30, 30), (30, 60, 200), (20, 140, 60),
               (240, 200, 40), (160, 40, 180), (255, 120, 30), (30, 180, 200), (120, 70, 20),
               (90, 90, 95), (255, 90, 160)]
HALO_COLORS = [(255, 255, 255), (120, 230, 255), (255, 230, 120), (255, 150, 200), (150, 180, 255),
               (255, 120, 90), (180, 255, 200), (230, 210, 150), (255, 60, 60), (90, 200, 255)]

def wrap_text(draw, text, font, max_w, script="latin"):
    if script in ("latin", "vi"):
        words = text.split()
        lines, cur = [], ""
        for wd in words:
            t = (cur + " " + wd).strip()
            if draw.textlength(t, font=font) <= max_w or not cur:
                cur = t
            else:
                lines.append(cur); cur = wd
        if cur:
            lines.append(cur)
        return lines
    # CJK/Hangul: break by chars
    lines, cur = [], ""
    for ch in text:
        if draw.textlength(cur + ch, font=font) <= max_w or not cur:
            cur += ch
        else:
            lines.append(cur); cur = ch
    if cur:
        lines.append(cur)
    return lines

def render_text_layer(rng, fonts, text, script, stratum, zone):
    """zone: (x0,y0,x1,y1) target area on canvas. Returns (acore, Fcore_img_or_None, f_core_color, params, bbox) at CANVAS res."""
    zx0, zy0, zx1, zy1 = zone
    zw, zh = zx1 - zx0, zy1 - zy0
    styles = {"glow": ["bold", "display", "serif_bold", "sans"],
              "sfx_nonglow": ["bold", "display", "serif_bold"],
              "flat_dialogue": ["sans", "serif", "display", "bold"],
              "screentone": ["sans", "bold", "serif", "display"],
              "cursive_overset": ["italic", "serif_italic", "display"]}
    cands = [k for k, f in fonts.items() if script in f["scripts"] and f["style"] in styles[stratum]]
    if stratum == "flat_dialogue" and rng.random() < 0.45:
        bold = [k for k in cands if fonts[k]["style"] in ("bold", "display", "serif_bold")]
        if bold:
            cands = bold
    if not cands:
        cands = [k for k, f in fonts.items() if script in f["scripts"]]
    fkey = rng.choice(cands)
    if stratum in ("glow", "sfx_nonglow"):
        size = max(rng.uniform(46, 120), zh * rng.uniform(0.5, 1.0))
    elif stratum == "cursive_overset":
        size = rng.uniform(24, 52)
    else:
        size = rng.uniform(23, 42)
    tmp = Image.new("L", (8, 8))
    d = ImageDraw.Draw(tmp)
    for _ in range(14):
        font = get_font(fonts, fkey, size * SS)
        lines = wrap_text(d, text, font, zw * SS * 0.96, script)
        lh = size * SS * rng.uniform(1.12, 1.3)
        maxw = max((d.textlength(ln, font=font) for ln in lines), default=0)
        if (len(lines) * lh <= zh * SS * 1.02 and maxw <= zw * SS * 0.99) or size < 11:
            break
        size *= 0.85
    font = get_font(fonts, fkey, size * SS)
    lh = size * SS * 1.22
    stroke_w = 0
    if stratum == "sfx_nonglow" and rng.random() < 0.75:
        stroke_w = int(size * SS * rng.uniform(0.04, 0.09))
    elif stratum == "glow" and rng.random() < 0.3:
        stroke_w = int(size * SS * rng.uniform(0.05, 0.12))
    W2, H2 = CANVAS * SS, CANVAS * SS
    layer = Image.new("L", (W2, H2), 0)
    dl = ImageDraw.Draw(layer)
    total_h = len(lines) * lh
    cx, cy = (zx0 + zx1) / 2 * SS, (zy0 + zy1) / 2 * SS
    if stratum == "cursive_overset" and rng.random() < 0.55:
        cx += rng.uniform(-0.16, 0.16) * zw * SS
        cy += rng.uniform(-0.2, 0.2) * zh * SS
    y = cy - total_h / 2
    for ln in lines:
        wln = dl.textlength(ln, font=font)
        dl.text((cx - wln / 2, y), ln, font=font, fill=255, stroke_width=stroke_w, stroke_fill=255)
        y += lh
    if stroke_w > 0:
        fill_layer = Image.new("L", (W2, H2), 0)
        df = ImageDraw.Draw(fill_layer)
        y = cy - total_h / 2
        for ln in lines:
            wln = df.textlength(ln, font=font)
            df.text((cx - wln / 2, y), ln, font=font, fill=255)
            y += lh
    else:
        fill_layer = layer
    acore = np.asarray(layer.resize((CANVAS, CANVAS), Image.LANCZOS)).astype(np.float32) / 255.0
    afill = np.asarray(fill_layer.resize((CANVAS, CANVAS), Image.LANCZOS)).astype(np.float32) / 255.0
    # colors
    if stratum == "flat_dialogue":
        f_core = rng.choice([(15,15,15),(25,25,30),(35,30,25),(40,40,95),(90,30,30)]) if rng.random() < 0.78 else rng.choice(CORE_COLORS)
    elif stratum == "screentone":
        f_core = rng.choice([(15,15,15),(240,240,240),(30,30,30),(235,235,235),(200,30,30),(30,60,200)])
    else:
        f_core = rng.choice(CORE_COLORS)
    f_stroke = rng.choice(CORE_COLORS)
    if stroke_w > 0 and abs(np.mean(f_core) - np.mean(f_stroke)) < 70:
        f_stroke = (245, 245, 245) if np.mean(f_core) < 140 else (15, 15, 15)
    if stroke_w > 0 and abs(np.mean(f_core) - np.mean(f_stroke)) < 70:
        f_stroke = (245, 245, 245) if np.mean(f_core) < 140 else (15, 15, 15)
    gradient = (stratum in ("sfx_nonglow", "glow") and rng.random() < 0.3)
    Fimg = None
    if stroke_w > 0 or gradient:
        Fimg = np.zeros((CANVAS, CANVAS, 3), np.float32)
        ring = np.clip(acore - afill, 0, 1)
        if gradient:
            c2 = rng.choice(CORE_COLORS)
            yy = np.linspace(0, 1, CANVAS)[:, None]
            grad = np.array(f_core)[None, None, :] * (1 - yy[..., None]) + np.array(c2)[None, None, :] * yy[..., None]
            grad = np.repeat(grad, CANVAS, axis=1)
            Fimg += grad * (afill[..., None] > 0)
        else:
            Fimg += np.array(f_core)[None, None, :] * (afill[..., None] > 0)
        Fimg += np.array(f_stroke)[None, None, :] * (ring[..., None] > 0)
        Fimg = np.where((acore[..., None] > 0), Fimg, np.array(f_core)[None, None, :])
    # rotation / shear
    angle = 0.0
    if stratum in ("glow", "sfx_nonglow"):
        angle = rng.uniform(-18, 18) if rng.random() < 0.55 else 0.0
    elif rng.random() < 0.25:
        angle = rng.uniform(-7, 7)
    shear = 0.0
    if stratum == "cursive_overset":
        shear = rng.uniform(-0.28, 0.28)
        angle = rng.uniform(-10, 10)
    if angle != 0.0 or shear != 0.0:
        def xform(arr, is_img=False):
            im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)) if not is_img else Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
            if shear != 0.0:
                im = im.transform(im.size, Image.AFFINE, (1, shear, -shear * CANVAS / 2, 0, 1, 0), resample=Image.BILINEAR)
            if angle != 0.0:
                im = im.rotate(angle, resample=Image.BILINEAR, center=(CANVAS / 2, CANVAS / 2))
            return np.asarray(im).astype(np.float32) / (1 if is_img else 255.0)
        acore = np.clip(xform(acore), 0, 1)
        if Fimg is not None:
            Fimg = xform(Fimg, is_img=True)
    ys, xs = np.where(acore > 0.04)
    if len(xs) == 0:
        return None
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    pad = 4
    bbox = [max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(CANVAS, bbox[2] + pad), min(CANVAS, bbox[3] + pad)]
    params = {"font": fkey, "font_size": round(size, 1), "script": script, "text": text,
              "stroke_w": round(stroke_w / SS, 1), "gradient": gradient, "angle": round(angle, 1),
              "shear": round(shear, 2), "f_core": list(f_core), "f_stroke": list(f_stroke) if stroke_w > 0 else None,
              "n_lines": len(lines)}
    return acore, Fimg, f_core, params, bbox

def make_halo(rng, acore, stratum):
    if stratum != "glow":
        return np.zeros_like(acore), None, {}
    tier = rng.choices(["small", "medium", "large"], weights=[0.34, 0.38, 0.28])[0]
    r = {"small": rng.uniform(2.5, 4.5), "medium": rng.uniform(4.5, 8.5), "large": rng.uniform(8.5, 15.0)}[tier]
    strength = rng.uniform(0.45, 1.0)
    ah = gaussian_filter(acore, r) * strength
    ah = np.clip(ah * 1.6, 0, 1)
    f_halo = rng.choice(HALO_COLORS)
    return ah, f_halo, {"glow_tier": tier, "glow_radius": round(float(r), 2), "glow_strength": round(float(strength), 2),
                         "f_halo": list(f_halo)}

def composite(B, acore, ah, Fimg, f_core, f_halo):
    ac = np.round(np.clip(acore, 0, 1) * 255) / 255.0
    ahq = np.round(np.clip(ah, 0, 1) * 255) / 255.0
    a = ac + (1 - ac) * ahq
    Fc = Fimg if Fimg is not None else np.array(f_core, np.float32)[None, None, :]
    Fh = np.array(f_halo if f_halo is not None else f_core, np.float32)[None, None, :]
    num = ac[..., None] * Fc + (1 - ac)[..., None] * ahq[..., None] * Fh
    I = num + (1 - a)[..., None] * B
    return np.clip(np.round(I), 0, 255).astype(np.uint8), ac, ahq, a

# ---------------------------------------------------------------- sample gen
STRATA = [("glow", 0.32, 0.70), ("flat_dialogue", 0.40, 0.75), ("sfx_nonglow", 0.15, 0.70),
          ("screentone", 0.10, 0.50), ("cursive_overset", 0.03, 0.70)]

def gen_sample(rng, fonts, plates, plate_pool, stratum, real_prob):
    text, script = make_text(rng, stratum)
    real = rng.random() < real_prob
    meta = {}
    if real:
        if stratum in ("glow", "sfx_nonglow") and rng.random() < 0.5:
            dark = [r for r in plate_pool if plates.luminance(r) < 135]
            rec = rng.choice(dark) if dark else rng.choice(plate_pool)
        else:
            rec = rng.choice(plate_pool)
        desat = (stratum == "screentone" and rng.random() < 0.55)
        B, pbox, meta = plates.crop(rec, rng, desat=desat)
        meta["canvas_source"] = "real_plate"
        zone = pbox
        # widen zone a bit for dialogue
        if stratum in ("flat_dialogue", "cursive_overset"):
            bw = (pbox[2] - pbox[0]) * rng.uniform(1.25, 1.7)
            bh = (pbox[3] - pbox[1]) * rng.uniform(1.25, 1.8)
            cx, cy = (pbox[0] + pbox[2]) / 2, (pbox[1] + pbox[3]) / 2
            B, bubble, fill = draw_bubble(B, rng, cx, cy, min(bw, CANVAS * 0.86), min(bh, CANVAS * 0.8))
            zone = [bubble[0] + bw * 0.1, bubble[1] + bh * 0.14, bubble[2] - bw * 0.1, bubble[3] - bh * 0.14]
            meta["bubble"] = [round(v, 1) for v in bubble]
            if sum(fill) < 200 and rng.random() < 0.7:
                meta["dark_bubble"] = True
        elif stratum == "screentone" and rng.random() < 0.4:
            bw = (pbox[2] - pbox[0]) * 1.5; bh = (pbox[3] - pbox[1]) * 1.5
            cx, cy = (pbox[0] + pbox[2]) / 2, (pbox[1] + pbox[3]) / 2
            B, bubble, fill = draw_bubble(B, rng, cx, cy, min(bw, CANVAS * 0.86), min(bh, CANVAS * 0.8))
            zone = [bubble[0] + bw * 0.1, bubble[1] + bh * 0.14, bubble[2] - bw * 0.1, bubble[3] - bh * 0.14]
            meta["bubble"] = [round(v, 1) for v in bubble]
    else:
        meta["canvas_source"] = "synthetic"
        if stratum == "screentone":
            if rng.random() < 0.4:
                B = synth_artnoise(rng, CANVAS, CANVAS)
                g = B.mean(axis=2, keepdims=True)
                B = np.concatenate([g] * 3, 2)
                im = Image.fromarray(np.clip(B, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
                x = rng.randint(40, CANVAS - 40)
                d.rectangle([x, 0, x + 3, CANVAS], fill=(20, 20, 20))
                B = np.asarray(im).astype(np.float32)
                meta["synth_kind"] = "bw_sketch"
            else:
                B = synth_tone(rng, CANVAS, CANVAS, dark=rng.random() < 0.4)
                meta["synth_kind"] = "screentone"
        elif stratum == "flat_dialogue":
            r_ = rng.random()
            if r_ < 0.25:
                B = np.full((CANVAS, CANVAS, 3), rng.uniform(242, 255), np.float32)
                meta["synth_kind"] = "white_page"
            elif r_ < 0.6:
                B = rng.choice([synth_gradient, synth_tone])(rng, CANVAS, CANVAS)
                meta["synth_kind"] = "art"
            else:
                B = synth_artnoise(rng, CANVAS, CANVAS)
                meta["synth_kind"] = "art"
        else:
            r_ = rng.random()
            if r_ < 0.35:
                B = synth_gradient(rng, CANVAS, CANVAS) * rng.uniform(0.15, 0.4)
                im = Image.fromarray(np.clip(B, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
                for _ in range(rng.randint(40, 160)):
                    x, y = rng.randint(0, CANVAS - 1), rng.randint(0, CANVAS - 1)
                    v = rng.randint(150, 255)
                    d.point((x, y), fill=(v, v, v))
                B = np.asarray(im).astype(np.float32)
                meta["synth_kind"] = "dark_starfield"
            else:
                B = rng.choice([synth_gradient, synth_artnoise, synth_speedlines])(rng, CANVAS, CANVAS)
                meta["synth_kind"] = "art"
        bw = CANVAS * rng.uniform(0.5, 0.8); bh = CANVAS * rng.uniform(0.38, 0.62)
        cx, cy = CANVAS / 2 + rng.uniform(-24, 24), CANVAS / 2 + rng.uniform(-24, 24)
        if stratum in ("flat_dialogue", "cursive_overset") or (stratum == "screentone" and rng.random() < 0.45):
            B, bubble, fill = draw_bubble(B, rng, cx, cy, bw, bh)
            zone = [bubble[0] + bw * 0.1, bubble[1] + bh * 0.14, bubble[2] - bw * 0.1, bubble[3] - bh * 0.14]
            meta["bubble"] = [round(v, 1) for v in bubble]
            if sum(fill) < 200:
                meta["dark_bubble"] = True
        else:
            zone = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
    # clamp zone inside canvas; widen SFX zone; overset expansion
    if stratum in ("glow", "sfx_nonglow"):
        zw2 = (zone[2] - zone[0]) * 1.3; zh2 = (zone[3] - zone[1]) * 1.25
        cxz, cyz = (zone[0] + zone[2]) / 2, (zone[1] + zone[3]) / 2
        zone = [cxz - zw2 / 2, cyz - zh2 / 2, cxz + zw2 / 2, cyz + zh2 / 2]
    overset = False
    if stratum == "cursive_overset" and rng.random() < 0.55:
        overset = True
        zw2 = (zone[2] - zone[0]) * 1.32; zh2 = (zone[3] - zone[1]) * 1.18
        cxz, cyz = (zone[0] + zone[2]) / 2 + rng.uniform(-14, 14), (zone[1] + zone[3]) / 2 + rng.uniform(-10, 10)
        zone = [cxz - zw2 / 2, cyz - zh2 / 2, cxz + zw2 / 2, cyz + zh2 / 2]
    zone = [max(4, zone[0]), max(4, zone[1]), min(CANVAS - 4, zone[2]), min(CANVAS - 4, zone[3])]
    if zone[2] - zone[0] < 60 or zone[3] - zone[1] < 40:
        zone = [30, 60, CANVAS - 30, CANVAS - 60]
    out = render_text_layer(rng, fonts, text, script, stratum, zone)
    if out is None:
        return None
    acore, Fimg, f_core, params, bbox = out
    params["overset"] = overset
    # translate glyph layer so bbox sits inside canvas (non-overset strata)
    if not overset:
        dx = dy = 0
        if bbox[0] < 5: dx = 5 - bbox[0]
        if bbox[2] > CANVAS - 5: dx = (CANVAS - 5) - bbox[2]
        if bbox[1] < 5: dy = 5 - bbox[1]
        if bbox[3] > CANVAS - 5: dy = (CANVAS - 5) - bbox[3]
        if dx or dy:
            def shift(arr, is_img=False):
                im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)) if is_img else Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
                im = im.transform(im.size, Image.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.BILINEAR)
                return np.asarray(im).astype(np.float32) / (1 if is_img else 255.0)
            acore = np.clip(shift(acore), 0, 1)
            if Fimg is not None:
                Fimg = shift(Fimg, is_img=True)
            ys, xs = np.where(acore > 0.04)
            if len(xs):
                bbox = [max(0, int(xs.min()) - 4), max(0, int(ys.min()) - 4), min(CANVAS, int(xs.max()) + 5), min(CANVAS, int(ys.max()) + 5)]
    # luminance-aware core color vs bubble/zone background
    if "bubble" in meta:
        bx0, by0, bx1, by1 = [int(max(0, v)) for v in meta["bubble"]]
        bx1, by1 = min(CANVAS, bx1), min(CANVAS, by1)
        bg_lum = float(B[by0:by1, bx0:bx1].mean()) if bx1 > bx0 and by1 > by0 else 200.0
    else:
        bg_lum = float(B.mean())
    fg_lum = float(np.mean(f_core))
    cthr = 100 if stratum in ("flat_dialogue", "screentone", "cursive_overset") else 55
    if abs(fg_lum - bg_lum) < cthr and not params.get("low_contrast"):
        f_core = (240, 240, 240) if bg_lum < 110 else (18, 18, 20)
        params["f_core"] = list(f_core)
        if Fimg is not None:
            Fimg = None; params["gradient"] = False; params["f_stroke"] = None
    # pale-on-light low contrast for a slice of glow
    if stratum == "glow" and rng.random() < 0.16:
        f_core = rng.choice([(216, 198, 144), (205, 205, 205), (190, 200, 215), (225, 215, 180)])
        params["f_core"] = list(f_core); params["low_contrast"] = True
        if Fimg is not None:
            Fimg = None; params["gradient"] = False; params["f_stroke"] = None
    ah, f_halo, hparams = make_halo(rng, acore, stratum)
    params.update(hparams)
    # B through JPEG q92 round-trip (stored plate), composite from decoded B
    buf = io.BytesIO()
    Image.fromarray(np.clip(B, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=92)
    Bbytes = buf.getvalue()
    Bdec = np.asarray(Image.open(io.BytesIO(Bbytes)).convert("RGB")).astype(np.float32)
    if Fimg is not None:
        Fimg = np.round(np.clip(Fimg, 0, 255))
    I, ac, ahq, aeff = composite(Bdec, acore, ah, Fimg, f_core, f_halo)
    # contrast stat
    ring = binary_dilation(ac > 0.05, iterations=5) & ~(ac > 0.05)
    bg_lum = float(Bdec[ring].mean()) if ring.sum() > 20 else float(Bdec.mean())
    fg_lum = float(np.mean(f_core))
    params["contrast"] = round(abs(fg_lum - bg_lum) / 255.0, 3)
    meta.update(params)
    meta["stratum"] = stratum
    meta["box"] = bbox
    meta["has_f_img"] = Fimg is not None
    # noise augmentation (separate file, exact I untouched)
    aug = None
    if rng.random() < 0.25:
        kind = rng.choice(["blur", "jpeg", "noise"])
        im = Image.fromarray(I)
        if kind == "blur":
            im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.1)))
        elif kind == "jpeg":
            b2 = io.BytesIO(); im.save(b2, "JPEG", quality=rng.randint(68, 88))
            im = Image.open(io.BytesIO(b2.getvalue())).convert("RGB")
        else:
            arr = np.asarray(im).astype(np.float32) + np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(3, 8), (CANVAS, CANVAS, 1))
            im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        aug = np.asarray(im)
        meta["noise_aug"] = kind
    return {"I": I, "Bbytes": Bbytes, "ac": ac, "ah": ahq, "Fimg": Fimg, "f_core": f_core,
            "f_halo": f_halo, "aug": aug, "meta": meta}

def gen_hardneg(rng, fonts, plates, plate_pool):
    meta = {"stratum": "hard_negative"}
    kind = rng.choices(["speedlines", "tone", "panel_edge", "bubble_tail", "ornament", "empty_bubble", "real_art", "credits_bar", "dark_scene", "starfield"], weights=[0.13, 0.13, 0.12, 0.10, 0.11, 0.10, 0.16, 0.06, 0.05, 0.04])[0]
    if kind == "real_art":
        rec = rng.choice(plate_pool)
        B, meta2 = plates.art_crop(rec, rng)
        meta.update(meta2); meta["canvas_source"] = "real_plate"; meta["neg_kind"] = kind
    else:
        meta["canvas_source"] = "synthetic"; meta["neg_kind"] = kind
        if kind == "speedlines":
            B = synth_speedlines(rng, CANVAS, CANVAS)
        elif kind == "tone":
            B = synth_tone(rng, CANVAS, CANVAS, dark=rng.random() < 0.3)
        elif kind == "panel_edge":
            B = synth_artnoise(rng, CANVAS, CANVAS)
            im = Image.fromarray(np.clip(B, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
            x = rng.randint(60, CANVAS - 60)
            d.rectangle([x, 0, x + rng.randint(3, 7), CANVAS], fill=(15, 15, 15))
            y = rng.randint(60, CANVAS - 60)
            d.rectangle([0, y, CANVAS, y + rng.randint(3, 7)], fill=(15, 15, 15))
            B = np.asarray(im).astype(np.float32)
        elif kind == "ornament":
            B = synth_gradient(rng, CANVAS, CANVAS)
            im = Image.fromarray(np.clip(B, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
            for _ in range(rng.randint(6, 16)):
                cx, cy = rng.randint(20, CANVAS - 20), rng.randint(20, CANVAS - 20)
                r = rng.randint(6, 26)
                d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(40, 40, 40), width=2)
                d.arc([cx - r, cy - r, cx + r, cy + r], 0, 270, fill=(40, 40, 40), width=2)
            B = np.asarray(im).astype(np.float32)
        elif kind == "credits_bar":
            B = synth_artnoise(rng, CANVAS, CANVAS) * 0.5
            im = Image.fromarray(np.clip(B, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
            y0 = rng.randint(30, CANVAS - 90)
            d.rectangle([10, y0, CANVAS - 10, y0 + rng.randint(34, 60)], fill=(25, 25, 35))
            for _ in range(rng.randint(2, 5)):
                x0 = rng.randint(16, CANVAS - 90)
                d.rectangle([x0, y0 + 8, x0 + rng.randint(24, 70), y0 + rng.randint(16, 26)], fill=(200, 200, 215))
            B = np.asarray(im).astype(np.float32)
        elif kind in ("dark_scene", "starfield"):
            B = synth_gradient(rng, CANVAS, CANVAS) * rng.uniform(0.12, 0.38)
            im = Image.fromarray(np.clip(B, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
            if kind == "starfield":
                for _ in range(rng.randint(60, 200)):
                    x, y = rng.randint(0, CANVAS - 1), rng.randint(0, CANVAS - 1)
                    v = rng.randint(140, 255); d.point((x, y), fill=(v, v, v))
            else:
                for _ in range(rng.randint(3, 7)):
                    x, y = rng.randint(0, CANVAS), rng.randint(0, CANVAS)
                    r = rng.randint(20, 80)
                    d.ellipse([x - r, y - r, x + r, y + r], fill=(rng.randint(5, 40),) * 3)
            B = np.asarray(im).astype(np.float32)
        else:  # bubble_tail / empty_bubble
            B = synth_artnoise(rng, CANVAS, CANVAS)
            bw, bh = CANVAS * rng.uniform(0.5, 0.8), CANVAS * rng.uniform(0.35, 0.6)
            B, bubble, fill = draw_bubble(B, rng, CANVAS / 2, CANVAS / 2, bw, bh)
            meta["bubble"] = [round(v, 1) for v in bubble]
    buf = io.BytesIO()
    Image.fromarray(np.clip(B, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=92)
    Bbytes = buf.getvalue()
    I = np.asarray(Image.open(io.BytesIO(Bbytes)).convert("RGB"))
    bw = rng.randint(60, 190); bh = rng.randint(50, 170)
    x0 = rng.randint(0, CANVAS - bw); y0 = rng.randint(0, CANVAS - bh)
    meta["box"] = [x0, y0, x0 + bw, y0 + bh]
    meta["has_f_img"] = False
    meta["f_core"] = [0, 0, 0]
    z = np.zeros((CANVAS, CANVAS), np.float32)
    return {"I": I, "Bbytes": Bbytes, "ac": z, "ah": z, "Fimg": None, "f_core": (0, 0, 0),
            "f_halo": None, "aug": None, "meta": meta}

# ---------------------------------------------------------------- io + gate
def write_sample(outdir, sid, s):
    d = outdir
    Image.fromarray(s["I"]).save(os.path.join(d, "img", f"{sid}.webp"), "WEBP", lossless=True)
    open(os.path.join(d, "plate", f"{sid}.jpg"), "wb").write(s["Bbytes"])
    Image.fromarray((s["ac"] * 255).astype(np.uint8)).save(os.path.join(d, "alpha", f"{sid}_core.png"))
    Image.fromarray((s["ah"] * 255).astype(np.uint8)).save(os.path.join(d, "alpha", f"{sid}_halo.png"))
    if s["Fimg"] is not None:
        Image.fromarray(np.clip(s["Fimg"], 0, 255).astype(np.uint8)).save(os.path.join(d, "f", f"{sid}.png"))
    if s["aug"] is not None:
        Image.fromarray(s["aug"]).save(os.path.join(d, "img_aug", f"{sid}.webp"), "WEBP", lossless=True)

def gate_sample(outdir, sid, meta):
    I = np.asarray(Image.open(os.path.join(outdir, "img", f"{sid}.webp")).convert("RGB")).astype(np.int32)
    B = np.asarray(Image.open(os.path.join(outdir, "plate", f"{sid}.jpg")).convert("RGB")).astype(np.float32)
    ac = np.asarray(Image.open(os.path.join(outdir, "alpha", f"{sid}_core.png"))).astype(np.float32) / 255.0
    ah = np.asarray(Image.open(os.path.join(outdir, "alpha", f"{sid}_halo.png"))).astype(np.float32) / 255.0
    if meta.get("has_f_img"):
        Fc = np.asarray(Image.open(os.path.join(outdir, "f", f"{sid}.png")).convert("RGB")).astype(np.float32)
    else:
        Fc = np.array(meta["f_core"], np.float32)[None, None, :]
    Fh = np.array(meta.get("f_halo") or meta["f_core"], np.float32)[None, None, :]
    a = ac + (1 - ac) * ah
    rec = ac[..., None] * Fc + (1 - ac)[..., None] * ah[..., None] * Fh + (1 - a)[..., None] * B
    rec = np.clip(np.round(rec), 0, 255).astype(np.int32)
    diff = np.abs(I - rec)
    inside = a > 0
    max_in = int(diff[inside].max()) if inside.any() else 0
    outside_ok = bool((I[~inside] == B[~inside].astype(np.int32)).all()) if (~inside).any() else True
    return max_in <= 1 and outside_ok, max_in, outside_ok

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--plates", required=True, help="plates_pack dir or plates.tar.gz")
    ap.add_argument("--fonts-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts"))
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-val", type=int, default=600)
    ap.add_argument("--n-neg-train", type=int, default=1200)
    ap.add_argument("--n-neg-val", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--batch", type=int, default=250)
    args = ap.parse_args()
    t0 = time.time()
    packdir = args.plates
    if packdir.endswith(".tar.gz"):
        dest = os.path.join(args.out, "_plates_unpack")
        os.makedirs(dest, exist_ok=True)
        with tarfile.open(packdir) as tf:
            tf.extractall(dest)
        packdir = os.path.join(dest, "plates_pack")
    fonts = load_fonts(args.fonts_dir)
    print("fonts:", {k: v["scripts"] for k, v in fonts.items()}, flush=True)
    plates = Plates(packdir)
    rng = random.Random(args.seed)
    # plate split: 15% val, stratified by hash
    by_hash = {}
    for r in plates.recs:
        by_hash.setdefault(r["hash"], []).append(r)
    train_pool, val_pool = [], []
    for h, rs in by_hash.items():
        rs = rs[:]; rng.shuffle(rs)
        nval = max(1, int(round(len(rs) * 0.15)))
        val_pool += rs[:nval]; train_pool += rs[nval:]
    print(f"plates train={len(train_pool)} val={len(val_pool)}", flush=True)
    manifest = []
    gate_log = {"batches": [], "failed_batches": []}
    man_path = os.path.join(args.out, "manifest.jsonl")
    done_ids = set()
    if os.path.exists(man_path):
        for line in open(man_path):
            try:
                r = json.loads(line); manifest.append(r); done_ids.add(r["id"])
            except Exception:
                pass
        print(f"resume: {len(done_ids)} existing samples", flush=True)
    gl_path = os.path.join(args.out, "gate_log.json")
    if os.path.exists(gl_path):
        try:
            gate_log = json.load(open(gl_path))
        except Exception:
            pass
    plan = []
    for split, n_text, n_neg, pool in [("train", args.n_train, args.n_neg_train, train_pool),
                                       ("val", args.n_val, args.n_neg_val, val_pool)]:
        counts = {}
        remain = n_text
        for i, (st, frac, rp) in enumerate(STRATA):
            c = int(round(n_text * frac)) if i < len(STRATA) - 1 else remain
            counts[st] = c; remain -= c
        items = []
        for st, frac, rp in STRATA:
            items += [(st, rp)] * counts[st]
        rng.shuffle(items)
        plan.append((split, items, n_neg, pool))
    for split, items, n_neg, pool in plan:
        outdir = os.path.join(args.out, split)
        for sub in ["img", "plate", "alpha", "f", "img_aug"]:
            os.makedirs(os.path.join(outdir, sub), exist_ok=True)
        jobs = [("text", st, rp) for st, rp in items] + [("neg", None, None)] * n_neg
        rng.shuffle(jobs)
        batch_ids = []
        for ji, (kind, st, rp) in enumerate(jobs):
            sid0 = f"d6_{split}_{st if kind == 'text' else 'hard_negative'}_{ji:05d}"
            if sid0 in done_ids and os.path.exists(os.path.join(outdir, "img", sid0 + ".webp")):
                continue
            s = None
            for attempt in range(6):
                s = gen_hardneg(rng, fonts, plates, pool) if kind == "neg" else gen_sample(rng, fonts, plates, pool, st, rp)
                if s is not None:
                    break
            if s is None:
                print("WARN sample failed", split, st, flush=True)
                continue
            sid = sid0
            write_sample(outdir, sid, s)
            rec = {"id": sid, "split": split}
            rec.update(s["meta"])
            manifest.append(rec)
            with open(man_path, "a") as mf:
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            batch_ids.append((sid, rec))
            if len(batch_ids) >= args.batch or ji == len(jobs) - 1:
                bad = []
                maxd = 0
                for bsid, brec in batch_ids:
                    ok, md, ook = gate_sample(outdir, bsid, brec)
                    maxd = max(maxd, md)
                    if not ok:
                        bad.append(bsid)
                gate_log["batches"].append({"split": split, "n": len(batch_ids), "max_diff": maxd, "bad": bad})
                if bad:
                    gate_log["failed_batches"].append({"split": split, "bad": bad})
                    print("GATE FAIL batch", split, bad[:5], flush=True)
                    # drop bad samples from manifest + files
                    badset = set(bad)
                    manifest = [m for m in manifest if m["id"] not in badset]
                    for bsid in bad:
                        for p in [os.path.join(outdir, "img", f"{bsid}.webp"), os.path.join(outdir, "plate", f"{bsid}.jpg"),
                                  os.path.join(outdir, "alpha", f"{bsid}_core.png"), os.path.join(outdir, "alpha", f"{bsid}_halo.png"),
                                  os.path.join(outdir, "f", f"{bsid}.png"), os.path.join(outdir, "img_aug", f"{bsid}.webp")]:
                            if os.path.exists(p):
                                os.remove(p)
                print(f"[{split}] {ji+1}/{len(jobs)} gate max_diff={maxd} elapsed={time.time()-t0:.0f}s", flush=True)
                batch_ids = []
    # dedupe manifest by id (resume safety), keep last
    seen = {}
    for m in manifest:
        seen[m["id"]] = m
    manifest = list(seen.values())
    with open(man_path, "w") as f:
        for m in manifest:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    json.dump(gate_log, open(os.path.join(args.out, "gate_log.json"), "w"), indent=1)
    prov = {"train_plates": sorted({m["plate_id"] for m in manifest if m["split"] == "train" and "plate_id" in m}),
            "val_plates": sorted({m["plate_id"] for m in manifest if m["split"] == "val" and "plate_id" in m})}
    json.dump(prov, open(os.path.join(args.out, "plates_used.json"), "w"), indent=1)
    from collections import Counter
    print("DONE", len(manifest), Counter(m["stratum"] for m in manifest), f"{time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
