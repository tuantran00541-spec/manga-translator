"""Comprehensive 19-shape manga/manhwa bubble taxonomy simulation suite.

Tests both multi-chamber connected bubbles (must split cleanly) and single-chamber
traps (must never false-split), covering round, oval, wide-neck, 1:5 asymmetric,
stepped L-shaped rectangles, hexagons, spiky+round, rect+round, triple chains,
triple staircases, clouds, tails, dents, and starbursts.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.detector.bubble_mask import derive_bubble_mask
from app.render.balloon_layout import balloon_chambers, plan_balloon_regions


def _box(b: tuple[int, int, int, int]) -> dict:
    return {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3],
            "region": {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}}


def _hex_pts(cx: int, cy: int, rx: int, ry: int) -> list[tuple[float, float]]:
    return [(cx + rx * math.cos(math.radians(60 * k)), cy + ry * math.sin(math.radians(60 * k))) for k in range(6)]


def _star_pts(cx: int, cy: int, r_out: int, r_in: int, n: int = 14) -> list[tuple[float, float]]:
    return [
        (cx + (r_out if k % 2 == 0 else r_in) * math.cos(k * math.pi / n),
         cy + (r_out if k % 2 == 0 else r_in) * 0.85 * math.sin(k * math.pi / n))
        for k in range(2 * n)
    ]


def _draw_cloud(d: ImageDraw.ImageDraw, cx: int, cy: int, rx: int, ry: int, bumps: int = 10) -> None:
    d.ellipse((cx - rx * 0.85, cy - ry * 0.85, cx + rx * 0.85, cy + ry * 0.85), fill="white")
    for k in range(bumps):
        ang = 2 * math.pi * k / bumps
        bx, by = cx + rx * 0.72 * math.cos(ang), cy + ry * 0.72 * math.sin(ang)
        br = min(rx, ry) * 0.34
        d.ellipse((bx - br, by - br, bx + br, by + br), fill="white")


BUBBLE_TAXONOMY = [
    # --- Positive cases: MUST split into N chambers / N plans ---
    ("01_twin_round_diag", 2, (800, 700),
     lambda d: (d.ellipse((45, 45, 385, 315), fill="white"), d.ellipse((235, 225, 705, 650), fill="white")),
     [(105, 115, 315, 245), (325, 330, 625, 555)]),
    ("02_twin_round_vert", 2, (600, 820),
     lambda d: (d.ellipse((110, 40, 490, 390), fill="white"), d.ellipse((110, 330, 490, 760), fill="white")),
     [(170, 120, 430, 290), (170, 450, 430, 660)]),
    ("03_twin_round_horiz", 2, (760, 520),
     lambda d: (d.ellipse((40, 90, 370, 430), fill="white"), d.ellipse((310, 80, 720, 440), fill="white")),
     [(100, 180, 290, 340), (410, 180, 640, 340)]),
    ("04_twin_wide_neck", 2, (720, 700),
     lambda d: (d.ellipse((50, 120, 355, 580), fill="white"), d.ellipse((295, 100, 635, 600), fill="white")),
     [(105, 220, 275, 470), (375, 220, 575, 480)]),
    ("05_twin_asymmetric_1to5", 2, (800, 750),
     lambda d: (d.ellipse((110, 80, 330, 270), fill="white"), d.ellipse((200, 160, 740, 680), fill="white")),
     [(145, 115, 290, 220), (300, 270, 650, 570)]),
    ("06_twin_stepped_rect_1to5", 2, (800, 700),
     lambda d: (d.rectangle((40, 30, 320, 200), fill="white"), d.rectangle((140, 200, 760, 620), fill="white")),
     [(70, 65, 290, 165), (210, 260, 690, 540)]),
    ("07_twin_horiz_stepped_rect", 2, (860, 500),
     lambda d: (d.rectangle((40, 50, 340, 270), fill="white"), d.rectangle((340, 140, 810, 450), fill="white")),
     [(80, 90, 300, 230), (400, 200, 750, 390)]),
    ("08_twin_hexagon_tv", 2, (850, 750),
     lambda d: (d.polygon(_hex_pts(260, 210, 190, 140), fill="white"), d.polygon(_hex_pts(490, 420, 240, 190), fill="white")),
     [(150, 140, 360, 270), (360, 330, 650, 530)]),
    ("09_mixed_spiky_and_round", 2, (850, 560),
     lambda d: (d.polygon(_star_pts(230, 270, 190, 135, 14), fill="white"), d.ellipse((350, 110, 790, 460), fill="white")),
     [(140, 200, 320, 340), (430, 190, 710, 380)]),
    ("10_mixed_rect_and_round", 2, (820, 700),
     lambda d: (d.rectangle((50, 40, 360, 230), fill="white"), d.ellipse((200, 180, 760, 640), fill="white")),
     [(90, 80, 320, 190), (290, 290, 670, 540)]),
    ("11_triple_round_chain", 3, (900, 900),
     lambda d: (d.ellipse((40, 40, 380, 340), fill="white"),
                d.ellipse((240, 250, 640, 590), fill="white"),
                d.ellipse((460, 500, 860, 850), fill="white")),
     [(100, 110, 310, 260), (310, 330, 560, 510), (530, 580, 780, 760)]),
    ("12_triple_stepped_rect", 3, (900, 900),
     lambda d: (d.rectangle((40, 30, 340, 220), fill="white"),
                d.rectangle((180, 220, 620, 520), fill="white"),
                d.rectangle((380, 520, 840, 820), fill="white")),
     [(80, 70, 290, 180), (230, 270, 560, 470), (430, 570, 780, 770)]),
    ("13_twin_cloud_thought", 2, (850, 750),
     lambda d: (_draw_cloud(d, 270, 220, 175, 130), _draw_cloud(d, 500, 440, 230, 180)),
     [(160, 155, 360, 280), (370, 350, 660, 540)]),

    # --- Negative cases: MUST remain single (0 chambers, 1 plan) ---
    ("14_single_tailed_oval", 1, (700, 700),
     lambda d: (d.ellipse((100, 80, 600, 440), fill="white"), d.polygon([(300, 420), (360, 420), (260, 620)], fill="white")),
     [(200, 140, 500, 240), (200, 270, 500, 370)]),
    ("15_single_dented_oval", 1, (700, 700),
     lambda d: (d.ellipse((100, 80, 600, 580), fill="white"), d.ellipse((490, 250, 660, 410), fill="black")),
     [(180, 170, 440, 290), (180, 330, 440, 460)]),
    ("16_single_spiky_shout", 1, (700, 700),
     lambda d: d.polygon(_star_pts(350, 350, 240, 170, 14), fill="white"),
     [(245, 250, 455, 325), (245, 345, 455, 425)]),
    ("17_single_plain_rect", 1, (600, 400),
     lambda d: d.rectangle((60, 50, 540, 350), fill="white"),
     [(120, 100, 480, 300)]),
    ("18_single_tall_vertical_oval", 1, (420, 820),
     lambda d: d.ellipse((60, 40, 360, 780), fill="white"),
     [(120, 150, 300, 360), (120, 420, 300, 660)]),
    ("19_single_cloud_thought", 1, (700, 600),
     lambda d: _draw_cloud(d, 350, 300, 240, 180),
     [(200, 190, 500, 280), (200, 310, 500, 400)]),
]


@pytest.mark.parametrize("name,expected,size,draw_fn,box_coords", BUBBLE_TAXONOMY, ids=[c[0] for c in BUBBLE_TAXONOMY])
def test_bubble_taxonomy_shape(name, expected, size, draw_fn, box_coords):
    im = Image.new("RGB", size, "black")
    draw_fn(ImageDraw.Draw(im))
    bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    union = (
        min(b[0] for b in box_coords),
        min(b[1] for b in box_coords),
        max(b[2] for b in box_coords),
        max(b[3] for b in box_coords),
    )
    mask = derive_bubble_mask(bgr, union)
    chambers = balloon_chambers(mask)
    if expected > 1:
        assert len(chambers) == expected, f"{name}: expected {expected} chambers, got {len(chambers)}"
    else:
        assert chambers == (), f"{name}: expected single bubble (0 chambers), got {len(chambers)}"

    boxes = [{"id": f"b{i}", **_box(b), "bubble_mask": mask} for i, b in enumerate(box_coords)]
    plans = plan_balloon_regions(bgr, bgr, boxes)
    assert len(plans) == expected, f"{name}: expected {expected} plans, got {len(plans)}"
