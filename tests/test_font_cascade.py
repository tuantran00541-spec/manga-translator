import pytest
from PIL import Image, ImageDraw
import numpy as np

from app.config import DEFAULT_FONT
from app.render.font_cascade import CascadeFont, choose_faces, graphemes
from app.render.font_metrics import get_font_object


def test_extended_graphemes_are_not_split():
    assert graphemes("a\u0301👩‍💻🇻🇳") == ["a\u0301","👩‍💻","🇻🇳"]
    covers = lambda p,c: (p=="first" and c=="A") or (p=="second" and c!="A")
    assert choose_faces("Aa\u0301",("first","second"),covers)==("first","second")


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_mixed_face_measurement_matches_raster():
    font = CascadeFont((str(DEFAULT_FONT),str(DEFAULT_FONT)+"#second"),30,
                       lambda path,size:get_font_object(str(DEFAULT_FONT),size),
                       lambda path,cluster: (cluster.isascii() != path.endswith("#second")))
    image = Image.new("L",(200,100))
    draw = ImageDraw.Draw(image)
    text = "A Việt"
    box = draw.textbbox((20,20),text,font=font,stroke_width=2)
    draw.text((20,20),text,font=font,fill=255,stroke_width=2,stroke_fill=255)
    actual = image.getbbox()
    assert actual and box[0]<=actual[0]<actual[2]<=box[2] and box[1]<=actual[1]<actual[3]<=box[3]
    assert np.asarray(image).any()
