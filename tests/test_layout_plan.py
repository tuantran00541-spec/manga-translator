from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from PIL import Image

from app.render.layout_plan import LayoutPlan, RasterLayer
from app.render.text_renderer import render_text_in_box


def test_immutable_layers_and_shifted_crop_are_pixel_identical():
    alpha = np.full((12,20),128,dtype=np.uint8)
    layers = (RasterLayer.from_alpha("stroke",(5,30),alpha,(255,255,255)),
              RasterLayer.from_alpha("glyph",(5,30),alpha,(0,0,0)))
    plan = LayoutPlan("font", 16, ((5,30,"Hello"),), (0,0,40,60), layers)
    with pytest.raises(FrozenInstanceError):
        plan.size = 50
    assert isinstance(plan.layers[0].rgba,bytes)
    _, mask = plan.footprint()
    with pytest.raises(ValueError):
        mask.setflags(write=True)
    full = plan.paint(Image.new("RGB",(40,60),"gray"))
    slice_ = plan.shifted(0,-35).paint(Image.new("RGB",(40,25),"gray"))
    assert np.array_equal(np.asarray(full.crop((0,35,40,60))),np.asarray(slice_))


def test_normal_renderer_uses_plan_with_independent_background_and_ink():
    base = Image.new("RGB",(320,200),"gray")
    image = base.copy()
    stats = {}
    render_text_in_box(image,"Xin chào",(20,20,300,180),font_size=28,
                       fill="#000000",stroke_width=2,stroke_color="#ffffff",
                       bg_color="#eeeeee",adapt_contrast=False,stats=stats)
    plan = stats["layout_plan"]
    assert {layer.kind for layer in plan.layers} == {"background","stroke","glyph"}
    assert np.array_equal(np.asarray(plan.paint(base.copy())),np.asarray(image))
