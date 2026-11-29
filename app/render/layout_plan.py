"""Shared immutable raster contract. All coordinates are half-open canvas pixels."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from PIL import Image


Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class RasterLayer:
    kind: str
    box: Box
    rgba: bytes

    def __post_init__(self):
        object.__setattr__(self,"box",tuple(map(int,self.box)))
        object.__setattr__(self,"rgba",bytes(self.rgba))
        x1, y1, x2, y2 = self.box
        if x2 <= x1 or y2 <= y1 or len(self.rgba) != 4 * (x2-x1) * (y2-y1):
            raise ValueError("Invalid raster layer dimensions")

    @classmethod
    def from_image(cls, kind, origin, image):
        rgba = image.convert("RGBA")
        x, y = origin
        return cls(kind, (x, y, x+rgba.width, y+rgba.height), rgba.tobytes())

    @classmethod
    def from_alpha(cls, kind, origin, alpha, color):
        mask = np.asarray(alpha, dtype=np.uint8)
        pixels = np.empty((*mask.shape, 4), dtype=np.uint8)
        pixels[..., :3] = color
        pixels[..., 3] = mask
        return cls.from_image(kind, origin, Image.fromarray(pixels))

    def image(self):
        x1, y1, x2, y2 = self.box
        return Image.frombytes("RGBA", (x2-x1, y2-y1), self.rgba)

    def shifted(self, dx, dy):
        a,b,c,d = self.box
        return replace(self, box=(a+dx,b+dy,c+dx,d+dy))

    def paint(self, canvas):
        a,b,c,d = self.box
        x1,y1,x2,y2 = max(0,a),max(0,b),min(canvas.width,c),min(canvas.height,d)
        if x1 >= x2 or y1 >= y2:
            return
        dst = canvas.crop((x1,y1,x2,y2)).convert("RGBA")
        src = self.image().crop((x1-a,y1-b,x2-a,y2-b))
        canvas.paste(Image.alpha_composite(dst,src).convert(canvas.mode),(x1,y1))


@dataclass(frozen=True)
class LayoutPlan:
    font: str
    size: int
    lines: tuple[tuple[int, int, str], ...]
    frame: Box
    layers: tuple[RasterLayer, ...]

    def __post_init__(self):
        object.__setattr__(self,"frame",tuple(map(int,self.frame)))
        object.__setattr__(self,"lines",tuple((int(x),int(y),str(t)) for x,y,t in self.lines))
        object.__setattr__(self,"layers",tuple(self.layers))
        if self.size <= 0 or any(layer.kind not in ("background","effect","stroke","glyph") for layer in self.layers):
            raise ValueError("Invalid lettering plan")

    def shifted(self, dx, dy):
        a,b,c,d = self.frame
        return replace(self, frame=(a+dx,b+dy,c+dx,d+dy),
                       lines=tuple((x+dx,y+dy,text) for x,y,text in self.lines),
                       layers=tuple(layer.shifted(dx,dy) for layer in self.layers))

    def paint(self, canvas, *, background=True):
        for layer in self.layers:
            if background or layer.kind != "background":
                layer.paint(canvas)
        return canvas

    def footprint(self, *, background=False):
        layers = [layer for layer in self.layers if background or layer.kind != "background"]
        if not layers:
            return None
        x1 = min(layer.box[0] for layer in layers)
        y1 = min(layer.box[1] for layer in layers)
        x2 = max(layer.box[2] for layer in layers)
        y2 = max(layer.box[3] for layer in layers)
        mask = np.zeros((y2-y1,x2-x1),dtype=bool)
        for layer in layers:
            a,b,c,d = layer.box
            alpha = np.frombuffer(layer.rgba,dtype=np.uint8).reshape(d-b,c-a,4)[...,3]
            mask[b-y1:d-y1,a-x1:c-x1] |= alpha > 0
        # Backed by immutable bytes, not merely a writeable flag on owned data.
        return (x1,y1,x2,y2), np.frombuffer(mask.tobytes(),dtype=bool).reshape(mask.shape)
