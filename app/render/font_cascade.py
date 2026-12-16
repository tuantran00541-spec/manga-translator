"""Grapheme-aware fallback with shared measurement and rasterization.

Adjacent clusters using the same face are shaped together, on a shared baseline.
A mixed-face line is supported for left-to-right text; a single face retains
Pillow's native shaping path (including RTL where RAQM is available).
"""
from __future__ import annotations

import math

import regex
from PIL import Image, ImageDraw, ImageFont


class MinimumReadableLayoutError(ValueError):
    """Raised when text cannot fit or be rasterized within minimum readable bounds."""


def graphemes(text):
    return regex.findall(r"\X", text)


def choose_faces(text, paths, covers):
    chosen = []
    for cluster in graphemes(text):
        face = next((path for path in paths if covers(path, cluster)), None)
        if face is None:
            return None
        if face not in chosen:
            chosen.append(face)
    return tuple(path for path in paths if path in chosen)


class CascadeFont(ImageFont.FreeTypeFont):
    # Per-instance bounded memo. A class-level lru_cache keys on ``self`` and
    # pins CascadeFont instances (and every face they loaded) in a shared cache
    # long after get_font_object() has evicted them.
    RUNS_CACHE_MAX = 256

    def __init__(self, paths, size, loader, covers):
        super().__init__(paths[0], size)
        self.paths = paths
        self._faces = tuple(loader(path,size) for path in paths)
        self._covers = covers
        self._runs_cache = {}

    def _runs(self, text):
        cached = self._runs_cache.get(text)
        if cached is not None:
            return cached
        runs = []
        for cluster in graphemes(text):
            index = next((i for i,p in enumerate(self.paths) if self._covers(p,cluster)), None)
            if index is None:
                raise MinimumReadableLayoutError("minimum readable layout: missing grapheme")
            if runs and runs[-1][0] == index:
                runs[-1] = (index, runs[-1][1]+cluster)
            else:
                runs.append((index,cluster))
        result = tuple(runs)
        if len(self._runs_cache) >= self.RUNS_CACHE_MAX:
            self._runs_cache.clear()
        self._runs_cache[text] = result
        return result

    def getmetrics(self):
        metrics = [face.getmetrics() for face in self._faces]
        return max(a for a,b in metrics),max(b for a,b in metrics)

    def getlength(self,text,mode="",direction=None,features=None,language=None):
        return sum(self._faces[i].getlength(run,mode=mode,direction=direction,
                   features=features,language=language) for i,run in self._runs(text))

    def _layout(self,text,mode="",direction=None,features=None,language=None,stroke_width=0,anchor=None):
        anchor = anchor or "la"
        if direction in ("rtl","ttb") or anchor not in ("la","ls","lt","lm","lb","ma","ms","mt","mm","mb","ra","rs","rt","rm","rb"):
            raise MinimumReadableLayoutError("minimum readable layout: mixed-font direction or anchor not supported")
        ascent,descent = self.getmetrics()
        total = self.getlength(text,mode,direction,features,language)
        x = -total/2 if anchor[0]=="m" else -total if anchor[0]=="r" else 0
        y = ascent if anchor[1]=="a" else 0 if anchor[1]=="s" else -descent if anchor[1]=="b" else ascent if anchor[1]=="t" else (ascent-descent)/2
        runs,boxes = [],[]
        for i,run in self._runs(text):
            face = self._faces[i]
            px,py = round(x),round(y)
            a,b,c,d = face.getbbox(run,mode=mode,direction=direction,features=features,
                                   language=language,stroke_width=stroke_width,anchor="ls")
            if a != c or b != d or run.strip():
                boxes.append((px+a,py+b,px+c,py+d))
            runs.append((face,run,px,py))
            x += face.getlength(run,mode=mode,direction=direction,features=features,language=language)
        if not boxes:
            return (0,0,0,0),runs
        box = (math.floor(min(a for a,b,c,d in boxes)), math.floor(min(b for a,b,c,d in boxes)),
               math.ceil(max(c for a,b,c,d in boxes)), math.ceil(max(d for a,b,c,d in boxes)))
        return box,runs

    def getbbox(self,text,mode="",direction=None,features=None,language=None,stroke_width=0,anchor=None):
        return self._layout(text,mode,direction,features,language,stroke_width,anchor)[0]

    def getmask2(self,text,mode="",direction=None,features=None,language=None,stroke_width=0,anchor=None,ink=0,start=None,*args,**kwargs):
        (x1,y1,x2,y2),runs = self._layout(text,mode,direction,features,language,stroke_width,anchor)
        mask = Image.new("L",(max(0,x2-x1),max(0,y2-y1)))
        draw = ImageDraw.Draw(mask)
        for face,run,x,y in runs:
            draw.text((x-x1,y-y1),run,font=face,anchor="ls",fill=255,
                      stroke_width=stroke_width,stroke_fill=255,direction=direction,
                      features=features,language=language)
        return mask.im,(x1,y1)

    def getmask(self,text,mode="",*args,**kwargs):
        return self.getmask2(text,mode,*args,**kwargs)[0]
