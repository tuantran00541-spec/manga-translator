"""Benchmark-only local ZIP series identity adapter; engine unchanged."""
from dataclasses import replace

from app.main import app
from app.routers.ai_mode import ai_mode_jobs

_original_start = ai_mode_jobs.start

def _start(settings, **kwargs):
    if settings.chapter_id and not settings.url:
        settings = replace(settings, url="https://asurascans.com/comics/nano-machine-7ba78ec7/chapter/338")
    return _original_start(settings, **kwargs)

ai_mode_jobs.start = _start
