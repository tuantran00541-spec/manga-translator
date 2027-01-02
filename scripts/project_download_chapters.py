"""Download chapter images for project mode (GitHub runner egress).

Usage: python scripts/project_download_chapters.py <out_dir> <url> [<url>...]
Writes <out_dir>/chapter-<n>/NNN.<ext> plus manifest.json with counts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.downloader.registry import download_chapter


def main() -> int:
    out = Path(sys.argv[1])
    urls = sys.argv[2:]
    if not urls:
        print("no urls", file=sys.stderr)
        return 2
    summary = []
    for index, url in enumerate(urls, start=1):
        chapter_dir = out / f"chapter-{index}"
        chapter_dir.mkdir(parents=True, exist_ok=True)
        paths = download_chapter(url, chapter_dir, comic_format="manhwa")
        print(f"chapter-{index}: {len(paths)} images from {url}", flush=True)
        summary.append({"index": index, "url": url, "images": len(paths),
                        "files": [p.name for p in paths]})
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
