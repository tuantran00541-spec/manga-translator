import json
import os
import time
from pathlib import Path

from bs4 import BeautifulSoup
from loguru import logger

from app.downloader.base import BaseAdapter
from app.downloader.asura import (
    AsuraScansJsAdapter,
    AsuraScansStaticAdapter,
    is_asura_chapter_page,
)
from app.downloader.generic_js import GenericJsAdapter
from app.downloader.http import read_response_limited, safe_get
from app.downloader.image_urls import best_srcset_candidate, resolve_image_candidate
from app.parameters import (
    DOWNLOAD_JS_MIN_IMAGE_WIDTH,
    DOWNLOAD_STATIC_MIN_DECLARED_WIDTH,
    REMOTE_CONNECT_TIMEOUT_SECONDS,
)
from app.security import MAX_REMOTE_DOCUMENT_BYTES


class GenericStaticAdapter(BaseAdapter):
    img_selector = "img"
    min_declared_width = DOWNLOAD_STATIC_MIN_DECLARED_WIDTH

    def can_handle(self, url: str) -> bool:
        return True

    def extract_image_urls(self, chapter_url: str) -> list[str]:
        response = safe_get(
            chapter_url,
            headers=self.headers,
            timeout=REMOTE_CONNECT_TIMEOUT_SECONDS,
            stream=True,
        )
        try:
            body = read_response_limited(response, limit_bytes=MAX_REMOTE_DOCUMENT_BYTES)
        finally:
            response.close()
        soup = BeautifulSoup(body, "lxml")
        urls = []
        for img in soup.select(self.img_selector):
            declared_width = img.get("width")
            if declared_width:
                try:
                    if int(str(declared_width).replace("px", "").strip()) < self.min_declared_width:
                        continue
                except ValueError:
                    pass
            srcset = best_srcset_candidate(img.get("data-srcset") or img.get("srcset"))
            url = resolve_image_candidate(
                chapter_url,
                srcset,
                img.get("data-src"),
                img.get("data-original"),
                img.get("data-lazy"),
                img.get("src"),
            )
            if url:
                urls.append(url)
        return self._dedupe(urls)


STATIC_ADAPTER = GenericStaticAdapter()
JS_ADAPTER = GenericJsAdapter()
ASURA_STATIC_ADAPTER = AsuraScansStaticAdapter()
ASURA_JS_ADAPTER = AsuraScansJsAdapter()


def _choose_image_urls(static_urls: list[str], js_urls: list[str]) -> list[str]:
    static_urls = STATIC_ADAPTER._dedupe(static_urls)
    js_urls = STATIC_ADAPTER._dedupe(js_urls)
    if len(js_urls) >= 2:
        return js_urls
    if static_urls:
        return static_urls
    return js_urls


DOWNLOAD_STATE_FILENAME = "download_state.json"


class ChapterDownloadIncomplete(Exception):
    """Some chapter images failed; partial state stays on disk for resume (4A)."""

    def __init__(
        self,
        *,
        failures: list[dict],
        completed_paths: list[Path],
        state_path: Path,
    ) -> None:
        super().__init__(
            f"Chapter download incomplete: {len(failures)} image(s) failed"
        )
        self.failures = failures
        self.completed_paths = completed_paths
        self.state_path = state_path


def _write_download_state(output_dir: Path, state: dict) -> Path:
    state_path = output_dir / DOWNLOAD_STATE_FILENAME
    payload = {**state, "updated_at": time.time()}
    tmp = state_path.with_name(f".{state_path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, state_path)
    return state_path


def _load_download_state(output_dir: Path) -> dict | None:
    state_path = output_dir / DOWNLOAD_STATE_FILENAME
    if not state_path.is_file():
        return None
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return state if isinstance(state, dict) else None


def _record_download_outcome(
    output_dir: Path,
    *,
    source_url: str,
    image_urls: list[str],
    paths: list[Path],
    failures: list[dict],
    comic_format: str | None = None,
) -> Path:
    failed_indices = {int(item.get("index", -1)) for item in failures}
    completed = []
    for index, _url in enumerate(image_urls):
        if index in failed_indices:
            continue
        match = next((p for p in paths if p.stem == f"{index:03d}"), None)
        if match is not None:
            completed.append({"index": index, "file": match.name})
    return _write_download_state(output_dir, {
        "source_url": source_url,
        "comic_format": comic_format,
        "image_urls": image_urls,
        "completed": completed,
        "failed": failures,
    })


def _filter_usable_pages(paths: list[Path]) -> list[Path]:
    def _usable_width(path: Path) -> int:
        try:
            return _image_width(path)
        except Exception as exc:
            logger.warning("Skipping corrupt download {}: {}", path.name, str(exc)[:150])
            return -1

    pages = [path for path in paths if _usable_width(path) >= DOWNLOAD_JS_MIN_IMAGE_WIDTH]
    if not pages:
        return paths
    for path in set(paths) - set(pages):
        path.unlink(missing_ok=True)
    return pages


def resume_download_chapter(output_dir: Path) -> list[Path]:
    """Fetch only the missing/failed images of a partial download (4A)."""
    state = _load_download_state(output_dir)
    if not state or not state.get("image_urls"):
        raise ValueError("No resumable download state for this chapter")
    image_urls = [str(url) for url in state["image_urls"]]
    source_url = str(state.get("source_url") or "")
    paths, failures = STATIC_ADAPTER.download_urls(
        image_urls, output_dir, referer=source_url
    )
    state_path = _record_download_outcome(
        output_dir,
        source_url=source_url,
        image_urls=image_urls,
        paths=paths,
        failures=failures,
        comic_format=state.get("comic_format"),
    )
    if failures:
        raise ChapterDownloadIncomplete(
            failures=failures, completed_paths=paths, state_path=state_path
        )
    return _filter_usable_pages(paths)


def download_chapter(
    chapter_url: str, output_dir: Path, comic_format: str | None = None
) -> list[Path]:
    from app.security import validate_url

    validate_url(chapter_url)
    static_urls: list[str] = []
    js_urls: list[str] = []
    failures: list[str] = []

    def attempt(label: str, adapter) -> list[str]:
        try:
            return adapter.extract_image_urls(chapter_url)
        except Exception as exc:
            failures.append(f"{label}: {getattr(exc, 'detail', None) or exc or type(exc).__name__}")
            return []

    if is_asura_chapter_page(chapter_url):
        static_urls = attempt("trang tĩnh", ASURA_STATIC_ADAPTER)
        if len(static_urls) >= 2:
            selected = static_urls
        else:
            js_urls = attempt("trình duyệt", ASURA_JS_ADAPTER)
            selected = js_urls or static_urls
    else:
        static_urls = attempt("trang tĩnh", STATIC_ADAPTER)
        js_urls = attempt("trình duyệt", JS_ADAPTER)
        selected = _choose_image_urls(static_urls, js_urls)
    if not selected:
        reason = "; ".join(str(item)[:200] for item in failures)
        raise ValueError("Không tìm thấy ảnh chương hợp lệ từ URL này" + (f" ({reason})" if reason else ""))

    selected = [url for url in selected if not url.lower().split("?")[0].endswith(".svg")] or selected
    # Persist the URL list before downloading so even a hard kill
    # mid-download leaves a resumable partial chapter (4A).
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_download_state(output_dir, {
        "source_url": chapter_url,
        "comic_format": comic_format,
        "image_urls": selected,
        "completed": [],
        "failed": [],
    })
    paths, failures = STATIC_ADAPTER.download_urls(selected, output_dir, referer=chapter_url)
    state_path = _record_download_outcome(
        output_dir,
        source_url=chapter_url,
        image_urls=selected,
        paths=paths,
        failures=failures,
        comic_format=comic_format,
    )
    if failures:
        raise ChapterDownloadIncomplete(
            failures=failures, completed_paths=paths, state_path=state_path
        )
    return _filter_usable_pages(paths)


def _image_width(path: Path) -> int:
    from PIL import Image

    with Image.open(path) as image:
        return image.width
