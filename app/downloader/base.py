from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time

from loguru import logger
import requests

from app.downloader.http import safe_download_file
from app.parameters import (
    DOWNLOAD_RETRY_ATTEMPTS,
    DOWNLOAD_RETRY_BACKOFF_SECONDS,
    DOWNLOAD_WORKER_LIMIT,
)



def _retry_delay(exc: requests.RequestException, attempt: int) -> float:
    response = getattr(exc, "response", None)
    if response is not None and response.status_code == 429:
        try:
            return min(60.0, max(1.0, float(response.headers.get("Retry-After", ""))))
        except ValueError:
            return 10.0 * attempt
    return float(DOWNLOAD_RETRY_BACKOFF_SECONDS) * attempt

class BaseAdapter(ABC):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    }

    @abstractmethod
    def can_handle(self, url: str) -> bool:
        ...

    @abstractmethod
    def extract_image_urls(self, chapter_url: str) -> list[str]:
        ...

    def download_urls(
        self,
        image_urls: list[str],
        output_dir: Path,
        *,
        referer: str,
    ) -> tuple[list[Path], list[dict]]:
        """Download every URL with per-URL fault isolation (4A).

        Returns (successful paths in URL-index order, failures). One
        failed URL never aborts the batch: remaining pages still
        download, and the caller persists the failure list so a resume
        fetches only the missing pages. A valid image already on disk
        at the deterministic target path is skipped (resume), a corrupt
        one is replaced.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        urls = self._dedupe(image_urls)
        if not urls:
            return [], []

        work: list[tuple[int, str, Path]] = []
        for i, img_url in enumerate(urls):
            ext = self._guess_ext(img_url)
            work.append((i, img_url, output_dir / f"{i:03d}{ext}"))

        succeeded: dict[int, Path] = {}
        failures: list[dict] = []

        def record_failure(index: int, url: str, exc: Exception) -> None:
            failures.append({
                "index": index,
                "url": url,
                "error_type": type(exc).__name__,
                "message": str(exc)[:200],
            })
            logger.warning(
                "Image download failed for page {} ({}): {}: {}",
                index, url, type(exc).__name__, str(exc)[:150],
            )

        pending: list[tuple[int, str, Path]] = []
        for index, img_url, out_path in work:
            if self._is_valid_image_file(out_path):
                succeeded[index] = out_path
            else:
                pending.append((index, img_url, out_path))

        max_workers = min(DOWNLOAD_WORKER_LIMIT, len(pending)) if pending else 1
        if max_workers <= 1:
            for index, img_url, out_path in pending:
                try:
                    self._download_file(img_url, out_path, referer=referer)
                    succeeded[index] = out_path
                except Exception as exc:
                    record_failure(index, img_url, exc)
        else:
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="chapter-download") as pool:
                futures = {
                    pool.submit(self._download_file, img_url, out_path, referer): (index, img_url, out_path)
                    for index, img_url, out_path in pending
                }
                for future in as_completed(futures):
                    index, img_url, out_path = futures[future]
                    try:
                        future.result()
                        succeeded[index] = out_path
                    except Exception as exc:
                        record_failure(index, img_url, exc)

        failures.sort(key=lambda item: item["index"])
        return [succeeded[i] for i in sorted(succeeded)], failures

    @staticmethod
    def _is_valid_image_file(path: Path) -> bool:
        try:
            if not path.is_file() or path.stat().st_size <= 0:
                return False
            from PIL import Image

            with Image.open(path) as image:
                image.verify()
            return True
        except Exception:
            return False

    def _download_file(self, url: str, out_path: Path, referer: str) -> None:
        headers = dict(self.headers)
        headers["Referer"] = referer
        attempts = max(1, int(DOWNLOAD_RETRY_ATTEMPTS))

        for attempt in range(1, attempts + 1):
            try:
                safe_download_file(url, out_path, headers=headers)
                return
            except requests.RequestException as exc:
                if attempt >= attempts:
                    raise
                delay = _retry_delay(exc, attempt)
                logger.warning(
                    "Image download attempt {}/{} failed for {}: {}. Retrying in {:.1f}s",
                    attempt,
                    attempts,
                    url,
                    exc,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)

    @staticmethod
    def _dedupe(urls: list[str]) -> list[str]:
        seen = set()
        result = []
        for url in urls:
            if url and url not in seen:
                seen.add(url)
                result.append(url)
        return result

    @staticmethod
    def _guess_ext(url: str) -> str:
        clean_url = url.lower().split("?")[0].split("#")[0]
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            if clean_url.endswith(ext):
                return ext
        return ".jpg"
