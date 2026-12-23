from __future__ import annotations

import io
import ipaddress
from pathlib import Path
import re
import socket
from urllib.parse import urlparse

from fastapi import HTTPException
from PIL import Image

CHAPTER_ID_RE = re.compile(r"^[a-f0-9]{8}$")

MAX_REQUEST_BYTES = 50 * 1024 * 1024
MAX_IMAGE_PIXELS = 100_000_000
MAX_RENDER_TRANSLATIONS = 100
MAX_RENDER_TEXT_LEN = 5000
MAX_BULK_TEXT_OBJECT_UPDATES = 1000

MAX_UPLOAD_FILE_BYTES = 100 * 1024 * 1024
MAX_UPLOAD_TOTAL_BYTES = 500 * 1024 * 1024
MAX_UPLOAD_FILES = 300
ALLOWED_UPLOAD_FORMATS = {"PNG", "JPEG", "WEBP", "BMP"}

MAX_REMOTE_IMAGE_BYTES = MAX_UPLOAD_FILE_BYTES
MAX_REMOTE_DOCUMENT_BYTES = 8 * 1024 * 1024
MAX_REMOTE_REDIRECTS = 5
MAX_REMOTE_URL_LENGTH = 8192

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

_BLOCKED_NETWORKS = [
    ipaddress.ip_network(n) for n in (
        "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8",
        "169.254.0.0/16", "172.16.0.0/12", "192.0.0.0/24", "192.0.2.0/24",
        "192.168.0.0/16", "198.18.0.0/15", "198.51.100.0/24",
        "203.0.113.0/24", "224.0.0.0/4", "240.0.0.0/4",
        "::/128", "::1/128", "64:ff9b::/96", "64:ff9b:1::/48",
        "100::/64", "2001::/23", "2001:db8::/32",
        "fc00::/7", "fe80::/10", "fec0::/10", "ff00::/8",
    )
]


_SECRET_TOKEN_RE = re.compile(
    r"(?:sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{16,}"
    r"|sk_(?:live|test)_[A-Za-z0-9]{16,}"
    r"|gsk_[A-Za-z0-9]{20,}"
    r"|hf_[A-Za-z0-9]{20,}"
    r"|AIza[0-9A-Za-z_-]{30,}"
    r"|gh[pousr]_[A-Za-z0-9]{25,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[baprs]-[0-9A-Za-z-]{20,}"
    r"|Bearer\s+[A-Za-z0-9._-]{20,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)


def contains_secret_token(text: str, known_secrets: tuple[str, ...] = ()) -> bool:
    if not text:
        return False
    for secret in known_secrets:
        cleaned = str(secret or "").strip()
        if len(cleaned) >= 8 and cleaned in text:
            return True
    return bool(_SECRET_TOKEN_RE.search(text))


def validate_chapter_id(chapter_id: str) -> str:
    if not chapter_id or not CHAPTER_ID_RE.match(chapter_id):
        raise HTTPException(400, f"Invalid chapter_id: {chapter_id!r}")
    return chapter_id


def _parse_remote_url(url: str) -> tuple[str, int | None]:
    if not url or not isinstance(url, str):
        raise HTTPException(400, "URL is required")
    if len(url) > MAX_REMOTE_URL_LENGTH:
        raise HTTPException(400, "URL is too long")
    try:
        parsed = urlparse(url)
    except ValueError as exc:
        raise HTTPException(400, "Malformed URL") from exc
    if parsed.scheme not in ("http", "https"):
        raise HTTPException(400, f"URL scheme '{parsed.scheme}' not allowed")
    if parsed.username is not None or parsed.password is not None:
        raise HTTPException(400, "Credentials in URLs are not allowed")
    hostname = parsed.hostname
    if not hostname:
        raise HTTPException(400, "URL has no hostname")
    try:
        port = parsed.port
    except ValueError as exc:
        raise HTTPException(400, "URL has an invalid port") from exc
    if port is not None and not 1 <= port <= 65535:
        raise HTTPException(400, "URL has an invalid port")
    return hostname, port


def _resolve_hostname(hostname: str, port: int | None) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise HTTPException(400, f"Cannot resolve hostname: {hostname}") from exc
    addresses: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for _, _, _, _, sockaddr in infos:
        if not sockaddr:
            continue
        try:
            addresses.append(ipaddress.ip_address(sockaddr[0]))
        except ValueError:
            continue
    if not addresses:
        raise HTTPException(400, f"Cannot resolve hostname: {hostname}")
    return addresses


def _url_addresses(hostname: str, port: int | None) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        return [ipaddress.ip_address(hostname)]
    except ValueError:
        return _resolve_hostname(hostname, port)


def _configured_provider_endpoints() -> set[tuple[str, int | None]]:
    try:
        from app.secret_store import configured_provider_endpoints
        return configured_provider_endpoints()
    except Exception:
        return set()


def _effective_port(scheme: str | None, port: int | None) -> int | None:
    if port is not None:
        return port
    return {"http": 80, "https": 443}.get(str(scheme or "").lower())


def validate_url(url: str) -> str:
    hostname, port = _parse_remote_url(url)
    endpoint = (hostname.lower().rstrip("."), _effective_port(urlparse(url).scheme, port))
    if endpoint in _configured_provider_endpoints():
        return url
    for ip_obj in _url_addresses(hostname, port):
        _check_ip(ip_obj, hostname)
    return url


def public_address(hostname: str, port: int | None) -> str:
    addresses = _url_addresses(hostname, port)
    if (hostname.lower().rstrip("."), port) in _configured_provider_endpoints():
        return str(addresses[0])
    for ip_obj in addresses:
        _check_ip(ip_obj, hostname)
    return str(addresses[0])


def _check_ip(ip_obj, hostname: str) -> None:
    mapped = getattr(ip_obj, "ipv4_mapped", None)
    if mapped is not None:
        _check_ip(mapped, hostname)
        return
    sixtofour = getattr(ip_obj, "sixtofour", None)
    if sixtofour is not None:
        _check_ip(sixtofour, hostname)
    teredo = getattr(ip_obj, "teredo", None)
    if teredo is not None:
        for embedded in teredo:
            _check_ip(embedded, hostname)

    if (
        not ip_obj.is_global
        or ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        raise HTTPException(
            400,
            f"Hostname '{hostname}' resolves to non-public IP {ip_obj}",
        )
    for net in _BLOCKED_NETWORKS:
        if ip_obj in net:
            raise HTTPException(
                400,
                f"Hostname '{hostname}' resolves to blocked IP {ip_obj}",
            )


def browser_request_allowed(url: str) -> bool:
    if not isinstance(url, str) or not url:
        return False
    lowered = url.lower()
    if lowered in {"about:blank", "about:srcdoc"}:
        return True
    try:
        scheme = urlparse(url).scheme.lower()
    except ValueError:
        return False
    if scheme in {"blob", "data"}:
        return True
    if scheme not in {"http", "https"}:
        return False
    try:
        validate_url(url)
        return True
    except HTTPException:
        return False


def validate_managed_path(path: str | Path, root: str | Path) -> Path:
    if "\x00" in str(path) or "\x00" in str(root):
        raise HTTPException(403, "Managed file path is invalid")
    try:
        root_path = Path(root).resolve(strict=False)
        resolved = Path(path).resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(403, "Managed file path is invalid") from exc
    try:
        resolved.relative_to(root_path)
    except ValueError as exc:
        raise HTTPException(403, "Managed file path escapes the allowed project directory") from exc
    return resolved


def validate_upload_image(data: bytes, filename: str) -> str:
    if not data:
        raise HTTPException(400, f"Empty file: {filename}")
    if len(data) > MAX_UPLOAD_FILE_BYTES:
        raise HTTPException(
            413,
            f"File too large: {filename} exceeds {MAX_UPLOAD_FILE_BYTES // (1024*1024)}MB",
        )
    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = img.format
            w, h = img.size
            if fmt not in ALLOWED_UPLOAD_FORMATS:
                raise HTTPException(
                    400,
                    f"Unsupported image format '{fmt}' for {filename}. Only PNG, JPEG, WEBP, BMP are allowed.",
                )
            if w <= 0 or h <= 0:
                raise HTTPException(400, f"Invalid image dimensions for {filename}")
            if w * h > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    413,
                    f"Image too large: {filename} is {w}x{h}, exceeds {MAX_IMAGE_PIXELS} pixels",
                )
            img.verify()
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            413,
            f"Image too large: {filename} exceeds {MAX_IMAGE_PIXELS} pixels",
        ) from exc
    except Exception as exc:
        raise HTTPException(400, f"Not a valid image file: {filename}") from exc
    return str(fmt)


def validate_image_file(path: str | Path) -> str:
    try:
        with Image.open(path) as img:
            fmt = img.format
            w, h = img.size
            if fmt not in ALLOWED_UPLOAD_FORMATS:
                raise HTTPException(400, "Downloaded file is not a supported image format")
            if w <= 0 or h <= 0:
                raise HTTPException(400, "Invalid image dimensions")
            if w * h > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    413,
                    f"Image too large: {w}x{h} exceeds {MAX_IMAGE_PIXELS} pixels",
                )
            img.verify()
        return str(fmt)
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            413,
            f"Image too large: exceeds {MAX_IMAGE_PIXELS} pixels",
        ) from exc
    except Exception as exc:
        raise HTTPException(400, "Invalid or unreadable image") from exc


def validate_image_size(path) -> None:
    try:
        with Image.open(path) as img:
            w, h = img.size
        if w <= 0 or h <= 0:
            raise HTTPException(400, "Invalid image dimensions")
        if w * h > MAX_IMAGE_PIXELS:
            raise HTTPException(
                413,
                f"Image too large: {w}x{h} exceeds {MAX_IMAGE_PIXELS} pixels",
            )
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            413,
            f"Image too large: exceeds {MAX_IMAGE_PIXELS} pixels",
        ) from exc
    except Exception as exc:
        raise HTTPException(400, "Invalid or unreadable image") from exc
