from __future__ import annotations

from fastapi import HTTPException

_UPLOAD_LIMIT_DETAIL = "Upload exceeds the remaining request size limit"


async def read_upload_limited(upload, max_bytes: int) -> bytes:
    if max_bytes < 0:
        raise HTTPException(413, _UPLOAD_LIMIT_DETAIL)

    declared_size = getattr(upload, "size", None)
    if declared_size is not None:
        try:
            if int(declared_size) > max_bytes:
                raise HTTPException(413, _UPLOAD_LIMIT_DETAIL)
        except (TypeError, ValueError):
            pass

    data = await upload.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, _UPLOAD_LIMIT_DETAIL)
    return data


async def stream_upload_to_file(upload, dest, max_bytes: int) -> int:
    """Stream an UploadFile to ``dest`` in chunks under a byte cap.

    Returns the number of bytes written. Raises HTTP 413 when the cap
    is exceeded (the partial file is removed). Peak memory stays at
    one chunk regardless of upload size.
    """
    from pathlib import Path

    dest = Path(dest)
    if max_bytes < 0:
        raise HTTPException(413, _UPLOAD_LIMIT_DETAIL)
    declared_size = getattr(upload, "size", None)
    if declared_size is not None:
        try:
            if int(declared_size) > max_bytes:
                raise HTTPException(413, _UPLOAD_LIMIT_DETAIL)
        except (TypeError, ValueError):
            pass
    written = 0
    try:
        with open(dest, "wb") as fh:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(413, _UPLOAD_LIMIT_DETAIL)
                fh.write(chunk)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return written
