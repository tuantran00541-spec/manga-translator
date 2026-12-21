"""Shared capped-report helpers independent of the A.I mode job module."""
from __future__ import annotations

from fastapi import HTTPException

MAX_REPORT_ITEMS = 50


def detail(exc: Exception) -> str:
    if isinstance(exc, HTTPException):
        return str(exc.detail)
    return str(exc) or type(exc).__name__


def append_capped(items: list, value) -> None:
    if len(items) < MAX_REPORT_ITEMS:
        items.append(value)


_detail = detail
_append = append_capped
