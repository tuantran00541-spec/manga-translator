"""Shared provider failure exceptions carrying billed usage/cost metadata."""
from __future__ import annotations


class BillableResponseError(RuntimeError):
    """Failed provider response with known usage (cost may be unknown)."""
    def __init__(self, message: str, usage: dict, cost: float | None):
        super().__init__(message)
        self.usage = usage
        self.cost = cost


class OutputTruncated(BillableResponseError):
    """Explicit provider length termination."""


class ContextOverflow(BillableResponseError):
    """Explicit provider context-window rejection."""
