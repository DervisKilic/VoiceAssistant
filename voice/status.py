"""Utility for tracking assistant status in-process."""

from __future__ import annotations

import threading
from typing import Optional

_VALID_STATES = {"idle", "listening", "speaking", "thinking", "error"}

_lock = threading.Lock()
_last_state: Optional[str] = None


def set_state(state: str) -> None:
    normalized = state.strip().lower()
    if normalized not in _VALID_STATES:
        return
    global _last_state
    with _lock:
        _last_state = normalized


def mark_idle() -> None:
    set_state("idle")


def mark_listening() -> None:
    set_state("listening")


def mark_thinking() -> None:
    set_state("thinking")


def mark_speaking() -> None:
    set_state("speaking")


def mark_error() -> None:
    set_state("error")
