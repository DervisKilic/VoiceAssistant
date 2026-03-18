"""
Enkel radiohantering för Sveriges Radio-strömmar.
"""

from __future__ import annotations

import subprocess
import threading
import time
import signal
from typing import Optional

import requests


CHANNEL_STREAMS = {
    "p1": "https://sverigesradio.se/topsy/direkt/132-hi.mp3",
    "p2": "https://sverigesradio.se/topsy/direkt/163-hi.mp3",
    "p3": "https://sverigesradio.se/topsy/direkt/164-hi.mp3",
    "p4": "https://sverigesradio.se/topsy/direkt/701-hi.mp3",
}

LATEST_NEWS_URL = "https://api.sr.se/api/v2/episodes/getlatest?programid=4540&format=json"

_radio_process: Optional[subprocess.Popen[bytes]] = None


class RadioError(Exception):
    """Specialiserat undantag för radiofel."""


def stop_radio() -> None:
    """Avsluta eventuell pågående radio-uppspelning."""
    global _radio_process
    if _radio_process and _radio_process.poll() is None:
        try:
            _radio_process.terminate()
            _radio_process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            _radio_process.kill()
        except Exception:
            pass
    _radio_process = None


def _start_player(url: str) -> None:
    global _radio_process
    stop_radio()
    try:
        process = subprocess.Popen(
            ["mpg123", "-q", url],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise RadioError(
            "Kunde inte starta mpg123. Installera spelaren, t.ex. med 'sudo apt install mpg123'."
        ) from exc
    except Exception as exc:
        raise RadioError(f"Kunde inte starta uppspelningen: {exc}") from exc

    _radio_process = process


def is_radio_playing() -> bool:
    """Return True if a radio process is currently active."""
    return bool(_radio_process and _radio_process.poll() is None)


def pause_radio_temporarily(duration: float = 4.0) -> None:
    """Briefly pause radio playback (if possible) to let wake word cut through."""
    proc = _radio_process
    if not proc or proc.poll() is not None:
        return
    if not hasattr(signal, "SIGSTOP"):
        # On platforms without SIGSTOP (e.g. Windows), do nothing.
        return

    try:
        proc.send_signal(signal.SIGSTOP)
    except Exception:
        return

    def _resume() -> None:
        try:
            time.sleep(max(0.5, duration))
            if _radio_process is proc and proc.poll() is None:
                proc.send_signal(signal.SIGCONT)
        except Exception:
            # Best-effort only; ignore failures.
            pass

    threading.Thread(target=_resume, daemon=True).start()


def play_channel(channel: str) -> None:
    """Spela en liveström för en given kanal (p1, p2, p3, p4)."""
    stream_url = CHANNEL_STREAMS.get(channel)
    if not stream_url:
        available = ", ".join(sorted(CHANNEL_STREAMS))
        raise RadioError(f"Ogiltig kanal '{channel}'. Tillgängliga kanaler: {available}.")

    _start_player(stream_url)


def play_latest_news() -> None:
    """Spela upp den senaste Ekot-nyhetssändningen."""
    try:
        response = requests.get(LATEST_NEWS_URL, timeout=10)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RadioError(f"Kunde inte hämta nyhetssändningen: {exc}") from exc

    payload = response.json()
    episode = payload.get("episode") or {}
    listen_info = episode.get("listenpodfile") or {}
    stream_url = listen_info.get("url")
    if not stream_url:
        raise RadioError("Hittade ingen ljudström för senaste nyhetssändningen.")

    _start_player(stream_url)
