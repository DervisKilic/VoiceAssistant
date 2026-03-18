"""Spotify control using the Spotify Web API.

Requires a Spotify Premium account and a user access/refresh token with
at least the following scopes:

  - user-read-playback-state
  - user-modify-playback-state
  - playlist-read-private (for playing playlists by name)

Configuration is read from environment variables via settings.py:
  SPOTIFY_CLIENT_ID
  SPOTIFY_CLIENT_SECRET
  SPOTIFY_REFRESH_TOKEN
  SPOTIFY_DEVICE_ID (optional; if empty, uses the currently active device)
  SPOTIFY_MARKET (e.g. "SE")
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Optional

import requests

from voice.settings import (
    SPOTIFY_CLIENT_ID,
    SPOTIFY_CLIENT_SECRET,
    SPOTIFY_REFRESH_TOKEN,
    SPOTIFY_DEVICE_ID,
    SPOTIFY_MARKET,
)


class SpotifyError(RuntimeError):
    """Raised when Spotify Web API control fails."""


@dataclass
class SpotifyCommand:
    # action can be: play, pause, resume, stop, next, previous,
    # shuffle_on, shuffle_off, quit, playlist, search
    action: str
    playlist: Optional[str] = None
    query: Optional[str] = None


_SPOTIFY_TOKEN: Optional[str] = None
_SPOTIFY_TOKEN_EXPIRES_AT: float = 0.0


def _ensure_config() -> None:
    if not (SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET and SPOTIFY_REFRESH_TOKEN):
        raise SpotifyError(
            "Spotify API är inte konfigurerat. Sätt SPOTIFY_CLIENT_ID, "
            "SPOTIFY_CLIENT_SECRET och SPOTIFY_REFRESH_TOKEN i miljön."
        )


def _get_access_token() -> str:
    global _SPOTIFY_TOKEN, _SPOTIFY_TOKEN_EXPIRES_AT

    _ensure_config()
    now = time.time()
    if _SPOTIFY_TOKEN and now < _SPOTIFY_TOKEN_EXPIRES_AT - 30:
        return _SPOTIFY_TOKEN

    auth_header = base64.b64encode(
        f"{SPOTIFY_CLIENT_ID}:{SPOTIFY_CLIENT_SECRET}".encode("utf-8")
    ).decode("ascii")

    resp = requests.post(
        "https://accounts.spotify.com/api/token",
        data={
            "grant_type": "refresh_token",
            "refresh_token": SPOTIFY_REFRESH_TOKEN,
        },
        headers={"Authorization": f"Basic {auth_header}"},
        timeout=10,
    )
    if resp.status_code != 200:
        raise SpotifyError(f"Kunde inte hämta Spotify-token: {resp.status_code} {resp.text}")

    data = resp.json()
    access_token = data.get("access_token")
    if not access_token:
        raise SpotifyError("Spotify-svar saknar access_token.")

    expires_in = int(data.get("expires_in", 3600))
    _SPOTIFY_TOKEN = access_token
    _SPOTIFY_TOKEN_EXPIRES_AT = now + expires_in
    return access_token


def _api_request(method: str, path: str, *, params=None, json=None) -> requests.Response:
    token = _get_access_token()
    url = f"https://api.spotify.com/v1{path}"
    headers = {"Authorization": f"Bearer {token}"}
    resp = requests.request(method, url, headers=headers, params=params, json=json, timeout=10)
    if resp.status_code == 401:
        # Token might be expired; refresh once and retry.
        token = _get_access_token()
        headers["Authorization"] = f"Bearer {token}"
        resp = requests.request(
            method, url, headers=headers, params=params, json=json, timeout=10
        )

    if resp.status_code >= 400:
        raise SpotifyError(f"Spotify API-fel {resp.status_code}: {resp.text}")
    return resp


def _get_device_id() -> Optional[str]:
    if SPOTIFY_DEVICE_ID:
        return SPOTIFY_DEVICE_ID
    resp = _api_request("GET", "/me/player/devices")
    data = resp.json()
    devices = data.get("devices", []) or []
    active = next((d for d in devices if d.get("is_active")), None)
    if active:
        return active.get("id")
    return devices[0]["id"] if devices else None


def spotify_play() -> None:
    """Resume playback on the current/selected device."""
    device_id = _get_device_id()
    params = {"device_id": device_id} if device_id else None
    _api_request("PUT", "/me/player/play", params=params)


def spotify_pause() -> None:
    """Pause playback on the current/selected device."""
    device_id = _get_device_id()
    params = {"device_id": device_id} if device_id else None
    _api_request("PUT", "/me/player/pause", params=params)


def spotify_next_track() -> None:
    device_id = _get_device_id()
    params = {"device_id": device_id} if device_id else None
    _api_request("POST", "/me/player/next", params=params)


def spotify_previous_track() -> None:
    device_id = _get_device_id()
    params = {"device_id": device_id} if device_id else None
    _api_request("POST", "/me/player/previous", params=params)


def spotify_shuffle(on: bool) -> None:
    device_id = _get_device_id()
    params = {"state": str(on).lower(), "device_id": device_id} if device_id else {
        "state": str(on).lower()
    }
    _api_request("PUT", "/me/player/shuffle", params=params)


def spotify_quit() -> None:
    """There is no real "quit" in the Web API, so just pause playback."""
    spotify_pause()


def spotify_play_playlist(name: str) -> None:
    """Search for a playlist by name and start playing it."""

    query = name.strip()
    if not query:
        raise SpotifyError("Ingen spellista angiven.")

    resp = _api_request(
        "GET",
        "/search",
        params={"q": query, "type": "playlist", "limit": 1, "market": SPOTIFY_MARKET},
    )
    items = resp.json().get("playlists", {}).get("items", [])
    if not items:
        raise SpotifyError(f"Hittade ingen spellista som matchar '{query}'.")

    uri = items[0].get("uri")
    if not uri:
        raise SpotifyError("Spellistan saknar URI.")

    device_id = _get_device_id()
    params = {"device_id": device_id} if device_id else None
    _api_request(
        "PUT",
        "/me/player/play",
        params=params,
        json={"context_uri": uri},
    )


def spotify_search_and_play(query: str) -> None:
    """Search for a track by query and start playing the top result."""

    q = query.strip()
    if not q:
        raise SpotifyError("Ingen låt eller artist angiven att spela.")

    resp = _api_request(
        "GET",
        "/search",
        params={"q": q, "type": "track", "limit": 1, "market": SPOTIFY_MARKET},
    )
    items = resp.json().get("tracks", {}).get("items", [])
    if not items:
        raise SpotifyError(f"Hittade ingen låt som matchar '{q}'.")

    track_uri = items[0].get("uri")
    if not track_uri:
        raise SpotifyError("Spåret saknar URI.")

    device_id = _get_device_id()
    params = {"device_id": device_id} if device_id else None
    _api_request(
        "PUT",
        "/me/player/play",
        params=params,
        json={"uris": [track_uri]},
    )


def execute_spotify_command(cmd: SpotifyCommand) -> None:
    """Dispatch a high-level SpotifyCommand to concrete Web API calls."""

    if cmd.action in {"play", "resume"}:
        spotify_play()
    elif cmd.action == "pause":
        spotify_pause()
    elif cmd.action == "toggle":
        # Simple toggle implementation: if playing -> pause, else -> play.
        try:
            resp = _api_request("GET", "/me/player")
        except SpotifyError:
            # If status cannot be fetched, just attempt play.
            spotify_play()
        else:
            data = resp.json() or {}
            if data.get("is_playing"):
                spotify_pause()
            else:
                spotify_play()
    elif cmd.action == "stop":
        spotify_pause()
    elif cmd.action == "next":
        spotify_next_track()
    elif cmd.action == "previous":
        spotify_previous_track()
    elif cmd.action == "shuffle_on":
        spotify_shuffle(True)
    elif cmd.action == "shuffle_off":
        spotify_shuffle(False)
    elif cmd.action == "quit":
        spotify_quit()
    elif cmd.action == "playlist":
        if not cmd.playlist:
            raise SpotifyError("Ingen spellista angiven.")
        spotify_play_playlist(cmd.playlist)
    elif cmd.action == "search":
        query = cmd.query or cmd.playlist
        if not query:
            raise SpotifyError("Ingen låt eller artist angiven att spela.")
        spotify_search_and_play(query)
    else:
        raise SpotifyError(f"Okänt Spotify-kommando: {cmd.action}")
