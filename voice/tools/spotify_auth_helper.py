"""Helper script to obtain a Spotify refresh token.

Usage:
    1. In the Spotify Developer Dashboard, create an app (or use an existing one).
    2. Add this Redirect URI in the app settings:

           http://127.0.0.1:8765/callback

    3. Export your client credentials in the shell:

           export SPOTIFY_CLIENT_ID="your_client_id"
           export SPOTIFY_CLIENT_SECRET="your_client_secret"

    4. From this project directory, run:

           python -m voice.tools.spotify_auth_helper

       The script will:
         - Start a tiny HTTP server on http://127.0.0.1:8765
         - Open the Spotify authorization URL in your browser
         - Wait for you to log in and authorize
         - Exchange the authorization code for access_token + refresh_token
         - Print the refresh_token so you can put it in SPOTIFY_REFRESH_TOKEN

This script uses the standard "authorization_code" flow (not PKCE) since
it's intended for local, manual use.
"""

from __future__ import annotations

import base64
import http.server
import os
import socketserver
import threading
import urllib.parse
import webbrowser
from dataclasses import dataclass
from typing import Optional

import requests

REDIRECT_HOST = "127.0.0.1"
REDIRECT_PORT = 8765
REDIRECT_PATH = "/callback"
REDIRECT_URI = f"http://{REDIRECT_HOST}:{REDIRECT_PORT}{REDIRECT_PATH}"

SPOTIFY_AUTH_URL = "https://accounts.spotify.com/authorize"
SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"

SCOPES = [
    "user-read-playback-state",
    "user-modify-playback-state",
    "playlist-read-private",
]


@dataclass
class AuthResult:
    code: Optional[str] = None
    state: Optional[str] = None
    error: Optional[str] = None


_auth_result = AuthResult()


class SpotifyAuthHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # type: ignore[override]
        global _auth_result

        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != REDIRECT_PATH:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"Not found")
            return

        query = urllib.parse.parse_qs(parsed.query)
        code = query.get("code", [None])[0]
        state = query.get("state", [None])[0]
        error = query.get("error", [None])[0]

        _auth_result = AuthResult(code=code, state=state, error=error)

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(
            b"<html><body><h1>Spotify auth complete</h1>"
            b"<p>You can close this window and return to the terminal.</p>"
            b"</body></html>"
        )

    def log_message(self, format: str, *args) -> None:  # type: ignore[override]
        # Silence default HTTP server logging
        return


def build_auth_url(client_id: str, state: str) -> str:
    params = {
        "client_id": client_id,
        "response_type": "code",
        "redirect_uri": REDIRECT_URI,
        "scope": " ".join(SCOPES),
        "state": state,
        "show_dialog": "true",
    }
    return f"{SPOTIFY_AUTH_URL}?{urllib.parse.urlencode(params)}"


def exchange_code_for_tokens(client_id: str, client_secret: str, code: str) -> dict:
    auth_header = base64.b64encode(
        f"{client_id}:{client_secret}".encode("utf-8")
    ).decode("ascii")

    resp = requests.post(
        SPOTIFY_TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": REDIRECT_URI,
        },
        headers={"Authorization": f"Basic {auth_header}"},
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()


def main() -> None:
    client_id = os.environ.get("SPOTIFY_CLIENT_ID", "").strip()
    client_secret = os.environ.get("SPOTIFY_CLIENT_SECRET", "").strip()

    if not client_id or not client_secret:
        print("Du måste sätta SPOTIFY_CLIENT_ID och SPOTIFY_CLIENT_SECRET i miljön först.")
        return

    # Random-ish state value
    state = base64.urlsafe_b64encode(os.urandom(16)).decode("ascii").rstrip("=")

    # Start HTTP server in a background thread
    handler = SpotifyAuthHandler
    httpd = socketserver.TCPServer((REDIRECT_HOST, REDIRECT_PORT), handler)

    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()

    url = build_auth_url(client_id, state)
    print("Öppnar webbläsaren för Spotify-inloggning...")
    print(f"Om den inte öppnas automatiskt, gå till:\n{url}\n")
    webbrowser.open(url)

    print("Väntar på svar från Spotify...")
    try:
        # Wait until _auth_result.code or error is set
        while _auth_result.code is None and _auth_result.error is None:
            server_thread.join(timeout=0.1)
    finally:
        httpd.shutdown()

    if _auth_result.error:
        print(f"Fel vid autentisering: {_auth_result.error}")
        return

    if not _auth_result.code:
        print("Ingen kod mottogs från Spotify.")
        return

    if _auth_result.state != state:
        print("State-värdet matchar inte. Avbryter (möjlig CSRF).")
        return

    print("Kod mottagen, byter mot tokens...")
    try:
        tokens = exchange_code_for_tokens(client_id, client_secret, _auth_result.code)
    except Exception as exc:  # noqa: BLE001
        print(f"Kunde inte hämta tokens: {exc}")
        return

    access_token = tokens.get("access_token")
    refresh_token = tokens.get("refresh_token")

    print("\n=== Spotify tokens ===")
    if access_token:
        print("access_token (kortlivad):")
        print(access_token)
    else:
        print("Inget access_token i svaret.")

    print("")
    if refresh_token:
        print("refresh_token (spara denna i SPOTIFY_REFRESH_TOKEN):")
        print(refresh_token)
    else:
        print("Inget refresh_token i svaret (kolla att du använder authorization_code-flödet och inte implicit).")


if __name__ == "__main__":
    main()
