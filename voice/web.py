"""Small HTTP server for the React-based Voice web UI."""

from __future__ import annotations

import json
import mimetypes
import threading
import time
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from voice.assistant import SpeechDispatcher, acknowledge_wake, handle_command_text
from voice.intents import classify_command_text, is_wake_phrase, normalize_text
from voice.recognizer import load_whisper_model, transcribe_wav_bytes
from voice.radio import stop_radio
from voice.settings import (
    COMMAND_TIMEOUT_SECONDS,
    INTENT_CONFIDENCE_THRESHOLD,
    INTENT_ROUTER_ENABLED,
    OLLAMA_BASE_URL,
    OLLAMA_FALLBACK_MODEL,
    OLLAMA_INTENT_MODEL,
    PROJECT_ROOT,
    WAKE_WORD_DEFAULT,
)
from voice.speech import get_tts_state, set_tts_model


FRONTEND_DIR = PROJECT_ROOT / "web"
FRONTEND_DIST_DIR = FRONTEND_DIR / "dist"
MAX_HISTORY = 120
LIVE_WAKE_BUFFER_MAX_CHARS = 200
LIVE_COMMAND_BUFFER_MAX_CHARS = 280
LIVE_COMMAND_COMMIT_SECONDS = 4.5
WAKE_REPEAT_DEDUP_SECONDS = 1.8


@dataclass(frozen=True)
class SessionMessage:
    role: str
    text: str
    kind: str


class WebAssistantSession:
    """Stateful text session that mirrors the assistant wake/command flow."""

    def __init__(self, wake_word: str, speaker: Optional[SpeechDispatcher] = None) -> None:
        self._wake_word = wake_word.strip().lower() or WAKE_WORD_DEFAULT
        self._speaker = speaker
        self._lock = threading.Lock()
        self._mode = "idle"
        self._status = "idle"
        self._listening_enabled = False
        self._command_wait_started_at: Optional[float] = None
        self._live_wake_buffer = ""
        self._live_command_buffer = ""
        self._live_command_started_at: Optional[float] = None
        self._last_wake_ack_at = 0.0
        self._messages: list[SessionMessage] = []
        self._append_message(
            "system",
            f"Webbläget är redo. Väcktassistans använder \"{self._wake_word}\".",
            "status",
        )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._expire_command_mode_locked()
            return self._snapshot_locked()

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._mode = "idle"
            self._status = "idle"
            self._listening_enabled = False
            self._command_wait_started_at = None
            self._clear_live_buffers_locked()
            self._messages.clear()
            stop_radio()
            self._append_message("system", "Sessionen återställdes.", "status")
            return self._snapshot_locked()

    def set_listening_enabled(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            self._listening_enabled = enabled
            self._mode = "idle"
            self._status = "idle"
            self._command_wait_started_at = None
            self._clear_live_buffers_locked()
            message = "Lyssningsläget är aktivt." if enabled else "Lyssningsläget är avstängt."
            self._append_message("system", message, "status")
            return self._snapshot_locked([asdict(self._messages[-1])])

    def process_live_transcript(self, transcript: str) -> dict[str, Any]:
        cleaned = transcript.strip()
        now = time.monotonic()
        with self._lock:
            self._expire_command_mode_locked()
            if not self._listening_enabled:
                self._clear_live_buffers_locked()
                return self._snapshot_locked()

            new_messages: list[dict[str, str]] = []

            if self._mode == "command":
                if cleaned:
                    self._live_command_buffer = self._append_live_fragment(
                        self._live_command_buffer,
                        cleaned,
                        LIVE_COMMAND_BUFFER_MAX_CHARS,
                    )
                    if self._live_command_started_at is None:
                        self._live_command_started_at = now
                    self._command_wait_started_at = now

                    command_elapsed = (
                        (now - self._live_command_started_at)
                        if self._live_command_started_at is not None
                        else 0.0
                    )
                    if command_elapsed < LIVE_COMMAND_COMMIT_SECONDS:
                        return self._snapshot_locked()

                if not self._live_command_buffer:
                    return self._snapshot_locked()

                command_text = self._live_command_buffer.strip()
                self._clear_live_command_buffer_locked()
                self._append_message("user", command_text, "mic")
                new_messages.append(asdict(self._messages[-1]))
                self._run_command_locked(command_text, new_messages, auto_wake=False)
                return self._snapshot_locked(new_messages)

            if not cleaned:
                return self._snapshot_locked()

            if classify_command_text(cleaned) == "stop":
                self._append_message("user", cleaned, "mic")
                new_messages.append(asdict(self._messages[-1]))
                self._run_command_locked(
                    cleaned,
                    new_messages,
                    auto_wake=False,
                    allow_without_wake=True,
                )
                return self._snapshot_locked(new_messages)

            self._live_wake_buffer = self._append_live_fragment(
                self._live_wake_buffer,
                cleaned,
                LIVE_WAKE_BUFFER_MAX_CHARS,
            )

            normalized_wake_buffer = normalize_text(self._live_wake_buffer)
            normalized_target = normalize_text(self._wake_word)
            has_full_wake_phrase = bool(normalized_target and normalized_target in normalized_wake_buffer)
            has_fuzzy_wake_phrase = (
                len(normalized_wake_buffer.split()) >= len(normalized_target.split())
                and is_wake_phrase(self._live_wake_buffer, self._wake_word)
            )
            if not (has_full_wake_phrase or has_fuzzy_wake_phrase):
                return self._snapshot_locked()

            combined_wake_text = self._live_wake_buffer
            self._append_message("user", combined_wake_text, "mic")
            new_messages.append(asdict(self._messages[-1]))
            self._wake_locked(new_messages)

            trailing_command = self._extract_command_after_wake(combined_wake_text)
            self._live_wake_buffer = ""
            if trailing_command:
                self._live_command_buffer = self._append_live_fragment(
                    "",
                    trailing_command,
                    LIVE_COMMAND_BUFFER_MAX_CHARS,
                )
                self._live_command_started_at = now
                self._command_wait_started_at = now

            return self._snapshot_locked(new_messages)

    def process_text(self, text: str, *, kind: str = "auto", source: str = "text") -> dict[str, Any]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Ingen text skickades.")

        with self._lock:
            self._append_message("user", cleaned, source)
            new_messages = [asdict(self._messages[-1])]

            normalized_kind = kind.strip().lower() or "auto"
            if normalized_kind == "wake":
                self._wake_locked(new_messages)
                return self._snapshot_locked(new_messages)

            if normalized_kind == "command":
                if self._mode == "command":
                    self._run_command_locked(cleaned, new_messages, auto_wake=False)
                    return self._snapshot_locked(new_messages)

                if classify_command_text(cleaned) == "stop":
                    self._run_command_locked(
                        cleaned,
                        new_messages,
                        auto_wake=False,
                        allow_without_wake=True,
                    )
                    return self._snapshot_locked(new_messages)

                if is_wake_phrase(cleaned, self._wake_word):
                    self._wake_locked(new_messages)
                    trailing_command = self._extract_command_after_wake(cleaned)
                    if trailing_command:
                        self._run_command_locked(
                            trailing_command,
                            new_messages,
                            auto_wake=False,
                        )
                    return self._snapshot_locked(new_messages)

                self._append_message(
                    "system",
                    "Säg wake word först, eller säg stopp/stoppa för att avbryta direkt.",
                    "hint",
                )
                new_messages.append(asdict(self._messages[-1]))
                return self._snapshot_locked(new_messages)

            if self._mode == "command":
                self._run_command_locked(cleaned, new_messages, auto_wake=False)
                return self._snapshot_locked(new_messages)

            if classify_command_text(cleaned) == "stop":
                self._run_command_locked(
                    cleaned,
                    new_messages,
                    auto_wake=False,
                    allow_without_wake=True,
                )
                return self._snapshot_locked(new_messages)

            if is_wake_phrase(cleaned, self._wake_word):
                self._wake_locked(new_messages)
                trailing_command = self._extract_command_after_wake(cleaned)
                if trailing_command:
                    self._run_command_locked(
                        trailing_command,
                        new_messages,
                        auto_wake=False,
                    )
                return self._snapshot_locked(new_messages)

            self._append_message(
                "system",
                "Säg wake word först, eller säg stopp/stoppa för att avbryta direkt.",
                "hint",
            )
            new_messages.append(asdict(self._messages[-1]))
            return self._snapshot_locked(new_messages)

    def _snapshot_locked(self, new_messages: Optional[list[dict[str, str]]] = None) -> dict[str, Any]:
        tts_state = get_tts_state()
        return {
            "wakeWord": self._wake_word,
            "mode": self._mode,
            "status": self._status,
            "listeningEnabled": self._listening_enabled,
            "messages": [asdict(message) for message in self._messages],
            "newMessages": new_messages or [],
            "ttsModel": tts_state["selectedModel"],
            "ttsModels": tts_state["models"],
            "llmRouterEnabled": INTENT_ROUTER_ENABLED,
            "llmIntentModel": OLLAMA_INTENT_MODEL,
            "llmFallbackModel": OLLAMA_FALLBACK_MODEL,
            "llmConfidenceThreshold": INTENT_CONFIDENCE_THRESHOLD,
            "llmBaseUrl": OLLAMA_BASE_URL,
        }

    def _append_message(self, role: str, text: str, kind: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        self._messages.append(SessionMessage(role=role, text=cleaned, kind=kind))
        if len(self._messages) > MAX_HISTORY:
            self._messages = self._messages[-MAX_HISTORY:]

    def _append_live_fragment(self, existing: str, fragment: str, max_chars: int) -> str:
        combined = " ".join(part for part in (existing.strip(), fragment.strip()) if part).strip()
        if len(combined) <= max_chars:
            return combined
        clipped = combined[-max_chars:]
        if " " in clipped:
            clipped = clipped.split(" ", 1)[1]
        return clipped.strip()

    def _clear_live_command_buffer_locked(self) -> None:
        self._live_command_buffer = ""
        self._live_command_started_at = None

    def _clear_live_buffers_locked(self) -> None:
        self._live_wake_buffer = ""
        self._clear_live_command_buffer_locked()

    def _wake_locked(self, new_messages: list[dict[str, str]]) -> None:
        now = time.monotonic()
        if (now - self._last_wake_ack_at) < WAKE_REPEAT_DEDUP_SECONDS:
            self._mode = "command"
            self._status = "listening"
            self._command_wait_started_at = now
            self._clear_live_command_buffer_locked()
            return

        wake_messages: list[str] = []
        acknowledge_wake(speaker=self._speaker, speak_responses=True, response_sink=wake_messages.append)
        for message in wake_messages:
            self._append_message("assistant", message, "assistant")
            new_messages.append(asdict(self._messages[-1]))
        self._last_wake_ack_at = now
        self._mode = "command"
        self._status = "listening"
        self._command_wait_started_at = now
        self._clear_live_command_buffer_locked()

    def _extract_command_after_wake(self, transcript: str) -> str:
        lowered = transcript.lower()
        target = self._wake_word.lower()
        index = lowered.find(target)
        if index == -1:
            return ""
        return transcript[index + len(self._wake_word) :].strip(" ,.!?:;-")

    def _expire_command_mode_locked(self) -> None:
        if self._mode != "command" or self._command_wait_started_at is None:
            return
        if (time.monotonic() - self._command_wait_started_at) <= COMMAND_TIMEOUT_SECONDS:
            return

        self._mode = "idle"
        self._status = "idle"
        self._command_wait_started_at = None
        self._clear_live_command_buffer_locked()
        self._live_wake_buffer = ""
        self._append_message(
            "system",
            "Ingen instruktion hördes efter wake word. Återgår till lyssningsläge.",
            "status",
        )

    def _run_command_locked(
        self,
        text: str,
        new_messages: list[dict[str, str]],
        *,
        auto_wake: bool,
        allow_without_wake: bool = False,
    ) -> None:
        if self._mode != "command":
            if auto_wake:
                self._wake_locked(new_messages)
            elif allow_without_wake:
                self._mode = "command"
                self._status = "listening"
                self._command_wait_started_at = time.monotonic()
            else:
                self._append_message("system", "Assistenten väntade inte på ett kommando.", "hint")
                new_messages.append(asdict(self._messages[-1]))
                return

        if normalize_text(text) == normalize_text(self._wake_word):
            self._wake_locked(new_messages)
            return

        self._status = "thinking"
        self._command_wait_started_at = None
        self._clear_live_command_buffer_locked()
        responses: list[str] = []

        try:
            handle_command_text(
                text,
                speaker=self._speaker,
                speak_responses=True,
                response_sink=responses.append,
            )
        except Exception as exc:
            self._status = "error"
            self._mode = "idle"
            self._clear_live_buffers_locked()
            self._append_message("assistant", f"Något gick fel: {exc}", "error")
            new_messages.append(asdict(self._messages[-1]))
            return

        if responses:
            for message in responses:
                self._append_message("assistant", message, "assistant")
                new_messages.append(asdict(self._messages[-1]))
        else:
            self._append_message("system", "Kommandot kördes utan textsvar.", "status")
            new_messages.append(asdict(self._messages[-1]))

        self._mode = "idle"
        self._status = "idle"
        self._clear_live_buffers_locked()


def _frontend_placeholder() -> bytes:
    html = """<!doctype html>
<html lang="sv">
  <head>
    <meta charset="utf-8" />
    <title>Voice Web UI saknas</title>
    <style>
      body {
        margin: 0;
        font-family: "Avenir Next", "Segoe UI", sans-serif;
        background: linear-gradient(160deg, #f6efe2, #dce9f2);
        color: #153246;
      }
      main {
        max-width: 720px;
        margin: 8vh auto;
        padding: 32px;
        background: rgba(255, 255, 255, 0.88);
        border-radius: 24px;
        box-shadow: 0 24px 60px rgba(21, 50, 70, 0.12);
      }
      code {
        font-family: "SFMono-Regular", "Menlo", monospace;
      }
    </style>
  </head>
  <body>
    <main>
      <h1>React-bygget hittades inte</h1>
      <p>Kör <code>npm install</code> och <code>npm run build</code> i <code>web/</code>, starta sedan om servern.</p>
    </main>
  </body>
</html>
"""
    return html.encode("utf-8")


def _build_handler(session: WebAssistantSession) -> type[BaseHTTPRequestHandler]:
    class VoiceWebHandler(BaseHTTPRequestHandler):
        server_version = "VoiceWeb/0.1"

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            if self.path == "/api/session":
                self._send_json(HTTPStatus.OK, session.snapshot())
                return

            self._serve_frontend()

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/api/session/reset":
                self._send_json(HTTPStatus.OK, session.reset())
                return

            if self.path == "/api/session/listening":
                payload = self._read_json()
                if payload is None:
                    return
                enabled = bool(payload.get("enabled"))
                self._send_json(HTTPStatus.OK, session.set_listening_enabled(enabled))
                return

            if self.path == "/api/session/audio":
                self._handle_audio_upload()
                return

            if self.path == "/api/session/audio-chunk":
                self._handle_audio_chunk()
                return

            if self.path == "/api/session/tts-model":
                self._handle_tts_model_update()
                return

            if self.path != "/api/session/input":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            payload = self._read_json()
            if payload is None:
                return

            try:
                response = session.process_text(
                    str(payload.get("text", "")),
                    kind=str(payload.get("kind", "auto")),
                    source=str(payload.get("source", "text")),
                )
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.OK, response)

        def log_message(self, format: str, *args: object) -> None:
            return

        def _read_json(self) -> Optional[dict[str, Any]]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid content length"})
                return None

            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                return None

            if not isinstance(payload, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"})
                return None

            return payload

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _handle_audio_upload(self) -> None:
            wav_bytes = self._read_wav_body()
            if wav_bytes is None:
                return

            try:
                load_whisper_model()
                transcript = transcribe_wav_bytes(wav_bytes)
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Kunde inte transkribera ljudet: {exc}"},
                )
                return

            if not transcript:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Jag kunde inte uppfatta något tal i inspelningen."},
                )
                return

            try:
                response = session.process_text(transcript, kind="command", source="mic")
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            response["transcript"] = transcript
            self._send_json(HTTPStatus.OK, response)

        def _handle_audio_chunk(self) -> None:
            wav_bytes = self._read_wav_body()
            if wav_bytes is None:
                return

            try:
                load_whisper_model()
                transcript = transcribe_wav_bytes(wav_bytes)
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Kunde inte transkribera ljudet: {exc}"},
                )
                return

            response = session.process_live_transcript(transcript)
            response["transcript"] = transcript
            self._send_json(HTTPStatus.OK, response)

        def _handle_tts_model_update(self) -> None:
            payload = self._read_json()
            if payload is None:
                return

            model_id = str(payload.get("model", "")).strip()
            if not model_id:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Ingen TTS-modell angavs."})
                return

            try:
                set_tts_model(model_id)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Kunde inte byta TTS-modell: {exc}"},
                )
                return

            self._send_json(HTTPStatus.OK, session.snapshot())

        def _read_wav_body(self) -> Optional[bytes]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid content length"})
                return None

            content_type = self.headers.get("Content-Type", "")
            if "audio/wav" not in content_type and "audio/x-wav" not in content_type:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Expected WAV audio"})
                return None

            wav_bytes = self.rfile.read(length)
            if not wav_bytes:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Ingen ljuddata skickades"})
                return None

            return wav_bytes

        def _serve_frontend(self) -> None:
            if not FRONTEND_DIST_DIR.exists():
                body = _frontend_placeholder()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            requested_path = self.path.split("?", 1)[0].lstrip("/")
            target = (FRONTEND_DIST_DIR / requested_path).resolve()
            dist_root = FRONTEND_DIST_DIR.resolve()

            if requested_path and dist_root in target.parents and target.is_file():
                self._send_file(target)
                return

            index_path = FRONTEND_DIST_DIR / "index.html"
            if index_path.exists():
                self._send_file(index_path)
                return

            body = _frontend_placeholder()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path) -> None:
            data = path.read_bytes()
            content_type, _ = mimetypes.guess_type(str(path))
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return VoiceWebHandler


def run_web_server(wake_word: str, host: str, port: int) -> None:
    """Start the Voice web server and serve the React UI."""
    speaker = SpeechDispatcher()
    session = WebAssistantSession(wake_word, speaker=speaker)
    server = ThreadingHTTPServer((host, port), _build_handler(session))
    print(f"Voice web UI kör på http://{host}:{port}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStänger webbservern.")
    finally:
        server.server_close()
        speaker.close()
