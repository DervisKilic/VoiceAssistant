"""Ollama-backed intent routing and fallback chat helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Optional

import requests

from voice.settings import (
    OLLAMA_BASE_URL,
    OLLAMA_FALLBACK_TIMEOUT_SECONDS,
    OLLAMA_FALLBACK_MODEL,
    OLLAMA_INTENT_TIMEOUT_SECONDS,
    OLLAMA_INTENT_MODEL,
    OLLAMA_REQUEST_TIMEOUT_SECONDS,
)

ALLOWED_INTENTS = {"weather", "radio", "spotify", "vasttrafik", "stop", "unknown"}

INTENT_SYSTEM_PROMPT = """Du är en strikt intent-router för en svensk röstassistent.
Tillåtna intent: weather, radio, spotify, vasttrafik, stop, unknown.
Returnera ENDAST ett JSON-objekt med exakt dessa nycklar:
intent, slots, confidence

Regler:
- intent måste vara en av tillåtna strängar.
- slots måste vara ett objekt (kan vara tomt).
- confidence måste vara ett tal mellan 0 och 1.
- Skriv ingen förklaring, ingen markdown, inga extra nycklar.

Slotsguide:
- weather: location, day(idag|imorgon)
- radio: action(news|channel), channel(p1|p2|p3|p4)
- spotify: action(play|pause|resume|stop|next|previous|shuffle_on|shuffle_off|quit|playlist|search), playlist, query
- vasttrafik: destination(optional), origin(optional), transport_mode(bus|tram|any)
- stop: inga slots
- unknown: inga slots
"""

FALLBACK_SYSTEM_PROMPT = """Du är en hjälpsam svensk röstassistent.
Svara kort, tydligt och direkt på svenska.
Undvik markdown och punktlistor.
Max 1-2 meningar.
"""


@dataclass(frozen=True)
class IntentRoute:
    intent: str
    slots: dict[str, Any]
    confidence: float


ChunkSink = Callable[[str], None]


def _extract_json_object(raw: str) -> Optional[dict[str, Any]]:
    content = raw.strip()
    if not content:
        return None

    candidates = [content]
    start = content.find("{")
    end = content.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(content[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _normalize_route_payload(payload: dict[str, Any]) -> IntentRoute:
    raw_intent = payload.get("intent")
    intent = str(raw_intent).strip().lower() if raw_intent is not None else "unknown"
    if intent not in ALLOWED_INTENTS:
        intent = "unknown"

    raw_slots = payload.get("slots")
    slots: dict[str, Any] = {}
    if isinstance(raw_slots, dict):
        for key, value in raw_slots.items():
            if not isinstance(key, str):
                continue
            if isinstance(value, (str, int, float, bool)) and value != "":
                slots[key] = value

    raw_confidence = payload.get("confidence", 0.0)
    try:
        confidence = float(raw_confidence)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = min(1.0, max(0.0, confidence))

    return IntentRoute(intent=intent, slots=slots, confidence=confidence)


def _extract_message_content(payload: dict[str, Any]) -> str:
    message = payload.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if not isinstance(content, str):
        return ""
    return content


def _post_chat(
    *,
    model: str,
    messages: list[dict[str, str]],
    as_json: bool,
    temperature: float,
    stream: bool = False,
    chunk_sink: Optional[ChunkSink] = None,
    timeout_seconds: float = OLLAMA_REQUEST_TIMEOUT_SECONDS,
) -> Optional[str]:
    payload: dict[str, Any] = {
        "model": model,
        "stream": stream,
        "messages": messages,
        "options": {"temperature": temperature},
    }
    if as_json:
        payload["format"] = "json"

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=timeout_seconds,
            stream=stream,
        )
        response.raise_for_status()
    except requests.RequestException:
        return None

    if stream:
        streamed_parts: list[str] = []
        try:
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                try:
                    line_payload = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue

                content = _extract_message_content(line_payload)
                if content:
                    streamed_parts.append(content)
                    if chunk_sink:
                        chunk_sink(content)

                if line_payload.get("done") is True:
                    break
        except requests.RequestException:
            pass
        finally:
            response.close()

        combined = "".join(streamed_parts).strip()
        return combined or None

    try:
        payload = response.json()
    except json.JSONDecodeError:
        return None
    finally:
        response.close()

    content = _extract_message_content(payload)
    if not content:
        return None
    return content.strip()


def classify_intent_with_llm(text: str) -> Optional[IntentRoute]:
    cleaned = text.strip()
    if not cleaned:
        return None

    raw = _post_chat(
        model=OLLAMA_INTENT_MODEL,
        as_json=True,
        temperature=0.0,
        timeout_seconds=OLLAMA_INTENT_TIMEOUT_SECONDS,
        messages=[
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": cleaned},
        ],
    )
    if not raw:
        return None

    payload = _extract_json_object(raw)
    if payload is None:
        return None

    return _normalize_route_payload(payload)


def generate_fallback_reply(text: str) -> Optional[str]:
    cleaned = text.strip()
    if not cleaned:
        return None

    raw = _post_chat(
        model=OLLAMA_FALLBACK_MODEL,
        as_json=False,
        temperature=0.3,
        timeout_seconds=OLLAMA_FALLBACK_TIMEOUT_SECONDS,
        messages=[
            {"role": "system", "content": FALLBACK_SYSTEM_PROMPT},
            {"role": "user", "content": cleaned},
        ],
    )
    if not raw:
        return None
    return _limit_to_two_sentences(raw)


def generate_fallback_reply_stream(
    text: str,
    *,
    chunk_sink: Optional[ChunkSink] = None,
) -> Optional[str]:
    cleaned = text.strip()
    if not cleaned:
        return None

    raw = _post_chat(
        model=OLLAMA_FALLBACK_MODEL,
        as_json=False,
        temperature=0.3,
        stream=True,
        chunk_sink=chunk_sink,
        timeout_seconds=OLLAMA_FALLBACK_TIMEOUT_SECONDS,
        messages=[
            {"role": "system", "content": FALLBACK_SYSTEM_PROMPT},
            {"role": "user", "content": cleaned},
        ],
    )
    if not raw:
        return None
    return _limit_to_two_sentences(raw)


def _limit_to_two_sentences(text: str) -> str:
    stripped = " ".join(text.split()).strip()
    if not stripped:
        return ""

    sentence_endings = {".", "!", "?"}
    endings_seen = 0
    for idx, ch in enumerate(stripped):
        if ch in sentence_endings:
            endings_seen += 1
            if endings_seen >= 2:
                return stripped[: idx + 1].strip()

    return stripped
