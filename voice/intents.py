"""
Hanterar tolkning av väckningsord samt väder-, radio-, Spotify- och Västtrafik-kommandon.
"""

from __future__ import annotations

import re
import string
import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from typing import Iterable, Optional

from rapidfuzz import fuzz, process

from voice.settings import COMMAND_THRESHOLD, DEFAULT_LOCATION, WAKE_WORD_THRESHOLD


BASE_WAKE_VARIANTS = {
    "hej dator",
    "i dator",
    "ej dato",
    "hej datorn",
    "hej data",
    "hej daton",
}

WAKE_GRAMMAR_TEMPLATES = [
    "{wake}",
    "hej dator",
    "ej dato",
    "hej datorn",
    "hej data",
    "hej daton",
]

DAY_KEYWORDS = (
    ("imorgon", 1, "imorgon"),
    ("i morgon", 1, "imorgon"),
    ("imorrn", 1, "imorgon"),
    ("idag", 0, "idag"),
    ("i dag", 0, "idag"),
)

LOCATION_PATTERNS = [
    r"\b(?:i|på|vid|för)\s+([A-Za-zÅÄÖåäöÉéÜüØøÆæẞßÇç\- ]+)",
    r"\bväd(?:er|ret)\s+([A-Za-zÅÄÖåäöÉéÜüØøÆæẞßÇç\- ]+)",
]

DAY_WORDS_REGEX = r"imorgon|i morgon|imorrn|idag|i dag"

STOP_COMMAND_WORDS = {
    "stopp",
    "stoppa",
    "stop",
    "sluta",
    "tyst",
    "tystnad",
    "håll käften",
}

WEATHER_COMMAND_VARIANTS = {
    "hur blir vädret",
    "hur blir vädret i",
    "hur blir vädret idag",
    "hur blir vädret imorgon",
    "vad är vädret",
    "vad är vädret i",
    "vad är vädret idag",
    "vad är vädret imorgon",
    "visa vädret",
    "berätta vädret",
    "ge mig vädret",
    "hur ser vädret ut",
    "väderprognos",
    "vädret tack",
    "väder",
    "vädret",
    "vädret i",
    "väder imorgon",
    "väder idag",
    "väder idag i",
    "väder imorgon i",
}

RADIO_GRAMMAR_PHRASES = (
    "radio",
    "radio p1",
    "radio p2",
    "radio p3",
    "radio p4",
    "spela radio",
    "spela radio p1",
    "spela radio p2",
    "spela radio p3",
    "spela radio p4",
    "nyheter",
    "spela nyheter",
    "spela senaste nyheterna",
)

VASTTRAFIK_GRAMMAR_PHRASES = (
    "när går nästa buss till [unk]",
    "nar gar nasta buss till [unk]",
    "när går nästa spårvagn till [unk]",
    "nar gar nasta sparvagn till [unk]",
    "när går nästa buss från [unk]",
    "nar gar nasta buss fran [unk]",
    "när går nästa spårvagn från [unk]",
    "nar gar nasta sparvagn fran [unk]",
    "när går nästa buss från [unk] till [unk]",
    "nar gar nasta buss fran [unk] till [unk]",
    "när går nästa spårvagn från [unk] till [unk]",
    "nar gar nasta sparvagn fran [unk] till [unk]",
)

_COMMAND_PHRASES_BASE = [
    "hur blir vädret",
    "hur blir vädret i [unk]",
    "hur blir vädret [unk]",
    "hur blir vädret imorgon",
    "hur blir vädret i [unk] imorgon",
    "hur blir vädret i [unk] idag",
    "vad är vädret",
    "vad är vädret i [unk]",
    "vad är vädret i [unk] imorgon",
    "vad är vädret imorgon",
    "vad blir vädret",
    "vad blir vädret i [unk]",
    "visa vädret",
    "visa vädret i [unk]",
    "berätta vädret",
    "väder",
    "väder i [unk]",
    "väder för [unk]",
    "väder [unk]",
    "väder [unk] idag",
    "väder [unk] imorgon",
    "vädret i [unk]",
    "väder idag i[unk]",
    "väder imorgon i[unk]",
]

COMMAND_GRAMMAR_PHRASES = tuple(
    dict.fromkeys(
        _COMMAND_PHRASES_BASE
        + list(RADIO_GRAMMAR_PHRASES)
        + list(VASTTRAFIK_GRAMMAR_PHRASES)
    )
)


@lru_cache(maxsize=1024)
def normalize_text(text: str) -> str:
    lowered = text.strip().lower()
    normalized = unicodedata.normalize("NFKD", lowered)
    return re.sub(
        r"\s+",
        " ",
        "".join(ch for ch in normalized if not unicodedata.combining(ch)),
    )


NORMALIZED_WEATHER_VARIANTS = sorted(
    {normalize_text(item) for item in WEATHER_COMMAND_VARIANTS}
)
STOP_COMMAND_WORDS_NORMALIZED = {
    normalize_text(item) for item in STOP_COMMAND_WORDS
}
_PUNCT_TO_SPACE = str.maketrans({char: " " for char in string.punctuation})


@dataclass
class WeatherInstruction:
    location: str
    target_date: date
    descriptor: str


@dataclass
class RadioInstruction:
    action: str  # "channel" eller "news"
    channel: Optional[str] = None


@dataclass
class SpotifyInstruction:
    """High-level intent for controlling Spotify/music playback."""

    # action can be: play, pause, resume, stop, next, previous,
    # shuffle_on, shuffle_off, quit, playlist, search
    action: str
    playlist: Optional[str] = None
    query: Optional[str] = None


@dataclass
class VasttrafikInstruction:
    destination: Optional[str] = None
    origin: Optional[str] = None
    transport_mode: Optional[str] = None  # "bus" | "tram" | None


RADIO_CHANNEL_ALIASES = {
    "p1": "p1",
    "srp1": "p1",
    "sr1": "p1",
    "kanalp1": "p1",
    "pi1": "p1",
    "p2": "p2",
    "srp2": "p2",
    "sr2": "p2",
    "kanalp2": "p2",
    "pi2": "p2",
    "p3": "p3",
    "srp3": "p3",
    "sr3": "p3",
    "kanalp3": "p3",
    "pi3": "p3",
    "p4": "p4",
    "srp4": "p4",
    "sr4": "p4",
    "kanalp4": "p4",
    "pi4": "p4",
    "1": "p1",
    "ett": "p1",
    "en": "p1",
    "ettan": "p1",
    "2": "p2",
    "tva": "p2",
    "tvaa": "p2",
    "tvaan": "p2",
    "två": "p2",
    "tvåan": "p2",
    "var": "p2",
    "va": "p2",
    "3": "p3",
    "tre": "p3",
    "trean": "p3",
    "4": "p4",
    "fyra": "p4",
    "fyran": "p4",
    "fyr": "p4",
    "fira": "p4",
}

RADIO_NEWS_KEYWORDS = {"nyhet", "ekot", "senaste nyheterna", "nyheterna"}

RADIO_STOPWORDS = {
    "radio",
    "sr",
    "sveriges",
    "sverigesradio",
    "spela",
    "spelar",
    "spel",
    "senaste",
    "nyheter",
    "den",
    "kanal",
}

RADIO_CONTEXT_KEYWORDS = {
    "radio",
    "sr",
    "sverigesradio",
    "spela",
    "spelar",
    "spel",
    "lyssna",
    "lyssnar",
    "kanal",
    "kanalen",
}

RADIO_LETTER_SYNONYMS = {
    "p": {
        "p",
        "pe",
        "pi",
        "pr",
        "per",
        "pm",
        "pn",
        "pa",
        "peta",
        "pet",
        "peh",
        "puh",
        "b",
        "be",
        "ber",
        "ba",
        "bat",
        "batt",
        "battr",
        "battre",
        "bet",
        "bett",
        "v",
        "ve",
        "ver",
    },
}

RADIO_LETTER_TOKEN_MAP = {
    variant: letter for letter, variants in RADIO_LETTER_SYNONYMS.items() for variant in variants
}
RADIO_LETTER_KEYS = tuple(RADIO_LETTER_TOKEN_MAP.keys())
RADIO_LETTER_THRESHOLD = 70

RADIO_NUMBER_SYNONYMS = {
    "1": {"1", "ett", "en", "ettan"},
    "2": {"2", "tva", "tvaa", "tvaan", "tvo", "var", "va"},
    "3": {"3", "tre", "trean"},
    "4": {"4", "fyra", "fyran", "fyr", "fira"},
}

RADIO_NUMBER_TOKEN_MAP = {
    variant: number for number, variants in RADIO_NUMBER_SYNONYMS.items() for variant in variants
}
RADIO_NUMBER_KEYS = tuple(RADIO_NUMBER_TOKEN_MAP.keys())
RADIO_NUMBER_THRESHOLD = 80

VASTTRAFIK_CONTEXT_KEYWORDS = {
    "vasttrafik",
    "västtrafik",
    "nasta",
    "nästa",
    "avgang",
    "avgång",
    "buss",
    "sparvag",
    "sparvagn",
    "spårvag",
    "spårvagn",
}

VASTTRAFIK_TRAILING_WORDS_PATTERN = (
    r"\b(?:idag|imorgon|i dag|i morgon|snalla|snälla|tack|nu)\b"
)


def _clean_token(token: str) -> str:
    return token.strip(string.punctuation)


def _match_letter_component(token: str) -> Optional[str]:
    if not token:
        return None
    direct = RADIO_LETTER_TOKEN_MAP.get(token)
    if direct:
        return direct
    best = process.extractOne(token, RADIO_LETTER_KEYS, scorer=fuzz.QRatio)
    if best and best[1] >= RADIO_LETTER_THRESHOLD:
        return RADIO_LETTER_TOKEN_MAP.get(best[0])
    return None


def _match_number_component(token: str) -> Optional[str]:
    if not token:
        return None
    direct = RADIO_NUMBER_TOKEN_MAP.get(token)
    if direct:
        return direct
    best = process.extractOne(token, RADIO_NUMBER_KEYS, scorer=fuzz.QRatio)
    if best and best[1] >= RADIO_NUMBER_THRESHOLD:
        return RADIO_NUMBER_TOKEN_MAP.get(best[0])
    return None


def _split_letter_number(token: str) -> Optional[tuple[str, str]]:
    length = len(token)
    for idx in range(1, length):
        prefix = token[:idx]
        suffix = token[idx:]
        letter_value = _match_letter_component(prefix)
        number_value = _match_number_component(suffix)
        if letter_value and number_value:
            return letter_value, number_value
    return None


def _normalize_radio_tokens(tokens: Iterable[str]) -> list[str]:
    normalized: list[str] = []
    for token in tokens:
        if not token:
            continue
        if token in RADIO_STOPWORDS:
            continue
        combined = _split_letter_number(token)
        if combined:
            letter_value, number_value = combined
            normalized.append(letter_value)
            normalized.append(number_value)
            continue
        letter_value = _match_letter_component(token)
        if letter_value:
            normalized.append(letter_value)
            continue
        number_value = _match_number_component(token)
        if number_value:
            normalized.append(number_value)
            continue
        normalized.append(token)
    return normalized


def _find_radio_channel(normalized_text: str) -> Optional[str]:
    raw_tokens = [_clean_token(token) for token in normalized_text.split()]
    tokens = _normalize_radio_tokens(token for token in raw_tokens if token)
    has_context = any(keyword in normalized_text for keyword in RADIO_CONTEXT_KEYWORDS)
    explicit_letter = any(("p" in token) or ("b" in token) for token in raw_tokens if token)

    letter_seen = False
    number_candidate: Optional[str] = None

    for token in tokens:
        if token == "p":
            letter_seen = True
            continue

        alias = RADIO_CHANNEL_ALIASES.get(token)
        if alias:
            if token in RADIO_NUMBER_TOKEN_MAP and not ((letter_seen and explicit_letter) or has_context):
                if number_candidate is None:
                    number_candidate = RADIO_NUMBER_TOKEN_MAP[token]
                continue
            return alias

        number_value = RADIO_NUMBER_TOKEN_MAP.get(token)
        if number_value:
            if (letter_seen and explicit_letter) or has_context:
                return f"p{number_value}"
            if number_candidate is None:
                number_candidate = number_value
            continue

    if number_candidate and ((letter_seen and explicit_letter) or has_context):
        return f"p{number_candidate}"

    condensed = normalized_text.replace(" ", "")
    alias = RADIO_CHANNEL_ALIASES.get(condensed)
    if alias:
        if condensed in RADIO_NUMBER_TOKEN_MAP and not has_context:
            return None
        return alias

    number_value = RADIO_NUMBER_TOKEN_MAP.get(condensed)
    if number_value and ((letter_seen and explicit_letter) or has_context):
        return f"p{number_value}"

    split = _split_letter_number(condensed)
    if split:
        _, suffix = split
        number_value = RADIO_NUMBER_TOKEN_MAP.get(suffix) or _match_number_component(suffix)
        if number_value:
            if (letter_seen and explicit_letter) or has_context:
                return f"p{number_value}"

    return None


def fuzzy_match(text: str, candidates: Iterable[str], threshold: int) -> Optional[str]:
    normalized = normalize_text(text)
    match = process.extractOne(normalized, candidates, scorer=fuzz.QRatio)
    if match and match[1] >= threshold:
        return match[0]
    return None


def build_wake_variants(wake_word: str) -> list[str]:
    variants = {normalize_text(wake_word)}
    variants.update(normalize_text(item) for item in BASE_WAKE_VARIANTS)
    return sorted({variant for variant in variants if variant})


def build_wake_grammar(wake_word: str) -> list[str]:
    normalized = normalize_text(wake_word)
    phrases = {template.format(wake=normalized) for template in WAKE_GRAMMAR_TEMPLATES}
    phrases.add(normalized)
    return sorted({phrase for phrase in phrases if phrase})


def get_command_grammar_phrases() -> list[str]:
    return list(COMMAND_GRAMMAR_PHRASES)


def is_wake_phrase(text: str, wake_word: str) -> bool:
    normalized = normalize_text(text)
    target = normalize_text(wake_word)
    if not normalized or not target:
        return False
    # Fast path: direct containment handles cases like "hej bamse hej" even if fuzzy scoring misfires.
    # Do not accept partial prefix matches (e.g. only "hej" for wake phrase "hej bamse").
    if target in normalized:
        return True
    if len(normalized.split()) < len(target.split()):
        return False

    variants = build_wake_variants(wake_word)
    matched = fuzzy_match(normalized, variants, WAKE_WORD_THRESHOLD)
    return matched is not None


def classify_command_text(text: str) -> Optional[str]:
    normalized = normalize_text(text)
    normalized_stop = re.sub(r"\s+", " ", normalized.translate(_PUNCT_TO_SPACE)).strip()

    if normalized_stop in STOP_COMMAND_WORDS_NORMALIZED or any(
        normalized_stop.startswith(f"{phrase} ")
        for phrase in STOP_COMMAND_WORDS_NORMALIZED
    ):
        return "stop"

    matched = fuzzy_match(text, NORMALIZED_WEATHER_VARIANTS, COMMAND_THRESHOLD)
    if matched or normalized.startswith("vader ") or normalized.startswith("vadret "):
        return "weather"

    if parse_radio_command(text):
        return "radio"

    if parse_vasttrafik_command(text):
        return "vasttrafik"

    if parse_spotify_command(text):
        return "spotify"

    return None


def parse_radio_command(text: str) -> Optional[RadioInstruction]:
    normalized = normalize_text(text)
    if not normalized:
        return None

    if any(keyword in normalized for keyword in RADIO_NEWS_KEYWORDS):
        return RadioInstruction(action="news")

    channel = _find_radio_channel(normalized)
    if channel:
        return RadioInstruction(action="channel", channel=channel)

    if "radio" in normalized or "sr" in normalized:
        return RadioInstruction(action="channel", channel="p1")

    return None


def parse_spotify_command(text: str) -> Optional[SpotifyInstruction]:
    """Parse high-level Spotify/music commands in Swedish.

    This is intentionally simple and keyword-based, matching the custom_commands.
    """

    normalized = normalize_text(text)
    if not normalized:
        return None

    # "spela" + artist/track name, e.g. "spela kent" or "spela highway to hell"
    if normalized.startswith("spela ") and not normalized.startswith("spela spotify") and not normalized.startswith("spela musik"):
        query = normalized[len("spela ") :].strip(" .!?")
        if query:
            return SpotifyInstruction(action="search", query=query)

    # Basic keywords
    has_spotify = "spotify" in normalized
    has_music = "musik" in normalized or "musiken" in normalized

    if not (has_spotify or has_music):
        # Also accept generic next/previous/playlist/shuffle commands if clearly about music
        relevant = any(
            kw in normalized
            for kw in (
                "nasta lat",
                "nasta låt",
                "forra lat",
                "förra låt",
                "byt lat",
                "byt låt",
                "hoppa fram lat",
                "hoppa fram låt",
                "hoppa tillbaka lat",
                "hoppa tillbaka låt",
                "shuffle",
                "spellista",
            )
        )
        if not relevant:
            return None

    # Normalize spelling variants
    # Play/resume
    if any(
        phrase in normalized
        for phrase in (
            "spela spotify",
            "spela musik",
            "dra igang spotify",
            "dra igang musiken",
            "kor igang spotify",
            "kor igang musiken",
            "fortsatt spotify",
            "fortsatt musiken",
            "ateruppta spotify",
            "ateruppta musiken",
        )
    ):
        return SpotifyInstruction(action="play")

    # Pause/stop/quit
    if any(
        phrase in normalized
        for phrase in (
            "pausa spotify",
            "pausa musiken",
        )
    ):
        return SpotifyInstruction(action="pause")

    if any(
        phrase in normalized
        for phrase in (
            "avsluta spotify",
            "avsluta musiken",
        )
    ):
        return SpotifyInstruction(action="quit")

    # Next / previous track
    if any(
        phrase in normalized
        for phrase in (
            "nasta lat",
            "nasta låt",
            "byt lat",
            "byt låt",
            "hoppa fram lat",
            "hoppa fram låt",
        )
    ):
        return SpotifyInstruction(action="next")

    if any(
        phrase in normalized
        for phrase in (
            "forra lat",
            "forra låt",
            "förra lat",
            "förra låt",
            "hoppa tillbaka lat",
            "hoppa tillbaka låt",
        )
    ):
        return SpotifyInstruction(action="previous")

    # Shuffle on/off
    if "satt shuffle pa" in normalized or "satt shuffle på" in normalized:
        return SpotifyInstruction(action="shuffle_on")

    if "stang av shuffle" in normalized or "stäng av shuffle" in normalized:
        return SpotifyInstruction(action="shuffle_off")

    # Playlist handling - try to grab simple playlist name after "spellista"
    if "spellista" in normalized:
        # crude extraction: everything after "spellista" as playlist name
        try:
            _, after = normalized.split("spellista", 1)
        except ValueError:
            after = ""
        playlist = after.strip(" .!?")
        if playlist:
            return SpotifyInstruction(action="playlist", playlist=playlist)
        return SpotifyInstruction(action="play")

    # Fallback generic play/pause if only spotify/music is mentioned
    if has_spotify or has_music:
        if "pausa" in normalized or "stop" in normalized or "stopp" in normalized:
            return SpotifyInstruction(action="pause")
        return SpotifyInstruction(action="play")

    return None


def _clean_vasttrafik_slot(value: str) -> str:
    candidate = value.strip(" ?!.,;:()[]{}\"'")
    candidate = re.split(
        VASTTRAFIK_TRAILING_WORDS_PATTERN, candidate, maxsplit=1, flags=re.IGNORECASE
    )[0]
    candidate = re.sub(r"\s{2,}", " ", candidate).strip(" -")
    return candidate


def parse_vasttrafik_command(text: str) -> Optional[VasttrafikInstruction]:
    normalized = normalize_text(text)
    if not normalized:
        return None

    if not any(keyword in normalized for keyword in VASTTRAFIK_CONTEXT_KEYWORDS):
        return None

    # Require a real departure-related phrase to avoid false positives.
    has_departure_intent = (
        ("nar gar" in normalized)
        or ("när går" in normalized)
        or ("nasta" in normalized)
        or ("nästa" in normalized)
        or ("avgang" in normalized)
        or ("avgång" in normalized)
    )
    if not has_departure_intent:
        return None

    compact_text = " ".join(text.strip().split())
    from_pattern = r"(?:från|fran)"
    to_pattern = r"(?:till)"

    origin_raw: Optional[str] = None
    destination_raw: Optional[str] = None

    from_to_match = re.search(
        rf"\b{from_pattern}\s+(.+?)\s+{to_pattern}\s+(.+)$",
        compact_text,
        flags=re.IGNORECASE,
    )
    if from_to_match:
        origin_raw = from_to_match.group(1)
        destination_raw = from_to_match.group(2)
    else:
        to_from_match = re.search(
            rf"\b{to_pattern}\s+(.+?)\s+{from_pattern}\s+(.+)$",
            compact_text,
            flags=re.IGNORECASE,
        )
        if to_from_match:
            destination_raw = to_from_match.group(1)
            origin_raw = to_from_match.group(2)
        else:
            to_match = re.search(
                rf"\b{to_pattern}\s+(.+)$", compact_text, flags=re.IGNORECASE
            )
            if to_match:
                destination_raw = to_match.group(1)
            else:
                from_match = re.search(
                    rf"\b{from_pattern}\s+(.+)$", compact_text, flags=re.IGNORECASE
                )
                if from_match:
                    origin_raw = from_match.group(1)

    destination = _clean_vasttrafik_slot(destination_raw or "")
    if destination == "":
        destination = None

    origin = _clean_vasttrafik_slot(origin_raw or "") if origin_raw else None
    if origin == "":
        origin = None

    if not destination and not origin:
        return None

    has_bus = "buss" in normalized
    has_tram = (
        ("sparvag" in normalized)
        or ("spårvag" in normalized)
        or ("sparvagn" in normalized)
        or ("spårvagn" in normalized)
    )
    mode: Optional[str] = None
    if has_bus and not has_tram:
        mode = "bus"
    elif has_tram and not has_bus:
        mode = "tram"

    return VasttrafikInstruction(
        destination=destination,
        origin=origin,
        transport_mode=mode,
    )


def detect_day(normalized_text: str) -> tuple[date, str]:
    for keyword, offset, descriptor in DAY_KEYWORDS:
        if keyword in normalized_text:
            return date.today() + timedelta(days=offset), descriptor
    return date.today(), "idag"


def extract_location(original_text: str) -> Optional[str]:
    for pattern in LOCATION_PATTERNS:
        match = re.search(pattern, original_text, flags=re.IGNORECASE)
        if not match:
            continue
        candidate = match.group(1)
        candidate = re.split(
            rf"\b({DAY_WORDS_REGEX})\b", candidate, flags=re.IGNORECASE
        )[0]
        candidate = candidate.strip(" ?!.,;:()[]{}\"'")
        candidate = re.sub(r"\s{2,}", " ", candidate)
        if candidate:
            return candidate
    return None


def parse_weather_command(text: str) -> WeatherInstruction:
    normalized = normalize_text(text)
    target_date, descriptor = detect_day(normalized)
    location = extract_location(text)
    if not location:
        location = DEFAULT_LOCATION
    return WeatherInstruction(location=location, target_date=target_date, descriptor=descriptor)
