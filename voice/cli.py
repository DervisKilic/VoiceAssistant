"""
Körbar modul för den svenska röstassistenten.
"""

from __future__ import annotations

import argparse
import sys

from voice.assistant import run_assistant
from voice.settings import (
    INTENT_CONFIDENCE_THRESHOLD,
    INTENT_ROUTER_ENABLED,
    OLLAMA_BASE_URL,
    OLLAMA_FALLBACK_MODEL,
    OLLAMA_INTENT_MODEL,
    WAKE_WORD_DEFAULT,
)
from voice.web import run_web_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="En svensk röstassistent med väder-, radio- och Spotify-kommandon."
    )
    parser.add_argument(
        "--wake-word",
        default=WAKE_WORD_DEFAULT,
        help="Svenskt väckningsord som assistenten lyssnar efter (standard: %(default)s)",
    )
    parser.add_argument(
        "--text-input",
        action="store_true",
        help="Aktivera textläge i stället för mikrofon (bra om ingen mikrofon finns).",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Starta React-baserat webbgränssnitt i stället för CLI-assistenten.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Värd för webbservern i webbläge (standard: %(default)s).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port för webbservern i webbläge (standard: %(default)s).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    wake_word = args.wake_word.strip().lower()
    if not wake_word:
        print("Väckningsordet får inte vara tomt.", file=sys.stderr)
        sys.exit(1)

    if args.web:
        run_web_server(wake_word, args.host, args.port)
        return

    if INTENT_ROUTER_ENABLED:
        print(
            "LLM-router: på "
            f"(intentmodell: {OLLAMA_INTENT_MODEL}, "
            f"fallbackmodell: {OLLAMA_FALLBACK_MODEL}, "
            f"tröskel: {INTENT_CONFIDENCE_THRESHOLD:.2f}, "
            f"ollama: {OLLAMA_BASE_URL})"
        )
    else:
        print("LLM-router: av (regelbaserad intent-routing används)")

    run_assistant(wake_word, text_mode=args.text_input)


if __name__ == "__main__":
    main()
