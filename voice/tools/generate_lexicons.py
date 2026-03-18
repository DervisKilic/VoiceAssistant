from __future__ import annotations

"""
Generate Swedish and English lexicons using frequency lists + espeak phonemization.

Outputs:
  - assets/lexicons/lexicon_sv.tsv
  - assets/lexicons/lexicon_en.tsv

Sources (HermitDave frequency lists):
  https://github.com/hermitdave/FrequencyWords
"""

import sys
from pathlib import Path
from typing import Iterable

import requests
from piper_phonemize import phonemize_espeak

from voice.settings import LEXICON_DIR

SV_URL = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/sv/sv_50k.txt"
EN_URL = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/en/en_50k.txt"

TARGETS = [
    ("sv", SV_URL, LEXICON_DIR / "lexicon_sv.tsv", 20000),
    ("en-us", EN_URL, LEXICON_DIR / "lexicon_en.tsv", 20000),
]


def download_words(url: str, limit: int) -> list[str]:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    words: list[str] = []
    for line in resp.text.splitlines():
        if not line:
            continue
        word = line.split()[0].strip()
        if not word:
            continue
        words.append(word.lower())
        if len(words) >= limit:
            break
    return words


def phonemize_words(words: Iterable[str], voice: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for word in words:
        try:
            sentences = phonemize_espeak(word, voice)
        except Exception:
            continue
        if not sentences:
            continue
        phonemes = " ".join(sentences[0]).strip()
        if phonemes:
            out[word] = phonemes
    return out


def write_lexicon(path: Path, mapping: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{w}\t{p}" for w, p in sorted(mapping.items())]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    for voice, url, path, limit in TARGETS:
        print(f"Fetching {limit} words for {voice} from {url} ...")
        words = download_words(url, limit=limit)
        print(f"Phonemizing {len(words)} words for {voice} ...")
        mapping = phonemize_words(words, voice)
        print(f"Writing {len(mapping)} entries to {path} ...")
        write_lexicon(path, mapping)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
