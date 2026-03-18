from __future__ import annotations

"""
Simple multilingual text→phoneme helper for Piper.

- Uses lexicons: word<TAB>phoneme sequence (space-separated phones).
- Optionally uses piper-phonemize (espeak) for unknown words.
- Heuristic: words with å/ä/ö are treated as Swedish; others as English by default.
"""

import re
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

from voice.settings import LEXICON_DIR

WORD_RE = re.compile(r"[\wÅÄÖåäöÉéÜüÕõ\-']+", re.UNICODE)
SWEDISH_CHARS = set("åäöÅÄÖ")


def _load_lexicon(path: Path) -> dict[str, str]:
    lex: dict[str, str] = {}
    if not path.exists():
        return lex
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            word, phonemes = line.split("\t", 1)
        except ValueError:
            continue
        word = word.strip().lower()
        phonemes = phonemes.strip()
        if word and phonemes:
            lex[word] = phonemes
    return lex


def _maybe_espeak_g2p(espeak_voice: str) -> Optional[Callable[[str], str]]:
    try:
        from piper_phonemize import phonemize_espeak
    except Exception:
        return None

    @lru_cache(maxsize=4096)
    def _g2p(word: str) -> str:
        sentences = phonemize_espeak(word, espeak_voice)
        if not sentences:
            return ""
        return " ".join(sentences[0])  # Use first sentence's phones

    return _g2p


def _looks_swedish(word: str) -> bool:
    return any(ch in SWEDISH_CHARS for ch in word)


class PhonemeFrontEnd:
    def __init__(
        self,
        lexicon_sv: Path,
        lexicon_en: Path,
        g2p_sv: Optional[Callable[[str], str]] = None,
        g2p_en: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.lex_sv = _load_lexicon(lexicon_sv)
        self.lex_en = _load_lexicon(lexicon_en)
        self.g2p_sv = g2p_sv
        self.g2p_en = g2p_en

    def __call__(self, text: str) -> str:
        if not text:
            return text
        return WORD_RE.sub(self._replace_word, text)

    def _replace_word(self, match: re.Match[str]) -> str:
        word = match.group(0)
        key = word.lower()

        if key in self.lex_sv:
            return f"[[ {self.lex_sv[key]} ]]"
        if key in self.lex_en:
            return f"[[ {self.lex_en[key]} ]]"

        # Heuristic: treat words with å/ä/ö as Swedish; others as English.
        if _looks_swedish(key):
            phonemes = self.g2p_sv(key) if self.g2p_sv else ""
        else:
            phonemes = ""
            if self.g2p_en:
                phonemes = self.g2p_en(key)
            if not phonemes and self.g2p_sv:
                phonemes = self.g2p_sv(key)

        if phonemes:
            return f"[[ {phonemes} ]]"

        return word


def build_frontend(
    lexicon_sv: str | Path = LEXICON_DIR / "lexicon_sv.tsv",
    lexicon_en: str | Path = LEXICON_DIR / "lexicon_en.tsv",
    enable_g2p_sv: bool = True,
    enable_g2p_en: bool = True,
    espeak_voice_sv: str = "sv",
    espeak_voice_en: str = "en-us",
) -> PhonemeFrontEnd:
    """
    Build a Swedish+English frontend.

    - Fill lexicon_sv.tsv / lexicon_en.tsv with custom pronunciations.
    - English G2P fallback is enabled by default (if piper-phonemize is installed).
    - Swedish G2P fallback is off by default to avoid changing Swedish you already like;
      toggle if you want espeak for unknown Swedish words too.
    """

    g2p_sv = _maybe_espeak_g2p(espeak_voice_sv) if enable_g2p_sv else None
    g2p_en = _maybe_espeak_g2p(espeak_voice_en) if enable_g2p_en else None

    return PhonemeFrontEnd(
        lexicon_sv=Path(lexicon_sv),
        lexicon_en=Path(lexicon_en),
        g2p_sv=g2p_sv,
        g2p_en=g2p_en,
    )


def build_sv_frontend(
    lexicon_path: str | Path = LEXICON_DIR / "lexicon_sv.tsv",
) -> PhonemeFrontEnd:
    """Backwards-compatible builder for Swedish-only use."""
    return build_frontend(
        lexicon_sv=lexicon_path,
        lexicon_en=LEXICON_DIR / "lexicon_en.tsv",
        enable_g2p_sv=False,
        enable_g2p_en=False,
    )
