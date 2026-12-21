"""STTEngine ABC and shared transcription types.

Engines receive 16 kHz mono float32 audio and return cleaned segments.
Non-speech annotations ([MUSIC], (applause), ♪ …) and whisper control
tokens are stripped centrally so every engine behaves the same. Text in
brackets that is part of what was said is kept.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

_CONTROL_TOKENS = re.compile(
    r"""
    <\|[^|>]*\|>      # <|nospeech|>, <|sv|> control tokens
    | [♪♫]+           # music notes
    """,
    re.VERBOSE,
)
# (…) or […] without nesting: a known annotation or possibly real speech.
_BRACKETED = re.compile(r"\[[^\[\]]*\]|\([^()]*\)")
_ANNOTATIONS = frozenset({
    "music", "musik", "applause", "applåder", "laughter", "laughing", "skratt", "skrattar",
    "silence", "tystnad", "noise", "brus", "blank_audio", "inaudible", "ohörbart",
    "coughing", "hostar", "sighs", "suck", "cheering", "jubel", "foreign",
    "speaking foreign language",
})
_CONTROL_SYMBOL = re.compile(r"_[a-z]+_\d*")  # [_BEG_], [_TT_123]


def _drop_annotation(match: re.Match[str]) -> str:
    content = " ".join(match.group()[1:-1].split()).casefold().strip(" .!?…*")
    if content in _ANNOTATIONS or _CONTROL_SYMBOL.fullmatch(content):
        return " "
    return match.group()


def strip_non_speech(text: str) -> str:
    """Remove non-speech annotations and collapse the leftover whitespace.

    Brackets go only when they are all there is (apart from punctuation) or when
    they hold a known annotation: "Anna (min syster) kommer" stays as it is.
    Call it per segment as well as on joined text, so that a segment which is
    nothing but an unknown annotation is caught.
    """
    cleaned = _CONTROL_TOKENS.sub(" ", text)
    rest, bracketed = _BRACKETED.subn(" ", cleaned)
    if bracketed and not rest.strip(_EDGE_PUNCTUATION):
        return ""
    cleaned = _BRACKETED.sub(_drop_annotation, cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def join_speech(texts: Iterable[str]) -> str:
    """Join segment texts, stripping non-speech from each one and from the whole."""
    return strip_non_speech(" ".join(filter(None, map(strip_non_speech, texts))))


RECOGNIZER_PROMPT_LIMIT = 600  # characters of priming text a Whisper engine gets
_VOCABULARY_SHARE = 400  # of those, the most the user's terms take when there is context


def recognizer_prompt(
    vocabulary: Iterable[str], context: str = "", limit: int = RECOGNIZER_PROMPT_LIMIT
) -> str:
    """The text that primes Whisper: the user's terms, then the earlier text.

    Terms are only included whole. With context they get at most 400 characters, so
    that they never crowd it out; the context loses its beginning, not its end.
    """
    context = context.strip()
    budget = min(limit, _VOCABULARY_SHARE) if context else limit
    terms = ""
    for term in vocabulary:
        longer = f"{terms}, {term}" if terms else term
        if len(longer) <= budget:
            terms = longer
    room = max(0, limit - (len(terms) + 2 if terms else 0))
    if len(context) > room:
        start = len(context) - room
        tail = context[start:]
        if start and not context[start - 1].isspace():  # do not start inside a word
            tail = tail.partition(" ")[2] or tail
        context = tail.strip()
    return ", ".join(filter(None, (terms, context)))


_EDGE_PUNCTUATION = " \t\n.,!?…:;\"'«»”“-–—"


@lru_cache(maxsize=1)
def _hallucination_patterns() -> tuple[re.Pattern[str], ...]:
    path = Path(__file__).resolve().parents[2] / "data" / "hallucinations.json"
    try:
        entries = json.loads(path.read_text(encoding="utf-8")).get("patterns", [])
    except (OSError, ValueError):
        return ()
    return tuple(re.compile(entry, re.IGNORECASE) for entry in entries)


def is_edge_hallucination(text: str) -> bool:
    """True if a whole segment is a known subtitle/outro line Whisper invents."""
    stripped = strip_non_speech(text).strip(_EDGE_PUNCTUATION)
    if not stripped:
        return False
    return any(pattern.fullmatch(stripped) for pattern in _hallucination_patterns())


def _is_blank(text: str) -> bool:
    return not strip_non_speech(text).strip(_EDGE_PUNCTUATION)


_SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+")


def strip_edge_sentences(text: str, *, leading: bool) -> str:
    """Drop a known subtitle line Whisper glued onto real text as its first/last sentence."""
    parts = _SENTENCE_BREAK.split(text.strip())
    if len(parts) < 2:
        return text
    index = 0 if leading else -1
    changed = False
    while len(parts) > 1 and is_edge_hallucination(parts[index]):
        parts.pop(index)
        changed = True
    return " ".join(parts) if changed else text


def _with_text(segment: Segment, text: str) -> Segment:
    """The segment with new text; word timings no longer match a changed text."""
    if text == segment.text:
        return segment
    return replace(segment, text=text, words=())


def drop_blank_edges(segments: list[Segment]) -> list[Segment]:
    """Remove blank edge segments such as ``<|nospeech|>``; no phrase is ever matched."""
    start, end = 0, len(segments)
    while start < end and _is_blank(segments[start].text):
        start += 1
    while end > start and _is_blank(segments[end - 1].text):
        end -= 1
    return segments if (start, end) == (0, len(segments)) else list(segments[start:end])


def drop_edge_hallucinations(
    segments: list[Segment], *, leading: bool = True, trailing: bool = True
) -> list[Segment]:
    """Remove known subtitle lines at the very start or end of a transcript.

    Whole edge segments go, and so does a first/last sentence glued onto real
    text ("… vi ses. Uppdrag granskning."). Blank edge segments such as
    ``<|nospeech|>`` are skipped so they cannot shield a line behind them.
    Phrases in the middle of real dictation are never touched. ``leading`` and
    ``trailing`` choose which edge is cleaned; the other edge is left as it is.
    """
    def junk(segment: Segment) -> bool:
        return _is_blank(segment.text) or is_edge_hallucination(segment.text)

    start, end = 0, len(segments)
    while leading and start < end and junk(segments[start]):
        start += 1
    while trailing and end > start and junk(segments[end - 1]):
        end -= 1
    kept = list(segments[start:end])
    if kept and leading:
        kept[0] = _with_text(kept[0], strip_edge_sentences(kept[0].text, leading=True))
    if kept and trailing:
        kept[-1] = _with_text(kept[-1], strip_edge_sentences(kept[-1].text, leading=False))
    if kept == segments:
        return segments
    return kept


@dataclass(frozen=True)
class Word:
    """One word with its time span (ms), for engines that report word timestamps."""

    text: str
    t0_ms: int
    t1_ms: int


@dataclass(frozen=True)
class Segment:
    text: str
    t0_ms: int
    t1_ms: int
    words: tuple[Word, ...] = ()  # empty when the engine has no word timestamps


@dataclass(frozen=True)
class TranscribeResult:
    segments: list[Segment] = field(default_factory=list)
    language: str | None = None
    # A finished text from a remote host: delivered as is, never cleaned like raw ASR text.
    final_text: str | None = None

    @property
    def text(self) -> str:
        if self.final_text is not None:
            return self.final_text
        return join_speech(s.text for s in self.segments)


class EngineUnavailable(RuntimeError):
    """The engine cannot run here; `hint` tells the user how to fix it."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.hint = hint


class EngineNotLoaded(RuntimeError):
    pass


SegmentCallback = Callable[[Segment], None]


class STTEngine(ABC):
    """Lifecycle: construct cheap → load() heavy → transcribe N times → unload()."""

    id: str = "base"
    name: str = "Base"

    @property
    @abstractmethod
    def is_loaded(self) -> bool: ...

    @abstractmethod
    def load(self) -> None:
        """Load model weights; raises EngineUnavailable with a fix hint."""

    @abstractmethod
    def unload(self) -> None:
        """Free model memory; safe to call when not loaded."""

    @abstractmethod
    def transcribe(
        self,
        audio: np.ndarray,
        language: str | None = None,
        on_segment: SegmentCallback | None = None,
    ) -> TranscribeResult:
        """Transcribe 16 kHz mono float32 audio.

        language None/"auto" lets the model detect; on_segment streams
        partial segments as they decode (engines that cannot stream call
        it once per final segment).
        """
