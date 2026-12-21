"""Meaning guard for Intuitive proofreading.

A language model asked to tidy dictation now and then changes what was said, and the
reader cannot see it. This module compares the recognizer's text with the proofread text,
without AI, and looks for three marks such a change leaves behind:

* ``added``: a word the speaker never said, and that does not sound like one they did;
* ``question``: a condition followed by a request ("if you find more ... then fix it")
  that came back as a question;
* ``joined``: an abandoned clause glued to the next one ("Order... there's a plumber
  coming" as "Order a plumber").

Only the sentences that carry a mark are redone, from the speaker's own words: accepted
spelling fixes and removed filler are kept, and the model may only set punctuation and
capitals, which is verified word by word. Everything else in the answer is left alone.

Standard library only: Viska Server ships a verbatim copy.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher

_WORD = re.compile(r"\w+(?:[-.:@'’]\w+)*")
# A sentence; a period inside a word ("aeon.se", "0.9") does not end it.
_SENTENCE = re.compile(r"[^.!?\n]+(?:\.(?=\w)[^.!?\n]+)*[.!?]*[\"”’»]?")

_SMALL_SV = frozenset({
    "att", "en", "ett", "är", "och", "det", "den", "de", "dem", "som", "i", "på", "av", "till",
    "så", "har", "kan", "ha", "vi", "jag", "du", "ni", "man", "om", "för", "med", "då", "men",
    "ska", "sig", "sin", "var", "när", "där", "här", "vad", "hur", "eller", "blir", "går",
    "finns", "från", "inte", "in", "upp", "ut", "också", "hade", "vara", "varit", "bli", "blev",
    "får", "få", "vill", "skulle", "sitt", "sina", "min", "mitt", "din", "ditt",
})
_SMALL_EN = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "and", "in", "on",
    "for", "it", "that", "this", "these", "those", "there", "i", "you", "we", "he", "she",
    "they", "them", "his", "her", "my", "your", "our", "their", "or", "but", "if", "so", "with",
    "at", "from", "by", "as", "do", "does", "did", "have", "has", "had", "will", "would", "can",
    "could", "should", "not", "up", "out", "also", "then", "than",
})
# Written forms of spoken amounts; the words differ but the meaning does not.
_UNITS = frozenset({
    "kr", "kronor", "kronors", "%", "procent", "percent", "usd", "eur", "sek", "dollar",
    "dollars",
})
_FILLER = frozenset({
    "eh", "öh", "hm", "ju", "typ", "liksom", "alltså", "sådär", "aja", "um", "uh", "like",
    "basically", "actually", "well", "you", "know",
})
_SUBJECTS = frozenset({
    "det", "vi", "jag", "du", "man", "han", "hon", "den", "de", "ni", "there", "we", "i", "you",
    "it", "they", "he", "she",
})
_CONDITION = ("om", "ifall", "if")
_THEN = ("så", "so", "then")
_ASKING = re.compile(
    r"\W*(vad|vem|vilk\w+|hur|när|var|varför|what|which|how|when|why|who|where)\b", re.IGNORECASE
)
# A repair longer than this many words is no longer a local touch-up.
_MAX_SPAN_WORDS = 120

PUNCTUATE = {
    "sv": (
        "Sätt skiljetecken och stor bokstav i texten. Ändra, lägg till och ta bort inga ord och"
        " byt inte ordning på dem. Dela i flera meningar där en ny tanke börjar. En sats som"
        " aldrig avslutades får punkt och står för sig själv. Sätt frågetecken bara vid en"
        " verklig fråga; ”om … så gör det” är en uppmaning. Svara bara med texten."
    ),
    "en": (
        "Set punctuation and capital letters in the text. Do not change, add or remove any words,"
        " and keep their order. Split it into sentences where a new thought begins. A clause that"
        " was never finished gets a period and stands alone. Use a question mark only for a real"
        " question; “if … then do it” is a request. Reply with the text only."
    ),
}


@dataclass(frozen=True)
class Mark:
    """One suspicious change; ``start`` is its position in the proofread text."""

    kind: str  # "added" | "question" | "joined"
    start: int


@dataclass(frozen=True)
class _Token:
    word: str
    start: int
    end: int


def _tokens(text: str) -> list[_Token]:
    return [_Token(m.group(0).casefold(), m.start(), m.end()) for m in _WORD.finditer(text)]


def _words(text: str) -> list[str]:
    return [token.word for token in _tokens(text)]


def _distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def _sounds_like(new: str, old: list[str]) -> bool:
    """True when ``new`` could be a spelling fix of the words it replaced."""
    plain = re.sub(r"\W", "", new)
    candidates = [*old, "".join(old), *(a + b for a, b in zip(old, old[1:], strict=False))]
    for candidate in candidates:
        other = re.sub(r"\W", "", candidate)
        if SequenceMatcher(None, plain, other, autojunk=False).ratio() >= 0.6:
            return True
        long_enough = min(len(plain), len(other)) >= 4
        if long_enough and plain[0] == other[0] and _distance(plain, other) <= 2:
            return True
    return False


def _small_words(raw: list[str]) -> frozenset[str] | None:
    """Function words of the dictation's language; None when it is not Swedish or English.

    Grammar may need a small word the speaker swallowed. For other languages there is no
    such list, so an added word cannot be judged.
    """
    scores = {
        small: sum(word in small for word in raw) / max(1, len(raw))
        for small in (_SMALL_SV, _SMALL_EN)
    }
    best = max(scores, key=lambda small: scores[small])
    return best if scores[best] >= 0.2 else None


def find_marks(raw: str, text: str, terms: Iterable[str] = ()) -> list[Mark]:
    """Places in ``text`` where the meaning of ``raw`` may have changed."""
    a, b = _tokens(raw), _tokens(text)
    if not a or not b:
        return []
    raw_words = [token.word for token in a]
    said = set(raw_words)
    known = {word for term in terms for word in _words(term)}
    small = _small_words(raw_words)
    marks: list[Mark] = []
    for op, i, j, k, m in SequenceMatcher(
        None, raw_words, [token.word for token in b], autojunk=False
    ).get_opcodes():
        if op in ("insert", "replace") and small is not None:
            old = raw_words[i:j]
            for token in b[k:m]:
                word = token.word
                if (word not in said and word not in small and word not in known
                        and word not in _UNITS and not any(c.isdigit() for c in word)
                        and not _sounds_like(word, old)):
                    marks.append(Mark("added", token.start))
        if op == "delete" and i > 0 and j < len(a) and 0 < k < len(b) and j - i >= 2:
            # Subject and verb after a break in the raw text are gone, and the words
            # around them now stand side by side as if they were one clause.
            boundary = raw[a[i - 1].end:a[i].start]
            now = text[b[k - 1].end:b[k].start]
            opening = " ".join(raw_words[i:i + 2])
            repeated = opening in " ".join(raw_words[max(0, i - 14):i])
            if (re.search(r"[.…?!]", boundary) and not re.search(r"[.,;:?!\n]", now)
                    and raw_words[i] in _SUBJECTS and len(set(raw_words[i:j])) > 1
                    and not repeated):
                marks.append(Mark("joined", b[k - 1].start))
    marks += _inverted(raw, text)
    marks += _false_questions(raw, raw_words, text)
    return sorted(marks, key=lambda mark: mark.start)


def _inverted(raw: str, text: str) -> list[Mark]:
    """", We will" that became "will we": the clause before it was made its opening."""
    found = []
    for match in re.finditer(r"(?:[.,;:?!…]\s+|\n)(\w+)\s+(\w+)", raw):
        subject, verb = match.group(1), match.group(2)
        if not subject[0].isupper() or subject.casefold() not in _SUBJECTS:
            continue
        turned = re.compile(rf"\b{re.escape(verb)}\s+{re.escape(subject)}\b", re.IGNORECASE)
        straight = re.compile(rf"\b{re.escape(subject)}\s+{re.escape(verb)}\b", re.IGNORECASE)
        after = list(turned.finditer(text))
        if (len(after) > len(turned.findall(raw))
                and len(straight.findall(text)) < len(straight.findall(raw))):
            before = len(turned.findall(raw))
            # Which of several occurrences is new cannot be told; only act when it is clear.
            if before == 0 and len(after) == 1:
                found.append(Mark("joined", after[0].start()))
    return found


def _false_questions(raw: str, raw_words: list[str], text: str) -> list[Mark]:
    found = []
    for match in _SENTENCE.finditer(text):
        sentence = match.group(0).strip()
        words = _words(sentence)
        if not sentence.rstrip("\"”’»").endswith("?") or len(words) < 3 or sentence in raw:
            continue
        if _ASKING.match(sentence) or words[-1] in ("eller", "right"):
            continue
        tail = words[-3:]
        at = next(
            (n for n in range(len(raw_words) - 3) if raw_words[n:n + 3] == tail), None
        )
        # The speaker went on "... then <do it>": a condition, not a question.
        continues = at is not None and raw_words[at + 3] in _THEN
        asked = at is not None and _asked_in(raw, at + 2)
        if not asked and (continues or (words[0] in _CONDITION and at is not None)):
            found.append(Mark("question", match.start()))
    return found


def _asked_in(raw: str, index: int) -> bool:
    token = _tokens(raw)[index]
    return raw[token.end:].lstrip("\"”’»").startswith("?")


def _capitalized(text: str) -> str:
    text = text.strip().rstrip(",;:")
    if not text:
        return text
    # Hesitation dots end the broken-off clause; the next one starts a sentence.
    text = re.sub(
        r"\s*(?:\.{3,}|…)(\s*)(\w?)", lambda m: "." + m.group(1) + m.group(2).upper(), text
    )
    text = text[0].upper() + text[1:]
    return text if text[-1] in ".!?" else text + "."


def _own_words(raw: str, text: str, first: int, last: int, marks: list[Mark]) -> str:
    """The raw words ``first..last``, with the harmless edits of ``text`` carried over."""
    a, b = _tokens(raw), _tokens(text)
    bad = {mark.start for mark in marks}
    edits: list[tuple[int, int, str]] = []
    for op, i, j, k, m in SequenceMatcher(
        None, [t.word for t in a], [t.word for t in b], autojunk=False
    ).get_opcodes():
        if i < first or j > last + 1 or i == j:
            continue
        if op == "replace" and not any(token.start in bad for token in b[k:m]):
            new = text[b[k].start:b[m - 1].end]
            if _sounds_like("".join(_words(new)), [t.word for t in a[i:j]]):
                edits.append((a[i].start, a[j - 1].end, new))
        elif op == "delete":
            for n in range(i, j):
                if a[n].word in _FILLER:
                    edits.append((a[n].start, a[n + 1].start if n + 1 < len(a) else a[n].end, ""))
    base = a[first].start
    span = raw[base:a[last].end]
    for start, end, new in reversed(edits):
        span = span[:max(0, start - base)] + new + span[end - base:]
    return span.strip()


def repair(
    raw: str,
    text: str,
    punctuate: Callable[[str, str], str] | None = None,
    language: str = "en",
    terms: Iterable[str] = (),
) -> str:
    """``text`` with every marked sentence redone from the speaker's own words.

    ``punctuate(system, span)`` asks the model for punctuation only; whatever it returns is
    used only when the words are unchanged. Without it, or when it fails, the raw words are
    kept as they were heard. Never raises because of the model.
    """
    terms = tuple(terms)
    marks = find_marks(raw, text, terms)
    if not marks:
        return text
    a, b = _tokens(raw), _tokens(text)
    places: dict[int, int] = {}
    for i, k, size in SequenceMatcher(
        None, [t.word for t in a], [t.word for t in b], autojunk=False
    ).get_matching_blocks():
        places.update({k + n: i + n for n in range(size)})
    sentences = [m.span() for m in _SENTENCE.finditer(text) if _words(m.group(0))]
    ranges: list[tuple[int, int]] = []
    for index, (start, end) in enumerate(sentences):
        kinds = {mark.kind for mark in marks if start <= mark.start < end}
        if not kinds:
            continue
        if "question" in kinds and index + 1 < len(sentences):
            end = sentences[index + 1][1]  # the request the condition belongs to
        if ranges and start < ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(end, ranges[-1][1]))
        else:
            ranges.append((start, end))
    for start, end in reversed(ranges):
        inside = [places[n] for n, t in enumerate(b)
                  if t.start >= start and t.end <= end and n in places]
        if not inside:
            continue
        first, last = min(inside), max(inside)
        following = [places[n] for n, t in enumerate(b) if t.start >= end and n in places]
        if following and min(following) > last:
            last = min(following) - 1  # nothing said in between may fall away
        elif not following:
            last = len(a) - 1
        if last - first >= _MAX_SPAN_WORDS:
            continue
        span = _own_words(raw, text, first, last, marks)
        if not span:
            continue
        lead = text[start:end][: len(text[start:end]) - len(text[start:end].lstrip())]
        text = text[:start] + lead + _punctuated(span, punctuate, language) + text[end:]
    return text


def _punctuated(
    span: str, punctuate: Callable[[str, str], str] | None, language: str
) -> str:
    if punctuate is not None:
        try:
            answer = punctuate(PUNCTUATE.get(language, PUNCTUATE["en"]), span).strip()
        except Exception:
            answer = ""
        if "?" not in span:
            answer = re.sub(
                r"\?(\s+)(så|so|then)\b", lambda m: ", " + m.group(2).lower(), answer,
                flags=re.IGNORECASE,
            )
        if answer and _words(answer) == _words(span):
            return answer
    return _capitalized(span)
