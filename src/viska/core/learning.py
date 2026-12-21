"""Learn names and terms from a dictation the user has corrected.

The user fixes the latest dictation wherever it landed, selects it and asks Viska to learn.
Viska compares the selection with what it delivered and suggests what to remember: a name
for the word list, or a replacement that always applies. Nothing is saved until the user
accepts it, and the comparison only uses text that is already in memory.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from PySide6.QtCore import Property, QObject, Signal, Slot

from viska.core.selection import SelectionGrabber
from viska.core.settings import SettingsService

_WORD = re.compile(r"\w+(?:[-.:@'’&]\w+)*")
_MAX_WORDS = 3
_MAX_SUGGESTIONS = 12
# Less overlap than this and the selection is some other text.
_MIN_OVERLAP = 0.4


@dataclass(frozen=True)
class Suggestion:
    heard: str
    written: str
    is_name: bool  # looks like a name or a term rather than an ordinary word


@dataclass(frozen=True)
class _Token:
    text: str
    starts_sentence: bool


def _tokens(text: str) -> list[_Token]:
    found = []
    end = 0
    for match in _WORD.finditer(text):
        gap = text[end:match.start()]
        found.append(_Token(match.group(0), end == 0 or bool(re.search(r"[.!?\n]", gap))))
        end = match.end()
    return found


def _key(token: _Token) -> str:
    return token.text.casefold()


def _looks_like_name(tokens: list[_Token]) -> bool:
    for token in tokens:
        text = token.text
        if any(c.isupper() for c in text[1:]) or any(c.isdigit() for c in text) or "." in text:
            return True
        if text[0].isupper() and not token.starts_sentence:
            return True
    return False


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, re.sub(r"\W", "", a), re.sub(r"\W", "", b), autojunk=False).ratio()


def suggestions(delivered: str, corrected: str, original: str = "") -> list[Suggestion] | None:
    """What the correction teaches; None when ``corrected`` is not that dictation.

    ``original`` is the text before proofreading, when proofreading changed it: it holds
    what the recognizer really heard, which is what a replacement has to match.
    """
    old, new = _tokens(delivered), _tokens(corrected)
    if not old or not new:
        return None
    matcher = SequenceMatcher(None, [_key(t) for t in old], [_key(t) for t in new],
                              autojunk=False)
    shared = sum(size for _, _, size in matcher.get_matching_blocks())
    if shared < _MIN_OVERLAP * len(new):
        return None
    found: list[Suggestion] = []
    seen: set[tuple[str, str]] = set()

    def add(heard: str, tokens: list[_Token]) -> None:
        written = " ".join(token.text for token in tokens)
        if (heard.casefold(), written) in seen or heard == written:
            return
        seen.add((heard.casefold(), written))
        found.append(Suggestion(heard, written, _looks_like_name(tokens)))

    for op, i, j, k, m in matcher.get_opcodes():
        if op == "equal":
            # The same word in another case: "github" corrected to "GitHub".
            for before, after in zip(old[i:j], new[k:m], strict=True):
                if before.text != after.text and _looks_like_name([after]):
                    add(before.text, [after])
            continue
        if op != "replace" or j - i > _MAX_WORDS or m - k > _MAX_WORDS:
            continue
        heard = " ".join(token.text for token in old[i:j])
        written = " ".join(token.text for token in new[k:m])
        # A correction of a misheard word sounds like it; a change of mind does not.
        # Names are misheard further from their spelling than ordinary words.
        needed = 0.3 if _looks_like_name(new[k:m]) else 0.6
        if _similar(heard.casefold(), written.casefold()) < needed:
            continue
        add(_as_heard(heard, old, i, j, original), new[k:m])
    return found[:_MAX_SUGGESTIONS]


def _as_heard(heard: str, old: list[_Token], first: int, last: int, original: str) -> str:
    """The words in ``original`` that proofreading turned into ``old[first:last]``."""
    if not original:
        return heard
    source = _tokens(original)
    for op, i, j, k, m in SequenceMatcher(
        None, [_key(t) for t in source], [_key(t) for t in old], autojunk=False
    ).get_opcodes():
        if op == "replace" and k <= first and last <= m and j - i <= _MAX_WORDS:
            return " ".join(token.text for token in source[i:j])
    return heard


class LearningController(QObject):
    """The latest dictation, the user's correction of it, and what to remember."""

    rowsChanged = Signal()
    latestChanged = Signal()
    messageChanged = Signal()
    openRequested = Signal()

    def __init__(self, settings: SettingsService, parent: QObject | None = None,
                 grabber: SelectionGrabber | None = None) -> None:
        super().__init__(parent)
        self._settings = settings
        self._delivered = ""
        self._original = ""
        self._rows: list[dict[str, object]] = []
        self._message = ""
        self._request = 0
        self._grabber = grabber or SelectionGrabber(self)
        self._grabber.finished.connect(self._on_selection)

    def remember(self, delivered: str, original: str) -> None:
        """Keep the latest dictation in memory only; the next one replaces it."""
        if not delivered.strip():
            return
        self._delivered, self._original = delivered, original
        self.latestChanged.emit()

    @Slot()
    def learnFromSelection(self) -> None:
        """Compare the text selected in the active app with the latest dictation."""
        self._show([], "")
        if not self._delivered:
            self._show([], self.tr("Dictate something first, then correct it."))
            self.openRequested.emit()
            return
        self._request = self._grabber.request()

    def _on_selection(self, request: int, text: str, error: str) -> None:
        if request != self._request:
            return
        self._request = 0
        if text and not error:
            self.compare(text)
        # Without a usable selection the window lets the user correct the text there.
        self.openRequested.emit()

    @Slot(str)
    def compare(self, corrected: str) -> None:
        found = suggestions(self._delivered, corrected, self._original)
        if found is None:
            self._show([], self.tr("That is not the latest dictation. Correct the text below."))
            return
        known = {term.casefold() for term in self._settings.vocabulary_value()}
        rows: list[dict[str, object]] = [
            {
                "heard": item.heard,
                "written": item.written,
                "term": item.is_name and item.written.casefold() not in known,
                "known": item.written.casefold() in known,
                # In the list and still misheard: only a replacement helps.
                "replace": item.written.casefold() in known,
            }
            for item in found
        ]
        self._show(rows, "" if rows else self.tr("Nothing to learn: no word was corrected."))

    @Slot(int, bool, bool, result=bool)
    def accept(self, index: int, term: bool, replacement: bool) -> bool:
        """Save one suggestion as a term, a replacement, or both, and drop the row."""
        if not 0 <= index < len(self._rows):
            return False
        row = self._rows[index]
        heard, written = str(row["heard"]), str(row["written"])
        if term:
            self._settings.add_vocabulary_term(written)
        if replacement:
            self._settings.add_replacement(heard, written)
        self._drop(index)
        return term or replacement

    @Slot(int)
    def dismiss(self, index: int) -> None:
        if 0 <= index < len(self._rows):
            self._drop(index)

    @Slot()
    def reset(self) -> None:
        self._show([], "")

    def _drop(self, index: int) -> None:
        self._rows = self._rows[:index] + self._rows[index + 1:]
        self.rowsChanged.emit()

    def _show(self, rows: list[dict[str, object]], message: str) -> None:
        self._rows = rows
        self.rowsChanged.emit()
        if message != self._message:
            self._message = message
            self.messageChanged.emit()

    def _get_rows(self) -> list[dict[str, object]]:
        return self._rows

    def _get_latest(self) -> str:
        return self._delivered

    def _get_message(self) -> str:
        return self._message

    rows = Property("QVariantList", _get_rows, notify=rowsChanged)  # type: ignore[arg-type]
    latestText = Property(str, _get_latest, notify=latestChanged)
    message = Property(str, _get_message, notify=messageChanged)
