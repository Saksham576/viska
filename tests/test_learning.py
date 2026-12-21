"""Learning names and replacements from a corrected dictation."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from viska.core.learning import LearningController, Suggestion, suggestions
from viska.core.settings import SettingsService

DELIVERED = "Vi testar Orveks i dag och pratar med github om nya kortet på fredag."
CORRECTED = "Vi testar Orvex i dag och pratar med GitHub om nya kortet på fredag."


def test_misheard_and_miscased_names_are_suggested() -> None:
    assert suggestions(DELIVERED, CORRECTED) == [
        Suggestion("Orveks", "Orvex", True), Suggestion("github", "GitHub", True),
    ]


def test_a_part_of_the_dictation_is_enough() -> None:
    assert suggestions(DELIVERED, "Vi testar Orvex i dag") == [Suggestion("Orveks", "Orvex", True)]


def test_a_replacement_uses_what_the_recognizer_heard() -> None:
    found = suggestions("Vi testar Orveks i dag.", "Vi testar Orvex i dag.",
                        "eh vi testar å veks i dag")
    assert found == [Suggestion("å veks", "Orvex", True)]


def test_names_may_be_spelled_far_from_how_they_were_heard() -> None:
    assert suggestions("Vi har klåd kvar till i kväll.", "Vi har Claude kvar till i kväll.") == [
        Suggestion("klåd", "Claude", True),
    ]


def test_ordinary_words_are_not_called_names() -> None:
    assert suggestions("Vi ses vid kagen klockan tre.", "Vi ses vid kajen klockan tre.") == [
        Suggestion("kagen", "kajen", False),
    ]


def test_rewording_and_punctuation_teach_nothing() -> None:
    assert suggestions("Vi ses på fredag, tror jag.", "Vi ses på måndag. Tror jag!") == []
    assert suggestions("Vi ses på fredag.", "Vi ses på fredag.") == []


def test_other_text_is_not_a_correction() -> None:
    assert suggestions(DELIVERED, "Hello, this is a completely different message.") is None
    assert suggestions("", "Hej") is None


class _Grabber(QObject):
    finished = Signal(int, str, str)

    def request(self) -> int:
        return 7


def _controller(tmp_path):  # type: ignore[no-untyped-def]
    settings = SettingsService(path=tmp_path / "config.json")
    grabber = _Grabber()
    controller = LearningController(settings, grabber=grabber)  # type: ignore[arg-type]
    return settings, grabber, controller


def test_selection_is_compared_and_saved_only_when_accepted(qapp, tmp_path) -> None:  # type: ignore[no-untyped-def]
    settings, grabber, controller = _controller(tmp_path)
    opened: list[bool] = []
    controller.openRequested.connect(lambda: opened.append(True))
    controller.remember(DELIVERED, "")
    controller.learnFromSelection()
    assert opened == []
    grabber.finished.emit(6, "an old answer", "")
    assert opened == []
    grabber.finished.emit(7, CORRECTED, "")
    assert opened == [True]
    assert [row["written"] for row in controller.rows] == ["Orvex", "GitHub"]
    assert settings.vocabulary_value() == [] and settings.replacements_value() == []

    assert controller.accept(0, True, True)
    controller.dismiss(0)
    assert controller.rows == []
    assert settings.vocabulary_value() == ["Orvex"]
    assert settings.replacements_value() == [{"from": "Orveks", "to": "Orvex"}]


def test_without_a_selection_the_window_opens_for_editing(qapp, tmp_path) -> None:  # type: ignore[no-untyped-def]
    _settings, grabber, controller = _controller(tmp_path)
    opened: list[bool] = []
    controller.openRequested.connect(lambda: opened.append(True))
    controller.learnFromSelection()
    assert opened == [True] and controller.message
    controller.remember(DELIVERED, "")
    controller.learnFromSelection()
    grabber.finished.emit(7, "", "empty")
    assert opened == [True, True]
    assert controller.latestText == DELIVERED and controller.message == ""
    controller.compare("Something else entirely, not dictated at all")
    assert controller.rows == [] and controller.message


def test_terms_and_replacements_are_not_duplicated(qapp, tmp_path) -> None:  # type: ignore[no-untyped-def]
    settings, _grabber, _controller_ = _controller(tmp_path)
    assert settings.add_vocabulary_term("Orvex")
    assert settings.add_vocabulary_term("Norrlid")
    assert not settings.add_vocabulary_term("orvex")
    assert not settings.add_vocabulary_term("  ")
    assert settings.vocabulary_value() == ["Norrlid", "Orvex"]
    assert settings.add_replacement("å veks", "Orveks")
    assert settings.add_replacement("Å veks", "Orvex")
    assert settings.replacements_value() == [{"from": "Å veks", "to": "Orvex"}]
