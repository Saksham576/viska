"""The meaning guard: what it flags, what it leaves alone, and how it repairs."""

from __future__ import annotations

import pytest

from viska.core.proofread.base import ProofreadProvider, ProofreadResult, load_prompt
from viska.core.proofread.fidelity import PUNCTUATE, find_marks, repair


def kinds(raw: str, text: str, terms: tuple[str, ...] = ()) -> list[str]:
    return [mark.kind for mark in find_marks(raw, text, terms)]


@pytest.mark.parametrize(("raw", "text", "expected"), [
    # A stub glued to the next thought.
    ("Boka ... det kommer en hantverkare på tisdag och han behöver komma in",
     "Boka en hantverkare på tisdag och han behöver komma in.", ["joined"]),
    ("Order ... there is a plumber coming on Tuesday and he needs the key",
     "Order a plumber coming on Tuesday and he needs the key.", ["joined"]),
    # "to get the sofa in" belonged to the sentence before it.
    ("Ring Ida om nycklarna, och för att få in soffan, Vi ska inte hyra släp i år",
     "Ring Ida om nycklarna. För att få in soffan ska vi inte hyra släp i år.", ["joined"]),
    # A condition and a request that came back as a question.
    ("Om det finns fler trasiga lampor, byter du någon i dag eller på fredag så gör det direkt",
     "Om det finns fler trasiga lampor, byter du någon i dag eller på fredag? Gör det direkt.",
     ["question"]),
    # A guess that replaced something that could not be understood.
    ("Det var säger att taket läcker men jag har inte sett det",
     "Grannen påstår att taket läcker, men jag har inte sett det.", ["added", "added"]),
])
def test_changed_meaning_is_marked(raw: str, text: str, expected: list[str]) -> None:
    assert kinds(raw, text) == expected


@pytest.mark.parametrize(("raw", "text"), [
    ("eh jag tänkte att vi ses på tisdag nej förresten onsdag", "Jag tänkte att vi ses på onsdag."),
    ("jag köpte en kaffe kopp och ett fönster bräde",
     "Jag köpte en kaffekopp och ett fönsterbräde."),
    ("det kostar trehundra kronor och rabatten är tio procent",
     "Det kostar 300 kr och rabatten är 10 %."),
    ("Kan du ringa dem i dag", "Kan du ringa dem i dag?"),
    ("Tror du att det är farligt jag tycker nog inte det",
     "Tror du att det är farligt? Jag tycker nog inte det."),
    ("Om vi hinner, ska vi ta bilen eller tåget? Så länge det går bra är jag nöjd",
     "Om vi hinner, ska vi ta bilen eller tåget? Så länge det går bra är jag nöjd."),
    ("I'd like to... what I mean is could you call the dentist", "Could you call the dentist?"),
    ("the car it's ready so you can pick it up at the work shop",
     "The car is ready, so you can pick it up at the workshop."),
    ("", "Hej."),
])
def test_ordinary_cleanup_is_left_alone(raw: str, text: str) -> None:
    assert kinds(raw, text) == []
    assert repair(raw, text) == text


def test_names_from_the_word_list_may_be_written_in() -> None:
    raw = "vi har klådan kvar och det räcker till på måndag"
    text = "Vi har Orvex kvar och det räcker till på måndag."
    assert kinds(raw, text) == ["added"]
    assert kinds(raw, text, ("Orvex",)) == []


def test_added_words_are_not_judged_in_other_languages() -> None:
    raw = "ich habe gestern Auto gekauft und fahre morgen damit nach Hause"
    text = "Ich habe gestern einen Wagen gekauft und fahre morgen damit nach Hause."
    assert kinds(raw, text) == []


def test_repair_touches_only_the_marked_sentence() -> None:
    raw = ("Hej Eva. Boka ... det kommer en hantverkare på tisdag och han behöver nyckeln."
           " Sen ska vi måla staketet i helgen")
    text = ("Hej Eva,\n\nBoka en hantverkare på tisdag och han behöver nyckeln.\n\n"
            "Sen ska vi måla staketet i helgen.")
    assert repair(raw, text) == (
        "Hej Eva,\n\nBoka. Det kommer en hantverkare på tisdag och han behöver nyckeln.\n\n"
        "Sen ska vi måla staketet i helgen."
    )


def test_repair_keeps_accepted_spelling_and_dropped_filler() -> None:
    raw = "Beställ ... vi har liksom en ny kaffe maskin i köket på jobbet"
    text = "Beställ en ny kaffemaskin i köket på jobbet."
    assert kinds(raw, text) == ["joined"]
    assert repair(raw, text) == "Beställ. Vi har en ny kaffemaskin i köket på jobbet."


def test_a_false_question_is_joined_with_the_request_that_follows() -> None:
    raw = "Om det finns fler trasiga lampor, byter du någon i dag eller på fredag så gör det direkt"
    text = "Om det finns fler trasiga lampor, byter du någon i dag eller på fredag? Gör det direkt."

    def model(_system: str, _span: str) -> str:  # repeats the same mistake
        return ("Om det finns fler trasiga lampor, byter du någon i dag eller på fredag?"
                " Så gör det direkt.")

    expected = ("Om det finns fler trasiga lampor, byter du någon i dag eller på fredag,"
                " så gör det direkt.")
    assert repair(raw, text, model, "sv") == expected


def test_the_model_may_only_set_punctuation() -> None:
    raw = "Boka ... det kommer en hantverkare på tisdag och han behöver komma in"
    text = "Boka en hantverkare på tisdag och han behöver komma in."
    plain = "Boka. Det kommer en hantverkare på tisdag och han behöver komma in."

    def rewrites(_system: str, _span: str) -> str:
        return "Boka hantverkaren."

    def fails(_system: str, _span: str) -> str:
        raise RuntimeError("offline")

    def punctuates(system: str, _span: str) -> str:
        assert system == PUNCTUATE["sv"]
        return "Boka. Det kommer en hantverkare på tisdag, och han behöver komma in."

    assert repair(raw, text, rewrites, "sv") == plain
    assert repair(raw, text, fails, "sv") == plain
    assert repair(raw, text, punctuates, "sv") == (
        "Boka. Det kommer en hantverkare på tisdag, och han behöver komma in."
    )


class _Fake(ProofreadProvider):
    id = "fake"
    name = "Fake"

    def __init__(self, *answers: str) -> None:
        super().__init__()
        self.answers = list(answers)
        self.systems: list[str] = []

    def _request(self, system, text, on_chunk):  # type: ignore[no-untyped-def]
        self.systems.append(system)
        return ProofreadResult(self.answers.pop(0), tokens_in=10, tokens_out=5, cost_uusd=2)


RAW = "Boka ... det kommer en hantverkare på tisdag och han behöver komma in"
GLUED = "Boka en hantverkare på tisdag och han behöver komma in."


def test_intuitive_with_the_bundled_prompt_is_guarded_and_usage_is_added_up() -> None:
    fixed = "Boka. Det kommer en hantverkare på tisdag, och han behöver komma in."
    provider = _Fake(GLUED, fixed)
    result = provider.proofread(RAW, "intuitive", "sv")
    assert result == ProofreadResult(fixed, tokens_in=20, tokens_out=10, cost_uusd=4)
    assert provider.systems[0].startswith(load_prompt("intuitive", "sv"))
    assert provider.systems[1].startswith(PUNCTUATE["sv"])


def test_a_custom_prompt_and_grammar_are_never_guarded() -> None:
    for level, override in (("intuitive", "Summarize the text."), ("grammar", "")):
        provider = _Fake(GLUED)
        assert provider.proofread(RAW, level, "sv", system_override=override).text == GLUED
        assert len(provider.systems) == 1
