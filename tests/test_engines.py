"""S1-3: STT engines — text cleaning, lifecycle, whisper.cpp integration."""

import os
from pathlib import Path

import pytest

from viska.core.engines.base import (
    EngineNotLoaded,
    EngineUnavailable,
    Segment,
    TranscribeResult,
    recognizer_prompt,
    strip_non_speech,
)

TINY_MODEL = Path(os.environ.get("VISKA_TEST_MODEL", "/nonexistent/viska-test-model.bin"))


class TestStripNonSpeech:
    def test_brackets_and_parens(self) -> None:
        assert strip_non_speech("[MUSIC] Hej (applåder) världen") == "Hej världen"

    def test_whisper_control_tokens(self) -> None:
        assert strip_non_speech("<|sv|><|nospeech|> Hej [_BEG_]") == "Hej"

    def test_music_notes(self) -> None:
        assert strip_non_speech("♪♪ text ♫") == "text"

    def test_plain_text_untouched(self) -> None:
        assert strip_non_speech("Åsa äter en räksmörgås.") == "Åsa äter en räksmörgås."

    def test_whitespace_collapsed(self) -> None:
        assert strip_non_speech("  hej   du  ") == "hej du"

    @pytest.mark.parametrize("text", [
        "Anna (min syster) kommer på fredag",
        "Se bilaga [2] i avtalet.",
        "Kostnaden (cirka 500 kr) är betald.",
    ])
    def test_keeps_brackets_that_are_part_of_the_speech(self, text):
        assert strip_non_speech(text) == text
        result = TranscribeResult(segments=[Segment(text, 0, 1000)])
        assert result.text == text

    @pytest.mark.parametrize("text", [
        "(upbeat music)", "[dog barking].", " (Textning av någon) ", "[_TT_123]",
        "(Applause.)", "[ BLANK_AUDIO ]", "(speaking foreign language)", "(a) [b]",
    ])
    def test_drops_a_segment_that_is_only_an_annotation(self, text):
        assert strip_non_speech(text).strip(" .") == ""

    def test_drops_known_annotations_inside_speech(self):
        assert strip_non_speech("Ja [_BEG_] visst (Skrattar) då [Inaudible].") == "Ja visst då ."

    def test_an_annotation_segment_is_dropped_from_the_joined_text(self):
        result = TranscribeResult(segments=[
            Segment("(upbeat music)", 0, 1), Segment("Anna (min syster)", 1, 2),
            Segment("[door slams]", 2, 3), Segment("kommer.", 3, 4),
        ])
        assert result.text == "Anna (min syster) kommer."


class TestTranscribeResult:
    def test_text_joins_and_cleans(self) -> None:
        result = TranscribeResult(
            segments=[
                Segment("[BLANK_AUDIO] Hej", 0, 500),
                Segment("världen (skratt)", 500, 900),
            ]
        )
        assert result.text == "Hej världen"

    def test_empty(self) -> None:
        assert TranscribeResult().text == ""


class TestWhisperCppLifecycle:
    def test_missing_model_file_raises_with_hint(self, tmp_path) -> None:
        pytest.importorskip("numpy")
        from viska.core.engines.whispercpp import WhisperCppEngine

        engine = WhisperCppEngine(tmp_path / "nope.bin")
        with pytest.raises(EngineUnavailable) as excinfo:
            engine.load()
        assert excinfo.value.hint

    def test_transcribe_before_load_raises(self, tmp_path) -> None:
        np = pytest.importorskip("numpy")
        from viska.core.engines.whispercpp import WhisperCppEngine

        engine = WhisperCppEngine(tmp_path / "nope.bin")
        with pytest.raises(EngineNotLoaded):
            engine.transcribe(np.zeros(16000, dtype=np.float32))

    def test_unload_when_not_loaded_is_safe(self, tmp_path) -> None:
        pytest.importorskip("numpy")
        from viska.core.engines.whispercpp import WhisperCppEngine

        WhisperCppEngine(tmp_path / "nope.bin").unload()


@pytest.mark.skipif(not TINY_MODEL.is_file(), reason="set VISKA_TEST_MODEL for native integration")
class TestWhisperCppIntegration:
    def test_load_transcribe_silence_unload(self) -> None:
        np = pytest.importorskip("numpy")
        pytest.importorskip("pywhispercpp")
        from viska.core.engines.whispercpp import WhisperCppEngine

        engine = WhisperCppEngine(TINY_MODEL)
        engine.load()
        assert engine.is_loaded
        result = engine.transcribe(np.zeros(16000, dtype=np.float32), language="sv")
        assert isinstance(result, TranscribeResult)  # silence → usually no segments
        engine.unload()
        assert not engine.is_loaded


class TestEdgeHallucinations:
    def test_known_subtitle_lines_are_recognised(self) -> None:
        from viska.core.engines.base import is_edge_hallucination

        for text in (
            "Tack för att du tittade!",
            "Textning: Stina Hedin",
            "Svensktextning.nu",
            "Thanks for watching.",
            "Subtitles by the Amara.org community",
            "Uppdrag granskning.",
            "www.sdimedia.se",
            "<|nospeech|> Applåder",
        ):
            assert is_edge_hallucination(text), text
        for text in (
            "Tack för att du tittade på mitt förslag, jag återkommer.",
            "Jag gillar textning på film.",
            "Thanks.",
            "",
        ):
            assert not is_edge_hallucination(text), text

    def test_only_whole_edge_segments_are_dropped(self) -> None:
        from viska.core.engines.base import Segment, drop_edge_hallucinations

        segments = [
            Segment("Textning: Stina Hedin", 0, 800),
            Segment("Hej, vi ses i morgon.", 900, 2000),
            Segment("Tack för att du tittade.", 2100, 2600),
            Segment("Sedan fortsätter vi.", 2700, 3500),
            Segment("Tack för att ni tittade!", 3600, 4000),
        ]

        kept = drop_edge_hallucinations(segments)

        assert [s.text for s in kept] == [
            "Hej, vi ses i morgon.",
            "Tack för att du tittade.",
            "Sedan fortsätter vi.",
        ]

    def test_glued_edge_sentence_is_dropped(self) -> None:
        from viska.core.engines.base import Segment, drop_edge_hallucinations

        segments = [
            Segment("Svensktextning.nu Hej Anna.", 0, 900),
            Segment("Vi ses vid lunch. Uppdrag granskning.", 1000, 3000),
        ]

        kept = drop_edge_hallucinations(segments)

        assert [s.text for s in kept] == ["Svensktextning.nu Hej Anna.", "Vi ses vid lunch."]

    def test_blank_edge_segments_do_not_shield_a_line(self) -> None:
        from viska.core.engines.base import Segment, TranscribeResult, drop_edge_hallucinations

        segments = [
            Segment("<|nospeech|>", 0, 400),
            Segment("Kom ihåg mjölken.", 500, 2000),
            Segment("www.sdimedia.se", 2100, 2600),
            Segment("<|nospeech|>", 2700, 4000),
        ]

        kept = drop_edge_hallucinations(segments)

        assert TranscribeResult(segments=kept).text == "Kom ihåg mjölken."

    def test_real_sentences_are_kept(self) -> None:
        from viska.core.engines.base import Segment, drop_edge_hallucinations

        segments = [
            Segment("Jag såg Uppdrag granskning i går.", 0, 2000),
            Segment("Tack så mycket. Läs mer på svt.se om du vill.", 2100, 5000),
        ]

        assert drop_edge_hallucinations(segments) == segments

    def test_only_the_chosen_edge_is_cleaned(self) -> None:
        from viska.core.engines.base import Segment, drop_blank_edges, drop_edge_hallucinations

        segments = [
            Segment("<|nospeech|>", 0, 100),
            Segment("Textning: Stina Hedin", 100, 500),
            Segment("Hej alla.", 600, 1500),
            Segment("Tack för att ni tittade.", 1600, 2000),
        ]

        assert [s.text for s in drop_edge_hallucinations(segments, trailing=False)] == [
            "Hej alla.", "Tack för att ni tittade."]
        assert [s.text for s in drop_edge_hallucinations(segments, leading=False)] == [
            "<|nospeech|>", "Textning: Stina Hedin", "Hej alla."]
        assert drop_edge_hallucinations(segments, leading=False, trailing=False) == segments
        assert [s.text for s in drop_blank_edges(segments)] == [s.text for s in segments[1:]]

    def test_all_junk_yields_no_segments(self) -> None:
        from viska.core.engines.base import Segment, drop_edge_hallucinations

        assert drop_edge_hallucinations([Segment("Thanks for watching!", 0, 900)]) == []


class TestRecognizerPrompt:
    TERMS = [f"term{i:02d}-" + "x" * 33 for i in range(30)]  # 40 characters each

    def test_whole_terms_only_up_to_the_full_limit_without_context(self):
        prompt = recognizer_prompt(self.TERMS)
        assert len(prompt) <= 600
        assert prompt.split(", ") == self.TERMS[:14]

    def test_context_keeps_its_end_and_terms_stay_within_400(self):
        context = " ".join(f"word{i}" for i in range(200))
        prompt = recognizer_prompt(self.TERMS, context)
        terms = ", ".join(self.TERMS[:9])
        assert len(terms) <= 400 < len(terms) + 42
        assert prompt.startswith(terms + ", word")
        assert len(prompt) <= 600
        assert prompt.endswith("word198 word199")
        assert context.endswith(prompt[len(terms) + 2:])

    def test_short_parts_are_joined_unchanged(self):
        assert recognizer_prompt(["Viska", "KWin"], "Hej där.") == "Viska, KWin, Hej där."
        assert recognizer_prompt([], "Hej där.") == "Hej där."
        assert recognizer_prompt([], "") == ""

    def test_a_term_that_does_not_fit_is_skipped_not_cut(self):
        assert recognizer_prompt(["a" * 8, "b" * 20, "cc"], limit=16) == "aaaaaaaa, cc"
