"""Affichage de l'app : fonctions pures, testées sans Gradio ni modèle."""
from __future__ import annotations

import sys
from pathlib import Path

# app.py est à la racine du dépôt, hors de src/ : on ajoute la racine au chemin.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from app import (  # noqa: E402
    EXAMPLES,
    LiveRecording,
    answer_events,
    header_html,
    live_step,
    load_questions,
    logo_html,
    render_latencies,
    render_live,
    render_match,
    render_transcript,
    stage_html,
    warm_up,
)
from faq_assistant.types import AssistantReply, Match, StageTimings, Transcript  # noqa: E402

QUESTIONS = {"Q05": "Comment connaître le crédit ?", "Q06": "Comment lire la consommation ?"}


def reply(status="ok", score=0.91, alternatives=(("Q06", 0.70),), text="sama crédit"):
    match = Match("Q05", QUESTIONS["Q05"], "Tapez 801.", score, list(alternatives))
    return AssistantReply(Transcript(text=text), match, "Tapez 801.", status,
                          StageTimings(asr_ms=420, retrieval_ms=12.4, total_ms=900))


def test_load_questions_covers_the_faq():
    assert len(load_questions()) == 30


def test_transcript():
    assert "« sama crédit »" in render_transcript(reply())
    assert "rien entendu" in render_transcript(reply(text="  "))


def test_match_shows_id_score_and_alternatives():
    md = render_match(reply(), QUESTIONS)
    assert "Q05" in md and "0.91" in md and "Q06 (0.70)" in md
    assert "Vouliez-vous" not in md


def test_close_alternative_is_offered():
    md = render_match(reply(score=0.91, alternatives=[("Q06", 0.90)]), QUESTIONS)
    assert "Vouliez-vous plutôt dire : **Comment lire la consommation ?**" in md


def test_unknown_shows_candidate_under_threshold():
    assert "sous le seuil" in render_match(reply(status="unknown", score=0.40), QUESTIONS)


def test_urgent_without_match():
    r = AssistantReply(Transcript(text="fil tombé"), None, "…", "urgent", StageTimings())
    assert "Urgence" in render_match(r, QUESTIONS)


def test_latency_table():
    md = render_latencies(reply())
    assert "| ASR | 420 ms |" in md and "| Recherche | 12 ms |" in md
    assert "| LLM | — |" in md  # étape non exécutée


def test_answer_events_turns_each_chunk_into_screen_updates():
    r = reply()
    events = list(answer_events([("p1.mp3", r), (None, r)], QUESTIONS))
    assert [e[0] for e in events] == ["p1.mp3", None]
    audio, heard, match, answer, latencies = events[-1]
    assert "sama crédit" in heard and "Q05" in match
    assert answer == "Tapez 801." and "| Étape |" in latencies


class _BrokenASR:
    def transcribe(self, audio_path):
        raise NotImplementedError("ASR pas encore mergé")


class _FakeTTS:
    def synthesize_stream(self, text):
        yield "p1.mp3"


class _FakeRetriever:
    def search(self, query, k=3):
        return Match("Q05", QUESTIONS["Q05"], "Tapez 801.", 0.95)


def test_warm_up_never_blocks_startup():
    from faq_assistant.pipeline import Pipeline

    p = Pipeline(_BrokenASR(), _FakeRetriever(), _FakeTTS())
    report = warm_up({False: p, True: p}, llm_ok=False, question=QUESTIONS["Q05"])
    assert report["texte (recherche, LLM, TTS)"].startswith("ok")
    assert report["audio (ASR)"].startswith("error")  # signalé, sans plantage


# ---- habillage ---------------------------------------------------------------------
def test_ai_voice_notice_is_always_visible():
    assert "Voix de synthèse générée par IA" in header_html()


def test_stage_contains_every_animated_part():
    html = stage_html()
    parts = ("fatou-head", "fatou-ear-glow", "fatou-hand", "fatou-fingers", "fatou-mouth-shape",
             "fatou-think", "fatou-caption")
    for part in parts:
        assert f'id="{part}"' in html
    assert 'data-state="idle"' in html


def test_neutral_wordmark_without_official_logo(tmp_path):
    assert "wf-wordmark" in logo_html(tmp_path)


def test_official_logo_is_embedded_when_present(tmp_path):
    (tmp_path / "logo-senelec-woyofal.png").write_bytes(b"PNG fake")
    assert 'src="data:image/png;base64,' in logo_html(tmp_path)


def test_examples_are_faq_questions():
    questions = set(load_questions().values())
    assert EXAMPLES[0] in questions and EXAMPLES[2] in questions


# ---- enregistrement en direct avec pause ------------------------------------------------
def test_live_placeholder():
    assert "écoute" in render_live("")
    assert "pause" in render_live("", paused=True)
    assert render_live("sama compteur") == "« sama compteur » …"


class _CountingASR:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio_path):
        import wave
        with wave.open(audio_path) as w:
            self.calls.append(w.getnframes() / w.getframerate())
        return Transcript(text=f"{len(self.calls)} morceaux")


def test_pause_ignores_audio_and_resume_continues_the_same_question():
    np = pytest.importorskip("numpy")
    second = np.full(16000, 1000, dtype=np.int16)
    asr = _CountingASR()

    rec, partial = live_step(None, (16000, second), asr)
    assert partial == "« 1 morceaux » …" and asr.calls == [1.0]

    rec.paused = True
    rec, partial = live_step(rec, (16000, second), asr)
    assert partial is None and rec.duration_s == 1.0  # pendant la pause : rien d'ajouté

    rec.paused = False
    rec, partial = live_step(rec, (16000, second), asr)
    assert asr.calls == [1.0, 2.0]  # la transcription repart de tout l'audio, pause exclue
    assert partial == "« 2 morceaux » …"


def test_live_transcription_waits_for_one_new_second():
    np = pytest.importorskip("numpy")
    asr = _CountingASR()
    rec, partial = live_step(None, (16000, np.zeros(8000, dtype=np.int16)), asr)
    assert partial is None and asr.calls == []


def test_stereo_float_chunks_become_mono_int16():
    np = pytest.importorskip("numpy")
    rec = LiveRecording()
    assert rec.add(48000, np.full((4800, 2), 0.5, dtype=np.float32))
    assert rec.chunks[0].dtype == np.int16 and rec.chunks[0].ndim == 1
    assert rec.duration_s == pytest.approx(0.1)


def test_recording_stops_growing_at_max_duration(monkeypatch):
    np = pytest.importorskip("numpy")
    from dataclasses import replace

    from faq_assistant.config import SETTINGS
    monkeypatch.setattr("app.SETTINGS", replace(SETTINGS, max_audio_s=1.0))
    rec = LiveRecording()
    assert rec.add(16000, np.zeros(16000, dtype=np.int16))
    assert not rec.add(16000, np.zeros(16000, dtype=np.int16))


def test_live_asr_failure_never_stops_recording():
    np = pytest.importorskip("numpy")
    rec, partial = live_step(None, (16000, np.zeros(16000, dtype=np.int16)), _BrokenASR())
    assert partial is None and rec.duration_s == 1.0
