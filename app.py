"""Interface Gradio. PROPRIÉTAIRE : Harouna.

Lancement Colab (GPU T4), la clé est copiée des secrets AVANT de lancer l'app :
    import os; from google.colab import userdata
    os.environ["ANTHROPIC_API_KEY"] = userdata.get("ANTHROPIC_API_KEY")   # facultatif
    !python app.py --share

Ce que fait l'app :
- Fatou, conseillère dessinée (assets/fatou.svg) : se penche et tend l'oreille quand le client parle,
  réfléchit pendant la recherche, articule en suivant la voix de synthèse (assets/app.js) ;
- micro en flux : transcription en direct ; « Pause » puis « Reprendre » continue la même
  question ; à l'arrêt, la question complète part dans le pipeline ;
- aussi : note vocale (WhatsApp), question tapée (plan B si le micro lâche), exemples cliquables ;
- question FAQ reconnue + score + alternatives, latences par étape ; « Voix de synthèse générée par IA » ;
- case « Reformulation LLM » : deux pipelines partagent les mêmes modèles (comparaison en soutenance) ;
- préchauffe les modèles au démarrage ; aucun module en panne n'empêche l'app de démarrer.

Logo : déposer le fichier officiel dans assets/ (voir assets/README.md) ; sinon logotype neutre.
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import sys
import tempfile
import wave
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
sys.path.insert(0, str(ROOT / "src"))

from faq_assistant.config import SETTINGS  # noqa: E402
from faq_assistant.pipeline import Pipeline  # noqa: E402
from faq_assistant.types import ASR, AssistantReply  # noqa: E402

log = logging.getLogger(__name__)

STATUS_LABELS = {
    "ok": "✅ Réponse de la FAQ",
    "unknown": "🤔 Pas sûr : renvoi vers le service client",
    "no_speech": "🔇 Rien entendu",
    "urgent": "🚨 Urgence : consigne de sécurité, sans recherche",
    "error": "⚠️ Erreur technique",
}
EXAMPLES = [
    "Comment connaître le crédit qui me reste ?",  # Q05 mot pour mot
    "Sama compteur dafa bip, naka laay def ?",     # Q11, wolof des exemples oraux
    "Quel est le prix du kilowattheure Woyofal ?",  # Q23 mot pour mot
]
LOGO_FILES = ["logo-senelec-woyofal.svg", "logo-senelec-woyofal.png",
              "logo-senelec-woyofal.webp", "logo-senelec-woyofal.jpg"]
LIVE_EVERY_S = 1.0  # le navigateur envoie un morceau de micro par seconde
PAUSE_LABEL, RESUME_LABEL = "⏸  Pause", "▶  Reprendre"


def load_questions(path: Path = SETTINGS.faq_path) -> dict[str, str]:
    """faq_id -> question, pour afficher les alternatives en clair."""
    return {e["id"]: e["question"] for e in json.loads(path.read_text(encoding="utf-8"))["faq"]}


# ---- affichage (fonctions pures, testées) -------------------------------------------
def render_transcript(reply: AssistantReply) -> str:
    text = reply.transcript.text.strip()
    return f"« {text} »" if text else "_(rien entendu)_"


def render_live(text: str, paused: bool = False) -> str:
    """Transcription provisoire pendant que le client parle."""
    if not text.strip():
        return "_En pause…_" if paused else "_Je vous écoute…_"
    return f"« {text.strip()} »" + (" _(en pause)_" if paused else " …")


def render_answer(reply: AssistantReply) -> str:
    return reply.text


def render_match(reply: AssistantReply, questions: dict[str, str]) -> str:
    lines = [f"**État :** {STATUS_LABELS.get(reply.status, reply.status)}"]
    m = reply.match
    if m is None:
        return "\n\n".join(lines)
    if reply.status == "unknown":
        lines.append(f"Meilleure candidate **{m.faq_id}** ({m.score:.2f}), "
                     f"sous le seuil {SETTINGS.unknown_threshold:.2f} : {m.question}")
    else:
        lines.append(f"**Question reconnue :** {m.faq_id} — {m.question} (score {m.score:.2f})")
    if m.alternatives:
        alt_id, alt_score = m.alternatives[0]
        if reply.status == "ok" and m.score - alt_score < SETTINGS.ambiguity_margin:
            lines.append(f"❓ Vouliez-vous plutôt dire : **{questions.get(alt_id, alt_id)}** ?")
        lines.append("Alternatives : " + ", ".join(f"{i} ({s:.2f})" for i, s in m.alternatives))
    return "\n\n".join(lines)


def render_latencies(reply: AssistantReply) -> str:
    t = reply.timings
    rows = [("ASR", t.asr_ms), ("Recherche", t.retrieval_ms), ("LLM", t.llm_ms),
            ("TTS, 1er son", t.tts_first_audio_ms), ("TTS, total", t.tts_total_ms), ("**Total**", t.total_ms)]
    body = "\n".join(f"| {name} | {f'{ms:.0f} ms' if ms > 0 else '—'} |" for name, ms in rows)
    return "| Étape | Latence |\n|---|---:|\n" + body


def answer_events(stream: Iterable[tuple[str | None, AssistantReply]], questions: dict[str, str]):
    """(morceau audio, réponse) du pipeline -> (audio, compris, question, réponse, latences) pour Gradio."""
    for chunk, reply in stream:
        yield (chunk, render_transcript(reply), render_match(reply, questions),
               render_answer(reply), render_latencies(reply))


# ---- enregistrement en direct, avec pause ---------------------------------------------
@dataclass
class LiveRecording:
    """Morceaux de micro d'UNE question. En pause, les morceaux reçus sont ignorés ;
    à la reprise, ils s'ajoutent à la suite : la transcription continue la même question."""

    paused: bool = False
    rate: int | None = None
    chunks: list[Any] = field(default_factory=list)
    samples: int = 0
    transcribed_s: float = 0.0  # durée couverte par la dernière transcription provisoire
    partial: str = ""
    path: str | None = None

    @property
    def duration_s(self) -> float:
        return self.samples / self.rate if self.rate else 0.0

    @property
    def full(self) -> bool:
        return self.duration_s >= SETTINGS.max_audio_s

    def add(self, rate: int, data) -> bool:
        """Ajoute un morceau (rate, tableau numpy) ; faux s'il est ignoré (pause, limite, vide)."""
        import numpy as np  # import tardif : la CI n'installe pas numpy

        if self.paused or self.full or data is None or len(data) == 0:
            return False
        if self.rate is not None and rate != self.rate:
            log.warning("Fréquence du micro changée (%s -> %s Hz) : morceau ignoré", self.rate, rate)
            return False
        audio = np.asarray(data)
        if audio.ndim > 1:  # stéréo -> mono
            audio = audio.mean(axis=1)
        if audio.dtype.kind == "f":  # flottants dans [-1, 1] -> entiers 16 bits
            audio = np.clip(audio, -1.0, 1.0) * 32767
        self.rate = rate
        self.chunks.append(audio.astype(np.int16))
        self.samples += len(audio)
        return True

    def to_wav(self) -> str:
        """Écrit tout l'enregistrement, toujours dans le même fichier pour cette question."""
        import numpy as np

        if self.path is None:
            fd, self.path = tempfile.mkstemp(prefix="woyofal_live_", suffix=".wav")
            os.close(fd)
        with wave.open(self.path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.rate or 16000)
            w.writeframes(np.concatenate(self.chunks).tobytes() if self.chunks else b"")
        return self.path


def live_step(rec: LiveRecording | None, chunk, asr: ASR | None) -> tuple[LiveRecording, str | None]:
    """Un morceau de micro -> (enregistrement, transcription provisoire à afficher, ou None).

    Retranscrit tout l'audio reçu au plus une fois par seconde de parole nouvelle ;
    une panne de l'ASR provisoire n'arrête jamais l'enregistrement.
    """
    rec = rec or LiveRecording()
    if chunk is None:
        return rec, None
    if rec.paused:
        return rec, None
    rate, data = chunk
    if not rec.add(rate, data) or asr is None:
        return rec, None
    if rec.duration_s - rec.transcribed_s < LIVE_EVERY_S:
        return rec, None
    try:
        rec.partial = asr.transcribe(rec.to_wav()).text
        rec.transcribed_s = rec.duration_s
    except Exception as exc:
        log.warning("Transcription provisoire impossible : %s", exc)
        return rec, None
    return rec, render_live(rec.partial)


# ---- modèles -------------------------------------------------------------------------
def build_pipelines() -> tuple[dict[bool, Pipeline], bool]:
    """Charge chaque modèle UNE fois ; deux pipelines les partagent (avec / sans LLM).

    Renvoie ({use_llm: pipeline}, llm_disponible).
    """
    from faq_assistant.asr import WhisperASR
    from faq_assistant.llm import make_rewriter
    from faq_assistant.retrieval import FaqRetriever
    from faq_assistant.tts import EdgeTTS

    asr, retriever, tts = WhisperASR(), FaqRetriever(SETTINGS.faq_path), EdgeTTS()
    rewriter = make_rewriter()
    pipelines = {False: Pipeline(asr, retriever, tts, None),
                 True: Pipeline(asr, retriever, tts, rewriter)}
    return pipelines, rewriter is not None


def _quiet_wav(seconds: float = 1.0, rate: int = 16000) -> str:
    """Fichier WAV presque silencieux (bruit très faible) pour réveiller Whisper et le VAD."""
    import random
    import struct

    path = Path(tempfile.gettempdir()) / "woyofal_warmup.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = (struct.pack("<h", random.randint(-30, 30)) for _ in range(int(seconds * rate)))
        w.writeframes(b"".join(frames))
    return str(path)


def warm_up(pipelines: dict[bool, Pipeline], llm_ok: bool, question: str) -> dict[str, str]:
    """Requêtes factices au démarrage : la 1re vraie question n'attend pas le chargement des modèles.

    `question` : une question de la FAQ mot pour mot, pour passer le seuil et réveiller aussi le LLM.
    Ne lève jamais d'exception : un module absent ou en panne n'empêche pas l'app de démarrer.
    """
    import time

    report = {}
    for name, run in [("texte (recherche, LLM, TTS)",
                       lambda: pipelines[llm_ok].run_text_stream(question)),
                      ("audio (ASR)", lambda: pipelines[False].run_stream(_quiet_wav()))]:
        t0 = time.perf_counter()
        try:
            *_, (_, reply) = list(run())
            report[name] = f"{reply.status} en {time.perf_counter() - t0:.1f} s"
        except Exception as exc:  # le pipeline attrape déjà presque tout ; ceinture et bretelles
            report[name] = f"échec : {exc}"
    return report


# ---- habillage -----------------------------------------------------------------------
def read_asset(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8")


def logo_html(assets: Path = ASSETS) -> str:
    """Logo officiel s'il est déposé dans assets/, sinon logotype neutre (aucune imitation de marque)."""
    mime = {".svg": "image/svg+xml", ".png": "image/png", ".webp": "image/webp", ".jpg": "image/jpeg"}
    for name in LOGO_FILES:
        path = assets / name
        if path.is_file():
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            return (f'<img class="wf-logo" alt="Senelec Woyofal" '
                    f'src="data:{mime[path.suffix]};base64,{data}">')
    bolt = ('<svg width="24" height="24" viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M13.5 2 5 13.5h6L9.5 22 19 10h-6.2z" fill="#FFFFFF"/></svg>')
    return (f'<div class="wf-wordmark"><div class="wf-wordmark-icon">{bolt}</div>'
            '<div class="wf-wordmark-text">Senelec<span>WOYOFAL</span></div></div>')


def header_html(assets: Path = ASSETS) -> str:
    return (f'<header class="wf-header">{logo_html(assets)}'
            '<div class="wf-title"><h1>Assistant vocal Woyofal</h1>'
            '<p>Posez votre question sur votre compteur prépayé, en français ou en wolof.</p></div>'
            '<div class="wf-pills"><span class="wf-pill ai">✨ Voix de synthèse générée par IA</span>'
            '<span class="wf-pill tel">📞 Service client 33 867 66 66</span></div></header>')


def stage_html() -> str:
    return ('<div class="fatou-stage" data-state="idle"><div class="fatou-halo"></div>'
            f'{read_asset("fatou.svg")}'
            '<div class="fatou-status"><span class="fatou-dot"></span>'
            '<span id="fatou-caption">Bonjour ! Posez votre question sur votre compteur Woyofal.</span></div>'
            '<div class="fatou-name">FATOU · CONSEILLÈRE VIRTUELLE WOYOFAL</div></div>')


def _js(call: str) -> str:
    """Code JS d'un événement Gradio : pilote le personnage (window.woyofal, dans assets/app.js)."""
    return f"() => {{ window.woyofal && window.woyofal.{call}; }}"


def build_demo(pipelines: dict[bool, Pipeline], llm_ok: bool, questions: dict[str, str],
               live: bool = True):
    import gradio as gr

    asr = pipelines[False].asr if live else None

    def stream_to_screen(stream):
        for audio, *texts in answer_events(stream, questions):
            # None = pas de nouveau morceau : on ne touche pas au lecteur audio en flux.
            yield (gr.skip() if audio is None else audio, *texts)

    def on_chunk(chunk, rec):
        rec, partial = live_step(rec, chunk, asr)
        return rec, gr.skip() if partial is None else partial

    def on_pause(rec):
        rec = rec or LiveRecording()
        rec.paused = not rec.paused
        return rec, RESUME_LABEL if rec.paused else PAUSE_LABEL, render_live(rec.partial, rec.paused)

    def on_stop(rec, use_llm):
        # État vide pour la question suivante ; le bouton revient sur « Pause ».
        reset = (None, PAUSE_LABEL)
        if rec is None or not rec.chunks:  # micro arrêté sans rien enregistrer : « rien entendu »
            stream = pipelines[use_llm].run_text_stream("")
        else:
            stream = pipelines[use_llm].run_stream(rec.to_wav())
        for event in stream_to_screen(stream):
            yield (*reset, *event)

    def on_upload(path, use_llm):
        if path:
            yield from stream_to_screen(pipelines[use_llm].run_stream(path))

    def on_text(text, use_llm):
        yield from stream_to_screen(pipelines[use_llm].run_text_stream(text or ""))

    def ask(question):
        def run(use_llm):
            yield from on_text(question, use_llm)
        return run

    with gr.Blocks(title="Assistant vocal Woyofal · Senelec") as demo:
        rec_state = gr.State(None)
        gr.HTML(header_html(), padding=False)
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_id="stage-col"):
                gr.HTML(stage_html(), padding=False)
                out_audio = gr.Audio(label="Réponse parlée", autoplay=True, streaming=True,
                                     elem_id="reponse-audio", interactive=False)
            with gr.Column(scale=6, elem_id="chat-col"):
                with gr.Group(elem_classes=["wf-bubble", "wf-bubble-user"]):
                    gr.HTML('<p class="wf-who">Vous</p>', padding=False)
                    heard = gr.Markdown("_Appuyez sur le micro et parlez._")
                with gr.Group(elem_classes=["wf-bubble", "wf-bubble-bot"]):
                    gr.HTML('<p class="wf-who">Fatou · Woyofal</p>', padding=False)
                    answer = gr.Markdown("Bonjour ! Je réponds aux questions sur les compteurs "
                                         "Woyofal : crédit, recharge, codes, coupures…")
                match = gr.Markdown(elem_classes=["wf-match"])

                with gr.Group(elem_classes=["wf-card"]):
                    with gr.Row(equal_height=True):
                        mic = gr.Audio(sources=["microphone"], type="numpy", streaming=True,
                                       label="Parlez à Fatou", elem_id="micro", scale=4)
                        pause = gr.Button(PAUSE_LABEL, elem_id="pause-btn", scale=1, min_width=120)
                    with gr.Row(equal_height=True):
                        text = gr.Textbox(show_label=False, scale=5, container=False,
                                          placeholder="… ou tapez votre question ici")
                        send = gr.Button("Envoyer", elem_id="envoyer", scale=1, min_width=110)
                    with gr.Row():
                        chips = [gr.Button(q, size="sm", elem_classes=["wf-chip"]) for q in EXAMPLES]
                    use_llm = gr.Checkbox(
                        value=llm_ok, interactive=llm_ok, label="Reformulation LLM (Claude Haiku 5.5)",
                        info=None if llm_ok else "Indisponible : pas de clé ANTHROPIC_API_KEY ou USE_LLM=0")

                with gr.Accordion("📎 Envoyer une note vocale (WhatsApp, mp3, wav…)", open=False):
                    upload = gr.Audio(sources=["upload"], type="filepath", show_label=False)
                with gr.Accordion("🔧 Détails techniques (latences par étape)", open=False):
                    latencies = gr.Markdown()
        gr.HTML('<p class="wf-foot">Réponses tirées de la FAQ officielle Woyofal (sources publiques '
                'Senelec et CRSE). En cas de doute, appelez le service client au 33 867 66 66. '
                'Voix de synthèse générée par IA.</p>', padding=False)

        outputs = [out_audio, heard, match, answer, latencies]

        # Le personnage réagit tout de suite, dans le navigateur, sans attendre le serveur.
        mic.start_recording(None, js=_js("set('listening')"))
        pause.click(None, js=_js("togglePause()"))
        mic.stop_recording(None, js=_js("set('thinking')"))
        for trigger in (send.click, text.submit, upload.upload, *(c.click for c in chips)):
            trigger(None, js=_js("set('thinking')"))

        mic.stream(on_chunk, [mic, rec_state], [rec_state, heard],
                   stream_every=LIVE_EVERY_S, time_limit=int(SETTINGS.max_audio_s) + 30)
        pause.click(on_pause, [rec_state], [rec_state, pause, heard])
        mic.stop_recording(on_stop, [rec_state, use_llm], [rec_state, pause, *outputs]
                           ).then(None, js=_js("done()"))
        upload.upload(on_upload, [upload, use_llm], outputs).then(None, js=_js("done()"))
        for trigger in (send.click, text.submit):
            (trigger(on_text, [text, use_llm], outputs)
             .then(lambda: "", None, text)
             .then(None, js=_js("done()")))
        for chip, question in zip(chips, EXAMPLES, strict=True):
            chip.click(ask(question), [use_llm], outputs).then(None, js=_js("done()"))
    return demo


def launch_options() -> dict[str, Any]:
    """Thème, styles et script : en Gradio 6, ils se passent à launch() et plus à Blocks."""
    import gradio as gr

    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.blue, secondary_hue=gr.themes.colors.purple,
        neutral_hue=gr.themes.colors.slate, radius_size="lg",
        font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "system-ui", "sans-serif"])
    return {"theme": theme, "css": read_asset("app.css"), "js": read_asset("app.js")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="lien public Gradio (Colab)")
    ap.add_argument("--no-live", action="store_true",
                    help="pas de transcription en direct (machine sans GPU : ASR trop lent)")
    args = ap.parse_args()
    pipelines, llm_ok = build_pipelines()
    print("LLM :", "actif" if llm_ok else "inactif (réponses FAQ brutes)")
    questions = load_questions()
    for step, result in warm_up(pipelines, llm_ok, next(iter(questions.values()))).items():
        print(f"Préchauffage {step} : {result}")
    demo = build_demo(pipelines, llm_ok, questions, live=not args.no_live)
    demo.queue().launch(share=args.share, **launch_options())


if __name__ == "__main__":
    main()
