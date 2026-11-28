"""Reconnaissance vocale. PROPRIÉTAIRE : Papa.

Contrat : WhisperASR().transcribe(audio_path) -> Transcript (voir types.ASR).

Cahier des charges :
1. faster-whisper, modèle chargé UNE fois (singleton), device="cuda" si dispo sinon CPU int8.
2. vad_filter=True (Silero) : sans VAD, Whisper invente du texte sur le silence.
3. language="fr" forcé (gain de latence), beam_size=1 à comparer avec 5.
4. initial_prompt avec le vocabulaire métier pour aider sur les noms et le wolof :
   « Senelec, Woyofal, compteur, clavier, kilowattheure, code 804, 801, Wave, Orange Money,
     dafa, sama, naka, courant bi, ñaata ».
5. Remplir avg_logprob, no_speech_prob, duration_s (après VAD) — le pipeline s'en sert.
6. Audio > SETTINGS.max_audio_s : tronquer. Fichier vide / illisible : Transcript(text="").
7. Benchmark à livrer (eval/bench_asr.py) : small, medium, large-v3-turbo -> temps + WER
   sur 10 enregistrements de DEV.
"""
from __future__ import annotations

import logging
from functools import cache
from typing import Any

from .config import SETTINGS
from .types import Transcript

log = logging.getLogger(__name__)


def nombre_de_gpu() -> int:
    """nombre de gpu cuda visibles par ctranslate2 (0 sans gpu)."""
    import ctranslate2  # import tardif : la ci n'installe pas faster-whisper

    return ctranslate2.get_cuda_device_count()


def choisir_materiel(nb_gpu: int, compute_type: str) -> tuple[str, str]:
    """(device, compute_type) : gpu avec le type configuré, sinon cpu."""
    if nb_gpu > 0:
        return "cuda", compute_type
    # float16 et int8_float16 visent le gpu ; config.py prévoit int8 sur cpu
    return "cpu", "int8" if "float16" in compute_type else compute_type


@cache
def charger_modele(model_name: str, device: str, compute_type: str) -> Any:
    """un seul chargement par configuration, partagé par l'app, l'évaluation et le benchmark."""
    from faster_whisper import WhisperModel  # import tardif : la ci n'installe pas faster-whisper

    log.info("chargement de whisper %s sur %s (%s)", model_name, device, compute_type)
    return WhisperModel(model_name, device=device, compute_type=compute_type)


class WhisperASR:
    def __init__(self, model_name: str | None = None, model: Any | None = None):
        """model : faux modèle injecté par les tests ; sinon chargement selon config.py."""
        self.model_name = model_name or SETTINGS.whisper_model
        self.device: str | None = None
        self.compute_type: str | None = None
        if model is None:
            self.device, self.compute_type = choisir_materiel(nombre_de_gpu(), SETTINGS.whisper_compute)
            model = charger_modele(self.model_name, self.device, self.compute_type)
        self.model = model

    def transcribe(self, audio_path: str) -> Transcript:
        raise NotImplementedError("Papa — feat/papa-asr")
