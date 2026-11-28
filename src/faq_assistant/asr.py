"""Reconnaissance vocale. PROPRIÉTAIRE : Papa.

Contrat : WhisperASR().transcribe(audio_path) -> Transcript (voir types.ASR).

Choix retenus :
1. faster-whisper, chargé une seule fois par configuration. gpu : modèle de config.py
   (WHISPER_MODEL, large-v3-turbo par défaut) avec le type configuré, retenu seulement après un
   test de fumée (1 s de silence réellement décodée). sans gpu, ou si ctranslate2 signale une
   panne gpu (RuntimeError, ValueError) : WHISPER_MODEL_CPU (small par défaut) en int8 sur cpu.
   un nom passé explicitement (benchmark) reste prioritaire, repli compris. le téléchargement
   est séparé du chargement : un nom invalide ou une panne réseau remonte, sans repli.
2. audio décodé en 16 khz mono par pyav, embarqué dans faster-whisper (notes whatsapp ogg,
   téléphone 8 khz), puis tronqué à SETTINGS.max_audio_s.
3. language="fr" forcé, vad_filter=True (silero : pas de texte inventé sur le silence),
   beam_size=5, condition_on_previous_text=False (évite les répétitions en boucle).
4. prompt métier du plan d'équipe (Woyofal, 804, dafa...) transmis en initial_prompt :
   vocabulaire tiré de la faq, wolof cité tel quel. faster-whisper n'en garde que les 223
   derniers jetons et, avec condition_on_previous_text=False, ne l'applique qu'à la première
   fenêtre de 30 s, soit tout l'audio après troncature. prompt=None le désactive (benchmark).
5. Transcript : texte des segments, langue, durée après vad ; avg_logprob et no_speech_prob
   sont des moyennes pondérées par la durée des segments. sans segment (silence éliminé par
   le vad) : texte vide et no_speech_prob = 1.0.
6. fichier absent, corrompu ou illisible par ffmpeg (av.error.FFmpegError), ou audio décodé
   vide : avertissement dans le journal et Transcript(text="", no_speech_prob=1.0), sans appeler
   le modèle ; le pipeline répond « je n'ai pas entendu ». ImportError, pannes du modèle (gpu)
   et autres exceptions remontent : le pipeline répond « error ».
"""
from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from functools import cache
from typing import Any

from .config import SETTINGS
from .types import Transcript

log = logging.getLogger(__name__)

FREQUENCE_HZ = 16000  # fréquence attendue par whisper
OPTIONS_TRANSCRIPTION: dict[str, Any] = {
    "language": "fr",
    "vad_filter": True,
    "beam_size": 5,
    "condition_on_previous_text": False,
}

# chaque mot figure dans data/faq_senelec_woyofal.json ; le wolof reprend la faq et le plan mot pour mot
PROMPT_METIER = (
    "Senelec, compteur Woyofal : code 804 ou 801, clavier, crédit en kilowattheures, "
    "coupure de courant, TVA, recharge par Wave ou Orange Money. "
    "Sama compteur dafa bip, naka laay def ? Ñaata kilowatt moo ma des ?"
)

MODELE_CPU = "small"  # d2 : turbo trop lent sur cpu ; surchargeable par WHISPER_MODEL_CPU
# test de fumée : vad coupé pour forcer l'encodeur, une seule passe de décodage
OPTIONS_FUMEE: dict[str, Any] = {"language": "fr", "vad_filter": False, "beam_size": 1, "temperature": 0.0}
# exceptions c++ de ctranslate2 traduites par pybind11 : erreurs cuda, cublas, cudnn -> RuntimeError ;
# type de calcul non supporté par le gpu, paquet compilé sans cuda -> ValueError
PANNES_GPU = (RuntimeError, ValueError)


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
def chemin_du_modele(model_name: str) -> str:
    """dossier local du modèle, téléchargé au besoin ; nom invalide ou réseau : l'erreur remonte."""
    if os.path.isdir(model_name):
        return model_name
    from faster_whisper import download_model  # import tardif : la ci n'installe pas faster-whisper

    return download_model(model_name)


@cache
def charger_modele(chemin: str, device: str, compute_type: str) -> Any:
    """un seul chargement par configuration, partagé par l'app, l'évaluation et le benchmark.
    une exception (chargement ou test de fumée) n'est jamais mise en cache : le prochain appel réessaie."""
    from faster_whisper import WhisperModel  # import tardif : la ci n'installe pas faster-whisper

    log.info("chargement de whisper %s sur %s (%s)", chemin, device, compute_type)
    modele = WhisperModel(chemin, device=device, compute_type=compute_type)
    if device == "cuda":
        tester_le_gpu(modele)
    return modele


def tester_le_gpu(modele: Any) -> None:
    """fait réellement calculer le modèle : certaines pannes cuda n'apparaissent qu'au premier calcul.
    en cas d'échec, libère la mémoire gpu puis relance l'erreur d'origine."""
    import numpy as np  # dépendance de faster-whisper, absente de la ci

    try:
        segments, _ = modele.transcribe(np.zeros(FREQUENCE_HZ, dtype=np.float32), **OPTIONS_FUMEE)
        list(segments)  # faster-whisper décode à la demande : le calcul a lieu ici
    except Exception:
        try:
            modele.model.unload_model()  # ctranslate2 : détache le modèle et vide le cache cuda
        except Exception as erreur:  # la libération ne doit jamais masquer la panne d'origine
            log.warning("mémoire gpu non libérée : %s", erreur)
        raise


def decoder_audio(audio_path: str) -> Any | None:
    """audio mono en 16 khz (tableau numpy float32), quel que soit le format d'origine ;
    None si ffmpeg ne peut pas lire le fichier ou n'en tire aucun échantillon."""
    # imports tardifs : la ci n'installe ni faster-whisper ni pyav, qui décode pour lui
    from av.error import FFmpegError
    from faster_whisper import decode_audio

    try:
        audio = decode_audio(audio_path, sampling_rate=FREQUENCE_HZ)
    except FFmpegError as erreur:  # erreurs de lecture de ffmpeg seulement : un bug python remonte
        log.warning("audio illisible (%s) : %s", type(erreur).__name__, erreur)
        return None
    if len(audio) == 0:
        log.warning("aucun échantillon audio décodé : %s", audio_path)
        return None
    return audio


def moyenne_ponderee(valeurs: list[float], poids: list[float]) -> float:
    """moyenne pondérée ; moyenne simple si tous les poids sont nuls."""
    total = sum(poids)
    if total <= 0:
        return sum(valeurs) / len(valeurs)
    return sum(v * p for v, p in zip(valeurs, poids, strict=True)) / total


def construire_transcript(segments: Iterable[Any], info: Any) -> Transcript:
    """assemble les segments de faster-whisper selon le contrat Transcript."""
    liste = list(segments)  # le décodage a lieu ici : segments est un générateur
    duree = float(info.duration_after_vad)
    if not liste:
        return Transcript(text="", language=info.language, no_speech_prob=1.0, duration_s=duree)
    poids = [max(s.end - s.start, 0.0) for s in liste]
    textes = [s.text.strip() for s in liste]
    return Transcript(
        text=" ".join(t for t in textes if t),
        language=info.language,
        avg_logprob=moyenne_ponderee([s.avg_logprob for s in liste], poids),
        no_speech_prob=moyenne_ponderee([s.no_speech_prob for s in liste], poids),
        duration_s=duree,
    )


class WhisperASR:
    def __init__(self, model_name: str | None = None, model: Any | None = None,
                 prompt: str | None = PROMPT_METIER):
        """model : faux modèle injecté par les tests, sinon chargement selon config.py ;
        model_name explicite (benchmark) : prioritaire sur gpu comme sur cpu ;
        prompt=None : transcription sans prompt métier."""
        self.model_name = model_name or SETTINGS.whisper_model
        self.prompt = prompt
        self.device: str | None = None
        self.compute_type: str | None = None
        self.model = model if model is not None else self._charger(model_name)

    def _charger(self, demande: str | None) -> Any:
        """gpu d'abord, cpu en repli ; les attributs ne décrivent que le modèle effectivement chargé."""
        device, compute = choisir_materiel(nombre_de_gpu(), SETTINGS.whisper_compute)
        if device == "cuda":
            nom = demande or SETTINGS.whisper_model
            chemin = chemin_du_modele(nom)  # hors du try : nom invalide ou réseau ne sont pas des pannes gpu
            try:
                modele = charger_modele(chemin, device, compute)
            except PANNES_GPU as panne:
                log.warning("gpu inutilisable pour whisper %s, repli sur cpu : %s", nom, panne)
            else:
                self.model_name, self.device, self.compute_type = nom, device, compute
                return modele
            device, compute = choisir_materiel(0, SETTINGS.whisper_compute)
        nom = demande or os.getenv("WHISPER_MODEL_CPU", MODELE_CPU)
        modele = charger_modele(chemin_du_modele(nom), device, compute)
        self.model_name, self.device, self.compute_type = nom, device, compute
        return modele

    def transcribe(self, audio_path: str) -> Transcript:
        audio = decoder_audio(audio_path)
        if audio is None:  # rien à transcrire : le modèle n'est pas appelé
            return Transcript(text="", no_speech_prob=1.0)
        limite = int(SETTINGS.max_audio_s * FREQUENCE_HZ)
        if len(audio) > limite:
            log.info("audio de %.1f s tronqué à %.0f s", len(audio) / FREQUENCE_HZ, SETTINGS.max_audio_s)
            audio = audio[:limite]
        segments, info = self.model.transcribe(audio, initial_prompt=self.prompt, **OPTIONS_TRANSCRIPTION)
        return construire_transcript(segments, info)
