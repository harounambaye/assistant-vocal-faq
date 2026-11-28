"""Tests de l'ASR avec de faux modules : sans faster-whisper, sans GPU, sans audio."""
from __future__ import annotations

import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest

from faq_assistant import asr
from faq_assistant.asr import WhisperASR, charger_modele, choisir_materiel
from faq_assistant.config import SETTINGS


@pytest.fixture
def faux_moteur(monkeypatch):
    """remplace faster_whisper et ctranslate2 ; expose la liste des chargements."""
    chargements = []

    class FauxWhisperModel:
        # même ordre de paramètres que faster_whisper.WhisperModel
        def __init__(self, model_size_or_path, device="auto", device_index=0, compute_type="default"):
            chargements.append((model_size_or_path, device, compute_type))

    faster_whisper = ModuleType("faster_whisper")
    faster_whisper.WhisperModel = FauxWhisperModel
    ctranslate2 = ModuleType("ctranslate2")
    ctranslate2.get_cuda_device_count = lambda: 1
    monkeypatch.setitem(sys.modules, "faster_whisper", faster_whisper)
    monkeypatch.setitem(sys.modules, "ctranslate2", ctranslate2)
    charger_modele.cache_clear()
    yield SimpleNamespace(chargements=chargements, ctranslate2=ctranslate2)
    charger_modele.cache_clear()


def test_sans_argument_charge_le_modele_de_la_config(faux_moteur):
    reco = WhisperASR()
    assert reco.model_name == SETTINGS.whisper_model
    assert faux_moteur.chargements == [(SETTINGS.whisper_model, "cuda", SETTINGS.whisper_compute)]
    assert (reco.device, reco.compute_type) == ("cuda", SETTINGS.whisper_compute)


def test_respecte_le_modele_et_le_type_configures(faux_moteur, monkeypatch):
    monkeypatch.setattr(asr, "SETTINGS", replace(SETTINGS, whisper_model="small",
                                                 whisper_compute="int8_float16"))
    WhisperASR()
    assert faux_moteur.chargements == [("small", "cuda", "int8_float16")]


def test_sans_gpu_charge_sur_cpu_en_int8(faux_moteur, monkeypatch):
    monkeypatch.setattr(asr, "SETTINGS", replace(SETTINGS, whisper_compute="float16"))
    faux_moteur.ctranslate2.get_cuda_device_count = lambda: 0
    WhisperASR("small")
    assert faux_moteur.chargements == [("small", "cpu", "int8")]


@pytest.mark.parametrize(("nb_gpu", "configure", "attendu"), [
    (1, "float16", ("cuda", "float16")),
    (2, "int8_float16", ("cuda", "int8_float16")),
    (1, "int8", ("cuda", "int8")),
    (0, "float16", ("cpu", "int8")),
    (0, "int8_float16", ("cpu", "int8")),
    (0, "int8", ("cpu", "int8")),
    (0, "float32", ("cpu", "float32")),
])
def test_choix_du_materiel(nb_gpu, configure, attendu):
    assert choisir_materiel(nb_gpu, configure) == attendu


def test_modele_charge_une_seule_fois(faux_moteur):
    premier, second = WhisperASR(), WhisperASR()
    assert len(faux_moteur.chargements) == 1
    assert premier.model is second.model


def test_autre_modele_autre_chargement(faux_moteur):
    petit, turbo = WhisperASR("small"), WhisperASR("large-v3-turbo")
    assert [nom for nom, _, _ in faux_moteur.chargements] == ["small", "large-v3-turbo"]
    assert petit.model is not turbo.model


def test_modele_injecte_sans_chargement_ni_detection_gpu(faux_moteur):
    def detection_interdite():
        raise AssertionError("la détection du gpu est inutile avec un modèle injecté")

    faux_moteur.ctranslate2.get_cuda_device_count = detection_interdite
    faux = object()
    reco = WhisperASR(model=faux)
    assert reco.model is faux and faux_moteur.chargements == []
    assert reco.device is None and reco.compute_type is None
