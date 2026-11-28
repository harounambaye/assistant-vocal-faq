"""Tests de l'ASR avec de faux modules : sans faster-whisper, sans GPU, sans audio."""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest

from faq_assistant import asr
from faq_assistant.asr import PROMPT_METIER, WhisperASR, charger_modele, chemin_du_modele, choisir_materiel
from faq_assistant.config import MSG_ERROR, MSG_NO_SPEECH, SETTINGS
from faq_assistant.pipeline import Pipeline
from faq_assistant.types import Match, Transcript


@pytest.fixture
def faux_moteur(monkeypatch):
    """remplace faster_whisper, ctranslate2 et numpy ; pannes réglables par test, appels enregistrés."""
    etat = SimpleNamespace(chargements=[], telechargements=[], fumees=[], liberations=[], chemins={},
                           pannes_telechargement={}, pannes_chargement={}, panne_calcul=None,
                           panne_liberation=None)

    # même signature que faster_whisper.download_model ; renvoie le nom tel quel par défaut
    def download_model(size_or_id, output_dir=None, local_files_only=False, cache_dir=None, revision=None,
                       use_auth_token=None):
        etat.telechargements.append(size_or_id)
        if size_or_id in etat.pannes_telechargement:
            raise etat.pannes_telechargement[size_or_id]
        return etat.chemins.get(size_or_id, size_or_id)

    class FauxWhisperModel:
        # même ordre de paramètres que faster_whisper.WhisperModel
        def __init__(self, model_size_or_path, device="auto", device_index=0, compute_type="default"):
            if device in etat.pannes_chargement:
                raise etat.pannes_chargement[device]
            etat.chargements.append((model_size_or_path, device, compute_type))

            # imite ctranslate2.models.Whisper.unload_model(to_cpu=False)
            def unload_model(to_cpu=False):
                etat.liberations.append(model_size_or_path)
                if etat.panne_liberation is not None:
                    raise etat.panne_liberation

            self.model = SimpleNamespace(unload_model=unload_model)

        def transcribe(self, audio, **options):
            etat.fumees.append((len(audio), options))
            return self.segments(), SimpleNamespace(language="fr")

        @staticmethod
        def segments():
            if etat.panne_calcul is not None:  # comme faster-whisper : la panne survient à l'itération
                raise etat.panne_calcul
            yield from ()

    faster_whisper = ModuleType("faster_whisper")
    faster_whisper.WhisperModel = FauxWhisperModel
    faster_whisper.download_model = download_model
    ctranslate2 = ModuleType("ctranslate2")
    ctranslate2.get_cuda_device_count = lambda: 1
    numpy = ModuleType("numpy")
    numpy.float32 = "float32"
    numpy.zeros = lambda n, dtype=None: [0.0] * n
    for nom, module in (("faster_whisper", faster_whisper), ("ctranslate2", ctranslate2), ("numpy", numpy)):
        monkeypatch.setitem(sys.modules, nom, module)
    monkeypatch.delenv("WHISPER_MODEL_CPU", raising=False)
    etat.ctranslate2 = ctranslate2
    charger_modele.cache_clear()
    chemin_du_modele.cache_clear()
    yield etat
    charger_modele.cache_clear()
    chemin_du_modele.cache_clear()


@pytest.fixture
def moteur(faux_moteur, monkeypatch):
    """faux moteur avec les valeurs par défaut de config.py, quel que soit l'environnement du poste."""
    monkeypatch.setattr(asr, "SETTINGS", replace(SETTINGS, whisper_model="large-v3-turbo",
                                                 whisper_compute="float16"))
    return faux_moteur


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


# ---- choix gpu / cpu, test de fumée et repli -------------------------------------

def materiel(reco):
    return reco.model_name, reco.device, reco.compute_type


def test_sans_gpu_small_en_int8_sans_test_de_fumee(moteur):
    moteur.ctranslate2.get_cuda_device_count = lambda: 0
    reco = WhisperASR()
    assert moteur.chargements == [("small", "cpu", "int8")] and materiel(reco) == ("small", "cpu", "int8")
    assert moteur.fumees == []


def test_sans_gpu_whisper_model_cpu_remplace_small(moteur, monkeypatch):
    moteur.ctranslate2.get_cuda_device_count = lambda: 0
    monkeypatch.setenv("WHISPER_MODEL_CPU", "base")
    assert materiel(WhisperASR()) == ("base", "cpu", "int8")


def test_sans_gpu_le_modele_explicite_reste_prioritaire(moteur, monkeypatch):
    moteur.ctranslate2.get_cuda_device_count = lambda: 0
    monkeypatch.setenv("WHISPER_MODEL_CPU", "base")
    assert materiel(WhisperASR("medium")) == ("medium", "cpu", "int8")


def test_gpu_retenu_apres_un_test_de_fumee_reussi(moteur):
    reco = WhisperASR()
    assert materiel(reco) == ("large-v3-turbo", "cuda", "float16")
    assert moteur.fumees == [(16000, {"language": "fr", "vad_filter": False, "beam_size": 1,
                                      "temperature": 0.0})]
    assert moteur.liberations == []


@pytest.mark.parametrize("panne", [
    RuntimeError("CUDA failed with error out of memory"),
    ValueError("Requested float16 compute type, but the target device or backend do not support "
               "efficient float16 computation."),
], ids=["memoire_gpu", "float16_non_supporte"])
def test_panne_gpu_au_chargement_repli_small_sur_cpu(moteur, caplog, panne):
    moteur.pannes_chargement["cuda"] = panne
    reco = WhisperASR()
    assert moteur.chargements == [("small", "cpu", "int8")] and materiel(reco) == ("small", "cpu", "int8")
    assert "repli sur cpu" in caplog.text


def test_panne_gpu_au_premier_calcul_liberee_puis_repli(moteur):
    moteur.panne_calcul = RuntimeError("cuBLAS failed with status CUBLAS_STATUS_NOT_INITIALIZED")
    reco = WhisperASR()
    assert moteur.chargements == [("large-v3-turbo", "cuda", "float16"), ("small", "cpu", "int8")]
    assert moteur.liberations == ["large-v3-turbo"] and materiel(reco) == ("small", "cpu", "int8")


def test_echec_de_liberation_ne_masque_pas_la_panne_du_test_de_fumee(moteur, caplog):
    panne = RuntimeError("cuBLAS failed with status CUBLAS_STATUS_EXECUTION_FAILED")
    moteur.panne_calcul = panne
    moteur.panne_liberation = OSError("pilote cuda hors service")  # ni RuntimeError ni ValueError
    with pytest.raises(RuntimeError) as remontee:
        charger_modele("large-v3-turbo", "cuda", "float16")
    assert remontee.value is panne and moteur.liberations == ["large-v3-turbo"]
    assert "mémoire gpu non libérée : pilote cuda hors service" in caplog.text
    # la panne d'origine atteint bien WhisperASR, qui bascule sur le cpu
    assert materiel(WhisperASR()) == ("small", "cpu", "int8")


def test_modele_gpu_defaillant_jamais_reutilise_par_le_cache(moteur):
    moteur.panne_calcul = RuntimeError("CUDA failed with error out of memory")
    defaillant = WhisperASR()
    moteur.panne_calcul = None
    retabli = WhisperASR()
    assert [device for _, device, _ in moteur.chargements] == ["cuda", "cpu", "cuda"]  # gpu rechargé
    assert materiel(retabli) == ("large-v3-turbo", "cuda", "float16")
    assert retabli.model is not defaillant.model


def test_repli_cpu_garde_le_modele_explicite(moteur):
    moteur.pannes_chargement["cuda"] = RuntimeError("CUDA failed with error unknown error")
    assert materiel(WhisperASR("medium")) == ("medium", "cpu", "int8")


def test_echec_aussi_sur_cpu_remonte(moteur):
    moteur.pannes_chargement.update(cuda=RuntimeError("CUDA failed with error out of memory"),
                                    cpu=RuntimeError("Unable to open file 'model.bin'"))
    with pytest.raises(RuntimeError, match="model.bin"):
        WhisperASR()


def test_erreur_python_au_chargement_gpu_remonte_sans_repli(moteur):
    moteur.pannes_chargement["cuda"] = TypeError("bug d'appel")
    with pytest.raises(TypeError):
        WhisperASR()
    assert moteur.chargements == []


def test_erreur_python_au_test_de_fumee_liberee_et_remontee_sans_repli(moteur):
    moteur.panne_calcul = TypeError("bug d'appel")
    with pytest.raises(TypeError):
        WhisperASR()
    assert moteur.liberations == ["large-v3-turbo"] and moteur.chargements == [
        ("large-v3-turbo", "cuda", "float16")]


@pytest.mark.parametrize("erreur", [ValueError("Invalid model size 'large-v3-turbbo'"),
                                    ConnectionError("réseau indisponible")], ids=["nom_invalide", "reseau"])
def test_erreur_de_telechargement_remonte_sans_repli_ni_chargement(moteur, monkeypatch, erreur):
    monkeypatch.setattr(asr, "SETTINGS", replace(asr.SETTINGS, whisper_model="large-v3-turbbo"))
    moteur.pannes_telechargement["large-v3-turbbo"] = erreur
    with pytest.raises(type(erreur)):
        WhisperASR()
    assert moteur.chargements == []


def test_dossier_local_charge_sans_telechargement(moteur, tmp_path):
    WhisperASR(str(tmp_path))
    assert moteur.telechargements == [] and moteur.chargements[0][0] == str(tmp_path)


def test_le_dossier_telecharge_est_celui_qui_est_charge(moteur):
    moteur.chemins["large-v3-turbo"] = "cache/faster-whisper-large-v3-turbo"
    reco = WhisperASR()
    assert moteur.chargements == [("cache/faster-whisper-large-v3-turbo", "cuda", "float16")]
    assert reco.model_name == "large-v3-turbo"


# ---- transcription ---------------------------------------------------------------

def segment(texte, debut, fin, logprob=-0.2, sans_parole=0.1):
    """mêmes champs que faster_whisper.transcribe.Segment."""
    return SimpleNamespace(text=texte, start=debut, end=fin, avg_logprob=logprob, no_speech_prob=sans_parole)


class FauxModele:
    """imite WhisperModel.transcribe : un générateur de segments et des informations."""

    def __init__(self, segments=(), duree_apres_vad=2.0):
        self.segments, self.duree_apres_vad, self.appels = list(segments), duree_apres_vad, []

    def transcribe(self, audio, **options):
        self.appels.append((len(audio), options))
        info = SimpleNamespace(language="fr", duration_after_vad=self.duree_apres_vad)
        return (s for s in self.segments), info


class FauxErreurFFmpeg(Exception):
    """imite av.error.FFmpegError, base des erreurs de lecture de pyav."""


# mêmes bases que dans pyav 19 (av/error.py) : erreur ffmpeg et exception standard
class FauxFichierAbsent(FauxErreurFFmpeg, FileNotFoundError):
    pass


class FauxDonneesInvalides(FauxErreurFFmpeg, ValueError):
    pass


@pytest.fixture
def faux_decodage(monkeypatch):
    """remplace faster_whisper.decode_audio et av.error ; durée ou erreur du décodage réglées par test."""
    etat = SimpleNamespace(duree_s=3.0, erreur=None, appels=[])

    # même signature que faster_whisper.decode_audio
    def decode_audio(input_file, sampling_rate=16000, split_stereo=False):
        etat.appels.append((input_file, sampling_rate))
        if etat.erreur is not None:
            raise etat.erreur
        return [0.0] * int(etat.duree_s * sampling_rate)

    faster_whisper = ModuleType("faster_whisper")
    faster_whisper.decode_audio = decode_audio
    av_error = ModuleType("av.error")
    av_error.FFmpegError = FauxErreurFFmpeg
    av = ModuleType("av")
    av.error = av_error
    for nom, module in (("faster_whisper", faster_whisper), ("av", av), ("av.error", av_error)):
        monkeypatch.setitem(sys.modules, nom, module)
    return etat


# écrites en dur : un changement involontaire dans asr.py doit faire échouer les tests
QUATRE_OPTIONS = {"language": "fr", "vad_filter": True, "beam_size": 5, "condition_on_previous_text": False}


def test_transcription_utilise_les_options_retenues(faux_decodage):
    modele = FauxModele([segment(" Bonjour.", 0.0, 1.0)])
    WhisperASR(model=modele).transcribe("note.ogg")
    assert faux_decodage.appels == [("note.ogg", 16000)]
    assert modele.appels[0][1] == {"initial_prompt": PROMPT_METIER, **QUATRE_OPTIONS}


def test_champs_du_transcript_remplis(faux_decodage):
    modele = FauxModele([segment(" Mon compteur", 0.0, 1.2), segment(" sonne, que faire ?", 1.2, 2.5)],
                        duree_apres_vad=2.4)
    t = WhisperASR(model=modele).transcribe("note.ogg")
    assert t.text == "Mon compteur sonne, que faire ?"
    assert t.language == "fr" and t.duration_s == 2.4


def test_moyennes_ponderees_par_la_duree_des_segments(faux_decodage):
    modele = FauxModele([segment("a", 0.0, 1.0, logprob=-1.0, sans_parole=0.8),
                         segment("b", 1.0, 4.0, logprob=-0.2, sans_parole=0.0)])
    t = WhisperASR(model=modele).transcribe("note.ogg")
    assert t.avg_logprob == pytest.approx(-0.4)     # (-1.0 * 1 + -0.2 * 3) / 4
    assert t.no_speech_prob == pytest.approx(0.2)   # (0.8 * 1 + 0.0 * 3) / 4


def test_durees_nulles_donnent_une_moyenne_simple(faux_decodage):
    modele = FauxModele([segment("a", 1.0, 1.0, logprob=-1.0), segment("b", 2.0, 2.0, logprob=-0.5)])
    assert WhisperASR(model=modele).transcribe("note.ogg").avg_logprob == pytest.approx(-0.75)


def test_sans_segment_texte_vide_et_pas_de_parole(faux_decodage):
    t = WhisperASR(model=FauxModele([], duree_apres_vad=0.0)).transcribe("silence.wav")
    assert (t.text, t.no_speech_prob, t.duration_s) == ("", 1.0, 0.0)


def test_segments_sans_texte_ignores(faux_decodage):
    modele = FauxModele([segment("  ", 0.0, 0.5), segment(" Tapez 801.", 0.5, 1.5)])
    assert WhisperASR(model=modele).transcribe("note.ogg").text == "Tapez 801."


def test_audio_long_tronque_a_la_duree_maximale(faux_decodage):
    faux_decodage.duree_s = SETTINGS.max_audio_s + 10
    modele = FauxModele([segment(" ok", 0.0, 1.0)])
    WhisperASR(model=modele).transcribe("long.ogg")
    assert modele.appels[0][0] == int(SETTINGS.max_audio_s * 16000)


def test_audio_court_transmis_en_entier(faux_decodage):
    modele = FauxModele([segment(" ok", 0.0, 1.0)])
    WhisperASR(model=modele).transcribe("court.ogg")
    assert modele.appels[0][0] == 3 * 16000


# ---- robustesse ------------------------------------------------------------------

TRANSCRIPT_VIDE = Transcript(text="", no_speech_prob=1.0)


@pytest.mark.parametrize("erreur", [FauxFichierAbsent(2, "No such file or directory"),
                                    FauxDonneesInvalides("Invalid data found when processing input")],
                         ids=["absent", "corrompu"])
def test_fichier_illisible_transcription_vide_sans_modele(faux_decodage, caplog, erreur):
    faux_decodage.erreur = erreur
    modele = FauxModele([segment(" ok", 0.0, 1.0)])
    assert WhisperASR(model=modele).transcribe("note.ogg") == TRANSCRIPT_VIDE
    assert modele.appels == [] and "audio illisible" in caplog.text


def test_audio_decode_vide_transcription_vide_sans_modele(faux_decodage, caplog):
    faux_decodage.duree_s = 0
    modele = FauxModele([segment(" ok", 0.0, 1.0)])
    assert WhisperASR(model=modele).transcribe("vide.ogg") == TRANSCRIPT_VIDE
    assert modele.appels == [] and "aucun échantillon" in caplog.text


@pytest.mark.parametrize("erreur", [ValueError("bug de décodage"), TypeError("bug d'appel")])
def test_erreur_logicielle_du_decodage_non_masquee(faux_decodage, erreur):
    faux_decodage.erreur = erreur  # pas une erreur ffmpeg : elle ne doit pas devenir un silence
    with pytest.raises(type(erreur)):
        WhisperASR(model=FauxModele()).transcribe("note.ogg")


def test_import_impossible_remonte(faux_decodage, monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)  # paquet absent ou installation cassée
    with pytest.raises(ImportError):
        WhisperASR(model=FauxModele()).transcribe("note.ogg")


class ModeleEnPanne(FauxModele):
    """panne gpu à l'appel, ou pendant l'itération des segments (faster-whisper décode à la demande)."""

    def __init__(self, differee):
        super().__init__([segment(" ok", 0.0, 1.0)])
        self.differee = differee

    def transcribe(self, audio, **options):
        if not self.differee:
            raise RuntimeError("CUDA failed with error out of memory")
        segments, info = super().transcribe(audio, **options)
        return self.puis_panne(segments), info

    @staticmethod
    def puis_panne(segments):
        yield from segments
        raise RuntimeError("CUDA failed with error out of memory")


@pytest.mark.parametrize("differee", [False, True], ids=["a_l_appel", "pendant_les_segments"])
def test_panne_du_modele_remonte(faux_decodage, differee):
    with pytest.raises(RuntimeError, match="CUDA"):
        WhisperASR(model=ModeleEnPanne(differee)).transcribe("note.ogg")


# ---- prompt métier ---------------------------------------------------------------

@pytest.mark.parametrize("prompt", [None, "Tapez 801 sur le clavier."])
def test_prompt_desactivable_ou_remplacable_sans_toucher_aux_options(faux_decodage, prompt):
    modele = FauxModele([segment(" ok", 0.0, 1.0)])
    WhisperASR(model=modele, prompt=prompt).transcribe("note.ogg")
    assert modele.appels[0][1] == {"initial_prompt": prompt, **QUATRE_OPTIONS}


def test_prompt_contient_les_exemples_du_plan():
    for terme in ("Woyofal", "804", "dafa"):
        assert terme in PROMPT_METIER


def mots(texte):
    """mots sans casse, sans accents (ñ devient n) et sans ponctuation."""
    decompose = unicodedata.normalize("NFD", texte.casefold())
    return set(re.findall(r"\w+", "".join(c for c in decompose if not unicodedata.combining(c))))


def chaines(valeur):
    """toutes les chaînes d'une structure json, clés exclues."""
    if isinstance(valeur, str):
        yield valeur
    elif isinstance(valeur, dict):
        for v in valeur.values():
            yield from chaines(v)
    elif isinstance(valeur, list):
        for v in valeur:
            yield from chaines(v)


def test_aucun_mot_du_prompt_n_est_invente():
    # fiches seulement (questions, réponses, exemples oraux), comme retrieval.py : sans note ni sources
    fiches = json.loads(SETTINGS.faq_path.read_text(encoding="utf-8"))["faq"]
    vocabulaire = set().union(*(mots(c) for c in chaines(fiches)))
    assert mots(PROMPT_METIER) - vocabulaire == set()


def test_mots_compares_sans_casse_accents_ni_ponctuation():
    assert mots("Ñaata kilowatt, moo ma des ?") == mots("ñaata KILOWATT moo-ma dés") == {
        "naata", "kilowatt", "moo", "ma", "des"}


def test_prompt_concis():
    # repère de relecture en caractères, distinct de la limite réelle de faster-whisper (223 jetons)
    assert len(PROMPT_METIER) < 300


def test_prompt_jamais_tronque_par_faster_whisper():
    # faster-whisper encode " " + prompt et garde 223 jetons ; un jeton couvre au moins un octet
    assert len(PROMPT_METIER.encode("utf-8")) <= 222


# ---- contrat avec le pipeline ----------------------------------------------------

class _Recherche:
    def search(self, query, k=3):
        return Match("Q05", "Comment connaître le crédit ?", "Tapez 801.", 0.95)


class _Synthese:
    def synthesize_stream(self, text):
        yield "phrase1.mp3"


def repondre(modele):
    pipeline = Pipeline(WhisperASR(model=modele), _Recherche(), _Synthese())
    *_, (_, reponse) = list(pipeline.run_stream("note.ogg"))
    return reponse


def test_pipeline_repond_a_une_question_transcrite(faux_decodage):
    r = repondre(FauxModele([segment(" Combien il me reste ?", 0.0, 1.5)], duree_apres_vad=1.5))
    assert r.status == "ok" and r.transcript.text == "Combien il me reste ?"


def test_pipeline_silence_donne_pas_entendu(faux_decodage):
    r = repondre(FauxModele([], duree_apres_vad=0.0))
    assert r.status == "no_speech" and r.text == MSG_NO_SPEECH


@pytest.mark.parametrize(("erreur", "duree_s"),
                         [(FauxDonneesInvalides("Invalid data found when processing input"), 3.0),
                          (None, 0.0)],
                         ids=["illisible", "vide"])
def test_pipeline_audio_illisible_ou_vide_donne_pas_entendu(faux_decodage, erreur, duree_s):
    faux_decodage.erreur, faux_decodage.duree_s = erreur, duree_s
    r = repondre(FauxModele([segment(" ok", 0.0, 1.0)]))
    assert r.status == "no_speech" and r.text == MSG_NO_SPEECH


@pytest.mark.parametrize("differee", [False, True], ids=["a_l_appel", "pendant_les_segments"])
def test_pipeline_panne_du_modele_donne_erreur(faux_decodage, differee):
    r = repondre(ModeleEnPanne(differee))
    assert r.status == "error" and r.text == MSG_ERROR


def test_pipeline_import_impossible_donne_erreur(faux_decodage, monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    r = repondre(FauxModele())
    assert r.status == "error" and r.text == MSG_ERROR
