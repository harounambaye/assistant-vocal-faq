"""Tests du TTS avec un faux edge_tts : sans réseau, sans audio réel, sans edge-tts installé."""
from __future__ import annotations

import asyncio
import re
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from faq_assistant import tts
from faq_assistant.config import ROOT, SETTINGS
from faq_assistant.pipeline import Pipeline
from faq_assistant.tts import EdgeTTS, cle_de_cache, decouper_en_phrases
from faq_assistant.types import Match, Transcript


@pytest.fixture
def faux_edge(monkeypatch):
    """remplace edge_tts ; enregistre les appels ; délais, pannes et attentes réglables par phrase."""
    etat = SimpleNamespace(appels=[], delais={}, pannes={}, panne_globale=None, attentes={}, signaux={})

    class Communicate:
        # mêmes paramètres et mêmes validations que edge_tts.Communicate (communicate.py, data_classes.py)
        def __init__(self, text, voice="en-US-EmmaMultilingualNeural", *, rate="+0%", volume="+0%",
                     pitch="+0Hz", boundary="SentenceBoundary", connector=None, proxy=None,
                     connect_timeout=10, receive_timeout=60):
            if re.match(r"^[+-]\d+%$", rate) is None:
                raise ValueError(f"Invalid rate '{rate}'.")
            if not isinstance(connect_timeout, int) or not isinstance(receive_timeout, int):
                raise TypeError("connect_timeout et receive_timeout doivent être des entiers")
            self.text = text
            etat.appels.append(SimpleNamespace(texte=text, voix=voice, debit=rate,
                                               delais=(connect_timeout, receive_timeout)))
            if text in etat.signaux:
                etat.signaux[text].set()

        async def save(self, audio_fname, metadata_fname=None):
            with open(audio_fname, "wb") as audio:  # comme edge-tts : écriture au fil de l'eau
                audio.write(self.text.encode("utf-8"))
                if self.text in etat.attentes:
                    assert etat.attentes[self.text].wait(2), "la phrase suivante n'a pas démarré en parallèle"
                await asyncio.sleep(etat.delais.get(self.text, 0))
                panne = etat.pannes.get(self.text, etat.panne_globale)
                if panne is not None:
                    raise panne

    module = ModuleType("edge_tts")
    module.Communicate = Communicate
    monkeypatch.setitem(sys.modules, "edge_tts", module)
    return etat


def contenus(chemins):
    return [Path(c).read_text(encoding="utf-8") for c in chemins]


# ---- découpage -------------------------------------------------------------------

@pytest.mark.parametrize(("texte", "attendu"), [
    ("Bonjour. Ça va ? Oui !", ["Bonjour.", "Ça va ?", "Oui !"]),
    ("Une seule phrase sans point final", ["Une seule phrase sans point final"]),
    ("Attendez… puis tapez.", ["Attendez…", "puis tapez."]),
    ("Attendez... puis tapez.", ["Attendez...", "puis tapez."]),
    ("Le message succès, puis accepté.", ["Le message succès, puis accepté."]),
    ("Première.\nDeuxième.", ["Première.", "Deuxième."]),
    ("  Espaces.   Multiples.  ", ["Espaces.", "Multiples."]),
    ("", []),
    ("   ", []),
])
def test_decoupage_en_phrases(texte, attendu):
    assert decouper_en_phrases(texte) == attendu


# ---- normalisation, ordre, parallélisme ------------------------------------------

def test_normalisation_appliquee_avant_le_decoupage(faux_edge, tmp_path):
    chemins = list(EdgeTTS(cache_dir=tmp_path).synthesize_stream(
        "Le tarif est de 136.49 francs. Tapez 804 puis Entrée."))
    assert contenus(chemins) == ["Le tarif est de cent trente-six virgule quarante-neuf francs.",
                                 "Tapez huit, zéro, quatre puis Entrée."]


def test_un_mp3_par_phrase_dans_l_ordre_meme_si_la_premiere_est_lente(faux_edge, tmp_path):
    faux_edge.delais["Un."] = 0.3
    chemins = list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Un. Deux. Trois."))
    assert contenus(chemins) == ["Un.", "Deux.", "Trois."]
    assert all(c.endswith(".mp3") for c in chemins)


def test_la_phrase_suivante_se_prepare_pendant_la_premiere(faux_edge, tmp_path):
    # la 1re phrase ne se termine que si la 2e a déjà démarré : impossible en séquentiel
    faux_edge.attentes["Un."] = faux_edge.signaux["Deux."] = threading.Event()
    assert contenus(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Un. Deux.")) == ["Un.", "Deux."]


def test_arret_de_la_lecture_sans_attendre_les_phrases_restantes(faux_edge, tmp_path):
    faux_edge.delais["Deux."] = 1.0
    flux = EdgeTTS(cache_dir=tmp_path).synthesize_stream("Un. Deux. Trois.")
    debut = time.perf_counter()
    assert contenus([next(flux)]) == ["Un."]
    flux.close()
    assert time.perf_counter() - debut < 0.8
    assert "Trois." not in [a.texte for a in faux_edge.appels]


def test_texte_vide_aucun_fichier_ni_appel(faux_edge, tmp_path):
    cache = tmp_path / "cache"
    assert list(EdgeTTS(cache_dir=cache).synthesize_stream("")) == []
    assert faux_edge.appels == [] and not cache.exists()


# ---- cache disque ----------------------------------------------------------------

def test_cle_de_cache_stable_et_sans_ambiguite():
    base = cle_de_cache("edge", "fr-FR-DeniseNeural", "+5%", "Bonjour.")
    assert re.fullmatch(r"[0-9a-f]{64}", base)
    assert base == cle_de_cache("edge", "fr-FR-DeniseNeural", "+5%", "Bonjour.")
    variantes = {cle_de_cache("gtts", "fr-FR-DeniseNeural", "+5%", "Bonjour."),
                 cle_de_cache("edge", "fr-FR-HenriNeural", "+5%", "Bonjour."),
                 cle_de_cache("edge", "fr-FR-DeniseNeural", "+0%", "Bonjour."),
                 cle_de_cache("edge", "fr-FR-DeniseNeural", "+5%", "Bonjour !")}
    assert len(variantes) == 4 and base not in variantes
    assert cle_de_cache("a", "b", "c", "d|e") != cle_de_cache("a", "b", "c|d", "e")


def test_le_cache_evite_une_seconde_synthese(faux_edge, tmp_path):
    premiers = list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Bonjour. Au revoir."))
    seconds = list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Bonjour. Au revoir."))
    assert seconds == premiers and len(faux_edge.appels) == 2


def test_autre_voix_ou_autre_debit_autre_fichier(faux_edge, tmp_path):
    def lire(voix, debit):
        return list(EdgeTTS(voice=voix, rate=debit, cache_dir=tmp_path).synthesize_stream("Oui."))

    denise = lire("fr-FR-DeniseNeural", "+5%")
    henri = lire("fr-FR-HenriNeural", "+5%")
    lent = lire("fr-FR-DeniseNeural", "-10%")
    assert len({*denise, *henri, *lent}) == 3
    assert [(a.voix, a.debit) for a in faux_edge.appels] == [
        ("fr-FR-DeniseNeural", "+5%"), ("fr-FR-HenriNeural", "+5%"), ("fr-FR-DeniseNeural", "-10%")]


def test_fichier_de_cache_vide_regenere(faux_edge, tmp_path):
    vide = tmp_path / f"{cle_de_cache('edge', SETTINGS.tts_voice, SETTINGS.tts_rate, 'Oui.')}.mp3"
    vide.write_bytes(b"")
    assert list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Oui.")) == [str(vide)]
    assert vide.read_text(encoding="utf-8") == "Oui." and len(faux_edge.appels) == 1


def test_fichier_partiel_jamais_mis_en_cache(faux_edge, tmp_path):
    faux_edge.pannes["Bonjour."] = ConnectionResetError("connexion coupée en pleine synthèse")
    with pytest.raises(ConnectionResetError):
        list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Bonjour."))
    assert list(tmp_path.iterdir()) == []  # ni mp3 tronqué, ni fichier temporaire


def test_dossier_de_cache_par_defaut_et_tts_cache_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("TTS_CACHE_DIR", raising=False)
    assert EdgeTTS().cache_dir == ROOT / ".cache" / "tts"
    monkeypatch.setenv("TTS_CACHE_DIR", str(tmp_path / "drive"))
    assert EdgeTTS().cache_dir == tmp_path / "drive"


# ---- edge tts : délais et erreurs ------------------------------------------------

def test_delai_maximal_par_phrase(faux_edge, tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "DELAI_EDGE_S", 0.1)
    faux_edge.delais["Bonjour."] = 5
    debut = time.perf_counter()
    with pytest.raises(asyncio.TimeoutError):
        list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Bonjour."))
    assert time.perf_counter() - debut < 2 and list(tmp_path.iterdir()) == []


def test_delais_entiers_transmis_a_edge_tts(faux_edge, tmp_path):
    list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Bonjour."))
    assert faux_edge.appels[0].delais == (4, 4)


def test_erreur_de_configuration_remonte(faux_edge, tmp_path):
    with pytest.raises(ValueError, match="Invalid rate"):
        list(EdgeTTS(rate="5%", cache_dir=tmp_path).synthesize_stream("Bonjour."))


# ---- contrat ---------------------------------------------------------------------

def test_constructeur_sans_argument_sans_import_ni_disque(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "edge_tts", None)  # edge-tts absent, comme dans la ci
    monkeypatch.setenv("TTS_CACHE_DIR", str(tmp_path / "cache"))
    moteur = EdgeTTS()
    assert (moteur.voice, moteur.rate) == (SETTINGS.tts_voice, SETTINGS.tts_rate)
    flux = moteur.synthesize_stream("Bonjour.")  # rien ne s'exécute avant la première lecture
    assert not (tmp_path / "cache").exists()
    with pytest.raises(ImportError):
        next(flux)


REPONSE = "Le kilowattheure coûte 136,49 francs en deuxième tranche. Tapez 804 pour vérifier."


class _ASR:
    def transcribe(self, audio_path):
        return Transcript(text="combien coûte le kilowattheure", duration_s=2.0)


class _Recherche:
    def search(self, query, k=3):
        return Match("Q23", "Combien coûte le kilowattheure ?", REPONSE, 0.95)


def test_pipeline_affiche_le_texte_brut_et_lit_le_texte_normalise(faux_edge, tmp_path):
    flux = list(Pipeline(_ASR(), _Recherche(), EdgeTTS(cache_dir=tmp_path)).run_stream("note.ogg"))
    chemins = [chemin for chemin, _ in flux if chemin is not None]
    reponse = flux[-1][1]
    assert reponse.status == "ok" and reponse.text == REPONSE  # l'écran garde les chiffres
    assert contenus(chemins) == ["Le kilowattheure coûte cent trente-six virgule quarante-neuf francs en "
                                 "deuxième tranche.", "Tapez huit, zéro, quatre pour vérifier."]
    assert not any(re.search(r"\d", a.texte) for a in faux_edge.appels)


def test_panne_edge_le_pipeline_affiche_le_texte_seul(faux_edge, tmp_path):
    faux_edge.panne_globale = OSError("réseau indisponible")
    flux = list(Pipeline(_ASR(), _Recherche(), EdgeTTS(cache_dir=tmp_path)).run_stream("note.ogg"))
    assert all(chemin is None for chemin, _ in flux)
    assert flux[-1][1].status == "ok" and flux[-1][1].text == REPONSE
