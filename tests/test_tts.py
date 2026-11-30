"""Tests du TTS avec de faux edge_tts, aiohttp et gtts : sans réseau, sans audio, sans paquet installé."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import socket
import subprocess
import sys
import textwrap
import threading
import time
import traceback
import warnings
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from faq_assistant import config, tts
from faq_assistant.config import ROOT, SETTINGS
from faq_assistant.pipeline import Pipeline
from faq_assistant.text_norm import normalize_for_tts
from faq_assistant.tts import CapaciteTTSIndisponible, EdgeTTS, cle_de_cache, decouper_en_phrases
from faq_assistant.types import Match, Transcript


@pytest.fixture(autouse=True)
def sans_pregeneration_auto(monkeypatch):
    """aucune pré-génération automatique en arrière-plan, sauf dans les tests qui la réactivent."""
    monkeypatch.setenv("TTS_PREGENERATION", "0")


@pytest.fixture(autouse=True)
def sans_cache_initial(monkeypatch):
    """aucun test ne lit le vrai data/tts_cache, même dans un sous-processus ; les tests du cache
    initial passent un dossier explicite ou retirent cette variable."""
    monkeypatch.setenv("TTS_CACHE_INITIAL", "0")


@pytest.fixture
def faux_edge(monkeypatch):
    """remplace edge_tts et aiohttp ; enregistre les appels ; délais, pannes et blocages par phrase."""
    etat = SimpleNamespace(appels=[], delais={}, pannes={}, panne_globale=None, erreur_constructeur=None,
                           attentes={}, signaux={}, fins={}, annulations={}, dns_bloque=None, pendant=None,
                           vides=set())
    exceptions = ModuleType("edge_tts.exceptions")
    exceptions.EdgeTTSException = type("EdgeTTSException", (Exception,), {})
    exceptions.NoAudioReceived = type("NoAudioReceived", (exceptions.EdgeTTSException,), {})
    exceptions.WebSocketError = type("WebSocketError", (exceptions.EdgeTTSException,), {})
    aiohttp = ModuleType("aiohttp")
    aiohttp.ClientError = type("ClientError", (Exception,), {})
    # comme aiohttp : ServerDisconnectedError n'est pas une OSError, ClientConnectorError en est une
    aiohttp.ServerDisconnectedError = type("ServerDisconnectedError", (aiohttp.ClientError,), {})
    aiohttp.ClientConnectorError = type("ClientConnectorError", (aiohttp.ClientError, OSError), {})
    etat.erreurs = {"OSError": OSError, "ConnectionResetError": ConnectionResetError,
                    "TimeoutError": TimeoutError,
                    "ServerDisconnectedError": aiohttp.ServerDisconnectedError,
                    "ClientConnectorError": aiohttp.ClientConnectorError,
                    "NoAudioReceived": exceptions.NoAudioReceived,
                    "WebSocketError": exceptions.WebSocketError}

    class Communicate:
        # mêmes paramètres et mêmes validations que edge_tts.Communicate (communicate.py, data_classes.py)
        def __init__(self, text, voice="en-US-EmmaMultilingualNeural", *, rate="+0%", volume="+0%",
                     pitch="+0Hz", boundary="SentenceBoundary", connector=None, proxy=None,
                     connect_timeout=10, receive_timeout=60):
            if etat.erreur_constructeur is not None:
                raise etat.erreur_constructeur
            for nom, valeur, motif in (("voice", voice, r"^[a-z]{2,}-[A-Z]{2,}-.+Neural$"),
                                       ("rate", rate, r"^[+-]\d+%$")):
                if re.match(motif, valeur) is None:
                    raise ValueError(f"Invalid {nom} '{valeur}'.")
            if not isinstance(connect_timeout, int) or not isinstance(receive_timeout, int):
                raise TypeError("connect_timeout must be int")
            self.texte = text
            etat.appels.append(SimpleNamespace(texte=text, voix=voice, debit=rate,
                                               delais=(connect_timeout, receive_timeout)))
            if text in etat.signaux:
                etat.signaux[text].set()

        async def stream(self):
            texte, moitie = self.texte, len(self.texte) // 2
            if texte in etat.vides:  # flux terminé sans aucun morceau audio ni erreur
                yield {"type": "SentenceBoundary", "offset": 0, "duration": 0, "text": texte}
                return
            try:
                yield {"type": "audio", "data": texte[:moitie].encode("utf-8")}
                yield {"type": "SentenceBoundary", "offset": 0, "duration": 0, "text": texte}
                if etat.pendant is not None:
                    etat.pendant()
                if texte in etat.attentes:
                    assert etat.attentes[texte].wait(2), "l'autre phrase n'a pas avancé en parallèle"
                if etat.dns_bloque is not None:  # comme aiohttp : getaddrinfo dans le pool de la boucle
                    await asyncio.get_running_loop().run_in_executor(None, etat.dns_bloque.wait, 5)
                await asyncio.sleep(etat.delais.get(texte, 0))
                panne = etat.pannes.get(texte, etat.panne_globale)
                if panne is not None:
                    raise panne
                yield {"type": "audio", "data": texte[moitie:].encode("utf-8")}
            except asyncio.CancelledError:
                if texte in etat.annulations:
                    etat.annulations[texte].set()
                raise
            if texte in etat.fins:
                etat.fins[texte].set()

    module = ModuleType("edge_tts")
    module.Communicate = Communicate
    module.exceptions = exceptions
    monkeypatch.setitem(sys.modules, "edge_tts", module)
    monkeypatch.setitem(sys.modules, "aiohttp", aiohttp)
    return etat


def parties_gtts(texte, tokenizer):
    """découpage de gTTS._tokenize : texte entier sous 100 caractères, sinon jetons puis coupe aux espaces."""
    if len(texte) <= 100:
        return [texte]
    jetons = tokenizer(texte) if tokenizer else re.split(r"(?<=[,.:;!?]) ", texte)  # défaut : chaque virgule
    return [partie for jeton in jetons for partie in textwrap.wrap(jeton, 100)]


@pytest.fixture
def faux_gtts(monkeypatch):
    """remplace gtts ; une requête http simulée par morceau, envoyée à la demande comme gTTS.stream."""
    etat = SimpleNamespace(appels=[], requetes=[], pannes={}, panne_a={}, panne_globale=None, blocage=None,
                           vides=set(), pendant=None)
    etat.gTTSError = type("gTTSError", (Exception,), {})

    class gTTS:
        def __init__(self, text, tld="com", lang="en", slow=False, lang_check=True,
                     pre_processor_funcs=None, tokenizer_func=None, timeout=None):
            assert text, "No text to speak"
            self.texte = text
            self.parties = parties_gtts(text, tokenizer_func)
            etat.appels.append(SimpleNamespace(texte=text, lang=lang, lang_check=lang_check, timeout=timeout,
                                               tokenizer=tokenizer_func))

        def stream(self):
            texte = self.texte
            for i, partie in enumerate(self.parties):
                etat.requetes.append((texte, i))
                if etat.pendant is not None:
                    etat.pendant()
                if etat.blocage is not None:
                    etat.blocage.wait(5)
                panne = etat.pannes.get(texte, etat.panne_globale)
                if panne is not None and i == etat.panne_a.get(texte, 0):
                    raise panne
                if texte not in etat.vides:
                    yield (f"[gtts] {partie}" if i == 0 else f" {partie}").encode("utf-8")

    module = ModuleType("gtts")
    module.gTTS = gTTS
    module.gTTSError = etat.gTTSError
    monkeypatch.setitem(sys.modules, "gtts", module)
    return etat


@pytest.fixture
def horloge(monkeypatch):
    """horloge simulée du disjoncteur : le temps n'avance que si le test le décide."""
    temps = SimpleNamespace(t=1000.0)
    monkeypatch.setattr(tts, "monotonic", lambda: temps.t)
    return temps


@pytest.fixture
def sans_edge(monkeypatch):
    monkeypatch.setitem(sys.modules, "edge_tts", None)


def contenus(chemins):
    return [Path(c).read_text(encoding="utf-8") for c in chemins]


def lu_par_gtts(phrase):
    return f"[gtts] {phrase}"


def cle_edge(phrase):
    return cle_de_cache("edge", SETTINGS.tts_voice, SETTINGS.tts_rate, phrase)


def cle_gtts(phrase):
    return cle_de_cache("gtts", "fr", "", phrase)


def fils_nouveaux(nom, avant):
    return [fil for fil in threading.enumerate() if fil.name == nom and fil not in avant]


LONGUE = "Le compteur " + "affiche le solde restant " * 10 + "jusqu'à la prochaine recharge."
NUMERO_LONG = ("Appelez le service client au trente-trois, huit, zéro, zéro, zéro, zéro, un, deux, trois, "
               "quatre, cinq, six, sept, huit, neuf, puis patientez.")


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
    faux_edge.delais["Deux."] = faux_edge.delais["Trois."] = 1.0
    flux = EdgeTTS(cache_dir=tmp_path).synthesize_stream("Un. Deux. Trois. Quatre.")
    debut = time.perf_counter()
    assert contenus([next(flux)]) == ["Un."]
    flux.close()
    assert time.perf_counter() - debut < 0.8
    time.sleep(0.1)
    assert "Quatre." not in [a.texte for a in faux_edge.appels]  # lancée seulement après « deux », jamais lue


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
    vide = tmp_path / f"{cle_edge('Oui.')}.mp3"
    vide.write_bytes(b"")
    assert list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Oui.")) == [str(vide)]
    assert vide.read_text(encoding="utf-8") == "Oui." and len(faux_edge.appels) == 1


def test_dossier_de_cache_par_defaut_et_tts_cache_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("TTS_CACHE_DIR", raising=False)
    assert EdgeTTS().cache_dir == ROOT / ".cache" / "tts"
    monkeypatch.setenv("TTS_CACHE_DIR", str(tmp_path / "drive"))
    assert EdgeTTS().cache_dir == tmp_path / "drive"


def test_panne_edge_en_pleine_synthese_aucun_fichier_edge(faux_edge, faux_gtts, tmp_path):
    faux_edge.pannes["Bonjour."] = ConnectionResetError("connexion coupée en pleine synthèse")
    assert contenus(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Bonjour.")) == [lu_par_gtts("Bonjour.")]
    assert [p.name for p in tmp_path.iterdir()] == [f"{cle_gtts('Bonjour.')}.mp3"]  # ni edge, ni .part


def test_panne_gtts_en_pleine_synthese_aucun_fichier(faux_gtts, sans_edge, tmp_path):
    faux_gtts.pannes[LONGUE], faux_gtts.panne_a[LONGUE] = faux_gtts.gTTSError("coupure"), 1
    with pytest.raises(faux_gtts.gTTSError):
        list(EdgeTTS(cache_dir=tmp_path).synthesize_stream(LONGUE))
    assert faux_gtts.requetes == [(LONGUE, 0), (LONGUE, 1)] and list(tmp_path.iterdir()) == []


def test_audio_gtts_reutilise_tant_qu_edge_reste_en_panne(faux_edge, faux_gtts, tmp_path, horloge):
    faux_edge.panne_globale = OSError("réseau coupé")
    moteur = EdgeTTS(cache_dir=tmp_path)
    premiers = list(moteur.synthesize_stream("Bonjour."))
    assert list(moteur.synthesize_stream("Bonjour.")) == premiers
    assert len(faux_gtts.appels) == 1 and len(faux_edge.appels) == 1


def test_edge_prefere_au_cache_gtts_quand_il_revient(faux_edge, faux_gtts, tmp_path, horloge):
    faux_edge.panne_globale = OSError("réseau coupé")
    moteur = EdgeTTS(cache_dir=tmp_path)
    assert contenus(moteur.synthesize_stream("Bonjour.")) == [lu_par_gtts("Bonjour.")]
    faux_edge.panne_globale = None
    horloge.t += tts.PAUSE_EDGE_S
    assert contenus(moteur.synthesize_stream("Bonjour.")) == ["Bonjour."]


# ---- classement des erreurs d'edge -----------------------------------------------

@pytest.mark.parametrize("nom", ["OSError", "ConnectionResetError", "TimeoutError", "ServerDisconnectedError",
                                 "ClientConnectorError", "NoAudioReceived", "WebSocketError"])
def test_panne_edge_repli_gtts_et_disjoncteur(faux_edge, faux_gtts, tmp_path, horloge, nom):
    faux_edge.panne_globale = faux_edge.erreurs[nom]("panne simulée")
    moteur = EdgeTTS(cache_dir=tmp_path)
    assert contenus(moteur.synthesize_stream("Bonjour.")) == [lu_par_gtts("Bonjour.")]
    assert contenus(moteur.synthesize_stream("Encore.")) == [lu_par_gtts("Encore.")]
    assert [a.texte for a in faux_edge.appels] == ["Bonjour."]  # disjoncteur ouvert : edge non réessayé


def test_edge_absent_repli_gtts(faux_gtts, sans_edge, tmp_path):
    assert contenus(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Bonjour.")) == [lu_par_gtts("Bonjour.")]


@pytest.mark.parametrize(("voix", "debit"), [("fr-FR-DeniseNeural", "5%"), ("Denise", "+5%")])
def test_voix_ou_debit_invalide_repli_gtts_et_erreur_journalisee(faux_edge, faux_gtts, tmp_path, caplog,
                                                                 voix, debit):
    caplog.set_level(logging.ERROR, logger="faq_assistant.tts")
    moteur = EdgeTTS(voice=voix, rate=debit, cache_dir=tmp_path)
    assert contenus(moteur.synthesize_stream("Bonjour.")) == [lu_par_gtts("Bonjour.")]
    erreurs = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(erreurs) == 1 and "configuration edge invalide" in erreurs[0]
    assert faux_edge.appels == []


def test_typeerror_du_constructeur_remonte_sans_repli(faux_edge, faux_gtts, tmp_path):
    faux_edge.erreur_constructeur = TypeError("connector must be aiohttp.BaseConnector")
    moteur = EdgeTTS(cache_dir=tmp_path)
    with pytest.raises(TypeError, match="connector"):
        list(moteur.synthesize_stream("Bonjour."))
    faux_edge.erreur_constructeur = None
    assert contenus(moteur.synthesize_stream("Bonjour.")) == ["Bonjour."]  # disjoncteur resté fermé
    assert faux_gtts.appels == []


@pytest.mark.parametrize("erreur", [ValueError("inattendue"), TypeError("inattendue"), KeyError("data")],
                         ids=["ValueError", "TypeError", "KeyError"])
def test_erreur_inattendue_pendant_la_synthese_remonte_sans_repli(faux_edge, faux_gtts, tmp_path, erreur):
    faux_edge.pannes["Bonjour."] = erreur
    moteur = EdgeTTS(cache_dir=tmp_path)
    with pytest.raises(type(erreur)):
        list(moteur.synthesize_stream("Bonjour."))
    del faux_edge.pannes["Bonjour."]
    assert contenus(moteur.synthesize_stream("Bonjour.")) == ["Bonjour."]  # disjoncteur resté fermé
    assert faux_gtts.appels == []


# ---- délais et fils de synthèse --------------------------------------------------

def test_delais_entiers_transmis_a_edge_tts(faux_edge, tmp_path):
    list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Bonjour."))
    assert faux_edge.appels[0].delais == (4, 4)


def test_edge_lent_repli_gtts_dans_le_delai_et_reseau_coupe(faux_edge, faux_gtts, tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "DELAI_EDGE_S", 0.2)
    faux_edge.delais["Bonjour."] = 5
    annulee = faux_edge.annulations["Bonjour."] = threading.Event()
    debut = time.perf_counter()
    assert contenus(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Bonjour.")) == [lu_par_gtts("Bonjour.")]
    assert time.perf_counter() - debut < 1.5
    assert annulee.wait(2)  # wait_for a coupé le flux : le fil ne traîne pas 5 s


def test_dns_bloque_le_pipeline_n_attend_pas_le_fil_edge(faux_edge, faux_gtts, tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "DELAI_EDGE_S", 0.2)
    dns = faux_edge.dns_bloque = threading.Event()  # résolution qui ne répond pas avant la fin du test
    moteur = EdgeTTS(cache_dir=tmp_path)
    avant, bloques = set(threading.enumerate()), []
    try:
        debut = time.perf_counter()
        flux = lancer_pipeline(moteur)
        duree = time.perf_counter() - debut
        bloques = fils_nouveaux("tts-edge", avant)
        assert duree < 1.5 and bloques and all(f.is_alive() for f in bloques)  # fils edge encore bloqués
        assert contenus(c for c, _ in flux if c is not None) == [lu_par_gtts(PHRASE_1), lu_par_gtts(PHRASE_2)]
        assert flux[-1][1].status == "ok" and flux[-1][1].text == REPONSE
    finally:
        dns.set()
    for fil in bloques:
        fil.join(5)
    assert not any(f.is_alive() for f in bloques)
    # fils terminés : aucun mp3 edge ni .part écrit après coup, et toutes les places sont rendues
    attendus = sorted(f"{cle_gtts(p)}.mp3" for p in (PHRASE_1, PHRASE_2))
    assert sorted(p.name for p in tmp_path.iterdir()) == attendus
    assert all(moteur._places.acquire(blocking=False) for _ in range(tts.MAX_FILS_SYNTHESE))


def test_fil_gtts_abandonne_n_ecrit_jamais_dans_le_cache(faux_gtts, sans_edge, tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "DELAI_GTTS_S", 0.2)
    bloque = faux_gtts.blocage = threading.Event()  # la requête n'aboutit qu'après l'abandon
    avant, abandonnes = set(threading.enumerate()), []
    try:
        debut = time.perf_counter()
        with pytest.raises(TimeoutError, match="pas de réponse"):
            list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Bonjour."))
        assert time.perf_counter() - debut < 1.5
        abandonnes = fils_nouveaux("tts-gtts", avant)
    finally:
        bloque.set()
    for fil in abandonnes:
        fil.join(2)
    assert len(abandonnes) == 1 and not abandonnes[0].is_alive()
    assert list(tmp_path.iterdir()) == []  # ni mp3 ni .part, même une fois la requête aboutie


def test_aucune_requete_gtts_apres_l_abandon(faux_gtts, sans_edge, tmp_path, monkeypatch):
    assert len(parties_gtts(LONGUE, lambda texte: [texte])) == 3
    monkeypatch.setattr(tts, "DELAI_GTTS_S", 0.2)
    bloque = faux_gtts.blocage = threading.Event()
    avant, abandonnes = set(threading.enumerate()), []
    try:
        with pytest.raises(TimeoutError):
            list(EdgeTTS(cache_dir=tmp_path).synthesize_stream(LONGUE))
        abandonnes = fils_nouveaux("tts-gtts", avant)
    finally:
        bloque.set()
    for fil in abandonnes:
        fil.join(2)
    assert faux_gtts.requetes == [(LONGUE, 0)]  # trois morceaux prévus, une seule requête envoyée


def test_plafond_de_fils_et_places_rendues_a_leur_fin_reelle(faux_gtts, sans_edge, tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "DELAI_GTTS_S", 0.1)
    monkeypatch.setattr(tts, "MAX_FILS_SYNTHESE", 2)
    moteur = EdgeTTS(cache_dir=tmp_path)
    bloque = faux_gtts.blocage = threading.Event()
    avant, abandonnes = set(threading.enumerate()), []
    try:
        for texte in ("Un.", "Deux."):
            with pytest.raises(TimeoutError, match="pas de réponse"):
                list(moteur.synthesize_stream(texte))
        abandonnes = fils_nouveaux("tts-gtts", avant)
        with pytest.raises(CapaciteTTSIndisponible, match="encore en cours"):  # échec immédiat, sans fil
            list(moteur.synthesize_stream("Trois."))
        assert [texte for texte, _ in faux_gtts.requetes] == ["Un.", "Deux."]
        assert len(abandonnes) == 2 and all(f.is_alive() for f in abandonnes)
    finally:
        bloque.set()
    for fil in abandonnes:
        fil.join(2)
    assert contenus(moteur.synthesize_stream("Quatre.")) == [lu_par_gtts("Quatre.")]  # places rendues


class ArretBrutal(BaseException):
    """hors Exception, comme SystemExit ou asyncio.CancelledError."""


def cadres(erreur):
    return [cadre.name for cadre in traceback.extract_tb(erreur.__traceback__)]


@pytest.mark.parametrize("erreur", [ArretBrutal("arrêt"), SystemExit(3), asyncio.CancelledError()],
                         ids=["BaseException", "SystemExit", "CancelledError"])
def test_base_exception_du_fil_jamais_masquee_et_place_rendue(tmp_path, erreur):
    moteur = EdgeTTS(cache_dir=tmp_path)

    def synthese(abandon):
        raise erreur

    with pytest.raises(tts.SyntheseInterrompue, match=type(erreur).__name__) as interruption:
        moteur._dans_un_fil(synthese, 1.0, "essai")
    assert interruption.value.__cause__ is erreur  # l'exception d'origine, pas une IndexError
    assert "synthese" in cadres(erreur)  # avec sa trace dans le fil de synthèse
    assert all(moteur._places.acquire(blocking=False) for _ in range(tts.MAX_FILS_SYNTHESE))  # place rendue


def test_exception_du_fil_relancee_telle_quelle_avec_sa_trace(tmp_path):
    moteur = EdgeTTS(cache_dir=tmp_path)
    erreur = KeyError("data")

    def synthese(abandon):
        raise erreur

    with pytest.raises(KeyError) as relancee:
        moteur._dans_un_fil(synthese, 1.0, "essai")
    assert relancee.value is erreur and "synthese" in cadres(relancee.value)
    assert all(moteur._places.acquire(blocking=False) for _ in range(tts.MAX_FILS_SYNTHESE))


def test_annulation_dans_le_fil_edge_texte_seul_sans_masquer_la_cause(faux_edge, faux_gtts, tmp_path, caplog):
    (tmp_path / f"{cle_edge(PHRASE_2)}.mp3").write_bytes(PHRASE_2.encode("utf-8"))  # seule la 1re va à edge
    faux_edge.pannes[PHRASE_1] = asyncio.CancelledError()
    moteur = EdgeTTS(cache_dir=tmp_path)
    flux = lancer_pipeline(moteur)
    assert all(chemin is None for chemin, _ in flux)  # texte seul, la réponse n'échoue pas
    assert flux[-1][1].status == "ok" and flux[-1][1].text == REPONSE
    journalisees = [r.exc_info[1] for r in caplog.records if r.exc_info]
    assert len(journalisees) == 1 and isinstance(journalisees[0], tts.SyntheseInterrompue)
    assert isinstance(journalisees[0].__cause__, asyncio.CancelledError)  # cause visible dans le journal
    assert faux_gtts.appels == [] and moteur._edge_autorise()  # erreur inattendue : ni repli, ni disjoncteur
    assert all(moteur._places.acquire(blocking=False) for _ in range(tts.MAX_FILS_SYNTHESE))


def test_parametres_gtts(faux_gtts, sans_edge, tmp_path):
    list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Bonjour."))
    appel = faux_gtts.appels[0]
    assert (appel.lang, appel.lang_check, appel.timeout) == ("fr", False, 4.0)
    assert appel.tokenizer("un, deux, trois") == ["un, deux, trois"]


def test_gtts_coupe_aux_espaces_et_non_a_chaque_virgule(faux_gtts, sans_edge, tmp_path):
    assert len(parties_gtts(NUMERO_LONG, None)) > 10  # découpage par défaut de gtts : un morceau par virgule
    assert contenus(EdgeTTS(cache_dir=tmp_path).synthesize_stream(NUMERO_LONG)) == [lu_par_gtts(NUMERO_LONG)]
    assert len(faux_gtts.requetes) == 2


def test_audio_gtts_vide_refuse(faux_gtts, sans_edge, tmp_path):
    faux_gtts.vides.add("Bonjour.")
    with pytest.raises(RuntimeError, match="aucun audio"):
        list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Bonjour."))
    assert list(tmp_path.iterdir()) == []


def test_deux_moteurs_en_panne_l_erreur_remonte_sans_fichier(faux_edge, faux_gtts, tmp_path):
    faux_edge.panne_globale = OSError("réseau coupé")
    faux_gtts.panne_globale = faux_gtts.gTTSError("Failed to connect")
    with pytest.raises(faux_gtts.gTTSError):
        list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Bonjour."))
    assert list(tmp_path.iterdir()) == []


def test_audio_edge_vide_jamais_mis_en_cache_repli_gtts(faux_edge, faux_gtts, tmp_path, horloge):
    faux_edge.vides.add("Bonjour.")
    moteur = EdgeTTS(cache_dir=tmp_path)
    assert contenus(moteur.synthesize_stream("Bonjour.")) == [lu_par_gtts("Bonjour.")]
    assert [p.name for p in tmp_path.iterdir()] == [f"{cle_gtts('Bonjour.')}.mp3"]  # aucun mp3 edge vide
    assert not moteur._edge_autorise()  # traité comme NoAudioReceived : panne du service


def test_audio_edge_vide_et_gtts_en_panne_aucun_fichier(faux_edge, faux_gtts, tmp_path):
    faux_edge.vides.add("Bonjour.")
    faux_gtts.panne_globale = faux_gtts.gTTSError("Failed to connect")
    with pytest.raises(faux_gtts.gTTSError):
        list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Bonjour."))
    assert list(tmp_path.iterdir()) == []


# ---- saturation de nos places : jamais une panne d'edge --------------------------

def occuper_toutes_les_places(moteur):
    assert all(moteur._places.acquire(blocking=False) for _ in range(tts.MAX_FILS_SYNTHESE))


def test_saturation_texte_seul_sans_ouvrir_le_disjoncteur(faux_edge, faux_gtts, tmp_path, horloge, caplog):
    caplog.set_level(logging.WARNING, logger="faq_assistant.tts")
    moteur = EdgeTTS(cache_dir=tmp_path)
    occuper_toutes_les_places(moteur)
    with pytest.raises(CapaciteTTSIndisponible):
        list(moteur.synthesize_stream("Bonjour."))
    assert moteur._edge_autorise()  # disjoncteur resté fermé
    assert not any("edge indisponible" in r.getMessage() for r in caplog.records)
    assert faux_gtts.requetes == [] and list(tmp_path.iterdir()) == []
    for _ in range(tts.MAX_FILS_SYNTHESE):
        moteur._places.release()
    assert contenus(moteur.synthesize_stream("Bonjour.")) == ["Bonjour."]  # edge aussitôt réessayé


def test_saturation_audio_gtts_en_cache_servi_sans_ouvrir_le_disjoncteur(faux_edge, faux_gtts, tmp_path,
                                                                         horloge):
    (tmp_path / f"{cle_gtts('Bonjour.')}.mp3").write_bytes(lu_par_gtts("Bonjour.").encode("utf-8"))
    moteur = EdgeTTS(cache_dir=tmp_path)
    occuper_toutes_les_places(moteur)
    assert contenus(moteur.synthesize_stream("Bonjour.")) == [lu_par_gtts("Bonjour.")]  # repli sûr
    assert moteur._edge_autorise() and faux_gtts.appels == []


def test_saturation_le_pipeline_affiche_le_texte_seul(faux_edge, faux_gtts, tmp_path, horloge):
    moteur = EdgeTTS(cache_dir=tmp_path)
    occuper_toutes_les_places(moteur)
    flux = lancer_pipeline(moteur)
    assert all(chemin is None for chemin, _ in flux)
    assert flux[-1][1].status == "ok" and flux[-1][1].text == REPONSE
    assert moteur._edge_autorise()


def test_reponses_simultanees_saturees_le_disjoncteur_reste_ferme(faux_edge, faux_gtts, tmp_path, horloge,
                                                                  monkeypatch):
    monkeypatch.setattr(tts, "MAX_FILS_SYNTHESE", 2)
    moteur = EdgeTTS(cache_dir=tmp_path)
    libere = faux_edge.attentes["Un."] = faux_edge.attentes["Deux."] = threading.Event()
    demarrees, places_prises = [], threading.Event()

    def pendant():  # appelé dans le flux edge, donc une fois la place prise
        demarrees.append(1)
        if len(demarrees) == 2:
            places_prises.set()

    faux_edge.pendant = pendant
    resultats = {}

    def repondre(texte):
        resultats[texte] = contenus(moteur.synthesize_stream(texte))

    fils = [threading.Thread(target=repondre, args=(texte,)) for texte in ("Un.", "Deux.")]
    try:
        for fil in fils:
            fil.start()
        assert places_prises.wait(2)  # deux synthèses edge saines occupent les deux places
        with pytest.raises(CapaciteTTSIndisponible):
            list(moteur.synthesize_stream("Trois."))
        assert moteur._edge_autorise()  # saturation : disjoncteur jamais ouvert
    finally:
        libere.set()
    for fil in fils:
        fil.join(5)
    assert resultats == {"Un.": ["Un."], "Deux.": ["Deux."]}
    assert contenus(moteur.synthesize_stream("Trois.")) == ["Trois."]


# ---- disjoncteur : verrou et accès concurrents -----------------------------------

def test_le_disjoncteur_passe_par_le_verrou(tmp_path):
    moteur = EdgeTTS(cache_dir=tmp_path)
    for operation in (moteur._edge_autorise, moteur._couper_edge):
        with moteur._verrou_disjoncteur:
            fil = threading.Thread(target=operation)
            fil.start()
            fil.join(0.2)
            assert fil.is_alive()  # bloqué tant que le verrou est tenu
        fil.join(2)
        assert not fil.is_alive()


def test_ouvertures_concurrentes_une_seule_ouverture(tmp_path, horloge):
    moteur = EdgeTTS(cache_dir=tmp_path)
    depart, ouvertures = threading.Barrier(16), []

    def ouvrir():
        depart.wait()
        ouvertures.append(moteur._couper_edge())

    fils = [threading.Thread(target=ouvrir) for _ in range(16)]
    for fil in fils:
        fil.start()
    for fil in fils:
        fil.join(2)
    assert len(ouvertures) == 16 and ouvertures.count(True) == 1
    assert not moteur._edge_autorise()
    horloge.t += tts.PAUSE_EDGE_S
    assert moteur._edge_autorise()


def test_verrou_libre_pendant_les_syntheses(faux_edge, faux_gtts, tmp_path):
    moteur = EdgeTTS(cache_dir=tmp_path)
    tenu = []
    faux_edge.pendant = faux_gtts.pendant = lambda: tenu.append(moteur._verrou_disjoncteur.locked())
    faux_edge.panne_globale = OSError("réseau coupé")
    assert contenus(moteur.synthesize_stream("Bonjour.")) == [lu_par_gtts("Bonjour.")]
    assert tenu == [False, False]  # pendant la synthèse edge, puis pendant la synthèse gtts


def test_reponses_concurrentes_sur_une_instance_partagee(faux_edge, faux_gtts, tmp_path, horloge, caplog):
    caplog.set_level(logging.DEBUG, logger="faq_assistant.tts")
    faux_edge.panne_globale = OSError("réseau coupé")
    textes = [f"Réponse {rang}." for rang in ("un", "deux", "trois", "quatre", "cinq", "six")]
    faux_edge.delais = dict.fromkeys(textes, 0.05)  # les essais edge se chevauchent avant la première panne
    moteur = EdgeTTS(cache_dir=tmp_path)
    depart, resultats = threading.Barrier(len(textes)), {}

    def repondre(texte):
        depart.wait()
        resultats[texte] = contenus(moteur.synthesize_stream(texte))

    fils = [threading.Thread(target=repondre, args=(texte,)) for texte in textes]
    for fil in fils:
        fil.start()
    for fil in fils:
        fil.join(5)
    assert resultats == {texte: [lu_par_gtts(texte)] for texte in textes}
    avertissements = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len([m for m in avertissements if "edge indisponible" in m]) == 1  # une seule ouverture


# ---- disjoncteur : durée ---------------------------------------------------------

def test_disjoncteur_edge_non_retente_avant_60_s(faux_edge, faux_gtts, tmp_path, horloge):
    faux_edge.pannes["Un."] = OSError("réseau coupé")
    moteur = EdgeTTS(cache_dir=tmp_path)
    list(moteur.synthesize_stream("Un."))
    horloge.t += tts.PAUSE_EDGE_S - 0.1
    assert contenus(moteur.synthesize_stream("Deux.")) == [lu_par_gtts("Deux.")]
    assert [a.texte for a in faux_edge.appels] == ["Un."]


def test_disjoncteur_edge_retente_apres_60_s(faux_edge, faux_gtts, tmp_path, horloge):
    faux_edge.pannes["Un."] = OSError("réseau coupé")
    moteur = EdgeTTS(cache_dir=tmp_path)
    list(moteur.synthesize_stream("Un."))
    horloge.t += tts.PAUSE_EDGE_S
    assert contenus(moteur.synthesize_stream("Deux.")) == ["Deux."]


def test_nouvel_echec_au_reessai_rouvre_le_disjoncteur(faux_edge, faux_gtts, tmp_path, horloge):
    faux_edge.panne_globale = OSError("réseau coupé")
    moteur = EdgeTTS(cache_dir=tmp_path)
    list(moteur.synthesize_stream("Un."))
    horloge.t += tts.PAUSE_EDGE_S
    list(moteur.synthesize_stream("Deux."))  # réessai raté : nouvelle pause de 60 s
    horloge.t += tts.PAUSE_EDGE_S - 0.1
    list(moteur.synthesize_stream("Trois."))
    assert [a.texte for a in faux_edge.appels] == ["Un.", "Deux."]
    horloge.t += 0.1
    faux_edge.panne_globale = None
    assert contenus(moteur.synthesize_stream("Quatre.")) == ["Quatre."]


def test_cache_edge_servi_disjoncteur_ouvert_et_reseau_coupe(faux_edge, faux_gtts, tmp_path, horloge):
    premiers = list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Bonjour. Au revoir."))  # pré-générés
    faux_edge.panne_globale = OSError("hors ligne")
    faux_gtts.panne_globale = faux_gtts.gTTSError("hors ligne")
    hors_ligne = EdgeTTS(cache_dir=tmp_path)
    hors_ligne._couper_edge()
    assert list(hors_ligne.synthesize_stream("Bonjour. Au revoir.")) == premiers
    assert len(faux_edge.appels) == 2 and faux_gtts.appels == []


# ---- une seule voix par réponse --------------------------------------------------

def test_apres_la_bascule_les_phrases_suivantes_restent_sur_gtts(faux_edge, faux_gtts, tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "PAUSE_EDGE_S", 0.0)  # disjoncteur neutralisé : seule la règle d-t2 joue
    faux_edge.pannes["Un."] = OSError("réseau coupé")
    chemins = list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Un. Deux. Trois. Quatre."))
    assert contenus(chemins) == [lu_par_gtts(p) for p in ("Un.", "Deux.", "Trois.", "Quatre.")]
    assert not {"Trois.", "Quatre."} & {a.texte for a in faux_edge.appels}


def test_phrase_prete_en_edge_apres_une_phrase_gtts_refaite_en_gtts(faux_edge, faux_gtts, tmp_path):
    faux_edge.pannes["Un."] = OSError("réseau coupé")
    faux_edge.attentes["Un."] = faux_edge.fins["Deux."] = threading.Event()  # « un » échoue après « deux »
    chemins = list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Un. Deux."))
    assert contenus(chemins) == [lu_par_gtts("Un."), lu_par_gtts("Deux.")]
    assert (tmp_path / f"{cle_edge('Deux.')}.mp3").read_text(encoding="utf-8") == "Deux."  # gardée en cache


def test_phrases_deja_lues_en_edge_conservees(faux_edge, faux_gtts, tmp_path):
    faux_edge.pannes["Deux."] = OSError("réseau coupé")
    chemins = list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Un. Deux. Trois."))
    assert contenus(chemins) == ["Un.", lu_par_gtts("Deux."), lu_par_gtts("Trois.")]


# ---- contrat ---------------------------------------------------------------------

def test_constructeur_sans_argument_sans_import_ni_disque(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "edge_tts", None)  # ni edge-tts ni gtts, comme dans la ci
    monkeypatch.setitem(sys.modules, "gtts", None)
    monkeypatch.setenv("TTS_CACHE_DIR", str(tmp_path / "cache"))
    moteur = EdgeTTS()
    assert (moteur.voice, moteur.rate) == (SETTINGS.tts_voice, SETTINGS.tts_rate)
    flux = moteur.synthesize_stream("Bonjour.")  # rien ne s'exécute avant la première lecture
    assert not (tmp_path / "cache").exists()
    with pytest.raises(ImportError):
        next(flux)


# ---- pipeline réel ---------------------------------------------------------------

REPONSE = "Le kilowattheure coûte 136,49 francs en deuxième tranche. Tapez 804 pour vérifier."
PHRASE_1 = "Le kilowattheure coûte cent trente-six virgule quarante-neuf francs en deuxième tranche."
PHRASE_2 = "Tapez huit, zéro, quatre pour vérifier."


class _ASR:
    def transcribe(self, audio_path):
        return Transcript(text="combien coûte le kilowattheure", duration_s=2.0)


class _Recherche:
    def search(self, query, k=3):
        return Match("Q23", "Combien coûte le kilowattheure ?", REPONSE, 0.95)


def lancer_pipeline(moteur):
    return list(Pipeline(_ASR(), _Recherche(), moteur).run_stream("note.ogg"))


def test_pipeline_affiche_le_texte_brut_et_lit_le_texte_normalise(faux_edge, tmp_path):
    flux = lancer_pipeline(EdgeTTS(cache_dir=tmp_path))
    reponse = flux[-1][1]
    assert reponse.status == "ok" and reponse.text == REPONSE  # l'écran garde les chiffres
    assert contenus(c for c, _ in flux if c is not None) == [PHRASE_1, PHRASE_2]
    assert not any(re.search(r"\d", a.texte) for a in faux_edge.appels)


def test_edge_en_panne_le_pipeline_lit_la_reponse_avec_gtts(faux_edge, faux_gtts, tmp_path):
    faux_edge.panne_globale = OSError("réseau indisponible")
    flux = lancer_pipeline(EdgeTTS(cache_dir=tmp_path))
    assert contenus(c for c, _ in flux if c is not None) == [lu_par_gtts(PHRASE_1), lu_par_gtts(PHRASE_2)]
    assert flux[-1][1].status == "ok" and flux[-1][1].text == REPONSE


def test_deux_moteurs_en_panne_le_pipeline_affiche_le_texte_seul(faux_edge, faux_gtts, tmp_path):
    faux_edge.panne_globale = OSError("réseau indisponible")
    faux_gtts.panne_globale = faux_gtts.gTTSError("Failed to connect")
    flux = lancer_pipeline(EdgeTTS(cache_dir=tmp_path))
    assert all(chemin is None for chemin, _ in flux)
    assert flux[-1][1].status == "ok" and flux[-1][1].text == REPONSE


def test_panne_des_deux_moteurs_en_milieu_de_reponse(faux_edge, faux_gtts, tmp_path):
    faux_edge.pannes[PHRASE_2] = OSError("réseau coupé")
    faux_gtts.panne_globale = faux_gtts.gTTSError("Failed to connect")
    flux = lancer_pipeline(EdgeTTS(cache_dir=tmp_path))
    assert contenus(c for c, _ in flux if c is not None) == [PHRASE_1]  # 1re phrase lue, puis texte seul
    assert flux[0][0] is not None and flux[-1][1].status == "ok" and flux[-1][1].text == REPONSE


# ---- pré-génération --------------------------------------------------------------

SOURCES = [f"Q{i:02d}" for i in range(1, 31)] + ["MSG_ERROR", "MSG_NO_SPEECH", "MSG_UNKNOWN", "MSG_URGENT"]
Bilan = tts.BilanPregeneration


def phrases_de(texte):
    """phrases lues pour un texte affiché, calculées sans passer par tts."""
    return decouper_en_phrases(normalize_for_tts(texte))


def toutes_les_phrases():
    return list(dict.fromkeys(p for _, texte in tts.textes_a_pregenerer() for p in phrases_de(texte)))


def sans_aucun_moteur(monkeypatch):
    """ni edge-tts ni gtts : toute phrase absente du cache ferait échouer la lecture."""
    monkeypatch.setitem(sys.modules, "edge_tts", None)
    monkeypatch.setitem(sys.modules, "gtts", None)


def vieillir(chemin, age_s):
    os.utime(chemin, (time.time() - age_s,) * 2)


def test_textes_a_pregenerer_30_reponses_puis_4_messages_depuis_leurs_sources():
    textes = tts.textes_a_pregenerer()
    faq = json.loads((ROOT / "data" / "faq_senelec_woyofal.json").read_text(encoding="utf-8"))["faq"]
    assert [source for source, _ in textes] == SOURCES
    assert textes[:30] == [(fiche["id"], fiche["reponse"]) for fiche in faq]  # mot pour mot, comme retrieval
    messages = {nom: getattr(config, nom) for nom in dir(config) if nom.startswith("MSG_")}
    assert dict(textes[30:]) == messages  # un nouveau MSG_ dans config.py fait échouer ce test


def test_57_phrases_a_pregenerer_toutes_differentes():
    phrases = [p for _, texte in tts.textes_a_pregenerer() for p in phrases_de(texte)]
    assert len(phrases) == len(set(phrases)) == 57
    assert [tts.phrases_a_synthetiser(t) for _, t in tts.textes_a_pregenerer()] == [
        phrases_de(t) for _, t in tts.textes_a_pregenerer()]


def test_pregeneration_par_edge_puis_second_passage_sans_aucun_moteur(faux_edge, faux_gtts, tmp_path):
    phrases = toutes_les_phrases()
    assert EdgeTTS(cache_dir=tmp_path).pregenerer() == Bilan(edge=phrases)
    assert [a.texte for a in faux_edge.appels] == phrases
    attendus = [tmp_path / f"{cle_edge(p)}.mp3" for p in phrases]
    assert sorted(tmp_path.iterdir()) == sorted(attendus) and contenus(attendus) == phrases
    second = EdgeTTS(cache_dir=tmp_path).pregenerer()  # autre instance : seul le disque compte
    assert second == Bilan(deja_en_cache=phrases)
    assert len(faux_edge.appels) == len(phrases) and faux_gtts.appels == []


@pytest.mark.parametrize("edge_en_panne", [False, True], ids=["cache edge", "cache gtts"])
def test_apres_la_pregeneration_la_lecture_sans_moteur_trouve_chaque_phrase(faux_edge, faux_gtts, monkeypatch,
                                                                             tmp_path, edge_en_panne):
    if edge_en_panne:
        faux_edge.panne_globale = OSError("réseau indisponible")
    EdgeTTS(cache_dir=tmp_path).pregenerer()
    sans_aucun_moteur(monkeypatch)
    cle = cle_gtts if edge_en_panne else cle_edge
    lecteur = EdgeTTS(cache_dir=tmp_path)
    for _, texte in tts.textes_a_pregenerer():  # le texte affiché, tel que le pipeline le transmet
        attendus = [str(tmp_path / f"{cle(p)}.mp3") for p in phrases_de(texte)]
        assert list(lecteur.synthesize_stream(texte)) == attendus


def test_edge_en_panne_pregeneration_par_gtts_puis_edge_au_passage_suivant(faux_edge, faux_gtts, tmp_path,
                                                                           horloge):
    phrases = toutes_les_phrases()
    faux_edge.panne_globale = OSError("réseau indisponible")
    moteur = EdgeTTS(cache_dir=tmp_path)
    assert moteur.pregenerer() == Bilan(gtts=phrases)
    assert len(faux_edge.appels) == 1  # disjoncteur ouvert dès la première panne, comme à la lecture
    assert all(t.startswith("[gtts] ") for t in contenus(tmp_path / f"{cle_gtts(p)}.mp3" for p in phrases))
    requetes = len(faux_gtts.appels)
    assert moteur.pregenerer() == Bilan(deja_en_cache=phrases)  # edge encore en panne : cache gtts réutilisé
    assert len(faux_gtts.appels) == requetes
    horloge.t += tts.PAUSE_EDGE_S + 1
    faux_edge.panne_globale = None
    assert moteur.pregenerer() == Bilan(edge=phrases)
    assert all((tmp_path / f"{cle_gtts(p)}.mp3").exists() for p in phrases)  # le cache gtts reste en secours


def test_deux_moteurs_en_panne_chaque_echec_au_bilan_sans_exception_ni_fichier(faux_edge, faux_gtts, tmp_path,
                                                                                caplog):
    phrases = toutes_les_phrases()
    faux_edge.panne_globale = OSError("réseau indisponible")
    faux_gtts.panne_globale = faux_gtts.gTTSError("Failed to connect")
    with caplog.at_level(logging.WARNING, logger="faq_assistant.tts"):
        bilan = EdgeTTS(cache_dir=tmp_path).pregenerer()
    assert bilan == Bilan(echecs=dict.fromkeys(phrases, "gTTSError: Failed to connect"))
    assert list(bilan.echecs) == phrases and [a.texte for a in faux_gtts.appels] == phrases
    assert list(tmp_path.iterdir()) == []  # ni mp3 ni .part
    assert sum("pré-génération, échec" in r.getMessage() for r in caplog.records) == len(phrases)


def test_erreur_inattendue_limitee_a_sa_phrase(faux_edge, faux_gtts, tmp_path):
    texte = next(t for _, t in tts.textes_a_pregenerer() if len(phrases_de(t)) > 1)
    fautive = phrases_de(texte)[0]  # la phrase suivante du même texte doit continuer
    faux_edge.pannes[fautive] = KeyError("data")  # un bug, pas une panne : ni repli gtts ni disjoncteur
    phrases = toutes_les_phrases()
    bilan = EdgeTTS(cache_dir=tmp_path).pregenerer()
    assert bilan == Bilan(edge=[p for p in phrases if p != fautive], echecs={fautive: "KeyError: 'data'"})
    assert faux_gtts.appels == [] and not (tmp_path / f"{cle_edge(fautive)}.mp3").exists()


def test_phrase_commune_a_deux_textes_faite_une_seule_fois(faux_edge, monkeypatch, tmp_path):
    monkeypatch.setattr(tts, "textes_a_pregenerer", lambda: [("Q01", "Un. Deux."), ("Q02", "Deux. Trois.")])
    assert EdgeTTS(cache_dir=tmp_path).pregenerer() == Bilan(edge=["Un.", "Deux.", "Trois."])
    assert [a.texte for a in faux_edge.appels] == ["Un.", "Deux.", "Trois."]


def test_une_seule_voix_par_texte_comme_a_la_lecture(faux_edge, faux_gtts, monkeypatch, tmp_path, horloge):
    monkeypatch.setattr(tts, "PAUSE_EDGE_S", 0.0)  # disjoncteur neutre : seule la règle d'une voix joue
    monkeypatch.setattr(tts, "textes_a_pregenerer",
                        lambda: [("A", "Un. Deux."), ("B", "Trois. Deux."), ("C", "Quatre.")])
    faux_edge.pannes["Trois."] = OSError("réseau coupé")
    bilan = EdgeTTS(cache_dir=tmp_path).pregenerer()
    assert bilan == Bilan(edge=["Un.", "Deux.", "Quatre."], gtts=["Trois.", "Deux."])
    # hors ligne, « Deux. » prête en edge est refaite en gtts après « Trois. » : son audio gtts est prêt
    sans_aucun_moteur(monkeypatch)
    chemins = list(EdgeTTS(cache_dir=tmp_path).synthesize_stream("Trois. Deux."))
    assert contenus(chemins) == [lu_par_gtts("Trois."), lu_par_gtts("Deux.")]


def test_nettoyage_des_seuls_part_de_plus_de_60_s(faux_edge, tmp_path):
    for nom in ("orphelin.0f.part", "recent.1e.part", "autre.mp3", "notes.txt"):
        (tmp_path / nom).write_bytes(b"x")
    vieillir(tmp_path / "orphelin.0f.part", 120)
    vieillir(tmp_path / "recent.1e.part", 10)  # écriture récente ou en cours : jamais touchée
    vieillir(tmp_path / "autre.mp3", 3600)
    vieillir(tmp_path / "notes.txt", 3600)
    (tmp_path / "dossier.part").mkdir()
    vieillir(tmp_path / "dossier.part", 3600)
    bilan = EdgeTTS(cache_dir=tmp_path).pregenerer()
    assert bilan.parts_supprimes == 1 and len(bilan.edge) == 57
    restants = {p.name for p in tmp_path.iterdir() if not re.fullmatch(r"[0-9a-f]{64}\.mp3", p.name)}
    assert restants == {"recent.1e.part", "autre.mp3", "notes.txt", "dossier.part"}


def test_nettoyage_part_impossible_a_supprimer_laisse_en_place_sans_erreur(monkeypatch, tmp_path):
    part = tmp_path / "ouvert.0f.part"
    part.write_bytes(b"x")
    vieillir(part, 120)

    def refuser(self, missing_ok=False):
        raise PermissionError("ouvert par un autre processus")

    monkeypatch.setattr(Path, "unlink", refuser)
    assert EdgeTTS(cache_dir=tmp_path)._nettoyer_parts() == 0
    assert part.exists()


def test_nettoyage_sans_dossier_de_cache_ne_cree_rien(tmp_path):
    absent = tmp_path / "absent"
    assert EdgeTTS(cache_dir=absent)._nettoyer_parts() == 0 and not absent.exists()


# ---- structure des mp3 -----------------------------------------------------------

def trame(entete_hex, longueur):
    """trame construite d'après la norme mpeg : 4 octets d'en-tête puis des données nulles."""
    return bytes.fromhex(entete_hex) + bytes(longueur - 4)


TRAME_EDGE = trame("FFF364C4", 144)  # mpeg-2 couche 3, 48 kbit/s, 24 khz : 72 * 48000 // 24000
TRAME_EDGE_REMPLIE = trame("FFF366C4", 145)  # même format avec l'octet de remplissage
TRAME_GTTS = trame("FFF344C4", 96)  # mpeg-2 couche 3, 32 kbit/s, 24 khz (vrai format gtts à confirmer)
TRAME_MPEG1 = trame("FFFB9064", 417)  # mpeg-1 couche 3, 128 kbit/s, 44,1 khz : 144 * 128000 // 44100
TRAME_MPEG25 = trame("FFE318C4", 72)  # mpeg-2.5 couche 3, 8 kbit/s, 8 khz
ID3V1 = b"TAG" + bytes(125)


def id3v2(contenu=300, version=4, pied=False):
    """balise id3v2 de `contenu` octets ; taille « synchsafe », pied (3DI) en id3v2.4 seulement."""
    entete = bytes([version, 0, 0x10 if pied else 0]) + bytes((contenu >> d) & 0x7F for d in (21, 14, 7, 0))
    return b"ID3" + entete + bytes(contenu) + (b"3DI" + entete if pied else b"")


def mp3(octets):
    """audio des faux moteurs emballé dans des trames au format d'edge ; un audio vide reste vide."""
    morceaux = [octets[i:i + 140] for i in range(0, len(octets), 140)]
    return b"".join(bytes.fromhex("FFF364C4") + morceau.ljust(140, b"\0") for morceau in morceaux)


@pytest.fixture
def en_mp3(monkeypatch):
    """les faux moteurs rendent des trames mp3 valides ; leurs pannes et délais restent inchangés."""
    audio_edge, audio_gtts = tts._audio_edge, tts._audio_gtts

    async def edge_en_mp3(communicate):
        return mp3(await audio_edge(communicate))

    monkeypatch.setattr(tts, "_audio_edge", edge_en_mp3)
    monkeypatch.setattr(tts, "_audio_gtts", lambda moteur, abandon: mp3(audio_gtts(moteur, abandon)))


def ecrire(chemin, octets):
    chemin.write_bytes(octets)
    return chemin


@pytest.mark.parametrize("octets", [
    TRAME_EDGE * 20,
    (TRAME_EDGE + TRAME_EDGE_REMPLIE) * 5,
    TRAME_GTTS,  # une seule trame complète suffit
    TRAME_MPEG1 * 3,
    TRAME_MPEG25 * 3,
    id3v2(version=3) + TRAME_EDGE * 5,
    id3v2(pied=True) + TRAME_EDGE * 5,
    TRAME_EDGE * 5 + ID3V1,
    id3v2() + TRAME_EDGE * 5 + id3v2(contenu=40) + TRAME_GTTS * 5 + ID3V1,  # morceaux concaténés
], ids=["edge", "remplissage", "une trame", "mpeg-1", "mpeg-2.5", "id3v2.3", "id3v2.4 avec pied",
        "id3v1 finale", "concatenation"])
def test_mp3_structurellement_valide(tmp_path, octets):
    assert tts.verifier_mp3(ecrire(tmp_path / "a.mp3", octets)) is None


@pytest.mark.parametrize(("octets", "raison"), [
    (b"", "vide"),
    (b"[gtts] Bonjour.", "aucune trame mp3 valide à l'octet 0"),
    (b"<!DOCTYPE html><html>erreur 429</html>", "aucune trame mp3 valide à l'octet 0"),
    ((TRAME_EDGE * 5)[:-10], "trame tronquée à l'octet 576"),
    (TRAME_EDGE * 2 + b"\xff\xf3", "trame tronquée à l'octet 288"),
    (TRAME_EDGE * 3 + b"fin" + TRAME_EDGE, "aucune trame mp3 valide à l'octet 432"),
    (id3v2(), "aucune trame audio"),
    (id3v2()[:50] + TRAME_EDGE, "balise id3 invalide ou tronquée à l'octet 0"),
    (b"ID3\x04\x00\x00\x00\x00\x00\x80" + bytes(128) + TRAME_EDGE,  # 0x80 lu sans masque : 128 octets
     "balise id3 invalide ou tronquée à l'octet 0"),
    (b"ID3\x05\x00\x00\x00\x00\x00\x00" + TRAME_EDGE, "balise id3 invalide ou tronquée à l'octet 0"),
    (TRAME_EDGE + ID3V1 + TRAME_EDGE, "aucune trame mp3 valide à l'octet 144"),
    (trame("7FF364C4", 144), "aucune trame mp3 valide à l'octet 0"),
    (trame("FFEB64C4", 144), "aucune trame mp3 valide à l'octet 0"),
    (trame("FFF564C4", 144), "aucune trame mp3 valide à l'octet 0"),
    (trame("FFF764C4", 144), "aucune trame mp3 valide à l'octet 0"),
    (trame("FFF304C4", 144), "aucune trame mp3 valide à l'octet 0"),
    (trame("FFF3F4C4", 144), "aucune trame mp3 valide à l'octet 0"),
    (trame("FFF36CC4", 144), "aucune trame mp3 valide à l'octet 0"),
], ids=["vide", "texte", "html", "derniere trame tronquee", "en-tete tronque", "octets parasites",
        "id3 sans audio", "id3 tronquee", "id3 non synchsafe", "id3 version inconnue", "id3v1 au milieu",
        "sans synchronisation", "version reservee", "couche 2", "couche 1", "debit libre", "debit interdit",
        "frequence reservee"])
def test_mp3_invalide_avec_sa_raison(tmp_path, octets, raison):
    assert tts.verifier_mp3(ecrire(tmp_path / "a.mp3", octets)) == raison


def test_mp3_absent_ou_illisible(tmp_path):
    assert tts.verifier_mp3(tmp_path / "absent.mp3") == "absent"
    (tmp_path / "dossier.mp3").mkdir()
    assert tts.verifier_mp3(tmp_path / "dossier.mp3").startswith("illisible : ")


# ---- vérification hors ligne du cache ---------------------------------------------

def instantane(dossier):
    """nom : (taille, date de modification en ns, contenu) de chaque fichier du dossier."""
    return {f.name: (f.stat().st_size, f.stat().st_mtime_ns, f.read_bytes()) for f in dossier.iterdir()}


def bloquer_le_reseau(monkeypatch):
    def interdit(*args, **kwargs):
        raise AssertionError("accès réseau interdit")

    for nom in ("socket", "create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, nom, interdit)


@pytest.mark.parametrize("edge_en_panne", [False, True], ids=["cache edge", "cache gtts"])
def test_cache_complet_et_valide_apres_la_pregeneration(faux_edge, faux_gtts, en_mp3, tmp_path,
                                                        edge_en_panne):
    if edge_en_panne:
        faux_edge.panne_globale = OSError("réseau indisponible")
    moteur = EdgeTTS(cache_dir=tmp_path)
    moteur.pregenerer()
    bilan = moteur.verifier_hors_ligne()
    assert (bilan.etat, bilan.phrases, bilan.edge, bilan.gtts) == ("complet", 57, 0 if edge_en_panne else 57,
                                                                   57 if edge_en_panne else 0)
    assert bilan.textes_lisibles == SOURCES and bilan.textes_incomplets == {} and bilan.invalides == {}


def test_phrase_manquante_cache_incomplet(faux_edge, en_mp3, tmp_path):
    moteur = EdgeTTS(cache_dir=tmp_path)
    moteur.pregenerer()
    manquante = phrases_de(config.MSG_ERROR)[1]
    (tmp_path / f"{cle_edge(manquante)}.mp3").unlink()
    bilan = moteur.verifier_hors_ligne()
    assert bilan.etat == "incomplet" and bilan.textes_incomplets == {"MSG_ERROR": [manquante]}
    assert bilan.invalides == {} and len(bilan.textes_lisibles) == 33 and bilan.edge == 56


@pytest.mark.parametrize(("octets", "raison"), [
    (b"", "vide"),
    ((TRAME_EDGE * 3)[:-1], "trame tronquée à l'octet 288"),
    (b"<html>", "aucune trame mp3 valide à l'octet 0"),
], ids=["vide", "tronque", "html"])
def test_fichier_inutilisable_cache_invalide_meme_s_il_est_aussi_incomplet(faux_edge, en_mp3, tmp_path,
                                                                           octets, raison):
    moteur = EdgeTTS(cache_dir=tmp_path)
    moteur.pregenerer()
    phrases = toutes_les_phrases()
    abime = ecrire(tmp_path / f"{cle_edge(phrases[0])}.mp3", octets)
    (tmp_path / f"{cle_edge(phrases[-1])}.mp3").unlink()
    bilan = moteur.verifier_hors_ligne()
    assert bilan.etat == "invalide" and bilan.invalides == {str(abime): raison}
    assert bilan.textes_incomplets == {"Q01": [phrases[0]], "MSG_URGENT": [phrases[-1]]}
    assert abime.read_bytes() == octets  # signalé, jamais supprimé ni remplacé


def test_cache_absent_dossier_inexistant_jamais_cree(tmp_path):
    dossier = tmp_path / "jamais-cree"
    bilan = EdgeTTS(cache_dir=dossier).verifier_hors_ligne()
    assert (bilan.etat, bilan.edge, bilan.gtts, bilan.invalides) == ("absent", 0, 0, {})
    assert len(bilan.textes_incomplets) == 34 and not dossier.exists()


def test_cache_absent_dossier_sans_aucun_de_nos_fichiers(tmp_path):
    ecrire(tmp_path / "notes.txt", b"x")
    ecrire(tmp_path / f"{'0' * 64}.mp3", TRAME_EDGE)  # mp3 valide mais d'une autre phrase
    assert EdgeTTS(cache_dir=tmp_path).verifier_hors_ligne().etat == "absent"


@pytest.mark.parametrize(("edge", "gtts", "manquantes"), [
    (["Deux."], ["Un."], ["Deux."]),  # « Deux. » serait refaite en gtts après « Un. » : introuvable
    (["Un."], ["Deux."], []),  # edge puis gtts : lisible
    (["Deux."], ["Un.", "Deux."], []),
    (["Un.", "Deux."], [], []),
], ids=["gtts puis edge seul", "edge puis gtts", "gtts complet", "edge complet"])
def test_verification_fidele_a_la_lecture_une_seule_voix_par_texte(monkeypatch, tmp_path, edge, gtts,
                                                                    manquantes):
    monkeypatch.setattr(tts, "textes_a_pregenerer", lambda: [("A", "Un. Deux.")])
    for phrase in edge:
        ecrire(tmp_path / f"{cle_edge(phrase)}.mp3", TRAME_EDGE * 3)
    for phrase in gtts:
        ecrire(tmp_path / f"{cle_gtts(phrase)}.mp3", TRAME_GTTS * 3)
    bilan = EdgeTTS(cache_dir=tmp_path).verifier_hors_ligne()
    assert (bilan.etat, bilan.textes_incomplets) == (("incomplet", {"A": manquantes}) if manquantes
                                                     else ("complet", {}))
    sans_aucun_moteur(monkeypatch)  # la lecture réelle hors ligne donne le même verdict
    lecture = EdgeTTS(cache_dir=tmp_path).synthesize_stream("Un. Deux.")
    if manquantes:
        with pytest.raises(ImportError):
            list(lecture)
    else:
        assert len(list(lecture)) == 2


def test_verification_sans_reseau_ni_moteur_ne_cree_supprime_ni_modifie_rien(faux_edge, en_mp3, monkeypatch,
                                                                            tmp_path):
    EdgeTTS(cache_dir=tmp_path).pregenerer()
    phrases = toutes_les_phrases()
    ecrire(tmp_path / f"{cle_edge(phrases[0])}.mp3", b"")
    ecrire(tmp_path / f"{cle_edge(phrases[1])}.mp3", TRAME_EDGE[:-1])
    vieillir(ecrire(tmp_path / "orphelin.0f.part", b"x"), 3600)  # la vérification ne nettoie pas
    avant = instantane(tmp_path)
    sans_aucun_moteur(monkeypatch)
    bloquer_le_reseau(monkeypatch)
    bilan = EdgeTTS(cache_dir=tmp_path).verifier_hors_ligne()
    assert bilan.etat == "invalide" and len(bilan.invalides) == 2
    assert instantane(tmp_path) == avant


# ---- ligne de commande -----------------------------------------------------------

def commande(argv, capsys):
    code = tts.main(argv)
    return code, capsys.readouterr().out


def test_commande_verifier_quatre_etats_et_codes_de_sortie(faux_edge, en_mp3, monkeypatch, tmp_path, capsys):
    cache = tmp_path / "cache"
    monkeypatch.setenv("TTS_CACHE_DIR", str(cache))
    code, sortie = commande(["--verifier"], capsys)
    assert code == 4 and "état : absent (code 4)" in sortie and not cache.exists()
    EdgeTTS(cache_dir=cache).pregenerer()
    code, sortie = commande(["--verifier"], capsys)
    assert code == 0 and "textes lisibles hors ligne : 34/34" in sortie
    assert f"cache tts : {cache}" in sortie and "état : complet et valide (code 0)" in sortie
    phrases = toutes_les_phrases()
    (cache / f"{cle_edge(phrases[-1])}.mp3").unlink()
    code, sortie = commande(["--verifier"], capsys)
    assert code == 1 and f"MSG_URGENT incomplet, sans audio lisible : « {phrases[-1]} »" in sortie
    assert "état : incomplet (code 1)" in sortie
    abime = ecrire(cache / f"{cle_edge(phrases[0])}.mp3", b"<html>")
    code, sortie = commande(["--verifier"], capsys)
    assert code == 3 and f"{abime} : aucune trame mp3 valide à l'octet 0" in sortie
    assert "état : invalide (code 3)" in sortie and abime.read_bytes() == b"<html>"


def test_commande_pregenerer_puis_verifier(faux_edge, en_mp3, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("TTS_CACHE_DIR", str(tmp_path))
    code, sortie = commande(["--pregenerer"], capsys)
    assert code == 0 and "pré-génération : 0 déjà en cache, 57 edge, 0 gtts, 0 échecs" in sortie
    assert "état : complet et valide (code 0)" in sortie
    code, sortie = commande(["--pregenerer"], capsys)
    assert code == 0 and "pré-génération : 57 déjà en cache, 0 edge" in sortie


def test_commande_pregenerer_echec_partiel_incomplet_et_panne_totale_absent(faux_edge, faux_gtts, en_mp3,
                                                                           monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("TTS_CACHE_DIR", str(tmp_path / "partiel"))
    faux_edge.pannes[toutes_les_phrases()[0]] = KeyError("data")
    code, sortie = commande(["--pregenerer"], capsys)
    assert code == 1 and "56 edge, 0 gtts, 1 échecs" in sortie and "état : incomplet (code 1)" in sortie
    monkeypatch.setenv("TTS_CACHE_DIR", str(tmp_path / "hors-ligne"))
    faux_edge.panne_globale = OSError("réseau indisponible")
    faux_gtts.panne_globale = faux_gtts.gTTSError("Failed to connect")
    code, sortie = commande(["--pregenerer"], capsys)
    assert code == 4 and "57 échecs" in sortie and "état : absent (code 4)" in sortie


@pytest.mark.parametrize("argv", [[], ["--pregenerer", "--verifier"], ["--cache-dir", "x"]],
                         ids=["sans option", "deux options", "option inconnue"])
def test_commande_erreur_d_usage_code_2(argv, capsys):
    with pytest.raises(SystemExit) as sortie:
        tts.main(argv)
    assert sortie.value.code == 2


def test_commande_python_m_reelle(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), TTS_CACHE_DIR=str(tmp_path / "cache"),
               PYTHONIOENCODING="utf-8")
    resultat = subprocess.run([sys.executable, "-m", "faq_assistant.tts", "--verifier"], cwd=ROOT, env=env,
                              capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert resultat.returncode == 4 and "état : absent (code 4)" in resultat.stdout
    assert not (tmp_path / "cache").exists()


# ---- pipeline réel hors ligne ----------------------------------------------------

class _ASRFixe:
    def __init__(self, texte="question sur le compteur woyofal", erreur=None):
        self.texte, self.erreur = texte, erreur

    def transcribe(self, audio_path):
        if self.erreur is not None:
            raise self.erreur
        return Transcript(text=self.texte, duration_s=2.0 if self.texte else 0.0)


class _RechercheFixe:
    def __init__(self, match=None):
        self.match = match

    def search(self, query, k=3):
        return self.match


@pytest.mark.parametrize("depuis", ["cache de travail", "cache initial seul"])
def test_pipeline_reel_hors_ligne_lit_les_30_reponses_et_les_4_messages_depuis_le_cache(faux_edge, en_mp3,
                                                                                       monkeypatch, tmp_path,
                                                                                       depuis):
    cache = tmp_path / "pregenere"
    EdgeTTS(cache_dir=cache).pregenerer()
    sans_aucun_moteur(monkeypatch)
    bloquer_le_reseau(monkeypatch)
    lecteur = (EdgeTTS(cache_dir=cache) if depuis == "cache de travail"
               else EdgeTTS(cache_dir=tmp_path / "travail", cache_initial=cache))
    scenarios = [(_ASRFixe(), _RechercheFixe(Match(source, "?", texte, 0.95)), texte)
                 for source, texte in tts.textes_a_pregenerer()[:30]]
    urgence = "il y a un fil électrique tombé devant chez moi"
    scenarios += [(_ASRFixe(""), _RechercheFixe(), config.MSG_NO_SPEECH),
                  (_ASRFixe(urgence), _RechercheFixe(), config.MSG_URGENT),
                  (_ASRFixe(), _RechercheFixe(Match("Q01", "?", "sans rapport", 0.2)), config.MSG_UNKNOWN),
                  (_ASRFixe(erreur=RuntimeError("micro débranché")), _RechercheFixe(), config.MSG_ERROR)]
    for asr, recherche, attendu in scenarios:
        flux = list(Pipeline(asr, recherche, lecteur).run_stream("note.ogg"))
        assert flux[-1][1].text == attendu
        assert [c for c, _ in flux if c is not None] == [str(cache / f"{cle_edge(p)}.mp3")
                                                         for p in phrases_de(attendu)]
    jamais = Match("Q99", "?", "Réponse jamais pré-générée.", 0.95)  # hors cache : texte seul
    flux = list(Pipeline(_ASRFixe(), _RechercheFixe(jamais), lecteur).run_stream("note.ogg"))
    assert all(c is None for c, _ in flux) and flux[-1][1].text == jamais.answer
    assert not (tmp_path / "travail").exists()


# ---- pré-génération automatique en arrière-plan ----------------------------------

@pytest.fixture
def espion_pregeneration(monkeypatch):
    """pré-génération automatique réactivée ; pregenerer() remplacé par un espion qui bloque ou lève."""
    monkeypatch.delenv("TTS_PREGENERATION")
    etat = SimpleNamespace(appels=[], debut=threading.Event(), liberer=threading.Event(), bloquer=False,
                           erreur=None)

    def espion(moteur):
        etat.appels.append(threading.current_thread().name)
        etat.debut.set()
        if etat.bloquer:
            assert etat.liberer.wait(5), "pré-génération jamais libérée"
        if etat.erreur is not None:
            raise etat.erreur
        return tts.BilanPregeneration()

    monkeypatch.setattr(EdgeTTS, "pregenerer", espion)
    return etat


def attendre_la_pregeneration(moteur):
    moteur._fil_pregeneration.join(5)
    assert not moteur._fil_pregeneration.is_alive()


@pytest.mark.parametrize(("valeur", "lancee"), [(None, True), ("1", True), ("0", False), (" 0 ", False)],
                         ids=["absente", "1", "0", "0 avec espaces"])
def test_pregeneration_auto_active_par_defaut_et_desactivee_par_0(faux_edge, espion_pregeneration,
                                                                  monkeypatch, tmp_path, valeur, lancee):
    if valeur is not None:
        monkeypatch.setenv("TTS_PREGENERATION", valeur)
    moteur = EdgeTTS(cache_dir=tmp_path)
    for texte in ("Un.", "Deux.", "Trois."):
        assert contenus(moteur.synthesize_stream(texte)) == [texte]
    if lancee:
        attendre_la_pregeneration(moteur)
        assert espion_pregeneration.appels == ["tts-pregeneration"] and moteur._fil_pregeneration.daemon
    else:
        assert espion_pregeneration.appels == [] and moteur._fil_pregeneration is None


def test_constructeur_ne_lance_rien(espion_pregeneration, monkeypatch, tmp_path):
    monkeypatch.setenv("TTS_CACHE_DIR", str(tmp_path / "cache"))
    avant = threading.enumerate()
    moteur = EdgeTTS()
    assert moteur._fil_pregeneration is None and fils_nouveaux("tts-pregeneration", avant) == []
    assert espion_pregeneration.appels == [] and not (tmp_path / "cache").exists()


def test_lancement_seulement_apres_la_fin_normale_de_la_reponse(faux_edge, espion_pregeneration, tmp_path):
    moteur = EdgeTTS(cache_dir=tmp_path)
    flux = moteur.synthesize_stream("Un. Deux.")
    next(flux)
    next(flux)  # dernier mp3 rendu, mais la réponse n'est pas encore lue jusqu'au bout
    assert moteur._fil_pregeneration is None
    assert next(flux, None) is None  # fin normale du générateur
    attendre_la_pregeneration(moteur)
    assert espion_pregeneration.appels == ["tts-pregeneration"]


def test_la_reponse_n_attend_pas_la_pregeneration(faux_edge, espion_pregeneration, tmp_path):
    espion_pregeneration.bloquer = True
    moteur = EdgeTTS(cache_dir=tmp_path)
    assert contenus(moteur.synthesize_stream("Un. Deux.")) == ["Un.", "Deux."]  # rendue, espion encore bloqué
    assert espion_pregeneration.debut.wait(2) and moteur._fil_pregeneration.is_alive()
    espion_pregeneration.liberer.set()
    attendre_la_pregeneration(moteur)


def test_reponse_interrompue_aucun_lancement_la_suivante_complete_lance(faux_edge, espion_pregeneration,
                                                                         tmp_path):
    moteur = EdgeTTS(cache_dir=tmp_path)
    flux = moteur.synthesize_stream("Un. Deux.")
    next(flux)
    flux.close()  # lecture arrêtée avant la fin
    flux = moteur.synthesize_stream("Trois.")
    next(flux)
    flux.close()  # tous les mp3 rendus, mais générateur fermé sans fin normale
    assert moteur._fil_pregeneration is None and espion_pregeneration.appels == []
    list(moteur.synthesize_stream("Quatre."))  # première réponse lue jusqu'au bout
    attendre_la_pregeneration(moteur)
    assert espion_pregeneration.appels == ["tts-pregeneration"]


def test_synthese_en_erreur_aucun_lancement(faux_edge, faux_gtts, espion_pregeneration, tmp_path):
    moteur = EdgeTTS(cache_dir=tmp_path)
    faux_edge.pannes["Deux."] = KeyError("data")  # erreur après une première phrase rendue
    with pytest.raises(KeyError):
        list(moteur.synthesize_stream("Un. Deux."))
    faux_edge.panne_globale = OSError("réseau indisponible")
    faux_gtts.panne_globale = faux_gtts.gTTSError("Failed to connect")
    flux = lancer_pipeline(moteur)  # le pipeline affiche le texte seul : la synthèse a échoué
    assert all(chemin is None for chemin, _ in flux)
    assert moteur._fil_pregeneration is None and espion_pregeneration.appels == []


def test_un_seul_lancement_reponses_successives_puis_simultanees(faux_edge, espion_pregeneration, tmp_path):
    moteur = EdgeTTS(cache_dir=tmp_path)
    for texte in ("Un.", "Deux.", "Trois."):
        list(moteur.synthesize_stream(texte))
    attendre_la_pregeneration(moteur)
    simultanes = EdgeTTS(cache_dir=tmp_path)  # aucune réponse encore terminée
    depart = threading.Barrier(6)

    def repondre(i):
        depart.wait(2)
        list(simultanes.synthesize_stream(f"Réponse {i}."))

    fils = [threading.Thread(target=repondre, args=(i,)) for i in range(6)]
    for fil in fils:
        fil.start()
    for fil in fils:
        fil.join(5)
    attendre_la_pregeneration(simultanes)
    assert espion_pregeneration.appels == ["tts-pregeneration"] * 2  # une fois par instance


def test_le_lancement_passe_par_le_verrou(faux_edge, espion_pregeneration, tmp_path):
    moteur = EdgeTTS(cache_dir=tmp_path)
    with moteur._verrou_pregeneration:
        fil = threading.Thread(target=lambda: list(moteur.synthesize_stream("Un.")))
        fil.start()
        fil.join(0.3)
        assert fil.is_alive() and moteur._fil_pregeneration is None  # bloquée sur le verrou
    fil.join(5)
    attendre_la_pregeneration(moteur)
    assert espion_pregeneration.appels == ["tts-pregeneration"]


def test_erreur_de_la_pregeneration_journalisee_jamais_relevee_ni_relancee(faux_edge, espion_pregeneration,
                                                                           tmp_path, caplog):
    espion_pregeneration.erreur = FileNotFoundError("faq introuvable")
    moteur = EdgeTTS(cache_dir=tmp_path)
    with caplog.at_level(logging.ERROR, logger="faq_assistant.tts"):
        assert contenus(moteur.synthesize_stream("Un.")) == ["Un."]
        attendre_la_pregeneration(moteur)
    erreurs = [r for r in caplog.records if r.getMessage() == "pré-génération automatique interrompue"]
    assert len(erreurs) == 1 and erreurs[0].exc_info[0] is FileNotFoundError
    assert contenus(moteur.synthesize_stream("Deux.")) == ["Deux."]
    assert espion_pregeneration.appels == ["tts-pregeneration"]  # pas de relance après un échec


def test_echec_du_demarrage_du_fil_reponse_intacte(faux_edge, espion_pregeneration, monkeypatch, tmp_path,
                                                   caplog):
    demarrer, refus = threading.Thread.start, []

    def refuser_la_pregeneration(fil):
        if fil.name == "tts-pregeneration" and not refus:  # seul le 1er échoue : une relance réussirait
            refus.append(fil)
            raise RuntimeError("can't start new thread")
        return demarrer(fil)

    monkeypatch.setattr(threading.Thread, "start", refuser_la_pregeneration)
    moteur = EdgeTTS(cache_dir=tmp_path)
    with caplog.at_level(logging.WARNING, logger="faq_assistant.tts"):
        assert contenus(moteur.synthesize_stream("Un. Deux.")) == ["Un.", "Deux."]
    assert any("pré-génération automatique non lancée" in r.getMessage() for r in caplog.records)
    assert contenus(moteur.synthesize_stream("Trois.")) == ["Trois."] and espion_pregeneration.appels == []


def test_pregeneration_auto_de_bout_en_bout_cache_complet(faux_edge, en_mp3, monkeypatch, tmp_path):
    monkeypatch.delenv("TTS_PREGENERATION")
    moteur = EdgeTTS(cache_dir=tmp_path)
    list(moteur.synthesize_stream(REPONSE))
    moteur._fil_pregeneration.join(30)
    assert not moteur._fil_pregeneration.is_alive()
    assert moteur.verifier_hors_ligne().etat == "complet"


# ---- cache initial en lecture seule ----------------------------------------------

def dans_le_cache_initial(dossier, phrases, octets=None):
    """un mp3 edge par phrase ; contenu reconnaissable par défaut. rend le dossier."""
    dossier.mkdir(parents=True, exist_ok=True)
    for phrase in phrases:
        contenu = f"[initial] {phrase}".encode() if octets is None else octets
        ecrire(dossier / f"{cle_edge(phrase)}.mp3", contenu)
    return dossier


def test_cache_initial_par_defaut_desactivable_et_argument_explicite(monkeypatch, tmp_path):
    defaut = ROOT / "data" / "tts_cache"
    monkeypatch.delenv("TTS_CACHE_INITIAL")
    assert EdgeTTS().cache_initial == defaut
    for valeur, attendu in (("0", None), (" 0 ", None), ("1", defaut), ("", defaut)):
        monkeypatch.setenv("TTS_CACHE_INITIAL", valeur)
        assert EdgeTTS().cache_initial == attendu
    monkeypatch.setenv("TTS_CACHE_INITIAL", "0")  # l'argument explicite prime, comme cache_dir
    assert EdgeTTS(cache_initial=str(tmp_path / "initial")).cache_initial == tmp_path / "initial"
    assert not (tmp_path / "initial").exists()  # aucun accès disque à la construction


def test_phrase_du_cache_initial_servie_sans_moteur_ni_reseau(monkeypatch, tmp_path):
    initial = dans_le_cache_initial(tmp_path / "initial", ["Bonjour.", "Au revoir."])
    sans_aucun_moteur(monkeypatch)
    bloquer_le_reseau(monkeypatch)
    lus = list(EdgeTTS(cache_dir=tmp_path / "travail", cache_initial=initial).synthesize_stream(
        "Bonjour. Au revoir."))
    assert lus == [str(initial / f"{cle_edge(p)}.mp3") for p in ("Bonjour.", "Au revoir.")]
    assert not (tmp_path / "travail").exists()


@pytest.mark.parametrize("travail", [b"[travail] Oui.", b""],
                         ids=["fichier du cache de travail", "fichier vide"])
def test_cache_de_travail_prioritaire_sur_le_cache_initial(monkeypatch, tmp_path, travail):
    initial = dans_le_cache_initial(tmp_path / "initial", ["Oui."])
    (tmp_path / "travail").mkdir()
    ecrire(tmp_path / "travail" / f"{cle_edge('Oui.')}.mp3", travail)
    sans_aucun_moteur(monkeypatch)  # un fichier vide n'est jamais servi : le cache initial prend le relais
    lus = EdgeTTS(cache_dir=tmp_path / "travail", cache_initial=initial).synthesize_stream("Oui.")
    assert contenus(lus) == [travail.decode() if travail else "[initial] Oui."]


def test_cache_initial_jamais_ecrit_ni_nettoye(faux_edge, en_mp3, tmp_path):
    phrases = toutes_les_phrases()
    initial = dans_le_cache_initial(tmp_path / "initial", ["Bonjour.", *phrases[:10]], TRAME_EDGE * 3)
    vieillir(ecrire(initial / "orphelin.0f.part", b"x"), 3600)  # seul le cache de travail est nettoyé
    avant = instantane(initial)
    travail = tmp_path / "travail"
    moteur = EdgeTTS(cache_dir=travail, cache_initial=initial)
    assert list(moteur.synthesize_stream("Bonjour. Nouvelle phrase.")) == [
        str(initial / f"{cle_edge('Bonjour.')}.mp3"), str(travail / f"{cle_edge('Nouvelle phrase.')}.mp3")]
    bilan = moteur.pregenerer()
    assert (len(bilan.deja_en_cache), len(bilan.edge), bilan.echecs) == (10, 47, {})
    verification = moteur.verifier_hors_ligne()
    assert (verification.etat, verification.edge, verification.edge_initial) == ("complet", 57, 10)
    assert instantane(initial) == avant
    ecrites = ["Nouvelle phrase.", *phrases[10:]]
    assert {f.name for f in travail.iterdir()} == {f"{cle_edge(p)}.mp3" for p in ecrites}
    assert [a.texte for a in faux_edge.appels] == ecrites


def test_cache_initial_absent_comportement_inchange_et_jamais_cree(faux_edge, en_mp3, tmp_path):
    absent = tmp_path / "initial-absent"
    moteur = EdgeTTS(cache_dir=tmp_path / "travail", cache_initial=absent)
    lus = list(moteur.synthesize_stream("Bonjour."))
    assert lus == [str(tmp_path / "travail" / f"{cle_edge('Bonjour.')}.mp3")]
    assert len(moteur.pregenerer().edge) == 57
    bilan = moteur.verifier_hors_ligne()
    assert (bilan.etat, bilan.edge, bilan.edge_initial) == ("complet", 57, 0) and not absent.exists()


def test_tts_cache_initial_0_fichiers_presents_ignores(faux_edge, monkeypatch, tmp_path):
    initial = dans_le_cache_initial(tmp_path / "initial", ["Bonjour."])
    monkeypatch.setattr(tts, "DOSSIER_CACHE_INITIAL", initial)
    monkeypatch.delenv("TTS_CACHE_INITIAL")
    assert contenus(EdgeTTS(cache_dir=tmp_path / "a").synthesize_stream("Bonjour.")) == ["[initial] Bonjour."]
    assert faux_edge.appels == []
    monkeypatch.setenv("TTS_CACHE_INITIAL", "0")  # mesure à froid : edge est réellement appelé
    assert contenus(EdgeTTS(cache_dir=tmp_path / "b").synthesize_stream("Bonjour.")) == ["Bonjour."]
    assert len(faux_edge.appels) == 1


def test_mp3_gtts_du_cache_initial_jamais_lu(faux_edge, faux_gtts, monkeypatch, tmp_path):
    initial = tmp_path / "initial"
    initial.mkdir()
    ecrire(initial / f"{cle_gtts('Bonjour.')}.mp3", TRAME_GTTS * 3)  # cache initial : edge seulement
    moteur = EdgeTTS(cache_dir=tmp_path / "travail", cache_initial=initial)
    monkeypatch.setattr(tts, "textes_a_pregenerer", lambda: [("A", "Bonjour.")])
    assert moteur.verifier_hors_ligne().etat == "absent"
    faux_edge.panne_globale = OSError("réseau indisponible")
    lus = list(moteur.synthesize_stream("Bonjour."))
    assert lus == [str(tmp_path / "travail" / f"{cle_gtts('Bonjour.')}.mp3")] and len(faux_gtts.appels) == 1


def test_apres_la_bascule_gtts_le_cache_initial_edge_n_est_plus_lu(faux_edge, faux_gtts, tmp_path):
    initial = dans_le_cache_initial(tmp_path / "initial", ["Deux."])
    faux_edge.pannes["Un."] = OSError("réseau coupé")
    lus = EdgeTTS(cache_dir=tmp_path / "travail", cache_initial=initial).synthesize_stream("Un. Deux.")
    assert contenus(lus) == [lu_par_gtts("Un."), lu_par_gtts("Deux.")]  # une seule voix par texte


def test_cache_initial_servi_disjoncteur_ouvert_et_reseau_coupe(faux_edge, faux_gtts, monkeypatch, tmp_path,
                                                                horloge):
    initial = dans_le_cache_initial(tmp_path / "initial", ["Bonjour."])
    faux_edge.panne_globale = OSError("hors ligne")
    faux_gtts.panne_globale = faux_gtts.gTTSError("hors ligne")
    moteur = EdgeTTS(cache_dir=tmp_path / "travail", cache_initial=initial)
    moteur._couper_edge()
    bloquer_le_reseau(monkeypatch)
    assert contenus(moteur.synthesize_stream("Bonjour.")) == ["[initial] Bonjour."]
    assert faux_edge.appels == [] and faux_gtts.appels == []


def test_fichier_vide_du_cache_initial_jamais_servi(faux_edge, tmp_path):
    initial = dans_le_cache_initial(tmp_path / "initial", ["Oui."], b"")
    lus = list(EdgeTTS(cache_dir=tmp_path / "travail", cache_initial=initial).synthesize_stream("Oui."))
    assert lus == [str(tmp_path / "travail" / f"{cle_edge('Oui.')}.mp3")] and len(faux_edge.appels) == 1
    assert (initial / f"{cle_edge('Oui.')}.mp3").read_bytes() == b""  # synthèse dans le cache de travail


def test_verification_cache_initial_seul_complet_sans_rien_creer(faux_edge, en_mp3, monkeypatch, tmp_path):
    initial = tmp_path / "initial"
    EdgeTTS(cache_dir=initial).pregenerer()
    avant = instantane(initial)
    sans_aucun_moteur(monkeypatch)
    bloquer_le_reseau(monkeypatch)
    bilan = EdgeTTS(cache_dir=tmp_path / "travail", cache_initial=initial).verifier_hors_ligne()
    assert (bilan.etat, bilan.phrases, bilan.edge, bilan.gtts) == ("complet", 57, 57, 0)
    assert bilan.edge_initial == 57
    assert bilan.textes_lisibles == SOURCES and bilan.invalides == {}
    assert instantane(initial) == avant and not (tmp_path / "travail").exists()


@pytest.mark.parametrize(("travail", "initial", "raison", "lisible"), [
    (None, b"<html>", "aucune trame mp3 valide à l'octet 0", False),
    (TRAME_EDGE * 3, b"<html>", "aucune trame mp3 valide à l'octet 0", True),
    (None, b"", "vide", False),
], ids=["servi", "masque par le cache de travail", "vide"])
def test_fichier_invalide_du_cache_initial_signale_jamais_modifie(monkeypatch, tmp_path, travail, initial,
                                                                  raison, lisible):
    monkeypatch.setattr(tts, "textes_a_pregenerer", lambda: [("A", "Oui.")])
    dossier = dans_le_cache_initial(tmp_path / "initial", ["Oui."], initial)
    if travail is not None:
        (tmp_path / "travail").mkdir()
        ecrire(tmp_path / "travail" / f"{cle_edge('Oui.')}.mp3", travail)
    avant = instantane(dossier)
    bilan = EdgeTTS(cache_dir=tmp_path / "travail", cache_initial=dossier).verifier_hors_ligne()
    assert bilan.etat == "invalide" and bilan.invalides == {str(dossier / f"{cle_edge('Oui.')}.mp3"): raison}
    attendu = (["A"], 1, 0) if lisible else ([], 0, 0)  # un fichier invalide n'est jamais compté
    assert (bilan.textes_lisibles, bilan.edge, bilan.edge_initial) == attendu
    assert instantane(dossier) == avant


def test_pregeneration_phrases_du_cache_initial_deja_en_cache_sans_synthese(faux_edge, en_mp3, tmp_path):
    initial = tmp_path / "initial"
    EdgeTTS(cache_dir=initial).pregenerer()
    appels = len(faux_edge.appels)
    bilan = EdgeTTS(cache_dir=tmp_path / "travail", cache_initial=initial).pregenerer()
    assert (len(bilan.deja_en_cache), len(bilan.edge), len(bilan.gtts), bilan.echecs) == (57, 0, 0, {})
    assert len(faux_edge.appels) == appels and not (tmp_path / "travail").exists()


def test_commande_affiche_le_cache_initial(faux_edge, en_mp3, monkeypatch, tmp_path, capsys):
    initial = tmp_path / "initial"
    monkeypatch.setattr(tts, "DOSSIER_CACHE_INITIAL", initial)
    monkeypatch.setenv("TTS_CACHE_DIR", str(tmp_path / "travail"))
    code, sortie = commande(["--verifier"], capsys)
    assert code == 4 and "cache initial : désactivé (TTS_CACHE_INITIAL=0)" in sortie
    monkeypatch.delenv("TTS_CACHE_INITIAL")
    code, sortie = commande(["--verifier"], capsys)
    assert code == 4 and f"cache initial (lecture seule) : {initial} (absent)\n" in sortie
    EdgeTTS(cache_dir=initial, cache_initial=tmp_path / "aucun").pregenerer()
    code, sortie = commande(["--verifier"], capsys)
    assert code == 0 and f"cache initial (lecture seule) : {initial}\n" in sortie
    assert "mp3 edge lus dans le cache initial : 57" in sortie and not (tmp_path / "travail").exists()


# ---- cache initial versionné : contrôle non bloquant de data/tts_cache -------------

class AvertissementCacheInitial(UserWarning):
    """écart du cache initial versionné : affiché par pytest, sans faire échouer la suite ni la ci."""


def ecarts_du_cache_initial(dossier, travail):
    """écarts entre le dossier et les 57 mp3 edge attendus par le code actuel ; liste vide si conforme."""
    if not dossier.is_dir():
        return [f"{dossier} absent : aucune réponse n'est lue hors ligne au premier lancement"]
    bilan = EdgeTTS(cache_dir=travail, cache_initial=dossier).verifier_hors_ligne()
    ecarts = []
    if bilan.edge_initial != bilan.phrases or bilan.invalides:
        invalides = " ; ".join(f"{fichier} ({raison})" for fichier, raison in bilan.invalides.items())
        ecarts.append(f"{bilan.edge_initial}/{bilan.phrases} mp3 edge valides ; textes incomplets : "
                      f"{', '.join(sorted(bilan.textes_incomplets)) or 'aucun'} ; fichiers invalides : "
                      f"{invalides or 'aucun'}")
    attendus = {f"{cle_edge(p)}.mp3" for p in toutes_les_phrases()} | {"README.md"}
    gtts = {f"{cle_gtts(p)}.mp3" for p in toutes_les_phrases()}
    for nom in sorted(f.name for f in dossier.iterdir() if f.name not in attendus):
        if nom in gtts:
            raison = "mp3 gtts, alors que le cache initial est edge seulement"
        elif re.fullmatch(r"[0-9a-f]{64}\.mp3", nom):
            raison = "mp3 orphelin, d'aucune phrase actuelle (faq, normalisation, voix ou débit modifiés)"
        elif nom.endswith(".part"):
            raison = "fichier temporaire .part"
        else:
            raison = "fichier inattendu"
        ecarts.append(f"{nom} : {raison}")
    return ecarts


def signaler_les_ecarts(dossier, travail):
    """un avertissement par écart, aucune assertion : contrôle non bloquant (décision mt3.5b)."""
    ecarts = ecarts_du_cache_initial(dossier, travail)
    for ecart in ecarts:
        warnings.warn(f"cache initial {dossier.name} : {ecart}", AvertissementCacheInitial, stacklevel=2)
    return ecarts


def test_cache_initial_versionne_controle_non_bloquant(tmp_path):
    signaler_les_ecarts(tts.DOSSIER_CACHE_INITIAL, tmp_path / "travail")
    assert not (tmp_path / "travail").exists()  # contrôle en lecture seule


def test_controle_du_cache_initial_conforme_sans_ecart(tmp_path):
    initial = dans_le_cache_initial(tmp_path / "initial", toutes_les_phrases(), TRAME_EDGE * 3)
    ecrire(initial / "README.md", b"# cache initial\n")
    assert ecarts_du_cache_initial(initial, tmp_path / "travail") == []


def test_controle_du_cache_initial_absent_un_seul_ecart(tmp_path):
    ecarts = ecarts_du_cache_initial(tmp_path / "absent", tmp_path / "travail")
    assert len(ecarts) == 1 and "absent" in ecarts[0] and not (tmp_path / "absent").exists()


def test_controle_du_cache_initial_chaque_ecart_devient_un_avertissement(tmp_path):
    phrases = toutes_les_phrases()
    initial = dans_le_cache_initial(tmp_path / "initial", phrases[1:], TRAME_EDGE * 3)  # 1re phrase manquante
    abime = ecrire(initial / f"{cle_edge(phrases[2])}.mp3", b"<html>")
    ecrire(initial / f"{cle_gtts(phrases[3])}.mp3", TRAME_GTTS * 3)
    ecrire(initial / f"{'0' * 64}.mp3", TRAME_EDGE * 3)
    ecrire(initial / "abc.0f.part", b"x")
    ecrire(initial / "notes.txt", b"x")
    avant = instantane(initial)
    with pytest.warns(AvertissementCacheInitial) as avertissements:
        ecarts = signaler_les_ecarts(initial, tmp_path / "travail")
    assert len(avertissements) == len(ecarts) == 5  # aucune exception : la suite continue
    assert ecarts[0].startswith("55/57 mp3 edge valides") and str(abime) in ecarts[0]
    assert sorted(e.split(" : ")[1].split(",")[0] for e in ecarts[1:]) == [
        "fichier inattendu", "fichier temporaire .part", "mp3 gtts", "mp3 orphelin"]
    assert instantane(initial) == avant and not (tmp_path / "travail").exists()
