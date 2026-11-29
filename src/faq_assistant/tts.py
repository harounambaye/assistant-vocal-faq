"""Synthèse vocale phrase par phrase. PROPRIÉTAIRE : Papa.

Contrat : EdgeTTS().synthesize_stream(text) -> Iterator[str] (un fichier mp3 par phrase).

Choix retenus :
1. le texte reçu est celui qu'affiche l'écran : il est normalisé ici (text_norm.normalize_for_tts)
   puis découpé en phrases ; l'affichage n'est jamais modifié.
2. une phrase = un fichier mp3, rendu dès qu'il est prêt ; la phrase suivante se prépare en
   parallèle pendant que la précédente est jouée. l'ordre des phrases est conservé.
3. moteurs : edge tts, puis gtts si edge tombe en panne. une réponse passée à gtts y reste
   jusqu'au bout (une seule voix). si gtts échoue aussi, l'erreur remonte et le pipeline
   affiche le texte seul (pipeline.py).
4. pannes d'edge menant à gtts : réseau, délai, service (EdgeTTSException ou audio vide),
   edge-tts absent, et voix ou débit invalides (ValueError du constructeur Communicate,
   journalisée en ERROR). toute autre erreur est un bug : elle remonte sans repli.
5. disjoncteur : après une panne, edge n'est plus essayé pendant PAUSE_EDGE_S ; son cache reste
   servi (garantie hors ligne des audios pré-générés).
6. délais : chaque synthèse tourne dans un fil démon et le pipeline ne l'attend pas plus de
   DELAI_EDGE_S (edge) ou DELAI_GTTS_S (gtts). ce délai borne l'attente, pas le fil : un fil
   abandonné (dns bloqué, requête lente) finit seul, ne touche jamais au disque et reste compté
   dans MAX_FILS_SYNTHESE jusqu'à sa fin réelle. sans place libre : CapaciteTTSIndisponible, qui
   n'est pas une panne d'edge (disjoncteur intact) ; sans place pour gtts, texte seul.
7. cache disque : clé sha-256 de (moteur, voix, débit, phrase normalisée), dossier .cache/tts
   (déjà ignoré par git) ou TTS_CACHE_DIR. les moteurs rendent des octets en mémoire ; seul le
   fil appelant écrit, dans un fichier temporaire puis par renommage atomique.
8. pré-génération (EdgeTTS.pregenerer, lancée à la demande) : les 30 réponses de la faq, telles que
   retrieval les rend au pipeline, et les 4 messages système. chaque texte suit le chemin de la
   lecture (mêmes phrases, mêmes clés ; cache edge, edge, cache gtts, gtts ; une seule voix par
   texte), une phrase à la fois. un échec reste limité à sa phrase et figure au bilan. les .part
   de plus de AGE_MIN_PART_S, laissés par un processus tué en pleine écriture, sont supprimés.
À venir : vérification hors ligne et ligne de commande (MT3.3b), lancement automatique (MT3.3c).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import threading
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from time import monotonic, time

from .config import MSG_ERROR, MSG_NO_SPEECH, MSG_UNKNOWN, MSG_URGENT, ROOT, SETTINGS
from .text_norm import normalize_for_tts

log = logging.getLogger(__name__)

DELAI_EDGE_S = 4.0  # d-t3 : attente maximale par phrase, à ajuster après mesure
DELAI_GTTS_S = 4.0  # d-t3
PAUSE_EDGE_S = 60.0  # disjoncteur
MAX_FILS_SYNTHESE = 8  # fils de synthèse vivants par instance, abandonnés compris
PHRASES_EN_AVANCE = 2  # synthétisées en parallèle : la phrase rendue et la suivante
LANGUE_GTTS = "fr"
DOSSIER_CACHE_DEFAUT = ROOT / ".cache" / "tts"
FIN_DE_PHRASE = re.compile(r"(?<=[.!?…])\s+")
AGE_MIN_PART_S = 60.0  # un .part plus ancien est orphelin : l'écriture d'un mp3 en mémoire dure des ms
MESSAGES_SYSTEME = {"MSG_ERROR": MSG_ERROR, "MSG_NO_SPEECH": MSG_NO_SPEECH,
                    "MSG_UNKNOWN": MSG_UNKNOWN, "MSG_URGENT": MSG_URGENT}  # envoyés au tts par pipeline.py


class EdgeIndisponible(RuntimeError):
    """panne d'edge après laquelle la phrase passe à gtts ; la cause d'origine est chaînée."""


class CapaciteTTSIndisponible(RuntimeError):
    """toutes nos places de synthèse sont prises : saturation interne, pas une panne de moteur."""


class SyntheseInterrompue(RuntimeError):
    """fil de synthèse arrêté par une BaseException hors Exception (SystemExit, CancelledError...) ;
    elle reste chaînée en __cause__ avec sa trace, et le pipeline peut afficher le texte seul."""


def decouper_en_phrases(texte: str) -> list[str]:
    """phrases non vides, coupées après . ! ? ou … suivis d'un blanc ; ponctuation conservée."""
    return [phrase for phrase in (p.strip() for p in FIN_DE_PHRASE.split(texte)) if phrase]


def phrases_a_synthetiser(texte: str) -> list[str]:
    """phrases lues pour un texte affiché : normalisées puis découpées (lecture et pré-génération)."""
    return decouper_en_phrases(normalize_for_tts(texte))


def textes_a_pregenerer() -> list[tuple[str, str]]:
    """(source, texte) : chaque réponse de la faq telle que retrieval la rend, puis les messages système."""
    faq = json.loads(SETTINGS.faq_path.read_text(encoding="utf-8"))["faq"]  # comme retrieval.py
    return [(fiche["id"], fiche["reponse"]) for fiche in faq] + list(MESSAGES_SYSTEME.items())


def cle_de_cache(moteur: str, voix: str, debit: str, phrase: str) -> str:
    """empreinte sha-256 ; json rend l'assemblage des quatre champs sans ambiguïté."""
    return hashlib.sha256(json.dumps([moteur, voix, debit, phrase]).encode("utf-8")).hexdigest()


def dossier_de_cache() -> Path:
    return Path(os.getenv("TTS_CACHE_DIR") or DOSSIER_CACHE_DEFAUT)


def en_cache(fichier: Path) -> bool:
    return fichier.is_file() and fichier.stat().st_size > 0


async def _audio_edge(communicate) -> bytes:
    """morceaux audio du flux edge, triés comme dans Communicate.save."""
    audio = bytearray()
    async for morceau in communicate.stream():
        if morceau["type"] == "audio":
            audio += morceau["data"]
    return bytes(audio)


def _audio_gtts(moteur, abandon: threading.Event) -> bytes:
    """gtts.stream() envoie une requête http par morceau, à la demande : l'abandon est vérifié
    avant chaque next(), donc aucune nouvelle requête ne part après l'abandon."""
    flux = moteur.stream()
    audio = bytearray()
    try:
        while not abandon.is_set():
            morceau = next(flux, None)
            if morceau is None:
                return bytes(audio)
            audio += morceau
        raise TimeoutError("gtts abandonné")
    finally:
        flux.close()


@dataclass
class BilanPregeneration:
    """issue de chaque phrase normalisée ; une phrase en échec n'a reçu aucun audio pendant ce passage."""
    deja_en_cache: list[str] = field(default_factory=list)
    edge: list[str] = field(default_factory=list)
    gtts: list[str] = field(default_factory=list)
    echecs: dict[str, str] = field(default_factory=dict)  # phrase : type et message de l'erreur
    parts_supprimes: int = 0


class EdgeTTS:
    def __init__(self, voice: str | None = None, rate: str | None = None,
                 cache_dir: str | Path | None = None):
        """sans argument : voix et débit de config.py. aucun import, accès disque ni réseau ici."""
        self.voice = voice or SETTINGS.tts_voice
        self.rate = rate or SETTINGS.tts_rate
        self.cache_dir = Path(cache_dir) if cache_dir is not None else dossier_de_cache()
        self._verrou_disjoncteur = threading.Lock()
        self._edge_coupe_jusqu_a = 0.0  # heure (monotonic) avant laquelle edge n'est pas réessayé
        self._places = threading.BoundedSemaphore(MAX_FILS_SYNTHESE)

    def synthesize_stream(self, text: str) -> Iterator[str]:
        phrases = iter(phrases_a_synthetiser(text))
        sur_gtts = threading.Event()  # posé dès qu'une phrase rendue vient de gtts
        preparation = ThreadPoolExecutor(max_workers=PHRASES_EN_AVANCE, thread_name_prefix="tts")

        def lancer(phrase: str):
            return phrase, preparation.submit(self._produire, phrase, sur_gtts)

        try:
            en_cours = deque(lancer(p) for p in islice(phrases, PHRASES_EN_AVANCE))
            while en_cours:
                phrase, futur = en_cours.popleft()
                chemin, moteur = futur.result()
                if moteur == "gtts":
                    sur_gtts.set()
                elif sur_gtts.is_set():  # prête en edge après une phrase gtts : refaite en gtts
                    chemin, moteur = self._produire(phrase, sur_gtts)
                en_cours.extend(lancer(p) for p in islice(phrases, 1))
                yield chemin
        finally:
            # erreur ou lecture interrompue : on n'attend pas les phrases restantes
            preparation.shutdown(wait=False, cancel_futures=True)

    def pregenerer(self) -> BilanPregeneration:
        """met en cache les phrases des réponses de la faq et des messages système.

        une phrase à la fois, par _produire comme à la lecture : le cache existant est réutilisé et
        une réponse passée à gtts y reste (sur_gtts par texte). une erreur, même inattendue, reste
        limitée à sa phrase : journalisée et portée au bilan, jamais relevée.
        """
        bilan = BilanPregeneration(parts_supprimes=self._nettoyer_parts())
        vues: set[tuple[str, bool]] = set()  # phrase commune à deux textes : une fois par voix
        for _, texte in textes_a_pregenerer():
            sur_gtts = threading.Event()
            for phrase in phrases_a_synthetiser(texte):
                if (phrase, sur_gtts.is_set()) in vues:
                    continue
                vues.add((phrase, sur_gtts.is_set()))
                deja = {moteur: en_cache(self._fichier(moteur, phrase)) for moteur in ("edge", "gtts")}
                try:
                    _, moteur = self._produire(phrase, sur_gtts)
                except Exception as exc:
                    bilan.echecs[phrase] = f"{type(exc).__name__}: {exc}"
                    log.warning("pré-génération, échec pour %r : %s", phrase, bilan.echecs[phrase])
                    log.debug("trace de l'échec", exc_info=True)
                    continue
                if moteur == "gtts":
                    sur_gtts.set()
                if deja[moteur]:
                    bilan.deja_en_cache.append(phrase)
                else:
                    (bilan.edge if moteur == "edge" else bilan.gtts).append(phrase)
        log.info("pré-génération : %d déjà en cache, %d edge, %d gtts, %d échecs, %d .part supprimés",
                 len(bilan.deja_en_cache), len(bilan.edge), len(bilan.gtts), len(bilan.echecs),
                 bilan.parts_supprimes)
        return bilan

    def _produire(self, phrase: str, sur_gtts: threading.Event) -> tuple[str, str]:
        """(chemin du mp3, moteur) : cache edge, edge, puis cache gtts, gtts ; erreur de gtts : remonte."""
        if not sur_gtts.is_set():
            cible = self._fichier("edge", phrase)
            if en_cache(cible):  # même disjoncteur ouvert : garantie hors ligne
                return str(cible), "edge"
            if self._edge_autorise():
                try:
                    self._ecrire(cible, self._synthetiser_edge(phrase))
                    return str(cible), "edge"
                except CapaciteTTSIndisponible as exc:  # nos places, pas edge : disjoncteur intact
                    log.warning("synthèse saturée, essai du cache ou de gtts : %s", exc)
                except EdgeIndisponible as exc:
                    if self._couper_edge():
                        log.warning("edge indisponible, gtts pendant %.0f s : %s", PAUSE_EDGE_S, exc)
                    else:
                        log.debug("edge indisponible, disjoncteur déjà ouvert : %s", exc)
        cible = self._fichier("gtts", phrase)
        if not en_cache(cible):
            self._ecrire(cible, self._synthetiser_gtts(phrase))
        return str(cible), "gtts"

    def _fichier(self, moteur: str, phrase: str) -> Path:
        """mp3 de la phrase pour ce moteur ; seule source des clés, à la lecture et en pré-génération."""
        voix, debit = (self.voice, self.rate) if moteur == "edge" else (LANGUE_GTTS, "")
        return self.cache_dir / f"{cle_de_cache(moteur, voix, debit, phrase)}.mp3"

    def _ecrire(self, cible: Path, octets: bytes) -> None:
        """écriture atomique par le fil appelant : un mp3 tronqué n'entre jamais dans le cache."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temporaire = cible.with_name(f"{cible.stem}.{uuid.uuid4().hex}.part")  # un par écrivain
        try:
            temporaire.write_bytes(octets)
            os.replace(temporaire, cible)
        finally:
            temporaire.unlink(missing_ok=True)

    def _nettoyer_parts(self) -> int:
        """supprime les .part de plus de AGE_MIN_PART_S ; un récent (écriture en cours) reste intact."""
        limite = time() - AGE_MIN_PART_S
        supprimes = 0
        for fichier in self.cache_dir.glob("*.part"):  # dossier absent : rien, et rien n'est créé
            try:
                if fichier.is_file() and fichier.stat().st_mtime < limite:
                    fichier.unlink()
                    supprimes += 1
            except OSError as exc:  # disparu entre-temps, ou encore ouvert par un autre processus
                log.debug("fichier temporaire laissé en place %s : %s", fichier, exc)
        return supprimes

    # ---- disjoncteur : le verrou n'est jamais tenu pendant une synthèse ----------------

    def _edge_autorise(self) -> bool:
        with self._verrou_disjoncteur:
            return monotonic() >= self._edge_coupe_jusqu_a

    def _couper_edge(self) -> bool:
        """ouvre ou prolonge la pause ; vrai si c'est cette panne qui l'a ouverte."""
        with self._verrou_disjoncteur:
            maintenant = monotonic()
            ouverture = maintenant >= self._edge_coupe_jusqu_a
            self._edge_coupe_jusqu_a = maintenant + PAUSE_EDGE_S
            return ouverture

    # ---- moteurs ----------------------------------------------------------------------

    def _dans_un_fil(self, synthese: Callable[[threading.Event], bytes], delai: float, nom: str) -> bytes:
        """octets rendus par synthese(abandon), attendus au plus delai secondes.

        le délai borne l'attente, pas le fil : un fil abandonné finit seul, sans chemin de
        fichier (il ne peut rien écrire), et garde sa place jusqu'à sa fin réelle. une erreur du
        fil est relancée telle quelle ; une BaseException hors Exception devient SyntheseInterrompue.
        """
        if not self._places.acquire(blocking=False):
            raise CapaciteTTSIndisponible(f"{nom} : {MAX_FILS_SYNTHESE} synthèses encore en cours")
        abandon = threading.Event()
        octets: list[bytes] = []
        erreurs: list[BaseException] = []

        def travail() -> None:
            try:
                octets.append(synthese(abandon))
            except BaseException as exc:  # transmise au fil appelant, jamais avalée
                erreurs.append(exc)
            finally:
                self._places.release()  # fin réelle du fil, même après l'abandon ou une BaseException

        fil = threading.Thread(target=travail, name=f"tts-{nom}", daemon=True)
        try:
            fil.start()
        except Exception:
            self._places.release()
            raise
        fil.join(delai)
        if fil.is_alive():
            abandon.set()
            raise TimeoutError(f"{nom} : pas de réponse en {delai} s")
        if erreurs:
            erreur = erreurs[0]
            if isinstance(erreur, Exception):
                raise erreur  # même objet : type, message et trace du fil conservés
            # relancée brute, elle échapperait au repli texte seul du pipeline (except Exception)
            raise SyntheseInterrompue(f"{nom} : fil interrompu par {type(erreur).__name__}") from erreur
        return octets[0]

    def _synthetiser_edge(self, phrase: str) -> bytes:
        """octets mp3 d'edge ; les pannes connues deviennent EdgeIndisponible, le reste remonte."""
        try:
            import aiohttp
            import edge_tts  # import tardif : la ci n'installe pas edge-tts
        except ImportError as exc:
            raise EdgeIndisponible(f"edge-tts absent : {exc}") from exc
        delai_socket = math.ceil(DELAI_EDGE_S)  # edge-tts exige des entiers
        try:
            communicate = edge_tts.Communicate(phrase, self.voice, rate=self.rate,
                                               connect_timeout=delai_socket, receive_timeout=delai_socket)
        except ValueError as exc:  # seule erreur de validation de la voix ou du débit (data_classes.py)
            log.error("configuration edge invalide (voix %r, débit %r) : %s", self.voice, self.rate, exc)
            raise EdgeIndisponible(f"configuration invalide : {exc}") from exc
        pannes = (OSError, asyncio.TimeoutError, aiohttp.ClientError, edge_tts.exceptions.EdgeTTSException)
        try:
            # wait_for annule le flux au délai, mais une résolution dns déjà lancée continue dans le
            # pool d'asyncio, que asyncio.run attend à sa fermeture : seul le join borne l'attente
            octets = self._dans_un_fil(
                lambda _: asyncio.run(asyncio.wait_for(_audio_edge(communicate), DELAI_EDGE_S)),
                DELAI_EDGE_S, "edge")
        except pannes as exc:
            raise EdgeIndisponible(f"{type(exc).__name__}: {exc}") from exc
        if not octets:  # edge-tts finit sans audio ni erreur si le texte n'a plus aucun morceau
            raise EdgeIndisponible("edge n'a rendu aucun audio")
        return octets

    def _synthetiser_gtts(self, phrase: str) -> bytes:
        """octets mp3 de gtts ; toute erreur remonte (le pipeline affiche alors le texte seul)."""
        from gtts import gTTS  # import tardif : la ci n'installe pas gtts

        # coupe aux espaces seulement (au plus 3 requêtes par phrase de la faq) et non à chaque virgule
        moteur = gTTS(phrase, lang=LANGUE_GTTS, lang_check=False, timeout=DELAI_GTTS_S,
                      tokenizer_func=lambda texte: [texte])
        octets = self._dans_un_fil(lambda abandon: _audio_gtts(moteur, abandon), DELAI_GTTS_S, "gtts")
        if not octets:  # gtts rend 0 octet sans erreur si la réponse ne contient pas d'audio
            raise RuntimeError(f"gtts n'a rendu aucun audio pour : {phrase!r}")
        return octets
