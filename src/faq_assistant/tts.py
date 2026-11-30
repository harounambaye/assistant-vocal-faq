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
7. cache disque : clé sha-256 de (moteur, voix, débit, phrase normalisée), dans deux dossiers.
   - cache de travail, .cache/tts (déjà ignoré par git) ou TTS_CACHE_DIR : toujours lu en premier,
     seul dossier écrit ou nettoyé. les moteurs rendent des octets en mémoire ; seul le fil
     appelant écrit, dans un fichier temporaire puis par renommage atomique.
   - cache initial, data/tts_cache (versionné) : lu ensuite, jamais écrit, mp3 edge seulement.
     TTS_CACHE_INITIAL=0 le désactive, par exemple pour mesurer edge à froid.
8. pré-génération (EdgeTTS.pregenerer) : les 30 réponses de la faq, telles que retrieval les rend
   au pipeline, et les 4 messages système. chaque texte suit le chemin de la lecture (mêmes
   phrases, mêmes clés ; cache edge, edge, cache gtts, gtts ; une seule voix par texte), une
   phrase à la fois. une phrase du cache initial compte comme déjà en cache, sans copie. un échec
   reste limité à sa phrase et figure au bilan. les .part de plus de AGE_MIN_PART_S, laissés par
   un processus tué en pleine écriture, sont supprimés du cache de travail.
   lancement : à la demande (ligne de commande), ou automatiquement dans un fil démon, une seule
   fois par instance, dès qu'une réponse a été lue jusqu'au bout sans erreur ni interruption ; la
   réponse n'attend jamais ce fil. TTS_PREGENERATION=0 désactive ce lancement automatique.
9. vérification hors ligne (EdgeTTS.verifier_hors_ligne) : lecture seule, sans réseau ni moteur.
   chaque mp3 est parcouru trame par trame (verifier_mp3) ; la structure est vérifiée, pas le son.
   elle suit la lecture : le fichier servi (cache de travail, puis cache initial) décide. tout
   fichier invalide est signalé, même masqué par un autre, jamais supprimé, remplacé ni réparé.

Ligne de commande, depuis la racine du dépôt (le paquet n'est pas installé : src dans PYTHONPATH) :
    PowerShell : $env:PYTHONPATH = "src"; python -m faq_assistant.tts --verifier
    Colab      : !PYTHONPATH=src python -m faq_assistant.tts --pregenerer
--pregenerer prépare le cache puis le vérifie ; --verifier le vérifie seulement.
dossiers : cache de travail TTS_CACHE_DIR, sinon .cache/tts ; cache initial data/tts_cache, en
lecture seule (TTS_CACHE_INITIAL=0 : désactivé).
codes de sortie : 0 complet et valide, 1 incomplet, 2 erreur d'usage, 3 invalide, 4 absent.
"""
from __future__ import annotations

import argparse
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
DOSSIER_CACHE_INITIAL = ROOT / "data" / "tts_cache"  # versionné, lecture seule, mp3 edge seulement
FIN_DE_PHRASE = re.compile(r"(?<=[.!?…])\s+")
AGE_MIN_PART_S = 60.0  # un .part plus ancien est orphelin : l'écriture d'un mp3 en mémoire dure des ms
MESSAGES_SYSTEME = {"MSG_ERROR": MSG_ERROR, "MSG_NO_SPEECH": MSG_NO_SPEECH,
                    "MSG_UNKNOWN": MSG_UNKNOWN, "MSG_URGENT": MSG_URGENT}  # envoyés au tts par pipeline.py
CODES_DE_SORTIE = {"complet": 0, "incomplet": 1, "invalide": 3, "absent": 4}  # 2 : erreur d'usage (argparse)
# mpeg couche 3 : débits en kbit/s par indice et fréquences en hz par code de version (3 : mpeg-1,
# 2 : mpeg-2, 0 : mpeg-2.5), comme mutagen/mp3/__init__.py
_DEBITS_MPEG1 = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
_DEBITS_MPEG2 = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)
_FREQUENCES = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000), 0: (11025, 12000, 8000)}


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


def dossier_cache_initial() -> Path | None:
    """data/tts_cache, ou None si TTS_CACHE_INITIAL=0 ; aucun accès disque."""
    return None if os.getenv("TTS_CACHE_INITIAL", "1").strip() == "0" else DOSSIER_CACHE_INITIAL


def en_cache(fichier: Path) -> bool:
    return fichier.is_file() and fichier.stat().st_size > 0


def _longueur_trame(entete: bytes) -> int | None:
    """octets d'une trame mpeg couche 3 d'après ses 4 octets d'en-tête ; None si l'en-tête est invalide."""
    if len(entete) < 4 or entete[0] != 0xFF or (entete[1] & 0xE0) != 0xE0:
        return None
    version, couche = (entete[1] >> 3) & 0b11, (entete[1] >> 1) & 0b11  # couche 1 : couche 3 (mp3)
    indice_debit, indice_frequence = entete[2] >> 4, (entete[2] >> 2) & 0b11
    if version == 1 or couche != 1 or indice_debit in (0, 15) or indice_frequence == 3:
        return None  # version réservée, autre couche, débit libre ou interdit, fréquence réservée
    debit = (_DEBITS_MPEG1 if version == 3 else _DEBITS_MPEG2)[indice_debit] * 1000
    echantillons_sur_8 = 144 if version == 3 else 72  # 1152 ou 576 échantillons par trame
    return echantillons_sur_8 * debit // _FREQUENCES[version][indice_frequence] + ((entete[2] >> 1) & 1)


def _taille_id3v2(octets: bytes, position: int) -> int | None:
    """octets d'une balise id3v2 (en-tête, contenu, pied éventuel) ; None si son en-tête est invalide."""
    entete = octets[position:position + 10]
    if len(entete) < 10 or entete[3] not in (2, 3, 4) or any(octet & 0x80 for octet in entete[6:]):
        return None  # taille « synchsafe » : 7 bits utiles par octet
    taille = 0
    for octet in entete[6:]:
        taille = (taille << 7) | octet
    return 10 + taille + (10 if entete[3] == 4 and entete[5] & 0x10 else 0)


def verifier_mp3(chemin: Path) -> str | None:
    """None si le fichier est un mp3 structurellement valide, sinon la raison ; lecture seule.

    parcours complet : balises id3v2 au début ou entre deux morceaux concaténés, trames mpeg
    couche 3 toutes complètes, balise id3v1 en fin de fichier. le contenu sonore n'est pas jugé.
    """
    try:
        octets = Path(chemin).read_bytes()
    except FileNotFoundError:
        return "absent"
    except OSError as exc:  # dossier, droits
        return f"illisible : {exc}"
    if not octets:
        return "vide"
    position, trames = 0, 0
    while position < len(octets):
        reste = len(octets) - position
        if octets.startswith(b"ID3", position):
            taille = _taille_id3v2(octets, position)
            if taille is None or taille > reste:
                return f"balise id3 invalide ou tronquée à l'octet {position}"
            position += taille
        elif reste == 128 and octets.startswith(b"TAG", position):
            break  # balise id3v1 : exactement les 128 derniers octets
        elif reste < 4:
            return f"trame tronquée à l'octet {position}"
        else:
            longueur = _longueur_trame(octets[position:position + 4])
            if longueur is None:
                return f"aucune trame mp3 valide à l'octet {position}"
            if longueur > reste:
                return f"trame tronquée à l'octet {position}"
            position += longueur
            trames += 1
    return None if trames else "aucune trame audio"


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


@dataclass
class BilanVerification:
    """lecture hors ligne des textes pré-générés : état global, puis détail par texte et par fichier."""
    etat: str  # complet, incomplet, invalide ou absent (CODES_DE_SORTIE)
    phrases: int  # phrases distinctes à lire
    edge: int  # phrases dont le mp3 edge est valide
    gtts: int  # phrases dont le mp3 gtts est valide
    textes_lisibles: list[str] = field(default_factory=list)  # sources lisibles en entier sans réseau
    textes_incomplets: dict[str, list[str]] = field(default_factory=dict)  # source : phrases sans audio
    invalides: dict[str, str] = field(default_factory=dict)  # fichier présent mais inutilisable : raison
    edge_initial: int = 0  # phrases dont le mp3 edge valide est servi par le cache initial


class EdgeTTS:
    def __init__(self, voice: str | None = None, rate: str | None = None,
                 cache_dir: str | Path | None = None, cache_initial: str | Path | None = None):
        """sans argument : voix et débit de config.py, dossiers de l'environnement (dossier_de_cache,
        dossier_cache_initial). aucun import, accès disque ni réseau ici."""
        self.voice = voice or SETTINGS.tts_voice
        self.rate = rate or SETTINGS.tts_rate
        self.cache_dir = Path(cache_dir) if cache_dir is not None else dossier_de_cache()
        self.cache_initial = Path(cache_initial) if cache_initial is not None else dossier_cache_initial()
        self._verrou_disjoncteur = threading.Lock()
        self._edge_coupe_jusqu_a = 0.0  # heure (monotonic) avant laquelle edge n'est pas réessayé
        self._places = threading.BoundedSemaphore(MAX_FILS_SYNTHESE)
        self._pregeneration_auto = os.getenv("TTS_PREGENERATION", "1").strip() != "0"
        self._verrou_pregeneration = threading.Lock()
        self._fil_pregeneration: threading.Thread | None = None  # créé une seule fois par instance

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
            self._lancer_pregeneration_auto()  # atteint seulement si la réponse a été lue jusqu'au bout
        finally:
            # erreur ou lecture interrompue : on n'attend pas les phrases restantes
            preparation.shutdown(wait=False, cancel_futures=True)

    def _lancer_pregeneration_auto(self) -> None:
        """pregenerer() dans un fil démon, une fois par instance, jamais attendu ; ne lève jamais."""
        if not self._pregeneration_auto:
            return
        with self._verrou_pregeneration:
            if self._fil_pregeneration is not None:  # déjà lancée, même si elle a échoué
                return
            self._fil_pregeneration = threading.Thread(target=self._pregenerer_en_arriere_plan,
                                                       name="tts-pregeneration", daemon=True)
            try:
                self._fil_pregeneration.start()
            except Exception as exc:  # plus de fil possible, interpréteur en arrêt : la réponse est intacte
                log.warning("pré-génération automatique non lancée : %s", exc)
                return
        log.info("pré-génération automatique lancée en arrière-plan")

    def _pregenerer_en_arriere_plan(self) -> None:
        try:
            self.pregenerer()
        except Exception:  # faq illisible ou bug : journalisée avec sa trace, jamais relevée
            log.exception("pré-génération automatique interrompue")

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
                deja = {moteur: self._trouver(moteur, phrase) is not None for moteur in ("edge", "gtts")}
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

    def verifier_hors_ligne(self) -> BilanVerification:
        """état du cache des textes pré-générés ; ni réseau ni moteur, et rien n'est créé ni modifié.

        un texte est lisible si chaque phrase a un mp3 valide en suivant la lecture : edge tant
        qu'aucune phrase du texte n'est passée à gtts, gtts ensuite ; pour chaque moteur, le fichier
        servi est celui du cache de travail, sinon celui du cache initial. priorité des états :
        absent (aucun fichier), invalide (un fichier présent est vide ou mal formé, même masqué),
        incomplet, complet.
        """
        raisons: dict[tuple[str, str], str | None] = {}  # (moteur, phrase) : None si le mp3 servi est valide
        lisibles: list[str] = []
        incomplets: dict[str, list[str]] = {}
        invalides: dict[str, str] = {}
        initiales: set[str] = set()  # phrases dont le mp3 edge valide vient du cache initial
        for source, texte in textes_a_pregenerer():
            sur_gtts, manquantes = False, []
            for phrase in phrases_a_synthetiser(texte):
                for moteur in ("edge", "gtts"):
                    if (moteur, phrase) not in raisons:
                        raison, servi = self._controler(moteur, phrase, invalides)
                        raisons[moteur, phrase] = raison
                        if raison is None and servi != self._fichier(moteur, phrase):
                            initiales.add(phrase)
                if not sur_gtts and raisons["edge", phrase] is None:
                    continue
                if raisons["gtts", phrase] is None:
                    sur_gtts = True
                else:
                    manquantes.append(phrase)
            if manquantes:
                incomplets[source] = manquantes
            else:
                lisibles.append(source)
        phrases = {phrase for _, phrase in raisons}
        if not invalides and all(raison == "absent" for raison in raisons.values()):
            etat = "absent"
        else:
            etat = "invalide" if invalides else "incomplet" if incomplets else "complet"
        return BilanVerification(etat, len(phrases), sum(raisons["edge", p] is None for p in phrases),
                                 sum(raisons["gtts", p] is None for p in phrases), lisibles, incomplets,
                                 invalides, edge_initial=len(initiales))

    def _controler(self, moteur: str, phrase: str,
                   invalides: dict[str, str]) -> tuple[str | None, Path | None]:
        """(raison du fichier servi, None s'il est valide ; fichier servi, None si aucun) ; lecture seule.

        chaque fichier présent mais invalide est ajouté à invalides, même s'il est masqué par un autre.
        """
        raison_servie, servi = "absent", None
        for fichier in self._fichiers_lus(moteur, phrase):
            raison = verifier_mp3(fichier)
            if raison not in (None, "absent"):
                invalides[str(fichier)] = raison
            if servi is None and en_cache(fichier):
                raison_servie, servi = raison, fichier
        return raison_servie, servi

    def _produire(self, phrase: str, sur_gtts: threading.Event) -> tuple[str, str]:
        """(chemin du mp3, moteur) : cache edge, edge, puis cache gtts, gtts ; erreur de gtts : remonte."""
        if not sur_gtts.is_set():
            servi = self._trouver("edge", phrase)
            if servi is not None:  # même disjoncteur ouvert : garantie hors ligne
                return str(servi), "edge"
            cible = self._fichier("edge", phrase)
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
        servi = self._trouver("gtts", phrase)
        if servi is None:
            servi = self._fichier("gtts", phrase)
            self._ecrire(servi, self._synthetiser_gtts(phrase))
        return str(servi), "gtts"

    def _fichier(self, moteur: str, phrase: str) -> Path:
        """mp3 de la phrase pour ce moteur dans le cache de travail, seul écrit ; seule source des clés."""
        voix, debit = (self.voice, self.rate) if moteur == "edge" else (LANGUE_GTTS, "")
        return self.cache_dir / f"{cle_de_cache(moteur, voix, debit, phrase)}.mp3"

    def _fichiers_lus(self, moteur: str, phrase: str) -> list[Path]:
        """emplacements lus, dans l'ordre : cache de travail, puis cache initial (edge seulement)."""
        travail = self._fichier(moteur, phrase)
        if moteur == "edge" and self.cache_initial is not None:
            return [travail, self.cache_initial / travail.name]
        return [travail]

    def _trouver(self, moteur: str, phrase: str) -> Path | None:
        """premier mp3 non vide parmi les emplacements lus ; None si aucun."""
        return next((fichier for fichier in self._fichiers_lus(moteur, phrase) if en_cache(fichier)), None)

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


# ---- ligne de commande ----------------------------------------------------------------

def _afficher_verification(bilan: BilanVerification) -> None:
    total = len(bilan.textes_lisibles) + len(bilan.textes_incomplets)
    print(f"textes lisibles hors ligne : {len(bilan.textes_lisibles)}/{total}")
    print(f"phrases : {bilan.phrases}, mp3 edge valides : {bilan.edge}, mp3 gtts valides : {bilan.gtts}")
    print(f"mp3 edge lus dans le cache initial : {bilan.edge_initial}")
    for fichier, raison in bilan.invalides.items():
        print(f"  fichier invalide, laissé en place : {fichier} : {raison}")
    if bilan.etat != "absent":  # absent : toutes les phrases manquent, la liste n'apprend rien
        for source, phrases in bilan.textes_incomplets.items():
            print(f"  {source} incomplet, sans audio lisible : " + " | ".join(f"« {p} »" for p in phrases))
    libelle = "complet et valide" if bilan.etat == "complet" else bilan.etat
    print(f"état : {libelle} (code {CODES_DE_SORTIE[bilan.etat]})")


def main(argv: list[str] | None = None) -> int:
    """pré-génère et/ou vérifie le cache de travail, avec le cache initial ; rend le code de vérification."""
    analyseur = argparse.ArgumentParser(prog="python -m faq_assistant.tts",
                                        description="cache audio des réponses faq et des messages système")
    commande = analyseur.add_mutually_exclusive_group(required=True)
    commande.add_argument("--pregenerer", action="store_true", help="prépare le cache puis le vérifie")
    commande.add_argument("--verifier", action="store_true", help="vérifie le cache sans réseau ni écriture")
    options = analyseur.parse_args(argv)
    logging.basicConfig(format="%(levelname)s %(message)s")  # avertissements : échecs de la pré-génération
    moteur = EdgeTTS()
    print(f"cache tts : {moteur.cache_dir}")
    if moteur.cache_initial is None:
        print("cache initial : désactivé (TTS_CACHE_INITIAL=0)")
    else:
        absent = "" if moteur.cache_initial.is_dir() else " (absent)"
        print(f"cache initial (lecture seule) : {moteur.cache_initial}{absent}")
    if options.pregenerer:
        bilan = moteur.pregenerer()
        print(f"pré-génération : {len(bilan.deja_en_cache)} déjà en cache, {len(bilan.edge)} edge, "
              f"{len(bilan.gtts)} gtts, {len(bilan.echecs)} échecs, {bilan.parts_supprimes} .part supprimés")
    verification = moteur.verifier_hors_ligne()
    _afficher_verification(verification)
    return CODES_DE_SORTIE[verification.etat]


if __name__ == "__main__":
    raise SystemExit(main())
