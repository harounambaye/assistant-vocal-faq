"""Synthèse vocale phrase par phrase. PROPRIÉTAIRE : Papa.

Contrat : EdgeTTS().synthesize_stream(text) -> Iterator[str] (un fichier mp3 par phrase).

Choix retenus :
1. le texte reçu est celui qu'affiche l'écran : il est normalisé ici (text_norm.normalize_for_tts)
   puis découpé en phrases ; l'affichage n'est jamais modifié.
2. une phrase = un fichier mp3, rendu dès qu'il est prêt ; la phrase suivante se prépare en
   parallèle pendant que la précédente est jouée. l'ordre des phrases est conservé.
3. cache disque : clé sha-256 de (moteur, voix, débit, phrase normalisée), dossier .cache/tts
   (déjà ignoré par git) ou TTS_CACHE_DIR. écriture dans un fichier temporaire puis renommage
   atomique : un mp3 tronqué n'entre jamais dans le cache.
4. edge tts : DELAI_EDGE_S au plus par phrase (asyncio.wait_for, car edge-tts ne borne que la
   connexion et chaque lecture), dans un fil de travail, ce qui marche aussi dans un notebook.
   jamais Communicate.stream_sync, qui se bloque si le flux échoue.
5. toute erreur remonte : le pipeline affiche alors le texte seul (pipeline.py).
À venir : repli gTTS (MT3.2) ; pré-génération des 30 réponses et des 4 messages (MT3.3).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import uuid
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from .config import ROOT, SETTINGS
from .text_norm import normalize_for_tts

log = logging.getLogger(__name__)

DELAI_EDGE_S = 4.0  # d-t3 : valeur initiale, à ajuster après mesure
PHRASES_EN_AVANCE = 2  # synthétisées en parallèle : la phrase rendue et la suivante
DOSSIER_CACHE_DEFAUT = ROOT / ".cache" / "tts"
FIN_DE_PHRASE = re.compile(r"(?<=[.!?…])\s+")


def decouper_en_phrases(texte: str) -> list[str]:
    """phrases non vides, coupées après . ! ? ou … suivis d'un blanc ; ponctuation conservée."""
    return [phrase for phrase in (p.strip() for p in FIN_DE_PHRASE.split(texte)) if phrase]


def cle_de_cache(moteur: str, voix: str, debit: str, phrase: str) -> str:
    """empreinte sha-256 ; json rend l'assemblage des quatre champs sans ambiguïté."""
    return hashlib.sha256(json.dumps([moteur, voix, debit, phrase]).encode("utf-8")).hexdigest()


def dossier_de_cache() -> Path:
    return Path(os.getenv("TTS_CACHE_DIR") or DOSSIER_CACHE_DEFAUT)


class EdgeTTS:
    def __init__(self, voice: str | None = None, rate: str | None = None,
                 cache_dir: str | Path | None = None):
        """sans argument : voix et débit de config.py. aucun import, accès disque ni réseau ici."""
        self.voice = voice or SETTINGS.tts_voice
        self.rate = rate or SETTINGS.tts_rate
        self.cache_dir = Path(cache_dir) if cache_dir is not None else dossier_de_cache()

    def synthesize_stream(self, text: str) -> Iterator[str]:
        phrases = iter(decouper_en_phrases(normalize_for_tts(text)))
        preparation = ThreadPoolExecutor(max_workers=PHRASES_EN_AVANCE, thread_name_prefix="tts")
        try:
            en_cours = deque(preparation.submit(self._produire, p)
                             for p in islice(phrases, PHRASES_EN_AVANCE))
            while en_cours:
                chemin = en_cours.popleft().result()
                en_cours.extend(preparation.submit(self._produire, p) for p in islice(phrases, 1))
                yield chemin
        finally:
            # erreur ou lecture interrompue : on n'attend pas les phrases restantes
            preparation.shutdown(wait=False, cancel_futures=True)

    def _produire(self, phrase: str) -> str:
        """chemin du mp3 de la phrase : depuis le cache, sinon synthétisé puis mis en cache."""
        cible = self.cache_dir / f"{cle_de_cache('edge', self.voice, self.rate, phrase)}.mp3"
        if cible.is_file() and cible.stat().st_size > 0:
            return str(cible)
        log.debug("synthèse edge : %s", phrase)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temporaire = cible.with_name(f"{cible.stem}.{uuid.uuid4().hex}.part")  # un par écrivain
        try:
            self._synthetiser_edge(phrase, temporaire)
            os.replace(temporaire, cible)
        finally:
            temporaire.unlink(missing_ok=True)
        return str(cible)

    def _synthetiser_edge(self, phrase: str, fichier: Path) -> None:
        import edge_tts  # import tardif : la ci n'installe pas edge-tts

        delai_socket = math.ceil(DELAI_EDGE_S)  # edge-tts exige des entiers
        communicate = edge_tts.Communicate(phrase, self.voice, rate=self.rate,
                                           connect_timeout=delai_socket, receive_timeout=delai_socket)
        asyncio.run(asyncio.wait_for(communicate.save(str(fichier)), DELAI_EDGE_S))
