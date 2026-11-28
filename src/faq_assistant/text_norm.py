"""Normalisation du texte avant TTS. PROPRIÉTAIRE : Papa.

Contrat : normalize_for_tts(text) -> str, appelé par tts.py avant le découpage en phrases ;
le texte affiché à l'écran garde ses chiffres.

Choix retenus (passes ordonnées : chaque passe remplace les chiffres qu'elle lit) :
1. codes clavier, après « code », « tapez », « composez »... : chiffre par chiffre,
   « Tapez 804 » -> « Tapez huit, zéro, quatre ».
2. téléphones, lus par groupes : « 33 867 66 66 » -> « trente-trois, huit cent soixante-sept,
   soixante-six, soixante-six ». une suite de 3 groupes ou plus dont un groupe (après le
   premier) n'a pas 3 chiffres est un numéro ; sinon c'est un montant (« 18 460 »).
3. montants et nombres en toutes lettres, convertisseur maison sans dépendance, orthographe
   traditionnelle (« vingt et un », « quatre-vingts » mais « quatre-vingt mille ») ; décimales
   avec « virgule » ; unités en toutes lettres (francs CFA, kilowattheures, pour cent).
4. sigles et mots affichés par le compteur : dictionnaire PRONONCIATIONS, à ajuster à l'écoute.
Périmètre : les nombres de la faq. le llm ne peut pas en ajouter (llm.numbers_are_grounded),
seulement changer leur forme : 4689, FCFA, kWh, %, 136.49, espaces insécables.
"""
from __future__ import annotations

import re

UNITES = ("zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix",
          "onze", "douze", "treize", "quatorze", "quinze", "seize")
DIZAINES = {2: "vingt", 3: "trente", 4: "quarante", 5: "cinquante", 6: "soixante"}
GRANDS_NOMBRES = ((10**9, "milliard"), (10**6, "million"))
MAXIMUM = 10**12 - 1

SEPARATEUR_CHIFFRES = ", "  # codes : une courte pause entre les chiffres, à valider à l'écoute
SEPARATEUR_GROUPES = ", "  # téléphones : une pause entre les groupes
PRONONCIATIONS = {
    # sigles épelés
    "CFA": "C F A", "CRSE": "C R S E", "STS": "S T S", "TVA": "T V A",
    # sigles lus comme des mots
    "COSSUEL": "Cossuel", "UEMOA": "Uémoa",
    # messages du compteur, en minuscules pour ne pas être épelés
    "ACCEPTE": "accepté", "CONNECT": "connect", "ECHEC": "échec", "FAILED": "failed", "SUCCES": "succès",
}

ESPACES_SPECIAUX = re.compile(r"[\u00a0\u202f\u2009]")
CODE = re.compile(r"\b((?:codes?|tapez|taper|composez|composer|saisissez|saisir)\s+(?:le\s+)?)(\d+)\b",
                  re.IGNORECASE)
GROUPES = re.compile(r"(?<![\d,.])\d{2,3}(?: \d{2,3}){2,}(?!\d)")
SUITE_LONGUE = re.compile(r"(?<![\d,.])\d{7,}(?!\d)")
NOMBRE = re.compile(r"(?<![\d,.])(\d{1,3}(?: \d{3})+|\d+)(?:[,.](\d+))?(?!\d)"
                    r"(?:\s?(kWh|kW|%|F\s?CFA|FCFA|XOF|F)(?!\w))?")
UNITE_SEULE = re.compile(r"(?<!\w)(kWh|kW|FCFA|%)(?!\w)")
SIGLE = re.compile(r"\b(" + "|".join(sorted(PRONONCIATIONS, key=len, reverse=True)) + r")\b")
ESPACES_MULTIPLES = re.compile(r" {2,}")


def _moins_de_cent(n: int, final: bool = True) -> str:
    if n <= 16:
        return UNITES[n]
    if n < 20:
        return "dix-" + UNITES[n - 10]
    dizaine, unite = divmod(n, 10)
    if dizaine in (7, 9):  # soixante-dix et quatre-vingt-dix se comptent en base vingt
        if n == 71:
            return "soixante et onze"
        base = "soixante" if dizaine == 7 else "quatre-vingt"
        return f"{base}-{_moins_de_cent(10 + unite)}"
    if dizaine == 8:
        if unite == 0:
            return "quatre-vingts" if final else "quatre-vingt"
        return "quatre-vingt-" + UNITES[unite]
    if unite == 0:
        return DIZAINES[dizaine]
    return DIZAINES[dizaine] + (" et " if unite == 1 else "-") + UNITES[unite]


def _moins_de_mille(n: int, final: bool = True) -> str:
    """final=False devant « mille » : « deux cent mille », « quatre-vingt mille »."""
    centaine, reste = divmod(n, 100)
    if centaine == 0:
        return _moins_de_cent(reste, final)
    tete = "cent" if centaine == 1 else UNITES[centaine] + " cent"
    if reste == 0:
        return tete + ("s" if centaine > 1 and final else "")
    return f"{tete} {_moins_de_cent(reste, final)}"


def nombre_en_lettres(n: int) -> str:
    """entier de 0 à 999 999 999 999 en toutes lettres, orthographe traditionnelle."""
    if not 0 <= n <= MAXIMUM:
        raise ValueError(f"nombre hors plage : {n}")
    if n == 0:
        return UNITES[0]
    mots = []
    for valeur, nom in GRANDS_NOMBRES:  # million et milliard sont des noms : ils s'accordent
        quotient, n = divmod(n, valeur)
        if quotient:
            mots.append(f"{_moins_de_mille(quotient)} {nom}{'s' if quotient > 1 else ''}")
    milliers, n = divmod(n, 1000)
    if milliers:
        mots.append("mille" if milliers == 1 else _moins_de_mille(milliers, final=False) + " mille")
    if n:
        mots.append(_moins_de_mille(n))
    return " ".join(mots)


def chiffre_par_chiffre(chiffres: str, separateur: str = " ") -> str:
    return separateur.join(UNITES[int(c)] for c in chiffres)


def _entier(chiffres: str) -> str:
    """entier écrit en chiffres ; au-delà de la plage du convertisseur, chiffre par chiffre."""
    return nombre_en_lettres(int(chiffres)) if int(chiffres) <= MAXIMUM else chiffre_par_chiffre(chiffres)


def _groupes(groupes: list[str]) -> str:
    """groupes d'un numéro ; un groupe qui commence par 0 est lu chiffre par chiffre (« 00 »)."""
    return SEPARATEUR_GROUPES.join(chiffre_par_chiffre(g) if g.startswith("0") else _entier(g)
                                   for g in groupes)


def _code(m: re.Match[str]) -> str:
    return m.group(1) + chiffre_par_chiffre(m.group(2), SEPARATEUR_CHIFFRES)


def _telephone(m: re.Match[str]) -> str:
    groupes = m.group().split(" ")
    if all(len(g) == 3 for g in groupes[1:]):  # séparateurs de milliers : c'est un montant
        return m.group()
    return _groupes(groupes)


def _suite_longue(m: re.Match[str]) -> str:
    chiffres = m.group()
    if len(chiffres) == 9:  # numéro sénégalais écrit sans espaces : groupes 2-3-2-2
        return _groupes([chiffres[:2], chiffres[2:5], chiffres[5:7], chiffres[7:]])
    return chiffre_par_chiffre(chiffres)


def _unite(unite: str, valeur: float) -> str:
    pluriel = "s" if valeur >= 2 else ""
    if unite == "%":
        return "pour cent"
    if unite == "kWh":
        return "kilowattheure" + pluriel
    if unite == "kW":
        return "kilowatt" + pluriel
    return "franc" + pluriel + ("" if unite == "F" else " CFA")


def _nombre(m: re.Match[str]) -> str:
    entier, decimales, unite = m.groups()
    chiffres = entier.replace(" ", "")
    mots = _entier(chiffres)
    if decimales:
        lues = chiffre_par_chiffre(decimales) if decimales.startswith("0") else _entier(decimales)
        mots += " virgule " + lues
    if unite is None:
        return mots
    return f"{mots} {_unite(unite, float(chiffres + '.' + (decimales or '0')))}"


def _unite_seule(m: re.Match[str]) -> str:
    return {"kWh": "kilowattheure", "kW": "kilowatt", "FCFA": "francs CFA", "%": "pour cent"}[m.group()]


def normalize_for_tts(text: str) -> str:
    """texte prêt à être lu : plus aucun chiffre, unité abrégée ni sigle connu en majuscules."""
    texte = ESPACES_SPECIAUX.sub(" ", text)
    texte = CODE.sub(_code, texte)
    texte = GROUPES.sub(_telephone, texte)
    texte = SUITE_LONGUE.sub(_suite_longue, texte)
    texte = NOMBRE.sub(_nombre, texte)
    texte = UNITE_SEULE.sub(_unite_seule, texte)
    texte = SIGLE.sub(lambda m: PRONONCIATIONS[m.group()], texte)
    return ESPACES_MULTIPLES.sub(" ", texte)
