"""Tests de la normalisation pour le TTS : convertisseur, montants, téléphones, codes, sigles."""
from __future__ import annotations

import json
import re

import pytest

from faq_assistant import config
from faq_assistant.config import MSG_UNKNOWN, SETTINGS
from faq_assistant.text_norm import PRONONCIATIONS, nombre_en_lettres, normalize_for_tts

TELEPHONE = "trente-trois, huit cent soixante-sept, soixante-six, soixante-six"


# ---- convertisseur ---------------------------------------------------------------

@pytest.mark.parametrize(("n", "attendu"), [
    (0, "zéro"), (1, "un"), (10, "dix"), (16, "seize"), (17, "dix-sept"), (19, "dix-neuf"),
    (20, "vingt"), (21, "vingt et un"), (22, "vingt-deux"), (30, "trente"), (61, "soixante et un"),
    (69, "soixante-neuf"), (70, "soixante-dix"), (71, "soixante et onze"), (72, "soixante-douze"),
    (77, "soixante-dix-sept"), (80, "quatre-vingts"), (81, "quatre-vingt-un"), (82, "quatre-vingt-deux"),
    (90, "quatre-vingt-dix"), (91, "quatre-vingt-onze"), (99, "quatre-vingt-dix-neuf"),
    (100, "cent"), (101, "cent un"), (180, "cent quatre-vingts"), (200, "deux cents"),
    (201, "deux cent un"), (280, "deux cent quatre-vingts"), (1000, "mille"), (1001, "mille un"),
    (2000, "deux mille"), (21000, "vingt et un mille"), (80000, "quatre-vingt mille"),
    (81000, "quatre-vingt-un mille"), (200000, "deux cent mille"), (280000, "deux cent quatre-vingt mille"),
    (1000000, "un million"), (2000000, "deux millions"), (80000000, "quatre-vingts millions"),
    (200000000, "deux cents millions"), (1000000000, "un milliard"), (3000001000, "trois milliards mille"),
    (4689, "quatre mille six cent quatre-vingt-neuf"), (5950, "cinq mille neuf cent cinquante"),
    (18460, "dix-huit mille quatre cent soixante"),
    (999999999999, "neuf cent quatre-vingt-dix-neuf milliards neuf cent quatre-vingt-dix-neuf millions "
                   "neuf cent quatre-vingt-dix-neuf mille neuf cent quatre-vingt-dix-neuf"),
])
def test_nombre_en_lettres(n, attendu):
    assert nombre_en_lettres(n) == attendu


@pytest.mark.parametrize("n", [-1, 10**12])
def test_nombre_hors_plage_refuse(n):
    with pytest.raises(ValueError):
        nombre_en_lettres(n)


# ---- montants, décimales et unités ------------------------------------------------

@pytest.mark.parametrize(("texte", "attendu"), [
    ("136,49", "cent trente-six virgule quarante-neuf"),
    ("136.49", "cent trente-six virgule quarante-neuf"),
    ("0,05", "zéro virgule zéro cinq"),
    ("2,50", "deux virgule cinquante"),
    ("18 460", "dix-huit mille quatre cent soixante"),
    ("1 000 000", "un million"),
    ("4689", "quatre mille six cent quatre-vingt-neuf"),
    ("4 689 FCFA", "quatre mille six cent quatre-vingt-neuf francs C F A"),
    ("4689 F CFA", "quatre mille six cent quatre-vingt-neuf francs C F A"),
    ("5 950 XOF", "cinq mille neuf cent cinquante francs C F A"),
    ("4\u00a0689\u202fFCFA", "quatre mille six cent quatre-vingt-neuf francs C F A"),
    ("82 F", "quatre-vingt-deux francs"),
    ("1 F", "un franc"),
    ("82 Francs", "quatre-vingt-deux Francs"),
    ("250 kWh", "deux cent cinquante kilowattheures"),
    ("250kWh", "deux cent cinquante kilowattheures"),
    ("1 kWh", "un kilowattheure"),
    ("1,5 kWh", "un virgule cinq kilowattheure"),
    ("6 kW", "six kilowatts"),
    ("18 %", "dix-huit pour cent"),
    ("18%", "dix-huit pour cent"),
    ("18\u00a0%", "dix-huit pour cent"),
    ("18  %", "dix-huit pour cent"),
    ("le prix du kWh", "le prix du kilowattheure"),
    ("en FCFA", "en francs C F A"),
])
def test_montants_decimales_et_unites(texte, attendu):
    assert normalize_for_tts(texte) == attendu


# ---- téléphones ------------------------------------------------------------------

@pytest.mark.parametrize(("texte", "attendu"), [
    ("33 867 66 66", TELEPHONE),
    ("33\u00a0867\u00a066\u00a066", TELEPHONE),
    ("338676666", TELEPHONE),
    ("800 00 00 00", "huit cents, zéro zéro, zéro zéro, zéro zéro"),
    ("appelez le 33 867 66 66.", f"appelez le {TELEPHONE}."),
    ("123 456 789", "cent vingt-trois millions quatre cent cinquante-six mille sept cent quatre-vingt-neuf"),
    ("12345678", "un deux trois quatre cinq six sept huit"),
])
def test_telephones_et_longues_suites(texte, attendu):
    assert normalize_for_tts(texte) == attendu


# ---- codes clavier ---------------------------------------------------------------

@pytest.mark.parametrize(("texte", "attendu"), [
    ("Tapez 804 puis Entrée", "Tapez huit, zéro, quatre puis Entrée"),
    ("tapez 801.", "tapez huit, zéro, un."),
    ("avec le code 804", "avec le code huit, zéro, quatre"),
    ("Codes 801", "Codes huit, zéro, un"),
    ("Composez le 801", "Composez le huit, zéro, un"),
    ("saisissez 804", "saisissez huit, zéro, quatre"),
    ("taper 804", "taper huit, zéro, quatre"),
    ("la tranche 150", "la tranche cent cinquante"),
    ("décode 12", "décode douze"),
    ("le code de vingt chiffres", "le code de vingt chiffres"),
])
def test_codes_clavier_chiffre_par_chiffre(texte, attendu):
    assert normalize_for_tts(texte) == attendu


# ---- sigles et mots du compteur --------------------------------------------------

@pytest.mark.parametrize(("sigle", "prononciation"), PRONONCIATIONS.items())
def test_chaque_sigle_du_dictionnaire(sigle, prononciation):
    assert normalize_for_tts(f"le {sigle}.") == f"le {prononciation}."


@pytest.mark.parametrize(("texte", "attendu"), [
    ("l'UEMOA", "l'Uémoa"),
    ("TVAX", "TVAX"),
    ("XTVA", "XTVA"),
    ("tva", "tva"),
    ("SUCCES ou ACCEPTE", "succès ou accepté"),
])
def test_sigles_limites_de_mots_et_casse(texte, attendu):
    assert normalize_for_tts(texte) == attendu


# ---- ponctuation, texte inchangé -------------------------------------------------

@pytest.mark.parametrize(("texte", "attendu"), [
    ("de 151 à 250, et", "de cent cinquante et un à deux cent cinquante, et"),
    ("250.", "deux cent cinquante."),
    ("(250)", "(deux cent cinquante)"),
    ("Bonjour, comment puis-je vous aider ?", "Bonjour, comment puis-je vous aider ?"),
    ("", ""),
])
def test_ponctuation_conservee_et_texte_sans_nombre_inchange(texte, attendu):
    assert normalize_for_tts(texte) == attendu


# ---- phrases complètes de la faq -------------------------------------------------

@pytest.mark.parametrize(("texte", "attendu"), [
    ("Tapez 804 puis Entrée sur le clavier : le numéro du compteur s'affiche. Vérifiez qu'il correspond "
     "bien au numéro inscrit sur votre ticket avant de saisir le code.",
     "Tapez huit, zéro, quatre puis Entrée sur le clavier : le numéro du compteur s'affiche. Vérifiez "
     "qu'il correspond bien au numéro inscrit sur votre ticket avant de saisir le code."),
    ("Les frais d'abonnement Woyofal sont de 4 689 francs CFA en monophasé et de 5 950 francs CFA en "
     "triphasé.",
     "Les frais d'abonnement Woyofal sont de quatre mille six cent quatre-vingt-neuf francs C F A en "
     "monophasé et de cinq mille neuf cent cinquante francs C F A en triphasé."),
    ("Pour un usage domestique petite puissance, le kilowattheure coûte 82 francs en première tranche, "
     "136,49 francs en deuxième tranche et 159,36 francs en troisième tranche.",
     "Pour un usage domestique petite puissance, le kilowattheure coûte quatre-vingt-deux francs en "
     "première tranche, cent trente-six virgule quarante-neuf francs en deuxième tranche et cent "
     "cinquante-neuf virgule trente-six francs en troisième tranche."),
    ("Sur le mois, la première tranche va de 0 à 150 kilowattheures au tarif réduit, la deuxième de 151 à "
     "250, et la troisième au-delà de 250 kilowattheures.",
     "Sur le mois, la première tranche va de zéro à cent cinquante kilowattheures au tarif réduit, la "
     "deuxième de cent cinquante et un à deux cent cinquante, et la troisième au-delà de deux cent "
     "cinquante kilowattheures."),
    ("La TVA de 18 pour cent s'applique uniquement à la consommation au-delà de 250 kilowattheures par "
     "mois.",
     "La T V A de dix-huit pour cent s'applique uniquement à la consommation au-delà de deux cent "
     "cinquante kilowattheures par mois."),
    (MSG_UNKNOWN,
     "Je ne suis pas sûr d'avoir la bonne réponse. Pour être aidé, appelez le service client Senelec au "
     f"{TELEPHONE}."),
], ids=["Q04", "Q14", "Q23", "Q24", "Q25", "MSG_UNKNOWN"])
def test_phrases_completes_de_la_faq(texte, attendu):
    assert normalize_for_tts(texte) == attendu


# ---- contrôle global : tout ce que le tts peut avoir à lire ----------------------

def textes_a_lire():
    """questions, réponses et messages système : (identifiant, texte)."""
    fiches = json.loads(SETTINGS.faq_path.read_text(encoding="utf-8"))["faq"]
    messages = [(nom, getattr(config, nom)) for nom in dir(config) if nom.startswith("MSG_")]
    return ([(f"{f['id']}_question", f["question"]) for f in fiches]
            + [(f"{f['id']}_reponse", f["reponse"]) for f in fiches] + messages)


TEXTES_A_LIRE = textes_a_lire()


@pytest.mark.parametrize("texte", [t for _, t in TEXTES_A_LIRE], ids=[i for i, _ in TEXTES_A_LIRE])
def test_controle_global_rien_d_illisible_et_idempotent(texte):
    sortie = normalize_for_tts(texte)
    assert not re.search(r"\d", sortie)
    assert not re.search(r"%|\bkWh?\b|\bFCFA\b", sortie)
    assert not re.findall(r"\b[A-ZÀ-Ý]{2,}\b", sortie)  # tout sigle du corpus est dans le dictionnaire
    assert normalize_for_tts(sortie) == sortie
