"""Nettoie le logo Senelec Woyofal capturé d'une vidéo. PROPRIÉTAIRE : Harouna.

    python scripts/clean_logo.py assets/logo-senelec-woyofal-source.png assets/logo-senelec-woyofal.png

1. fond gris et trait de séparation -> transparents (les couleurs de bord sont « démélangées »
   du gris pour éviter un liseré) ; les textes foncés restent opaques ;
2. agrandi x2 puis netteté renforcée (la capture est floue) ;
3. recadré au plus près du dessin, avec une petite marge ;
4. ramené à HAUTEUR_MAX px de haut (affiché à 64 px : net sur écran haute densité, page légère).
Requiert Pillow (installé avec Gradio).
"""
from __future__ import annotations

import colorsys
import sys

from PIL import Image, ImageEnhance, ImageFilter

FOND = (226, 226, 226)  # gris de la capture
HAUTEUR_MAX = 200


def detourer(im: Image.Image) -> Image.Image:
    im = im.convert("RGBA")
    px = im.load()
    for y in range(im.height):
        for x in range(im.width):
            r, g, b, _ = px[x, y]
            _, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
            if v < 0.55:  # texte foncé (« L'électricité prépayée »)
                continue
            a = min(1.0, max(0.0, (s - 0.07) / 0.18))
            if a <= 0:
                px[x, y] = (255, 255, 255, 0)
                continue
            # couleur d'origine avant mélange avec le gris : c = (pixel - (1 - a) * fond) / a
            c = [min(255, max(0, round((p - (1 - a) * f) / a))) for p, f in zip((r, g, b), FOND, strict=True)]
            px[x, y] = (*c, round(a * 255))
    return im


def nettoyer(source: str, cible: str) -> None:
    im = detourer(Image.open(source))
    im = im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
    im = im.filter(ImageFilter.UnsharpMask(radius=2.2, percent=140, threshold=2))
    alpha = im.getchannel("A")
    im = ImageEnhance.Color(im.convert("RGB")).enhance(1.12)
    im.putalpha(alpha)
    boite = alpha.point(lambda a: 255 if a > 40 else 0).getbbox()
    if boite:
        marge = 12
        gauche, haut, droite, bas = boite
        im = im.crop((max(0, gauche - marge), max(0, haut - marge),
                      min(im.width, droite + marge), min(im.height, bas + marge)))
    if im.height > HAUTEUR_MAX:
        im = im.resize((round(im.width * HAUTEUR_MAX / im.height), HAUTEUR_MAX), Image.LANCZOS)
    im.save(cible, optimize=True)
    print(f"{cible} : {im.width} x {im.height}")


if __name__ == "__main__":
    nettoyer(sys.argv[1], sys.argv[2])
