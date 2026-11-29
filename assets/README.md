# Habillage de l'app (PROPRIÉTAIRE : Harouna)

| Fichier | Rôle |
|---|---|
| `fatou.svg` | Fatou, conseillère dessinée (personnage original, voilée). Chaque partie animée a un `id` (`fatou-head`, `fatou-ear-glow`, `fatou-hand`, `fatou-mouth-shape`…). |
| `app.css` | Palette Senelec (dégradé violet → orange) et Woyofal (rouge, bleu), mise en page, poses des 5 états (`idle`, `listening`, `paused`, `thinking`, `speaking`). |
| `app.js` | Passe d'un état à l'autre (`window.woyofal.set`), bouton Pause, mouvement des lèvres calé sur la voix de synthèse. |

## Logo officiel

L'app affiche le logo s'il est présent ici, sous l'un de ces noms (le premier trouvé l'emporte) :

```
assets/logo-senelec-woyofal.svg
assets/logo-senelec-woyofal.png
assets/logo-senelec-woyofal.webp
assets/logo-senelec-woyofal.jpg
```

Sans fichier, un logotype neutre (éclair + « Senelec WOYOFAL » en texte) s'affiche à la place.
On ne redessine pas le logo de Senelec : on part du fichier officiel, ou rien.
Hauteur affichée : 64 px.

Le logo actuel vient d'une capture vidéo (fond gris, flou) : `logo-senelec-woyofal-source.png`.
`scripts/clean_logo.py` en tire `logo-senelec-woyofal.png` : fond et trait gris retirés,
agrandi puis plus net, recadré, 200 px de haut. Pour un nouveau fichier source :

```
python scripts/clean_logo.py assets/logo-senelec-woyofal-source.png assets/logo-senelec-woyofal.png
```
