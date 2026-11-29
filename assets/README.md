# Habillage de l'app (PROPRIÉTAIRE : Harouna)

| Fichier | Rôle |
|---|---|
| `awa.svg` | Awa, conseillère dessinée (personnage original). Chaque partie animée a un `id` (`awa-head`, `awa-ear`, `awa-hand`, `awa-mouth-shape`…). |
| `app.css` | Palette, mise en page, poses des 5 états (`idle`, `listening`, `paused`, `thinking`, `speaking`). |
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
On ne redessine pas le logo de Senelec : on utilise le fichier officiel, tel quel, ou rien.
Hauteur affichée : 52 px. Un PNG à fond transparent d'au moins 200 px de haut rend le mieux.
