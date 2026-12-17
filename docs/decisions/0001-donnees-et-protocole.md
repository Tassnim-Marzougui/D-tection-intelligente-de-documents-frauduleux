# ADR 0001 : données, classes et protocole d'évaluation

Statut : accepté

## Contexte
AIForge-Doc v2.0 contient 3 066 paires (document falsifié, original, masque de la zone
modifiée), générées avec GPT-Image-2. Documents : tickets (86 %) et formulaires (14 %), 9 langues.

## Décision
- Classes : 1 = falsifié (`images/`), 0 = authentique (`authentic/`). 6 132 images, 50/50.
- `group_id` = `authentic_sha256` : 3 035 groupes pour 3 066 paires (25 originaux falsifiés
  plusieurs fois, 3 au maximum). Un groupe ne traverse jamais deux splits.
- Split : split officiel conservé ; 6 groupes présents dans les deux splits officiels sont
  placés en train ; la validation est 15 % du train, tirée par groupe (seed 42).
  Résultat : train 4 182, val 736, test 1 214 images.
- Sélection de modèle et seuil de décision sur la validation uniquement. Le test sert à
  rapporter les résultats.
- Aucun débruitage ni JPEG dans le cache : ils effacent les traces de retouche. Cache en `.npy`.
- Les masques servent à placer les patchs d'entraînement et à évaluer l'explicabilité. Ils ne
  sont jamais utilisés à l'inférence.

## Contrôles effectués (`reports/validation_report.json`)
0 fichier manquant ou illisible, 0 masque vide, 0 paire identique, écart de pixels hors masque
égal à 0. Aucun pixel vert détecté sur 60 paires (le README mentionne un marqueur vert : à
confirmer par Grad-CAM).
