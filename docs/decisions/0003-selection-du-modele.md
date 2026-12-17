# ADR 0003 : sélection du modèle

Statut : validé sous réserve (une seed, un seul générateur, PNG non compressés)

## Résultats (AUC par image ; voir `docs/experiments.md`)
| Run | Val | Test |
|---|---|---|
| a2_patch224_r50 (référence) | 0,938 | 0,944 |
| a2_aug_r50 | 0,962 | 0,966 |
| a2_neg3_r50 | 0,965 | 0,972 |
| a2_neg3_aug_wd_r50 | 0,964 | 0,965 |

Erreur standard de l'AUC en test : environ 0,006. Les trois variantes sont indiscernables ;
le dernier run change deux paramètres à la fois.

## Décision
Champion : `a2_neg3_r50` (meilleur en validation et en test, le plus simple des trois).

## Vérifications faites (test, 607 paires, `export/scam-a/a2_neg3_r50/xai.json`)
- AUC train 0,942 / val 0,938 / test 0,944 pour la référence : pas de surapprentissage.
- AUC apparié par patch (même endroit, original contre falsifié) : 0,997 ; le falsifié a un meilleur
  score que l'original dans 100 % des 300 paires.
- Grad-CAM (layer3) : point maximal dans le masque 76 % (contrôle authentique 5,3 % ; hasard 9,7 %) ;
  énergie dans le masque 56 % (contrôle 8,9 %).
- Image entière : le patch de score maximum contient le centre de la falsification dans 82,9 % des
  cas (hasard 15,9 %) et chevauche la zone dans 95,1 % (hasard 22,0 %).
- AUC par taille de falsification : 0,928 (quart le plus petit) à 0,989 (quart le plus grand).

## Limites connues
- Un seul générateur (GPT-Image-2) ; aucune évaluation inter-générateur.
- Le modèle repère aussi des défauts de rendu du texte (ex. « ecemter » pour « ecember »).
- Formulaires (83 paires, source XFUND, falsifications de 0,04 % de surface en médiane) : AUC 0,870,
  18 % de faux positifs. Type de document, langue et taille sont confondus : pas d'attribution.
- Haute résolution : 12,2 % de faux positifs (agrégation par maximum sur plus de patchs).
- Robustesse à la compression JPEG et au redimensionnement : voir `robustness.csv`.
- Coût : environ 50 patchs par image en moyenne.

## Avant promotion en Staging
Résultats de robustesse, seconde seed, puis comparaison avec le ViT/DiT.
