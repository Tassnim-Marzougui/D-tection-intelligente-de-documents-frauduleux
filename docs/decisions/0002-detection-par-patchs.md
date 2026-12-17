# ADR 0002 : détection par patchs en pleine résolution

Statut : accepté

## Contexte
La zone falsifiée occupe en médiane 0,76 % de l'image (minimum 0,003 %, maximum 15 %).
Trois essais sur l'image entière ou ses statistiques globales sont au niveau du hasard :
- ML classique (LogReg, SVM, Random Forest, XGBoost ; CV groupée 5 plis) : AUC test 0,49 à 0,53.
- Diagnostic local sur la zone exacte : AUC de bruit et de netteté entre 0,49 et 0,53.
- ResNet50 sur l'image entière redimensionnée à 384 : loss constante à 0,693, AUC test 0,505.

## Décision
ResNet50 (ImageNet) fine-tuné sur des patchs 224x224 en pleine résolution :
- positifs : patch du document falsifié contenant un point de la zone modifiée ;
- négatifs : patch du document authentique, au même endroit ou à un endroit aléatoire ;
- inférence : grille de patchs sur toute l'image, score d'image = maximum des scores patch ;
- augmentations sans perte uniquement (flip, rotation de 90 degrés) ; seuil choisi sur la validation.

## Conséquences
- Le coût d'inférence dépend de la taille de l'image (environ 20 patchs à plus de 200).
- L'échelle des patchs varie d'un document à l'autre (tailles natives de 720 à 4 096 px).
- Les faux positifs viennent surtout de l'agrégation par maximum.
