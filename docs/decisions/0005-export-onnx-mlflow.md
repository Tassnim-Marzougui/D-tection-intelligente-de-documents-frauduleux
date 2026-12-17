# ADR 0005 : export ONNX et suivi MLflow

Statut : accepté

## Décision
- Les 10 runs exportés de Kaggle sont importés dans MLflow (3 expériences : scam-ml, scam-a, scam-b)
  depuis les run.json, sans réentraînement.
- 9 modèles sur 10 sont exportés en ONNX (opset 17). Écart max PyTorch/ONNX inférieur à 1e-5
  pour les ResNet50 et le ViT ; accord de classes de 100 % pour logreg, random forest et SVM.
- xgboost n'est pas exporté : le fichier joblib ne se recharge pas (version de xgboost différente
  de celle de Kaggle). Modèle de comparaison à AUC proche de 0,5, sans impact sur le produit.
- Champion enregistré dans le Model Registry : `docguard-detector`, alias `champion`
  (a2_neg3_r50, ResNet50 en patchs 224).

## Limites
- Parité mesurée sur des entrées aléatoires, pas encore sur de vraies images.
- Le prétraitement de l'API doit reproduire `ck.to_tensor` et `ck.pad_to` à l'identique.