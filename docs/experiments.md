# Journal d'expériences

Généré automatiquement depuis `export/` (10 runs). Ne pas éditer à la main.

## scam-ml

| run | cv_accuracy_mean | cv_roc_auc_mean | test_accuracy | test_f1 | test_roc_auc |
|---|---|---|---|---|---|
| logreg | 0.5102 | 0.5117 | 0.5124 | 0.4983 | 0.5140 |
| random_forest | 0.5161 | 0.5247 | 0.5189 | 0.5182 | 0.5289 |
| svm_rbf | 0.4968 | 0.4939 | 0.4951 | 0.4570 | 0.4927 |
| xgboost | 0.5075 | 0.5102 | 0.5025 | 0.5145 | 0.5102 |

## scam-a

| run | p_mode | p_n_neg | p_aug | p_wd | val_image_auc_max | test_auc | test_accuracy | test_f1 | best_epoch | train_seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| a1_whole384_r50 | whole | - | - | 0.0001 | 0.5039 | 0.5046 | 0.5016 | 0.5434 | 2 | 253 |
| a2_aug_r50 | patch | 1 | True | 0.0001 | 0.9618 | 0.9655 | 0.9061 | 0.9059 | 10 | 888 |
| a2_neg3_aug_wd_r50 | patch | 3 | True | 0.01 | 0.9643 | 0.9645 | 0.8946 | 0.8924 | 6 | 1385 |
| a2_neg3_r50 | patch | 3 | False | 0.0001 | 0.9652 | 0.9716 | 0.9053 | 0.9021 | 6 | 1351 |
| a2_patch224_r50 | patch | 1 | False | 0.0001 | 0.9378 | 0.9443 | 0.8740 | 0.8749 | 7 | 879 |

## scam-b

| run | p_mode | val_image_auc_max | test_auc | test_accuracy | test_f1 |
|---|---|---|---|---|---|
| vit_s16_neg3 | patch | 0.8203 | 0.8128 | 0.7084 | 0.7442 |
