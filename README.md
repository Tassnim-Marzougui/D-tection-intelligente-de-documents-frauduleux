# DocGuard AI

Détection de falsifications locales dans des images de documents (tickets, formulaires), avec une chaîne MLOps complète : versioning (DVC), suivi (MLflow), export ONNX, API FastAPI, historique MongoDB, interface React, Docker Compose, monitoring (Prometheus, Grafana), détection de dérive, orchestration (Prefect) et CI/CD (GitHub Actions).

Projet du cours MLOps (TEK-UP). L'entraînement des modèles a été fait sur GPU Kaggle ; ce dépôt contient les runs exportés, le code de service et l'outillage MLOps.

## Le modèle en bref

La zone falsifiée est minuscule (médiane 0,76 % de l'image), donc redimensionner l'image efface la trace. Le modèle classe des patchs 224x224 en pleine résolution (ResNet50, poids ImageNet). Le score d'une image est le maximum des scores de ses patchs, comparé à un seuil choisi sur la validation.

| Mesure (test : 607 falsifiées + 607 authentiques) | Valeur |
|---|---|
| AUC par image | 0,9716 (erreur standard environ 0,006) |
| Rappel au seuil 0,583 | 0,873 |
| Faux positifs au seuil 0,583 | 0,063 |

Limites connues : un seul générateur de falsifications, des PNG non compressés, une seule seed par modèle. Sous compression JPEG qualité 30, le modèle ne sépare plus les deux classes (rappel 0,10, faux positifs 0,10 sur 20 + 20 images). Voir `docs/decisions/`.

## Architecture

```
Frontend React (nginx, :8081)
        |
        v
API FastAPI (:8000)  --->  MongoDB (historique : score, verdict, SHA-256)
   |  ONNX Runtime (CPU)
   |  /metrics
   v
Prometheus (:9090) ---> Grafana (:3000)

MLflow (:5000)  : 10 runs, Model Registry (docguard-detector, alias champion)
DVC             : poids .pt et ONNX hors de Git (remote S3 compatible)
Prefect (:4200) : flow de dérive -> export -> promotion conditionnelle
```

## Structure du dépôt

```
src/docguard_ai/
  api/             API FastAPI (predict, history, health, metrics)
  inference/       détecteur ONNX (grille de patchs, score = max)
  models/          entraînement (code Kaggle), ML classique, robustesse
  vision/          patchs, explicabilité (Grad-CAM)
  data/            manifeste, découpage sans fuite, validation
  tracking/        export des runs (run.json), journal des expériences
  monitoring/      dérive (KS, PSI)
  orchestration/   flow Prefect
scripts/           export ONNX, import MLflow, registry, trafic, dérive, latence
tests/             tests unitaires (prétraitement, API, dérive, flow)
frontend/          React (Vite)
monitoring/        configuration Prometheus et Grafana
docs/decisions/    ADR (décisions d'architecture)
export/            runs exportés de Kaggle (suivis par DVC pour les poids)
dvc.yaml, params.yaml
docker-compose.yml, Dockerfile.api, Dockerfile.mlflow
.github/workflows/ CI et CD
```

## Installation

Prérequis : Python 3.11 ou plus, Docker Desktop, Node 20 (pour le développement du frontend), Git, DVC.

```bat
git clone <url-du-depot>
cd DocGuard
python -m venv .venv
.venv\Scripts\activate.bat
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,ml,api]" dvc prefect scipy
```

Récupérer les poids et les ONNX (il faut configurer les identifiants du remote dans `.dvc/config.local`, jamais dans Git) :

```bat
dvc pull
```

## Utilisation

### Lancer toute la pile

```bat
docker compose up -d --build
docker compose ps
```

| Service | Adresse |
|---|---|
| Frontend | http://localhost:8081 |
| API (Swagger) | http://localhost:8000/docs |
| État de l'API | http://localhost:8000/health |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (admin / admin, pour la démonstration locale seulement) |

Les fichiers montés (`mlflow.db`, `monitoring/`) doivent exister avant `docker compose up`, sinon Docker crée des dossiers à leur place. Pour les créer : `python scripts/make_monitoring.py`.

### Prédire en ligne de commande

```bat
curl -F "file=@document.png" http://127.0.0.1:8000/predict
```

La réponse contient le score, le verdict, le seuil, le nombre de patchs, la boîte du patch le plus suspect et la latence.

### MLflow et Model Registry

```bat
python scripts\export_onnx.py
python scripts\import_mlflow.py
python scripts\log_onnx_mlflow.py
python scripts\register_champion.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Pipeline DVC

```bat
dvc repro
dvc push
```

`dvc.yaml` décrit l'étape `export_onnx` (poids vers ONNX). L'entraînement a eu lieu sur Kaggle et n'est pas rejoué ici.

### Monitoring et dérive

```bat
python scripts\generate_traffic.py --n 40
python scripts\generate_traffic.py --n 40 --degrade
python scripts\drift_report.py --limit 40
```

`generate_traffic.py` lit des images dans `data/aiforge_test/` (non versionné). `--degrade` recompresse en JPEG qualité 30 pour provoquer une dérive. Le rapport produit `reports/drift_summary.csv` et `reports/drift_scores.png`. Cinq alertes Prometheus sont définies dans `monitoring/alerts.yml` (sans Alertmanager : visibles dans l'interface, non envoyées).

### Orchestration (Prefect)

```bat
prefect server start
set PREFECT_API_URL=http://127.0.0.1:4200/api
set MONGO_URI=mongodb://localhost:27018
python -m docguard_ai.orchestration.flows --candidate a2_aug_r50
```

Le flow lit les scores récents, teste la dérive (KS), puis exporte le candidat et ne le promeut champion que si son AUC dépasse celle du champion d'au moins 0,01. Sinon le champion est conservé : c'est la stratégie de rollback. Le réentraînement exécute la commande de la variable `RETRAIN_CMD` et est sauté si elle est absente.

## Tests et qualité

```bat
ruff check src scripts tests
pytest -q
```

La CI (`.github/workflows/ci.yml`) lance le lint, les tests et le build du frontend à chaque push. La CD (`cd.yml`) construit et publie l'image de l'API sur GitHub Container Registry lors d'un tag `v*`, après `dvc pull` du modèle ; elle demande les secrets `DVC_ACCESS_KEY_ID` et `DVC_SECRET_ACCESS_KEY`.

## Documentation

- `docs/decisions/` : décisions d'architecture (ADR), dont l'export ONNX et le suivi MLflow (0005).
- `docs/experiments.md` : journal des expériences généré depuis les `run.json`.
- `docs/archive_kaggle/` : historique du notebook Kaggle et environnement d'origine.

## Limites

- L'entraînement n'est pas reproductible en local (GPU Kaggle, jeu de données externe en archive).
- Aucune vérité terrain en production : le monitoring suit des indicateurs indirects (distribution des scores, part de falsifiés, latence), pas le rappel réel.
- La latence est proportionnelle au nombre de patchs (environ 0,14 s par patch sur CPU) : un A4 scanné à 300 dpi (192 patchs) prend environ 27 s.
- Performances non garanties sur des JPEG fortement compressés.
- Le modèle XGBoost de comparaison n'est pas exporté en ONNX (fichier joblib incompatible entre versions).
- Environnements dev, staging et prod non encore séparés.

## Données

Jeu AIForge-Doc, utilisé pour l'entraînement et l'évaluation. Il n'est pas redistribué dans ce dépôt ; respecter sa licence d'origine.