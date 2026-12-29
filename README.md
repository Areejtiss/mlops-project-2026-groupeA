# CrediScore Inclusion

[![CI](https://github.com/Areejtiss/mlops-project-2026-groupeA/actions/workflows/ci.yml/badge.svg?branch=dev)](https://github.com/Areejtiss/mlops-project-2026-groupeA/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![Coverage ≥ 75 %](https://img.shields.io/badge/coverage-%E2%89%A575%25-brightgreen.svg)

Plateforme MLOps de scoring de crédit explicable pour l'inclusion financière
(dataset Home Credit Default Risk). Voir [SYNOPSIS.md](SYNOPSIS.md) pour le cadrage du projet.

Équipe : Areej Tiss (Data & DVC), Achraf Gharbi (Modeling & MLflow), Iyed Ouerghi (Serving & CI/CD).

## Arborescence

```
src/crediscore/
  config.py        # lecture et validation de params.yaml (contrat 1)
  data/            # download, validate, featurize, split
  models/          # train, threshold, cost, evaluate, registry, promote
  explain/         # SHAP
  fairness/        # audit d'équité
  monitoring/      # simulateur de dérive, drift, métriques Prometheus
  flows/           # flows Prefect (training_flow, monitoring_flow, demo)
  api/             # FastAPI : /predict, /predict/batch, /model-info, /metrics, page /ui
  deploy/          # bascule Blue/Green (appelée par scripts/deploy_blue_green.py)
tests/             # pytest (tests/fixtures/ : échantillon CI)
data/raw/          # données brutes, versionnées par DVC (fichiers .dvc dans Git)
data/processed/    # sorties du pipeline DVC (features, train, test)
reports/           # validation.json (métriques DVC)
dvc.yaml, dvc.lock # pipeline validate -> featurize -> split
params.yaml        # paramètres du pipeline (contrat 1)
docker-compose.yml # MinIO, MLflow ; profil serving : api-blue/green, nginx, prometheus, grafana
Dockerfile         # image multi-stage de l'API
deploy/            # configs nginx, prometheus, grafana ; deploy/state/ (ignoré par Git)
docs/contracts/    # contrats entre membres (2 : modèle, 3 : /predict, 4 : dérive)
```

## Reproduire le projet

### Prérequis

| Outil | Version | Vérification |
|---|---|---|
| Git | récent | `git --version` |
| Python | 3.11 | `python --version` (ou `py -3.11 --version` sous Windows) |
| Poetry | 2.x | `poetry --version` |
| Docker Desktop | récent, démarré | `docker compose version` |
| Compte Kaggle | vérifié par téléphone | uniquement pour retélécharger les données brutes |

### 1. Cloner le dépôt

```bash
git clone https://github.com/Areejtiss/mlops-project-2026-groupeA.git
cd mlops-project-2026-groupeA
```

### 2. Installer l'environnement Python

```bash
poetry install                  # crée .venv/ et installe les versions exactes de poetry.lock
poetry run pre-commit install   # active les vérifications avant chaque commit
```

### 3. Créer le fichier `.env` (secrets, jamais commité)

```bash
cp .env.example .env            # PowerShell : Copy-Item .env.example .env
```

Puis remplir `.env` :

- `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` : identifiants MinIO (mot de passe de 8 caractères minimum).
- `MINIO_API_PORT` / `MINIO_CONSOLE_PORT` : laisser `9000` / `9001`, sauf si ces ports sont déjà pris.
- Kaggle : **soit** `KAGGLE_API_TOKEN` (token qui commence par `KGAT_`), **soit** `KAGGLE_USERNAME` + `KAGGLE_KEY` (fichier `kaggle.json`).

### 4. Démarrer MinIO

```bash
docker compose up -d
docker compose ps -a
```

Attendu : `crediscore-minio` est `Up (healthy)` et `minio-init` est `Exited (0)`.
Console web : <http://localhost:9001>, le bucket `dvc-store` existe.

### 5. Donner les identifiants MinIO à DVC (en local uniquement)

```bash
poetry run dvc remote modify --local minio access_key_id     <MINIO_ROOT_USER>
poetry run dvc remote modify --local minio secret_access_key <MINIO_ROOT_PASSWORD>
# seulement si MINIO_API_PORT n'est pas 9000 :
poetry run dvc remote modify --local minio endpointurl http://localhost:<MINIO_API_PORT>
```

Ces valeurs vont dans `.dvc/config.local`, ignoré par Git.

### 6. Récupérer les données

```bash
poetry run dvc pull
```

Attendu : `data/raw/application_train.csv` (307 511 lignes × 122 colonnes),
`data/raw/HomeCredit_columns_description.csv`, et les sorties du pipeline dans
`data/processed/` (`features.parquet`, `train.parquet`, `test.parquet`).

> **Bucket vide ?** `dvc pull` télécharge depuis le MinIO configuré. Si ce MinIO ne contient pas
> encore les données (premier lancement sur une machine), on les récupère depuis Kaggle puis on
> les envoie dans MinIO :
>
> ```bash
> poetry run python -m crediscore.data.download   # idempotent, vérifie 307 511 x 122
> poetry run dvc push
> ```
>
> Pour télécharger, il faut avoir accepté les règles de la compétition :
> <https://www.kaggle.com/competitions/home-credit-default-risk/rules>

### 7. Rejouer le pipeline de données

```bash
poetry run dvc repro    # ne relance que les étapes dont une entrée a changé
poetry run dvc push     # après une modification : envoie les nouvelles sorties dans MinIO
```

Étapes de données du pipeline (`dvc.yaml`) :

| Étape | Rôle | Sortie |
|---|---|---|
| `validate` | 307 511 × 122, colonnes requises, `TARGET` binaire (~8 %), ids uniques. Code de sortie 1 en cas d'échec : le pipeline s'arrête. | `reports/validation.json` (Git) |
| `featurize` | Échantillon stratifié de 100 000 lignes, suppression des colonnes > 60 % manquantes, `DAYS_EMPLOYED = 365243` → NaN + `DAYS_EMPLOYED_ANOM`, 8 features dérivées. | `data/processed/features.parquet` |
| `split` | Train/test stratifié 80/20, sans client commun, et fixture CI de 5 000 lignes. | `train.parquet`, `test.parquet`, `tests/fixtures/ci_sample.parquet` (Git) |
| `simulate_crisis` | Version « crise économique » du jeu de test (voir ci-dessous). | `data/simulated/economic_crisis.parquet` |
| `simulate_inclusion` | Version « campagne d'inclusion » du jeu de test : plus de moins de 30 ans et de *thin files*. | `data/simulated/inclusion_campaign.parquet` |
| `simulate_concept_drift` | Concept drift : 10 % des bons payeurs « Commercial associate » deviennent défaillants. | `data/simulated/concept_drift.parquet` |
| `production` | 3 lots étiquetés de 10 000 lignes tirés **hors échantillon et hors hold-out** : les « nouvelles données » de la boucle de réentraînement. | `data/production/batch_<k>.parquet` |

Chaque étape déclare les clés de `params.yaml` qu'elle lit : modifier `data.test_size` relance
uniquement `split`. Les empreintes de toutes les entrées et sorties sont dans `dvc.lock` (commité).

`IS_THIN_FILE = 1` quand au moins 2 des 3 `EXT_SOURCE` manquent, ou qu'aucune demande au bureau
de crédit n'a été faite dans l'année (`AMT_REQ_CREDIT_BUREAU_YEAR` nul ou manquant) : le client
est peu connu des bureaux de crédit, c'est la population visée par l'inclusion (~40 % de l'échantillon).

`tests/fixtures/ci_sample.parquet` est commité dans Git (et non dans MinIO) car la CI GitHub ne peut
pas accéder à MinIO : CI et CML s'entraînent uniquement sur ce fichier.

**Simulation de dérive.** `DriftSimulator` (`src/crediscore/monitoring/simulator.py`) produit une
copie dérivée d'un lot, pour tester la détection de dérive. Scénario `economic_crisis` : revenus × 0,8,
crédit et annuité × 1,25, ancienneté d'emploi × 0,7, chacun avec un bruit gaussien de 5 %. Les ratios
revenu/crédit sont recalculés, les autres colonnes restent identiques. Intensités et graine dans la
section `drift` de `params.yaml` : même graine, même lot.

```python
from crediscore.config import load_params
from crediscore.monitoring.simulator import DriftSimulator

drifted = DriftSimulator(load_params().drift).economic_crisis(batch)
```

### 8. Lancer les tests

```bash
poetry run pytest
```

Attendu : tous les tests passent. Les tests de `tests/test_data_quality.py` vérifient les vraies
sorties de `data/processed/` : ils sont ignorés (`skipped`) si les données n'ont pas été récupérées
avec `dvc pull`, comme dans la CI GitHub.

> **Windows.** `.gitattributes` force les fins de ligne LF : DVC calcule ses empreintes sur les octets
> des fichiers, et des fins de ligne CRLF feraient voir à `dvc status` des étapes modifiées alors
> qu'elles ne le sont pas. Si `dvc status` signale du code modifié sans raison après un `git pull`,
> lancer `git add --renormalize .` puis vérifier que `git status` est propre.

### 9. Boucle de réentraînement (Prefect)

Deux flows Prefect (`src/crediscore/flows/`) enchaînent les commandes d'Achraf
(`docs/handoff/boucle-reentrainement.md`) et lisent leurs codes de sortie. Ils n'écrivent jamais
dans Git ni dans DVC.

| Flow | Rôle | Statuts possibles |
|---|---|---|
| `crediscore-monitoring` (tous les jours à 6 h, Europe/Paris) | Sans `@champion` : lance l'amorçage. Sinon : prend le lot le plus récent **non traité** de `data/incoming/`, calcule la dérive contre le test avec le champion (`auc_drop`), archive le rapport JSON + HTML dans MLflow (expérience `crediscore-monitoring`, tags `alert`, `batch`, `drift_share`), et sur alerte déclenche l'entraînement avec ce lot. | `bootstrap_triggered`, `no_new_batch`, `no_alert`, `retraining_triggered` |
| `crediscore-training` (déclenché) | `dvc pull` → validation bloquante du brut → validation bloquante des nouveaux lots → données du champion + lots, écrites sous leur md5 dans `data/refreshed/` → garde md5 → archivage du fichier d'entraînement dans MLflow (expérience `crediscore-data`, `train.parquet` compris) → `train` → `registry --select` (jamais relancé) → `promote` → `deploy` (si promu : `scripts/deploy_blue_green.py --version <n>`, jamais relancé). | `skipped_same_data`, `bootstrap_pending`, `already_champion`, `promoted`, `kept_champion` |

**Démo locale, sans serveur Prefect** (le flow d'entraînement tourne en sous-flow) :

```bash
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
poetry run python -m crediscore.flows.monitoring_flow --trigger subflow             # amorçage : v1 @champion
poetry run python -m crediscore.flows.monitoring_flow --trigger subflow `
    --current data/simulated/economic_crisis.parquet --no-retrain-on-batch          # alerte, mêmes données : skipped_same_data
poetry run python -m crediscore.flows.demo --batch 1 --scenario concept_drift      # dépose un lot dans data/incoming/
poetry run python -m crediscore.flows.monitoring_flow --trigger subflow             # alerte auc_drop -> réentraînement -> promote
```

`--no-retrain-on-batch` est obligatoire pour un lot tiré du **test** (scénarios `data/simulated/`) :
réentraîner dessus ferait fuiter le test. Les lots de `data/incoming/` viennent du réservoir de
production. Un lot `inclusion_campaign` répète des identifiants : il est détecté, mais refusé comme
donnée d'entraînement.

**Avec serveur et worker** (planification réelle, `prefect.yaml`, vérifié le 28/12) :

```bash
poetry run prefect server start                                    # terminal 1, UI http://127.0.0.1:4200
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"                 # terminaux 2 et 3
$env:PYTHONIOENCODING = "utf-8"                                    # sinon la CLI Prefect plante à l'affichage (cp1252)
poetry run prefect work-pool create crediscore-pool --type process
$env:CREDISCORE_ROOT = (Get-Location).Path
poetry run prefect deploy --all
poetry run prefect worker start --pool crediscore-pool             # terminal 3 (avec MLFLOW_TRACKING_URI)
poetry run prefect deployment run crediscore-monitoring/crediscore-monitoring
```

### 10. API et page de démo

L'API charge le champion de MLflow (`models:/crediscore@champion`) ou, pour une
démo sans serveur, la sortie locale de `dvc repro train` (`models/`) :

```powershell
$env:CREDISCORE_MODEL_DIR = "models"        # sinon : MLFLOW_TRACKING_URI + champion du registre
poetry run uvicorn crediscore.api.main:app --port 8000
```

| URL | Contenu |
|---|---|
| http://localhost:8000/ui/ | page de démo : trois profils types, décision, probabilité, 3 facteurs SHAP (`/ui/#Profil%20risqué` pour un lien direct) |
| http://localhost:8000/docs | Swagger : `POST /predict`, `POST /predict/batch` (1 à 1 000 dossiers), `GET /model-info`, `GET /health` |
| http://localhost:8000/metrics | métriques Prometheus (requêtes, latence, décisions, jauges de dérive) |

Le contrat de la réponse est dans `docs/contracts/03-predict-response.md`.
Les variables sensibles (`CODE_GENDER`…), `SK_ID_CURR` et `TARGET` sont
refusées en 422.

### 11. Pile de serving : Docker, Blue/Green, Prometheus, Grafana

```powershell
docker build -t crediscore-api .                   # long la première fois (dépendances)
docker compose --profile serving up -d             # + api-blue, api-green, nginx, prometheus, grafana
python scripts/deploy_blue_green.py --version 3    # bascule vers crediscore v3 ; 0 = basculé, 1 = rien n'a changé
```

`docker compose up -d` sans profil ne démarre que MinIO et MLflow. API derrière
nginx : http://localhost:8080 ; Prometheus : http://localhost:9090 ;
Grafana : http://localhost:3000 (tableau de bord « CrediScore API »). Après
une promotion, le `training_flow` lance lui-même le script. Détails et codes
de sortie : `docs/handoff/deploiement-apres-promotion.md`, section 5.

### 12. CI/CD

| Workflow | Quand | Ce qu'il fait |
|---|---|---|
| `ci.yml`, job `quality` | push sur `main`, `dev`, `feat/**`, `feature/**` ; PR vers `main` et `dev` | `black --check`, `flake8`, `mypy --strict`, `pytest` avec au moins 75 % de couverture |
| `ci.yml`, job `docker` | idem | construit l'image de l'API (sans push) |
| `cml.yml` | PR vers `main` et `dev` | commentaire CML sur la PR : KPI de `reports/metrics.json` et couverture |

La CI n'a besoin ni de MinIO ni de MLflow : les tests utilisent
`tests/fixtures/ci_sample.parquet` ou des données synthétiques.

## Dépannage

| Symptôme | Cause | Solution |
|---|---|---|
| `Bind for 0.0.0.0:9000 failed: port is already allocated` | Un autre service utilise le port | Changer `MINIO_API_PORT` / `MINIO_CONSOLE_PORT` dans `.env`, puis l'`endpointurl` de l'étape 5 |
| `poetry` introuvable | Dossier de Poetry absent du `PATH` | Ajouter le dossier au `PATH`, puis **redémarrer** le terminal (et VS Code) |
| `The request signature we calculated does not match` | Mauvais `secret_access_key` dans `.dvc/config.local` | Refaire l'étape 5 avec le mot de passe de `.env` |
| Kaggle `401` | Token absent ou mal rangé | Un token `KGAT_...` va dans `KAGGLE_API_TOKEN`, pas dans `KAGGLE_KEY` |
| Kaggle `403` | Règles de la compétition non acceptées | Accepter les règles sur Kaggle (compte vérifié par téléphone) |
