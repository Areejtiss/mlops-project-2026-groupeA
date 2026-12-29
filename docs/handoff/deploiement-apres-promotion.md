# Passation : déploiement après une promotion (Areej → Iyed)

Ce que le `training_flow` produit, et ce qu'il te reste à brancher pour que
la boucle aille jusqu'au déploiement Blue/Green.

## 1. Ce que le flow fait aujourd'hui

`crediscore-training` (`src/crediscore/flows/training_flow.py`) enchaîne
`promote` puis, si le challenger gagne, `deploy`. Quand le challenger gagne :

- l'alias MLflow `crediscore@champion` pointe sur la **nouvelle version**
  (c'est `promote` d'Achraf qui le déplace) ;
- la tâche `deploy` lance ton script (section 2) ;
- le flow renvoie `TrainingResult(status="promoted", version="<n>",
  deployed=True|False, ...)` ;
- un artefact Markdown Prefect `crediscore-training` affiche
  `version to deploy: crediscore v<n>` puis `deployed: yes` ou
  `deployed: no (deploy script missing)` ;
- la décision complète est dans `reports/promotion/promotion_<uuid>.json`
  (scores des deux modèles sur le hold-out, contrôles refusés).

Dans tous les autres statuts (`kept_champion`, `skipped_same_data`,
`already_champion`, `bootstrap_pending`), il n'y a **rien à déployer** :
`@champion` n'a pas bougé et `deploy` n'est jamais appelé.

## 2. Le contrat de ton script (option 1, branchée de mon côté)

L'option 1 est retenue et **déjà branchée** dans le flow : il ne te reste
qu'à écrire `scripts/deploy_blue_green.py`. Le flow l'appelle ainsi, depuis
la racine du dépôt, avec le Python du worker :

```
python scripts/deploy_blue_green.py --version <n>
```

- `<n>` : le numéro de version MLflow de `crediscore` qui vient de passer
  `@champion`.
- Le flow **attend la fin** du script et lit son code de sortie :
  - **0** = le trafic est basculé sur la version `<n>` → `deployed: yes` ;
  - **tout autre code** = échec (rien n'a basculé, ou ton script a fait le
    retour arrière) → la tâche lève `StepError("deploy failed with exit code
    N: crediscore v<n> is @champion but not deployed")` et **le run échoue**.
    **Aucun retry** (un basculement à moitié fait n'est pas forcément
    idempotent). La version reste `@champion` : il faut la déployer à la
    main (`python scripts/deploy_blue_green.py --version <n>`).
- **Script absent** (cas actuel) : le run réussit avec `deployed: false` et
  l'artefact affiche `deployed: no (deploy script missing)`.

Si tu veux une autre ligne de commande ou d'autres codes, dis-le dans ta PR :
seuls `DEPLOY_SCRIPT` et `deploy_command` (`src/crediscore/flows/steps.py`)
sont à changer.

L'option 2 (l'API recharge `models:/crediscore@champion` d'elle-même) reste
compatible : sans script, le flow s'arrête à la promotion.

## 3. Garanties de mon côté

- `@champion` ne bouge **que** si `promote` sort en 0 avec une décision
  `promote: true` ; tout désaccord code / fichier fait échouer le flow.
- Une seule exécution à la fois (`concurrency_limit: 1` dans `prefect.yaml`).
- Le flow n'écrit jamais dans Git ni DVC ; les données d'entraînement de
  chaque version sont retrouvables par son tag `train_data_hash`
  (fichier archivé dans l'expérience MLflow `crediscore-data`).

## 4. Variables d'environnement du worker

`MLFLOW_TRACKING_URI`, identifiants du remote DVC (`.dvc/config.local`),
`CREDISCORE_ROOT` (racine du dépôt, utilisée par `prefect.yaml`). Si ton
script a besoin d'autres variables (Docker, ports), dis-le-moi pour la
section Prefect du README.

## 5. Script

Le script existe (lot E2) : `scripts/deploy_blue_green.py` est une enveloppe
de `crediscore.deploy.blue_green` (logique testée dans
`tests/test_deploy_blue_green.py`, sans Docker). La ligne de commande et les
codes de sortie de la section 2 sont inchangés.

**Prérequis.** `.env` doit exister à la racine (`cp .env.example .env`, puis
les vrais identifiants) : `docker-compose.yml` utilise des variables `:?`
(`MINIO_ROOT_USER`, `MINIO_ROOT_PASSWORD`) et refuse de démarrer sans elles.
Docker doit être accessible depuis le worker Prefect (`docker compose` dans le
`PATH`).

**Démarrage de la pile de service (une fois) :**

```
docker build -t crediscore-api .
docker compose --profile serving up -d     # MinIO, MLflow, api-blue, api-green, nginx, prometheus, grafana
```

`docker compose up -d` sans profil ne démarre toujours que MinIO et MLflow.
Au premier démarrage, Nginx sert **blue** (`deploy/nginx/start.sh` écrit
`deploy/state/active.conf`).

**Déploiement d'une version :**

```
python scripts/deploy_blue_green.py --version <n>            # délai de santé : 180 s
python scripts/deploy_blue_green.py --version <n> --timeout 300
```

Étapes : la couleur inactive est recréée avec
`CREDISCORE_MODEL_URI=models:/crediscore/<n>` ; le script sonde
`http://localhost:<port de la couleur>/health` jusqu'à `model_version == <n>` ;
il écrit `deploy/state/active.conf` (bloc `upstream crediscore_active`) puis
`nginx -s reload` ; il vérifie à travers Nginx
(`http://localhost:${API_PORT}/health`) ; il enregistre la couleur dans
`deploy/state/active_color`.

- Échec avant la bascule (recréation, santé, mauvaise version, délai
  dépassé) : code 1, Nginx et `deploy/state/` intacts.
- Échec après la bascule (reload ou vérification à travers Nginx) : l'ancien
  `active.conf` est restauré, Nginx rechargé, code 1.
- `deploy/state/` est ignoré par Git : rien de versionné n'est réécrit.

**Variables lues par le script** (environnement, sinon `.env`, sinon défaut) :
`API_PORT` (8080, Nginx), `API_BLUE_PORT` (8001), `API_GREEN_PORT` (8002).

**URL :** API via Nginx `http://localhost:8080` (`/health`, `/predict`,
`/docs`) ; Prometheus `http://localhost:9090` ; Grafana `http://localhost:3000`
(identifiants `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD`, tableau de bord
« CrediScore API »).
