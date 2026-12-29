# Plan : serving, Blue/Green, monitoring, CI/CD (lots d'Iyed, repris par Areej)

- **Décision humaine du 29/12/2026 :** Areej reprend les livrables S5 à S8
  d'Iyed (slide « Planning et prochaines étapes »). Chaque lot arrive par une
  PR que l'équipe, Iyed compris, peut relire (CLAUDE.md, propriété des fichiers).
- **Sources :** contrat 2 (`docs/contracts/02-model-artifact.md`, sections 3 à 6
  et 9 : chemin de service, seuils, SHAP), D2 et D4
  (`docs/decisions/2026-10-24-decisions-modelisation.md`), SYNOPSIS (API,
  cibles SHAP < 50 ms/ligne, p95 < 150 ms), passation
  `docs/handoff/deploiement-apres-promotion.md` (commande du script).
- **Base :** `dev` après les PR #14 et #16.

## 0. Livrables (slide) et lots

| Semaine | Livrable d'Iyed | Lot |
|---|---|---|
| S5 | `/predict`, `/predict/batch`, `/model-info`, Docker multi-stage, CML | E1, E2, E3 |
| S6 | `/metrics`, jauges de dérive, Prometheus, Blue/Green Nginx | E1, E2 |
| S7 | Blue/Green déclenché par Prefect, Grafana (bonus) | E2 (le déclenchement est déjà fait : lot D) |
| S8 | Rapport architecture, API, CI/CD, badges | E3, E4 |

Trois lots en parallèle (un agent chacun, une branche chacun), puis E4.

## 1. Interfaces fixées (communes aux lots)

- **Application :** `crediscore.api.main:app`, port **8000**.
- **Variables d'environnement de l'API :**
  - `CREDISCORE_MODEL_URI` (défaut `models:/crediscore@champion`) ; le
    script de déploiement passe `models:/crediscore/<n>` ;
  - `CREDISCORE_MODEL_DIR` : si renseigné, charge `model.joblib` et
    `thresholds.json` de ce dossier au lieu de MLflow (tests, démo sans
    serveur) ; version rapportée `"local"`, `shap_unit` lu dans
    `metrics.json` s'il existe, sinon `log_odds` ;
  - `MLFLOW_TRACKING_URI` (jamais en dur) ;
  - `CREDISCORE_DRIFT_REPORT` (défaut `reports/drift/latest.json`) pour les
    jauges de dérive.
- **`GET /health`** → `{"status": "healthy", "model_version": "<n>"}` (200), ou
  503 `{"status": "unavailable", "model_version": null}` si le modèle n'a pas
  pu être chargé. Le script Blue/Green attend `model_version == <n>`.
- **`GET /model-info`** → `model_name`, `model_version`, `model_uri`,
  `threshold_low`, `threshold_high`, `shap_unit`, `loaded_at` (ISO 8601 UTC).
- **`POST /predict`** (contrat 3, `docs/contracts/03-predict-response.md`) :
  entrée = les champs bruts du contrat 2 §9 (23 numériques brutes +
  `DAYS_BIRTH`, `DAYS_EMPLOYED` + 10 catégorielles), tous optionnels (`None`),
  `extra="forbid"` (donc `CODE_GENDER`, `SK_ID_CURR`, `TARGET` refusés en 422).
  Sortie : `model_version`, `proba` (arrondie à 4 décimales **après** la
  décision), `decision: Literal["ACCEPTE", "A_ETUDIER", "REFUSE"]`,
  `threshold_low`, `threshold_high`, `shap_unit`, `factors` (3 facteurs SHAP :
  `feature`, `value`, `contribution`, ordre décroissant de |contribution|).
- **`POST /predict/batch`** : `{"applications": [...]}` (1 à 1 000), réponse
  `{"model_version": ..., "predictions": [...]}` dans l'ordre ; SHAP inclus.
- **`GET /metrics`** (Prometheus, `crediscore.monitoring.metrics`) :
  `crediscore_requests_total{endpoint,status}`,
  `crediscore_request_latency_seconds{endpoint}` (histogramme),
  `crediscore_decisions_total{decision}`, `crediscore_proba` (histogramme),
  `crediscore_model_info{version}` (jauge = 1), et les jauges de dérive lues
  dans le dernier rapport (contrat 4) : `crediscore_drift_alert`,
  `crediscore_drift_share`, `crediscore_feature_psi{feature}`,
  `crediscore_auc_drop` (absente si le rapport n'en a pas).
- **Docker / Blue/Green :** services compose `api-blue` et `api-green` (même
  image `crediscore-api`), `nginx` (port hôte `${API_PORT:-8080}`),
  `prometheus` (`${PROMETHEUS_PORT:-9090}`), `grafana` (`${GRAFANA_PORT:-3000}`,
  bonus). Couleur active écrite dans `deploy/nginx/active.conf`
  (`set $active_upstream api-blue;` ou un `upstream` inclus) ; fichier d'état
  `deploy/state/active_color` ignoré par Git.
- **`scripts/deploy_blue_green.py --version <n>`** (passation) : 0 = basculé,
  autre = échec et rien n'a basculé (ou retour arrière fait).

## 2. Lot E1 : API et métriques (`feature/api-serving`)
Fichiers : `src/crediscore/api/` (`main.py`, `schemas.py`, `service.py`),
`src/crediscore/monitoring/metrics.py`, `docs/contracts/03-predict-response.md`,
`tests/test_api*.py`, `pyproject.toml`/`poetry.lock` (`prometheus-client`,
`httpx` si besoin du `TestClient`).
- `service.py` pur et testable : `load_served_model(uri | dir)` →
  `ServedModel(model, low, high, shap_unit, version, uri, explainer)` ;
  `predict_frame(served, raw_df)` suit **exactement** le chemin du contrat 2
  §9 (`fix_days_employed` → `add_derived_features` → `features.all` →
  float64 → `predict_proba` → `decide` → SHAP `Explainer`).
  Forçage `params.threshold.low/high` respecté et journalisé (D9).
- Modèle chargé au démarrage (lifespan) ; échec → `/health` 503, `/predict` 503.
- Tests (sans MLflow) : petit modèle ajusté sur `tests/fixtures/ci_sample.parquet`
  comme `tests/test_shap.py`, écrit dans un dossier temporaire
  (`CREDISCORE_MODEL_DIR`) ; schéma (422 sur colonne sensible, type faux,
  champ inconnu) ; décision = `decide` sur la proba non arrondie ; batch dans
  l'ordre ; **test de parité** (contrat 2 §3) : colonnes de l'API =
  colonnes de `featurize` ; `/metrics` expose les compteurs et les jauges
  d'un rapport de dérive factice ; latence p95 de `/predict` mesurée (borne
  large en CI, chiffre réel dans le rapport) ; chargement par URI MLflow sur
  un MLflow sqlite temporaire (version, tags de seuils).

## 3. Lot E2 : Docker, Blue/Green, Prometheus, Grafana (`feature/docker-bluegreen`)
Fichiers : `Dockerfile`, `.dockerignore`, `docker-compose.yml` (ajout des
services), `deploy/nginx/`, `deploy/prometheus/`, `deploy/grafana/`,
`scripts/deploy_blue_green.py`, `tests/test_deploy_blue_green.py`, README
(section déploiement).
- Dockerfile multi-stage : étape `build` (Poetry, export des dépendances
  verrouillées sans le groupe dev, wheel de `crediscore`), étape `runtime`
  (`python:3.11-slim`, utilisateur non root, `HEALTHCHECK` sur `/health`,
  `uvicorn crediscore.api.main:app --host 0.0.0.0 --port 8000`). scikit-learn
  exactement à la version de `poetry.lock` (contrat 2 §2).
- Script : logique pure (`plan_switch(active) -> idle`, réécriture de
  `active.conf`, attente de santé avec délai) et effets de bord injectés
  (`docker compose up -d --no-deps --force-recreate api-<idle>` avec
  `CREDISCORE_MODEL_URI=models:/crediscore/<n>`, sondage de
  `http://localhost:<port idle>/health`, `nginx -s reload` via
  `docker compose exec`, vérification à travers nginx). Échec avant la
  bascule : rien ne change, code 1. Échec après : retour à l'ancienne
  couleur, code 1. Tests sans Docker (faux exécuteur).
- Prometheus : scrape `api-blue:8000/metrics` et `api-green:8000/metrics`.
  Grafana : provisionnement de la source Prometheus et d'un tableau de bord
  JSON (requêtes, p95, décisions, jauges de dérive).
- Vérification réelle si Docker est disponible : `docker build`, puis
  `docker compose up` d'une couleur avec `CREDISCORE_MODEL_DIR` monté,
  `/health` 200.

## 4. Lot E3 : CI/CD (`feature/ci-cml`)
Fichiers : `.github/workflows/ci.yml`, `.github/workflows/cml.yml`, README (badges).
- Correction : Poetry installé **avant** `setup-python` (`pipx install
  poetry`), sinon `cache: poetry` échoue (cause du rouge depuis le 25/11).
- Couverture exigée : `--cov-fail-under=75` (CLAUDE.md : obligatoire à partir de S4).
- Job `docker` : `docker build` de l'image (sans push).
- CML (sur PR) : commentaire avec le tableau de `reports/metrics.json`
  (versionné) et la couverture, via `cml comment create` (`GITHUB_TOKEN`).
- La CI ne doit jamais avoir besoin de MinIO ni de MLflow : l'agent fait
  tourner la suite sur une copie `git archive` (sans `data/` ni `models/`) et
  rend les tests qui dépendent de fichiers locaux absents explicitement
  ignorés (`pytest.mark.skipif` avec une raison), sans changer leur logique.
- Badges README : CI, couverture (texte), Python 3.11.

## 5. Lot E4 : rapport (`docs/rapport/serving.md`)
Architecture (schéma), API (exemples), Blue/Green (séquence), Prometheus et
Grafana, CI/CD, chiffres mesurés (latence p95, SHAP par ligne), limites.

## 6. Décisions techniques
- T1 Le chargement local (`CREDISCORE_MODEL_DIR`) rend l'API testable en CI
  sans MLflow (règle CLAUDE.md).
- T2 Le script Blue/Green pilote `docker compose` ; pas d'orchestrateur.
- T3 SHAP dans `/predict` (SYNOPSIS) ; latence vérifiée contre la cible.
- T4 Pas de push d'image vers un registre (hors périmètre, pas de secret).

## 7. Critères « prêt »
Tests, `black`, `flake8`, `mypy --strict` verts, sorties à l'appui ; TDD ;
chaque lot relu par un agent neuf sur copie isolée, avec mutation (≥ 30
bugs plantés dans le nouveau code).

## 8. Révision 1 (relecture indépendante du 29/12 : « pas prêt », 9 points, corrigés)
1. Champ de réponse **`top_factors`** (contrat 2 §10), 3 facteurs construits par
   `Factor._asdict()`. Les champs ajoutés (`threshold_low`, `threshold_high`,
   `shap_unit`) sont un changement du contrat 3, à relire par Achraf et Iyed.
2. `shap_unit` : en local, `Explainer(model).unit` (`metrics.json` n'a pas cette
   clé) ; avec MLflow, il doit être égal au tag de la version, sinon 503.
3. Seuils : `crediscore.models.evaluate.load_model(ref)` (dossier ou
   `models:/`, lit `thresholds.json`, qui fait foi) ; `registry_version(ref)`
   donne le numéro (`@champion` → `<n>`) et les tags ; tags ≠ fichier → 503.
4. Forçage D9 : `low` et `high` sont optionnels séparément ; chacun remplace la
   valeur du modèle s'il est renseigné, `low ≤ high` revérifié, journalisé.
   Le Dockerfile fixe `WORKDIR /app` et copie `params.yaml`.
5. Logique Blue/Green dans `src/crediscore/deploy/blue_green.py` (typée,
   couverte) ; `scripts/deploy_blue_green.py` reste une fine enveloppe : la
   commande appelée par le flow ne change pas.
6. Compose : ports hôte `${API_BLUE_PORT:-8001}` / `${API_GREEN_PORT:-8002}` ;
   `MLFLOW_TRACKING_URI=http://mlflow:5000`, `depends_on: mlflow`,
   `reports/drift` monté en lecture seule ; nginx par `upstream` inclus (pas de
   variable, donc pas de `resolver`) ; fichier actif dans `deploy/state/`
   (ignoré par Git), créé au premier déploiement, bleu par défaut ; `.env` doit
   exister pour toute commande compose.
7. CI : déclenchement aussi sur `feature/**` (l'équipe n'utilise pas `feat/`) ;
   couverture mesurée avant d'imposer `--cov-fail-under=75`.
8. Conflits entre lots : le README passe entièrement au lot E4 ; le job
   `docker` de E3 est conditionné à l'existence du Dockerfile (E2) ; seule
   dépendance nouvelle : `prometheus-client` (E1).
9. Données locales : seul `tests/test_data_quality.py` lit des données non
   suivies et il a déjà un `skipif` ; E3 le vérifie sur une copie `git archive`.
