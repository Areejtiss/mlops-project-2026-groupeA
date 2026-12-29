# Rapport — Serving, Blue/Green, monitoring, CI/CD (sections d'Iyed)

Lots S5 à S8 d'Iyed, repris par Areej le 29/12/2026 (plan
`docs/plans/2026-12-29-serving-cicd.md`). Rédigé pour être repris dans le
rapport PDF.

**Règle de lecture :** chaque chiffre renvoie à sa source, entre crochets.
- [C2] / [C3] / [C4] : contrats `docs/contracts/02-model-artifact.md`,
  `03-predict-response.md`, `04-drift-report.md`.
- [Plan] : `docs/plans/2026-12-29-serving-cicd.md`.
- [M] : mesure du 29/12/2026 sur le champion local (`models/`, LightGBM
  calibré), machine au repos, `TestClient` FastAPI, 200 appels après 20
  appels de chauffe.
- [CI] : GitHub Actions, run du merge de la PR #20 sur `dev` (jobs `quality`
  et `docker` verts).

---

## 1. Architecture

```
                      ┌──────────── Prefect ────────────┐
                      │ monitoring_flow (06:00, CRON)    │
 data/incoming ──────►│  dérive → archive MLflow → alerte│
                      │ training_flow                    │
                      │  refresh → train → register      │
                      │  → promote → deploy ─────────────┼──┐
                      └──────────────────────────────────┘  │
                                                            ▼
 MLflow (registre, alias @champion)          scripts/deploy_blue_green.py
        ▲   models:/crediscore/<n>                          │
        │                                                   ▼
 ┌──────┴──────┐   ┌─────────────┐        ┌──────────── nginx :8080 ─────┐
 │ api-blue    │   │ api-green   │◄───────┤ upstream crediscore_active    │◄── clients, /ui
 │ :8001       │   │ :8002       │        └───────────────────────────────┘
 └──────┬──────┘   └──────┬──────┘
        └──── /metrics ───┴──► Prometheus :9090 ──► Grafana :3000
```

- Une seule image (`crediscore-api`) sert les deux couleurs ; seule la
  variable `CREDISCORE_MODEL_URI` change [Plan §1].
- Le profil compose `serving` isole cette pile : `docker compose up -d` seul
  ne démarre toujours que MinIO et MLflow.

## 2. API (contrat 3)

| Endpoint | Rôle |
|---|---|
| `GET /health` | `{"status": "healthy", "model_version": "<n>"}`, ou 503 si le modèle n'est pas chargé |
| `GET /model-info` | nom, version, URI, seuils, unité SHAP, date de chargement |
| `POST /predict` | un dossier → `proba`, `decision`, seuils, `top_factors` (3 facteurs SHAP) |
| `POST /predict/batch` | 1 à 1 000 dossiers, ordre conservé, un seul appel vectorisé |
| `GET /metrics` | métriques Prometheus (section 4) |
| `GET /ui/` | page de démo (section 3) |

**Chemin de service, identique à l'entraînement [C2 §9] :**
`fix_days_employed` → `add_derived_features` → colonnes `features.all` →
float64 → `predict_proba` → `decide` → `Explainer.explain`. Un test de parité
compare les colonnes de l'API à la sortie de `featurize` (à 1e-9 près).

**Garde-fous :**
- schéma strict (`extra="forbid"`) : `CODE_GENDER`, `SK_ID_CURR`, `TARGET`,
  les variables dérivées et toute clé inconnue sont refusés en 422 ; les
  nombres non finis aussi ;
- la décision est prise sur la probabilité float64 non arrondie, l'arrondi à
  4 décimales vient après [C2 §5] ;
- seuils lus dans `thresholds.json` de la version (la source qui fait foi) ;
  le modèle n'est pas servi (503 avec la raison) si un tag de seuil ou
  `shap_unit` diffère du fichier ou de l'explainer, ou si les seuils sont
  hors bornes [Plan §8, points 2 et 3] ;
- forçage manuel D9 : `params.threshold.low` et `.high` remplacent chacun la
  valeur du modèle s'ils sont renseignés, et c'est journalisé.

**Latence [M] :**

| Mesure | p50 | p95 | Cible (SYNOPSIS) |
|---|---|---|---|
| `POST /predict` (un dossier, SHAP compris) | 110,7 ms | **143,9 ms** | < 150 ms : atteinte |
| SHAP seul, une ligne | 38,0 ms | **44,5 ms** | < 50 ms : atteinte |
| `POST /predict/batch`, 200 dossiers | 2,0 ms par dossier | | |
| SHAP par lot de 200 | 1,44 ms par ligne | | |

- La marge sur la p95 de `/predict` est faible (6 ms). Sur une ligne, l'essentiel
  du temps est le prétraitement scikit-learn (`ColumnTransformer`), pas SHAP :
  pour du volume, `/predict/batch` est 50 fois plus rapide par dossier.
- Mesurée pendant que d'autres tâches chargeaient la machine, la p95 de SHAP
  montait à 67 ms : le chiffre dépend de la machine, la mesure du rapport est
  celle de la machine au repos.

## 3. Page de démo (`/ui`)

- Formulaire des 35 champs bruts de `/predict` ; âge et ancienneté en années,
  envoyés en `DAYS_*` comme dans les données brutes ; un champ vide est
  envoyé comme manquant.
- Trois profils types, avec un lien direct (`/ui/#Profil%20risqué`).
  Résultats sur le champion [M] :

| Profil | Décision | Probabilité | Facteurs principaux |
|---|---|---|---|
| Dossier solide | Accepté | 1,7 % | `EXT_SOURCE_2`, `_3`, `_1` élevés (diminuent le risque) |
| Jeune sans historique | À étudier, badge « sans historique » | 9,8 % | âge, prix du bien, annuité |
| Profil risqué | Refusé | 28 % | `EXT_SOURCE_2` et `_1` faibles, entourage en défaut |

- Un test vérifie que les champs envoyés par la page sont exactement ceux du
  schéma de `/predict` : sans lui, un champ renommé donnerait une erreur 422.

## 4. Monitoring : Prometheus et Grafana

| Métrique | Type | Contenu |
|---|---|---|
| `crediscore_requests_total{endpoint,status}` | compteur | requêtes par endpoint et code HTTP |
| `crediscore_request_latency_seconds{endpoint}` | histogramme | latence ; Grafana en tire la p95 |
| `crediscore_decisions_total{decision}` | compteur | ACCEPTE / A_ETUDIER / REFUSE |
| `crediscore_proba` | histogramme | probabilités servies (dérive des prédictions) |
| `crediscore_model_info{version}` | jauge | version servie, par couleur |
| `crediscore_drift_alert`, `crediscore_drift_share`, `crediscore_feature_psi{feature}`, `crediscore_auc_drop` | jauges | dernier rapport de dérive [C4], relu à chaque scrape |

- Chaque application a son propre registre Prometheus : les tests sont isolés.
- Un rapport de dérive absent ou illisible ne fait disparaître que les jauges
  de dérive, sans erreur ; `auc_drop` est absente quand le rapport n'a pas de
  modèle.
- Grafana est provisionné (source Prometheus et tableau de bord « CrediScore
  API ») : débit, p95 avec la ligne des 150 ms, décisions, version par
  couleur, alerte et part de dérive, PSI par variable avec le seuil 0,20.

## 5. Blue/Green

Séquence de `scripts/deploy_blue_green.py --version <n>`
(`src/crediscore/deploy/blue_green.py`) :

1. lire la couleur active (`deploy/state/active_color`, bleu par défaut) ;
2. recréer la couleur inactive avec `CREDISCORE_MODEL_URI=models:/crediscore/<n>` ;
3. sonder son `/health` jusqu'à `model_version == "<n>"` (délai 180 s par défaut) ;
4. écrire `deploy/state/active.conf` (bloc `upstream`), puis `nginx -s reload` ;
5. vérifier la version à travers nginx ;
6. enregistrer la nouvelle couleur.

- Échec aux étapes 2 et 3 : code 1, nginx et l'état intacts.
- Échec aux étapes 4 et 5 : l'ancien `active.conf` est restauré, nginx
  rechargé, code 1.
- Le `training_flow` appelle le script après une promotion, sans retry : une
  bascule n'est pas forcément idempotente. Code ≠ 0 → le flow échoue, la
  version reste `@champion` et se déploie à la main.
- L'état runtime est dans `deploy/state/`, ignoré par Git : aucun fichier
  versionné n'est réécrit.
- Tests : 25 cas avec un faux exécuteur (premier déploiement, retour, délai
  dépassé, mauvaise version, échec du reload, échec de la vérification,
  codes de sortie, enveloppe).

## 6. Image Docker

- **Build :** Poetry exporte les dépendances verrouillées du groupe principal,
  installées avec `--require-hashes`, plus la roue `crediscore`.
- **Runtime :** `python:3.11-slim`, `libgomp1` (LightGBM et XGBoost),
  utilisateur non root, `HEALTHCHECK` sur `/health`, `params.yaml` copié,
  `uvicorn` sur le port 8000.
- scikit-learn est exactement à la version de `poetry.lock` (1.9.1) : un
  modèle sérialisé n'est fiable qu'avec la même version [C2 §2].
- `nvidia-nccl` (bibliothèque multi-GPU de XGBoost, ~350 Mo) est retirée :
  inutile sur une API CPU.
- Le job `docker` de la CI construit l'image à chaque push [CI].

## 7. CI/CD

| Workflow | Contenu |
|---|---|
| `ci.yml` / `quality` | `black --check`, `flake8`, `mypy --strict`, `pytest --cov-fail-under=75` |
| `ci.yml` / `docker` | `docker build` de l'image (sans push) |
| `cml.yml` | sur chaque PR : commentaire CML avec les KPI de `reports/metrics.json` et la couverture |

- **Incident :** la CI était rouge du 25/11 au 29/12. `setup-python` demandait
  le cache Poetry avant que Poetry soit installé. Corrigé (Poetry installé
  d'abord), et la CI se déclenche maintenant aussi sur `feature/**`, le
  préfixe réellement utilisé par l'équipe.
- Sur une copie propre (`git archive`, sans `data/` ni `models/`) :
  804 tests réussis, 12 ignorés (des `skipif` qui demandent les données DVC),
  couverture 96 %.

## 8. Limites

- **Pas de bascule Blue/Green réelle avant la démo** à la date de ce rapport :
  la séquence est vérifiée par les tests et par la construction de l'image en
  CI, pas encore par une exécution de bout en bout sur la pile compose.
- **Le contrat 3 attend une relecture :** les champs `threshold_low`,
  `threshold_high` et `shap_unit` ajoutés à la réponse doivent être relus par
  Achraf et Iyed (CLAUDE.md : un changement de contrat est relu par les deux
  autres membres).
- **Pas de registre d'images** ni de déploiement distant : l'image est
  construite en local et en CI, sans push (pas de secret dans le dépôt).
- **Pas de relecture adversariale avec mutation** des lots E1 à E3, que la
  méthode du projet demande pour chaque lot.
- **Latence :** la p95 de `/predict` n'a que 6 ms de marge sous la cible.
