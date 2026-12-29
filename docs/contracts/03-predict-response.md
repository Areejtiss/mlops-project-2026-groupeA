# Contrat 3 — Réponse de `/predict`

- **Propriétaire :** Iyed (API), lot E1 repris par Areej (décision du 29/12/2026). **Consommateurs :** interface, script Blue/Green (`/health`), Prometheus (`/metrics`), rapport.
- **Statut :** **proposition du 29/12/2026, en attente de relecture par Achraf et Iyed.** Elle reprend la « Proposition pour le contrat 3 » du contrat 2 (fin du document) et y **ajoute trois champs** : `threshold_low`, `threshold_high`, `shap_unit` (voir section 3). Tout changement passe par une PR relue par les deux autres membres.
- **Code :** `src/crediscore/api/schemas.py` (modèles Pydantic), `service.py` (chargement, chemin de service), `main.py` (routes). Tests : `tests/test_api.py`, `tests/test_api_mlflow.py`, `tests/test_api_latency.py`.

## 1. Entrée de `POST /predict`

Un objet JSON avec les **35 champs bruts** du contrat 2 §10, **tous optionnels** (absent ou `null` = manquant, imputé par le modèle) :

- 23 numériques brutes de `params.features.numeric` (`AMT_INCOME_TOTAL` … `TOTALAREA_MODE`) ;
- `DAYS_BIRTH` et `DAYS_EMPLOYED` (sources des dérivées `AGE_YEARS`, `EMPLOYED_YEARS`, `DAYS_EMPLOYED_ANOM` ; `365243` = sentinelle « sans emploi ») ;
- 10 catégorielles de `params.features.categorical`.

La liste est écrite explicitement dans `Application` (pour Swagger et mypy) ; un test vérifie qu'elle est exactement celle déduite de `params.yaml` (`schemas.raw_fields`).

Rejets (**422**) :
- toute clé inconnue (`extra="forbid"`), donc `CODE_GENDER`, `SK_ID_CURR`, `TARGET` et les 8 dérivées (`AGE_YEARS`…), qui sont calculées par l'API ;
- un nombre envoyé en chaîne (`"1.5"`), un booléen, une liste ; `NaN`, `Infinity`, `-Infinity` (nombres stricts et finis) ;
- une catégorie qui n'est pas une chaîne.

Une modalité inconnue n'est **pas** rejetée : le `OneHotEncoder(handle_unknown="ignore")` lui donne un vecteur nul (contrat 2 §3).

## 2. Chemin de service (contrat 2 §10, exactement)

champs bruts → `fix_days_employed` → `add_derived_features` → colonnes `params.features.all`, numériques en float64 → `model.predict_proba` → `decide` sur la proba **float64 non arrondie** → `Explainer.explain` (3 facteurs) → arrondi de `proba` à 4 décimales **pour la réponse seulement**.

Test de parité : les colonnes calculées par l'API à partir des champs bruts sont identiques (noms, ordre, valeurs à 1e-9 près) à celles écrites par l'étape `featurize` (`tests/fixtures/ci_sample.parquet`).

## 3. Réponse (200)

```json
{
  "model_version": "1",
  "proba": 0.0978,
  "decision": "A_ETUDIER",
  "threshold_low": 0.09405060544577634,
  "threshold_high": 0.13294897717543763,
  "shap_unit": "log_odds",
  "top_factors": [
    {"feature": "EXT_SOURCE_2", "value": 0.3023938171668298, "contribution": 0.3960677271526772},
    {"feature": "EXT_SOURCE_1", "value": 0.2620051155519113, "contribution": 0.21113877101579187},
    {"feature": "REGION_POPULATION_RELATIVE", "value": 0.072508, "contribution": -0.16480913253840848}
  ]
}
```

| Champ | Type | Sens |
|---|---|---|
| `model_version` | `str` | version du Registry qui a répondu (`@champion` résolu en numéro), `"local"` pour un dossier (`CREDISCORE_MODEL_DIR`) |
| `proba` | `float` dans [0, 1], 4 décimales | probabilité **calibrée** de défaut. La décision est prise **avant** cet arrondi |
| `decision` | `"ACCEPTE"` \| `"A_ETUDIER"` \| `"REFUSE"` | D4 : `proba < low` → ACCEPTE ; `low ≤ proba < high` → A_ETUDIER ; `proba ≥ high` → REFUSE |
| `threshold_low`, `threshold_high` | `float`, pleine précision | **ajout**, seuils réellement appliqués : `thresholds.json` de la version, ou forçage `params.threshold.low/high` (D9) |
| `shap_unit` | `"log_odds"` \| `"probability"` | **ajout**, unité de `contribution` (contrat 2 §6) |
| `top_factors` | exactement 3 objets, \|contribution\| décroissante | `Factor._asdict()` de l'`Explainer` |
| `top_factors[].feature` | `str` | colonne d'origine de `params.features.all` (jamais un nom one-hot) |
| `top_factors[].value` | `float` \| `int` \| `str` \| `null` | valeur d'entrée du modèle pour cette colonne (après calcul des dérivées), `null` si manquante |
| `top_factors[].contribution` | `float` | > 0 augmente le risque ; agit sur la marge **non calibrée**, ne s'additionne pas à `proba` |

**Pourquoi les trois ajouts :** l'interface doit afficher l'unité des contributions (sinon « +0,40 » est illisible), et un forçage D9 doit être visible dans chaque réponse, pas seulement dans les journaux. Ces champs sont à valider par Achraf (seuils, SHAP) et Iyed (schéma).

## 4. `POST /predict/batch`

- Entrée : `{"applications": [ ... ]}`, **1 à 1 000** objets du format de la section 1 (0 ou 1 001 → 422 ; un seul objet invalide → 422 pour tout le lot).
- Sortie : `{"model_version": "1", "predictions": [ ... ]}`, une réponse de la section 3 par objet, **dans l'ordre** de la requête. Un seul appel vectorisé à `predict_proba` et à SHAP ; résultats identiques à `/predict` ligne par ligne (testé).

## 5. Autres routes

- `GET /health` → 200 `{"status": "healthy", "model_version": "1"}`, ou **503** `{"status": "unavailable", "model_version": null}` si le modèle n'a pas pu être chargé. Le script Blue/Green attend `model_version == <n>`.
- `GET /model-info` → `model_name`, `model_version`, `model_uri` (tel que demandé, par exemple `models:/crediscore@champion`), `threshold_low`, `threshold_high`, `shap_unit`, `loaded_at` (ISO 8601 UTC).
- `GET /metrics` → format texte Prometheus (section 7).

## 6. Chargement du modèle (au démarrage) et échec fermé

- `CREDISCORE_MODEL_DIR` renseigné : `model.joblib` + `thresholds.json` de ce dossier, version `"local"`, `shap_unit` = unité de l'`Explainer` construit sur le modèle (`metrics.json` ne la contient pas).
- Sinon `CREDISCORE_MODEL_URI` (défaut `models:/crediscore@champion`) via MLflow (`MLFLOW_TRACKING_URI`) : l'alias est résolu **une fois** en numéro, puis exactement `models:/crediscore/<n>` est chargé (`crediscore.models.evaluate.load_model`, qui lit `thresholds.json` du run : il **fait foi**).
- `CREDISCORE_PARAMS` (défaut `params.yaml`) : features et forçage D9. `threshold.low` et `threshold.high` sont **chacun optionnels** : chaque valeur renseignée remplace celle du modèle, l'API l'écrit en avertissement dans le journal, puis vérifie `low ≤ high` et les bornes.
- **Échec fermé (503 sur `/health`, `/model-info`, `/predict`, `/predict/batch`, avec la raison dans `detail`)** : modèle ou `params.yaml` illisible ; tags `threshold_low/high` de la version absents ou différents de `thresholds.json` ; tag `shap_unit` différent de l'unité de l'`Explainer` ; seuils hors [0, 1] ou `low > high` après forçage ; modèle incapable de noter une ligne vide (test au chargement). `/metrics` reste disponible.

## 7. Métriques Prometheus (`crediscore.monitoring.metrics`)

Registre dédié par application (pas le registre global).

| Métrique | Type | Labels |
|---|---|---|
| `crediscore_requests_total` | compteur | `endpoint` (les 5 routes, sinon `other`), `status` |
| `crediscore_request_latency_seconds` | histogramme | `endpoint` |
| `crediscore_decisions_total` | compteur (3 codes présents dès 0) | `decision` |
| `crediscore_proba` | histogramme (proba non arrondie) | |
| `crediscore_model_info` | jauge = 1 | `version` |
| `crediscore_drift_alert`, `crediscore_drift_share` | jauges | |
| `crediscore_feature_psi` | jauge | `feature` |
| `crediscore_auc_drop` | jauge, **absente** si `null` dans le rapport | |

Les jauges de dérive sont relues dans `CREDISCORE_DRIFT_REPORT` (défaut `reports/drift/latest.json`, contrat 4) **à chaque collecte**. Fichier absent ou invalide : pas de jauge de dérive, pas d'erreur. La règle d'alerte n'est pas recalculée : `crediscore_drift_alert` recopie `alert`.

## 8. Latence (SYNOPSIS : p95 < 150 ms, SHAP < 50 ms/ligne)

Mesurée par `tests/test_api_latency.py` (`pytest -s`) avec le petit LightGBM de test (30 arbres) au travers du `TestClient`, 200 appels d'une ligne, le 29/12/2026 sur le poste de développement **chargé par d'autres processus en parallèle** : `/predict` p50 118,9 ms, **p95 142,4 ms** ; `explain` seul p50 39,0 ms, p95 66,7 ms. Le contrat 2 §10 donnait 14,9 ms (p95 SHAP) et 33,2 ms (`predict_proba` + SHAP) pour le champion sur une machine au repos : la mesure finale du rapport (lot E4) doit être refaite au repos, dans le conteneur. La borne en CI est large (1 s).
