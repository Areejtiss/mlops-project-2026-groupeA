# Rapport — Données, DVC, scénarios de dérive, Prefect (sections d'Areej)

Chapitres attribués à Areej dans la roadmap : pipeline de données versionné,
simulateur de dérive, orchestration Prefect de la boucle de réentraînement.
Rédigé le 28/12/2026 pour être repris dans le rapport PDF.

**Règle de lecture :** chaque chiffre renvoie à sa source, entre crochets.
- [P] : `params.yaml` ; [L] : `dvc.lock` ; [V] : `reports/validation.json`.
- [R] : vérification réelle du 28/12/2026 (MLflow jetable, sqlite), section 4.
- [Plan] : `docs/plans/2026-12-28-areej-s5-s8.md`.

---

## 1. Pipeline de données (DVC)

| Étape | Entrée → sortie | Chiffres |
|---|---|---|
| `validate` | `application_train.csv` → `reports/validation.json` | 307 511 × 122, `TARGET` ≈ 8,07 %, ids uniques ; code 1 = arrêt du pipeline [V] |
| `featurize` | brut → `features.parquet` | échantillon stratifié de 100 000 lignes, colonnes > 60 % manquantes retirées, `DAYS_EMPLOYED = 365243` → NaN + indicateur, 8 variables dérivées, 44 colonnes [P] |
| `split` | → `train.parquet` / `test.parquet` + fixture CI | 80 000 / 20 000, stratifié, aucun client commun ; fixture de 5 000 lignes commitée (la CI n'a pas MinIO) |
| `holdout` | lignes hors échantillon → `holdout.parquet` | 20 000 lignes, md5 `8bc410e8…` (le jeu de la promotion) |
| `production` | lignes hors échantillon **et** hors hold-out → `data/production/batch_<k>.parquet` | 3 lots × 10 000, taux de défaut 8,07 % [P `data.production_*`] |
| `simulate_*` | test → `data/simulated/<scénario>.parquet` | voir section 2 |

**Versionnement.** Le remote DVC est un bucket MinIO (Docker). `dvc.lock`
fige le md5 de chaque entrée et sortie : modifier `data.test_size` ne relance
que `split`. Les étapes déclarent seulement les clés de `params.yaml` qu'elles
lisent.

**Règle *thin file*** (une seule fonction, `ext_source_flags`) : au moins 2
des 3 `EXT_SOURCE` manquants, ou aucune demande au bureau de crédit dans
l'année. C'est 39,4 % du test : la population visée par l'inclusion.

**Pourquoi un réservoir de production.** Une première version tirait les lots
« nouveaux » du test. La relecture indépendante l'a refusée : réentraîner sur
des lignes du test, c'est évaluer le modèle sur ce qu'il a appris (fuite).
Les lots de production sont tirés de lignes que ni l'entraînement, ni
l'évaluation, ni la promotion n'ont jamais lues [Plan, R1-1].

## 2. Simulateur de dérive (trois scénarios)

`DriftSimulator` (`monitoring/simulator.py`), graine `drift.seed` : même
graine, même lot. Intensités dans la section `drift` de `params.yaml`.

| Scénario | Ce qui change | Mesuré sur le test | Dérive (rapport d'Achraf) |
|---|---|---|---|
| `economic_crisis` | revenus × 0,8 ; crédit et annuité × 1,25 ; ancienneté × 0,7 (bruit 5 %) ; ratios recalculés | revenu moyen 168 920 → 135 092 | drift_share 0,171 ; PSI ANNUITY_INCOME_RATIO 0,676 → **alerte** |
| `inclusion_campaign` | ré-échantillonnage (raking 2 × 2) : 30 % de moins de 30 ans, 60 % de *thin files*, puis 10 % d'`EXT_SOURCE` en plus manquants | < 30 ans 14,9 % → 29,9 % ; thin file 39,4 % → 64,8 % ; EXT_SOURCE_2 manquant 0,2 % → 10,2 % | drift_share 0,732 ; PSI EXT_SOURCE_2 0,401 → **alerte** |
| `concept_drift` | 10 % des bons payeurs « Commercial associate » (23,6 % des lignes) passent en défaut ; **aucune variable ne bouge** | taux de défaut du groupe 7,2 % → 16,5 %, autres groupes inchangés | drift_share 0 : invisible sans modèle ; avec le champion, `auc_drop` ≈ 0,04–0,05 > 0,03 → **alerte** |

Le raking ajuste deux marges à la fois (âge, *thin file*) : des poids
indépendants auraient déformé l'une en corrigeant l'autre. Il échoue
explicitement (marge vide, case nécessaire vide, non-convergence) plutôt que
de produire un lot faux.

**Limite assumée.** Même avec des valeurs adoucies, l'inclusion déclenche
toujours l'alerte (drift_share seul suffit) : c'est voulu pour la démo, mais
le scénario ne teste pas un « cas limite » [Plan, R1-6].

## 3. Orchestration Prefect

Deux flows qui enchaînent les commandes d'Achraf (passation
`boucle-reentrainement.md`) et ne prennent **aucune décision cachée** : les
décisions sont des fonctions pures (`flows/steps.py`) testées sans Prefect.

```
crediscore-monitoring (CRON 0 6 * * *, Europe/Paris)
  pas de @champion ? ─────────────► training (amorçage)
  lot le plus récent non traité de data/incoming/ (md5 ∉ processed.json)
  dérive vs test, avec le champion (retry 1)
  rapport JSON + HTML archivé dans MLflow (crediscore-monitoring, retry 1)
  alert ? ──► crediscore-training(new_batches=[lot])   puis lot marqué traité

crediscore-training (déclenché, 1 exécution à la fois)
  dvc pull (retry 2) → validation du brut (bloquante, sans retry)
  → validation des nouveaux lots (bloquante : colonnes, TARGET ∈ {0,1},
    ids uniques, aucun id du test ni du hold-out)
  → base = fichier du champion (trouvé par son md5) + lots
  → data/refreshed/train_<md5>.parquet
  → garde md5 : mêmes données que le champion ? stop
  → archive MLflow (crediscore-data) du fichier d'entraînement,
    train.parquet compris (amorçage)
  → train (retry 1) → registry --select (jamais relancé) → promote (retry 1)
```

| Choix | Raison |
|---|---|
| Sous-processus, pas d'import des modules d'Achraf | Le contrat, c'est la CLI et ses codes de sortie : un changement interne chez Achraf ne casse pas les flows. |
| `registry` jamais relancé | Chaque succès crée une version : relancer après un timeout en créerait deux. |
| Décision de `promote` dans un fichier neuf à chaque appel | Le code 1 veut dire « refusé » **ou** « erreur » : seul le fichier tranche, et un vieux fichier ne doit jamais être relu. |
| Garde md5 (`train_data_hash`) | Une dérive persistante ne doit pas relancer un entraînement chaque matin sur les mêmes données. |
| Base = données du **champion** | Un challenger refusé n'entre jamais dans les données suivantes (vérifié, section 4). |
| Aucune écriture Git/DVC depuis un flow | Un flow planifié qui commite serait incontrôlable ; chaque fichier d'entraînement (rafraîchi, ou `train.parquet` à l'amorçage) est archivé dans MLflow et retrouvé par son md5 : un nouveau `train.parquet` ne fait pas perdre les données du champion. |
| `concurrency_limit: 1` | Deux entraînements simultanés écriraient dans `models/challenger/`. |
| Sans champion : amorçage sans attendre d'alerte | Passation §1 : le premier modèle n'a rien à surveiller. |

## 4. Vérification réelle de la boucle (28/12/2026) [R]

MLflow jetable (sqlite, port 5341), données réelles ; lignes 1 à 5 en local
(`--trigger subflow`), ligne 6 avec serveur et worker Prefect.

| # | Action | Résultat |
|---|---|---|
| 1 | Surveillance, aucun champion | amorçage : v1 entraînée sur `train.parquet`, **promue** (`bootstrap_triggered (promoted)`) |
| 2 | Crise (tirée du test, `--no-retrain-on-batch`) | alerte (drift_share 0,171, `auc_drop` 0,009) ; mêmes données → **`skipped_same_data`** |
| 3 | Lot de production 1 + concept drift | alerte (`auc_drop` 0,041) ; v2 sur 90 000 lignes ; AUC 0,7598 vs 0,7591 mais coût 0,3287 vs 0,3141 → **`kept_champion`** (refus : `cost`) — l'issue attendue par le plan |
| 4 | Relance sans nouveau lot | `no_new_batch` |
| 5 | Lot de production 2 + crise | alerte (drift_share 0,195) ; v3 sur 80 000 + 10 000 lignes ; AUC 0,7614, coût 0,3098 < 0,3141 → **`promoted`**, `@champion` = v3 |
| 6 | Mode production : serveur Prefect, work pool, `prefect deploy --all`, worker ; lot 3 + concept drift, run du déploiement `crediscore-monitoring` | alerte → `run_deployment` → run `crediscore-training` exécuté par le worker → v4 refusée (`auc`, `cost`) → **`kept_champion`** ; les runs planifiés à 6 h apparaissent dans l'UI |

Points vérifiés au passage : v3 est partie des données de v1 (80 000 lignes)
et non de celles de v2 refusée ; le lot 1 n'a été marqué traité qu'après une
exécution réussie (un premier essai avait échoué, voir ci-dessous).

**Bug trouvé par cette vérification, corrigé :** MLflow écrit un émoji
(« 🏃 View run… ») à la fin d'un run ; sous Windows, une sortie redirigée
(log, worker Prefect) est en cp1252 et l'écriture plante. Le flow rend la
sortie tolérante (`errors="replace"`), comme `train.py` d'Achraf. Test dédié.

## 5. Tests et qualité

- `pytest` : tests des étapes pures, du runner (MLflow sqlite réel, champion
  absent, alias absent, tag absent, serveur injoignable = erreur et non
  « amorçage »), des deux flows sous `prefect_test_harness` avec un faux
  runner (retries réels, chaque statut, chaque échec), de `prefect.yaml`.
- `black`, `flake8`, `mypy --strict` verts sur `src/`.
- Relectures adversariales sur copie isolée, avec mutation (lot A :
  50 mutants, les survivants ont donné des tests ajoutés et un bug corrigé :
  bascule d'étiquettes hors du groupe quand l'index est dupliqué ; lot B :
  64 mutants, 57 tués, deux bugs moyens corrigés — une promotion relancée
  qui aurait masqué un déplacement de `@champion`, et un lot invalide qui
  faisait échouer la surveillance chaque matin) [Plan, Révision 4] ;
  seconde relecture du lot B : verdict « prêt », 53 mutants, 48 tués, un
  défaut moyen corrigé — le fichier d'entraînement d'un champion d'amorçage
  n'était pas archivé, un nouveau `train.parquet` aurait bloqué tout
  réentraînement [Plan, Révision 5].
- Suite complète : 798 tests verts ; couverture totale 96 % (flows 95 à
  100 %, `refresh` 95 %, `production` 97 %, simulateur 99 %).
