# Proposition : features bureau de crédit et demandes précédentes (lot 8)

- **Auteur :** Achraf (modélisation). **Date :** 29/12/2026.
- **Statut :** proposition à l'équipe, **non intégrée**. Décision d'équipe requise (Areej : contrat 1 et étapes de données ; Iyed : contrat 3 et API).
- **Prototype :** `notebooks/03_bureau_features.ipynb`. **Figure :** `reports/figures/bureau_features_cv_gain.png`.

## 1. Ce qui a été testé

Deux tables Kaggle que le pipeline n'utilise pas aujourd'hui, agrégées par `SK_ID_CURR` :

- `bureau.csv` (crédits déclarés par les autres établissements) : 13 colonnes. Nombre de crédits, nombre et part de crédits actifs, nombre de crédits en retard, retard maximal en jours, montants en retard (somme, maximum), somme des montants accordés, somme des encours, ratio encours / montant accordé, ancienneté moyenne et la plus récente, prolongations.
- `previous_application.csv` (demandes précédentes chez Home Credit) : 10 colonnes. Nombre de demandes, part et nombre de refus, part d'acceptations, montants demandés et accordés (moyennes), ratio accordé / demandé, ancienneté des décisions (moyenne, la plus récente), durée moyenne.

Sans dossier : les comptes valent 0, les autres colonnes restent manquantes (imputation médiane du pipeline actuel).

## 2. Protocole

- Données : `data/processed/train.parquet` seulement (80 000 lignes). **Le split de test n'est jamais lu.**
- Validation croisée stratifiée à 5 plis, graine `params.data.random_state` (42), mêmes plis pour les deux variantes.
- Modèle : LightGBM avec les hyperparamètres du champion (`configs/champion_model_params.json`), **non réglés à nouveau** pour les nouvelles colonnes.
- Mesures :
  - ROC-AUC du pipeline non calibré (comme l'objectif `auc` de `tune`) ;
  - coût métier par dossier : pipeline calibré (contrat 2), seuils 3 zones optimisés sur chaque pli tenu à l'écart sous les contraintes D3/D8 (`crediscore.models.tune.cv_cost_per_file`).

## 3. Résultats mesurés

| 5 plis, train | ROC-AUC (écart-type entre plis) | Coût par dossier |
|---|---|---|
| Sans (31 + 10 features actuelles) | 0,7537 (0,0059) | 0,3297 |
| Avec bureau + demandes précédentes (+ 23) | **0,7620** (0,0069) | **0,3097** |
| **Gain** | **+0,0084** | **−6,1 %** |

- **Thin file (D10) :** ROC-AUC hors-pli sur les seuls dossiers thin file : 0,7544 → **0,7647** (+0,010). Le gain est au moins aussi grand sur ce segment que sur l'ensemble.
- **Couverture :** 85,7 % des clients du train ont au moins un crédit au bureau, 94,6 % au moins une demande précédente. Chez les thin file : 64,8 % et 88,3 %. Un thin file sur trois n'a donc aucun historique au bureau ; les demandes précédentes, elles, couvrent presque tout le monde.

**Limites, à dire telles quelles :**
- Gain mesuré en validation croisée sur le train, pas sur le test ni sur le lot de promotion. On ne peut pas en déduire que les cibles du SYNOPSIS (ROC-AUC ≥ 0,75, PR-AUC ≥ 0,25, coût −15 %) seraient atteintes sur le test.
- Les écarts-types sont ceux de chaque variante entre plis, pas l'écart-type de la différence par pli (non calculé) : le gain AUC vaut environ 1,3 écart-type.
- Hyperparamètres non réglés pour 54 colonnes : le gain réel après réglage pourrait être un peu plus grand.
- Équité (D5) non mesurée avec ces features ; elle devra l'être avant toute promotion.

## 4. Ce que l'intégration changerait (pourquoi ce n'est pas branché)

1. **Contrat 1 (`params.yaml`, Areej) :** 23 nouvelles colonnes numériques dans `features.numeric`, et deux nouvelles tables brutes suivies par DVC (environ 575 Mo) avec une étape d'agrégation. La logique d'agrégation doit vivre dans une fonction partagée, comme `featurize` (D2).
2. **Contrat 3 (`/predict`, Iyed) :** l'API ne reçoit aujourd'hui que la demande. Avec ces features, il faut au moment du scoring l'historique bureau et les demandes précédentes du client. Deux options :
   - **(a) recommandée :** l'API retrouve les agrégats par `SK_ID_CURR` dans une table pré-calculée (petit « feature store » : parquet ou SQLite versionné par DVC) ; la requête ne change pas pour l'appelant, mais l'API dépend d'une donnée à tenir à jour ;
   - **(b)** l'appelant envoie les 23 agrégats dans la requête : le schéma Pydantic grossit et le calcul se fait hors de notre contrôle (risque de divergence entre entraînement et service, ce que D2 voulait éviter).
   Dans les deux cas, un client inconnu du bureau doit rester scorable (colonnes manquantes, imputées).
3. **Contrat 2 :** signature du modèle élargie (54 colonnes au lieu de 41) ; le reste de l'artefact ne change pas.
4. **Contrat 4 (dérive) :** les nouvelles colonnes entrent dans le calcul de `drift_share` ; certaines (`BUR_DEBT_SUM`, `PREV_REFUSED_SHARE`) seraient de bonnes `key_features` en cas de crise.
5. **Promotion :** le modèle avec ces features passe le cycle normal (`challenger`, porte de promotion sur le lot récent, D5) ; rien n'est promu directement.

## 5. Recommandation

Le gain est réel en validation croisée (+0,008 AUC, −6 % de coût, +0,010 AUC sur les thin file) et c'est le levier le plus fort mesuré dans ce lot. Je propose de l'intégrer **après** accord de l'équipe sur l'option (a), dans cet ordre : étape DVC d'agrégation et contrat 1 (Areej), table de recherche dans l'API et contrat 3 (Iyed), puis réglage, évaluation sur le test une seule fois et audit d'équité (Achraf).
