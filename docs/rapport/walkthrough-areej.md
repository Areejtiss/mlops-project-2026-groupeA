# Walkthrough Areej : la boucle de réentraînement, et la démo

À lire avant l'oral : chaque module en trois phrases, puis la démo pas à pas.

## 1. Les modules, dans l'ordre de la boucle

| Module | Ce qu'il fait | La question qu'on peut te poser |
|---|---|---|
| `data/production.py` | Tire 3 lots de 10 000 clients que personne n'a jamais vus (ni entraînement, ni test, ni hold-out). | « Pourquoi pas le test ? » → réentraîner sur le test = fuite : on évaluerait le modèle sur ce qu'il a appris. |
| `monitoring/simulator.py` | Déforme un lot : crise (revenus en baisse), inclusion (plus de jeunes et de *thin files*), concept drift (les étiquettes changent, pas les variables). | « Pourquoi le concept drift est-il invisible ? » → les variables ne bougent pas : seule la perte d'AUC du champion le voit. |
| `data/refresh.py` | Vérifie un lot (colonnes, `TARGET` 0/1, pas d'ids en double, aucun id du test ni du hold-out), l'ajoute aux données du champion, écrit le fichier une seule fois sous son md5. | « Pourquoi le md5 dans le nom ? » → la version du modèle porte le md5 de ses données : on retrouve toujours le fichier exact. |
| `flows/steps.py` | Toutes les décisions, en fonctions pures : lire les codes de sortie, la garde md5, le choix du lot. | « Où est la logique ? » → ici, testée sans Prefect ni MLflow. |
| `flows/runner.py` | Le seul fichier qui touche l'extérieur : lance les commandes, interroge MLflow. | « Et si MLflow est en panne ? » → erreur, jamais « pas de champion » (sinon on réentraînerait par erreur). |
| `flows/training_flow.py` | `dvc pull` → validations bloquantes → refresh → garde md5 → train → registry → promote. | « Pourquoi `registry` n'est-il jamais relancé ? » → chaque succès crée une version ; relancer en créerait deux. |
| `flows/monitoring_flow.py` | Chaque matin à 6 h : prend le lot le plus récent non traité, mesure la dérive, déclenche l'entraînement sur alerte. | « Et sans champion ? » → il lance l'amorçage directement. |
| `prefect.yaml` | Work pool `crediscore-pool`, deux déploiements, CRON, une exécution à la fois. | « Pourquoi `concurrency_limit: 1` ? » → deux entraînements écriraient dans le même dossier. |

Les cinq statuts du flow d'entraînement : `skipped_same_data` (mêmes données
que le champion), `bootstrap_pending` (premier modèle refusé, un humain doit
regarder), `already_champion`, `promoted`, `kept_champion`.

## 2. Démo (environ 6 minutes)

Un MLflow **jetable**, pour ne pas toucher au registre de l'équipe et partir
sans champion. Terminal PowerShell, à la racine du dépôt.

**Avant la démo (la veille ou 10 min avant) :**

```powershell
poetry install
poetry run dvc pull                       # ou : poetry run dvc repro (si le remote est vide)
Remove-Item -Recurse -Force data/incoming, data/refreshed, reports/monitoring, reports/promotion -ErrorAction SilentlyContinue
# terminal 1 : MLflow jetable (laisser ouvert)
poetry run mlflow server --backend-store-uri sqlite:///demo-mlflow/mlflow.db --artifacts-destination demo-mlflow/artifacts --host 127.0.0.1 --port 5341
```

Dans le terminal 2 : `$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5341"`.
Étape 1 (amorçage, ~1 min 30) : la lancer **avant** de passer à l'écran si le temps est court.

| # | Commande (terminal 2) | Ce que tu dis | Attendu |
|---|---|---|---|
| 1 | `poetry run python -m crediscore.flows.monitoring_flow --trigger subflow` | « Pas encore de modèle : la surveillance lance l'amorçage. » | `bootstrap_triggered (promoted)` ; dans MLflow (http://127.0.0.1:5341), `crediscore` v1 `@champion` |
| 2 | `poetry run python -m crediscore.flows.monitoring_flow --trigger subflow --current data/simulated/economic_crisis.parquet --no-retrain-on-batch` | « Une crise : les revenus baissent, l'alerte se déclenche, mais il n'y a pas de nouvelles données étiquetées : on ne réentraîne pas pour rien. » | `alert True`, `retraining_triggered (skipped_same_data)` |
| 3 | `poetry run python -m crediscore.flows.demo --batch 1 --scenario concept_drift` puis `poetry run python -m crediscore.flows.monitoring_flow --trigger subflow` | « Un lot de production où un groupe se met à faire défaut. Les variables ne bougent pas : seule la perte d'AUC du champion le voit. On réentraîne, mais le nouveau modèle a appris des étiquettes bruitées : il coûte plus cher, la promotion le refuse. » | `auc_drop` ≈ 0,04, `retraining_triggered (kept_champion)`, refus `cost` ; v2 `@challenger`, v1 reste `@champion` |
| 4 | `poetry run python -m crediscore.flows.demo --batch 2 --scenario economic_crisis` puis la même commande de surveillance | « Un vrai nouveau lot, avec une crise : cette fois le modèle réentraîné est meilleur et moins cher : il est promu. » | `retraining_triggered (promoted)` ; v3 `@champion` |

Chiffres mesurés le 28/12 (à citer si on te les demande) : v1 coût 0,3141 ;
v2 coût 0,3287 (refusée) ; v3 AUC 0,7614, coût 0,3098 (promue). Détails :
`docs/rapport/donnees.md`, section 4.

**Si quelque chose casse pendant la démo :** le flow s'arrête avec le nom de
l'étape et le code de sortie. Un lot n'est marqué traité qu'après une
exécution réussie : il suffit de relancer la même commande.

**Après :** arrêter MLflow (Ctrl+C dans le terminal 1), supprimer
`demo-mlflow/` et les dossiers nettoyés plus haut.

## 3. Ce qui n'est pas fait (à dire honnêtement)

- Le déploiement Blue/Green après une promotion : le script d'Iyed n'existe
  pas encore ; le flow affiche « version à déployer »
  (`docs/handoff/deploiement-apres-promotion.md`).
- La planification réelle (serveur Prefect et worker) est décrite dans le
  README ; la démo lance les flows en local, sans serveur.
