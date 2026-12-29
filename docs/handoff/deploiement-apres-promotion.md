# Passation : déploiement après une promotion (Areej → Iyed)

Ce que le `training_flow` produit, et ce qu'il te reste à brancher pour que
la boucle aille jusqu'au déploiement Blue/Green.

## 1. Ce que le flow fait aujourd'hui

`crediscore-training` (`src/crediscore/flows/training_flow.py`) se termine
par `promote`. Quand le challenger gagne :

- l'alias MLflow `crediscore@champion` pointe sur la **nouvelle version**
  (c'est `promote` d'Achraf qui le déplace) ;
- le flow renvoie `TrainingResult(status="promoted", version="<n>", ...)` ;
- un artefact Markdown Prefect `crediscore-training` affiche
  `version to deploy: crediscore v<n>` ;
- la décision complète est dans `reports/promotion/promotion_<uuid>.json`
  (scores des deux modèles sur le hold-out, contrôles refusés).

Dans tous les autres statuts (`kept_champion`, `skipped_same_data`,
`already_champion`, `bootstrap_pending`), il n'y a **rien à déployer** :
`@champion` n'a pas bougé.

## 2. Ce qu'il faut brancher

Le script `scripts/deploy_blue_green.py` (le tien) n'existe pas encore dans
`dev`. Deux options, à toi de choisir :

1. **Le flow appelle ton script** (recommandé : la boucle est complète et
   visible dans Prefect). Après `promote`, si `status == "promoted"`, une
   tâche `deploy` lance `python scripts/deploy_blue_green.py --version <n>`
   (sans retry tant que ton script n'est pas idempotent). Il me faut :
   la ligne de commande exacte, ses codes de sortie, et s'il attend la fin
   du basculement. J'ajoute la tâche et ses tests (PR que tu relis).
2. **Ton déploiement suit l'alias** : l'API recharge `models:/crediscore@champion`
   (au démarrage, ou périodiquement) ; le flow n'a rien à appeler. Plus
   simple, mais pas de Blue/Green contrôlé ni de retour arrière par le flow.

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
