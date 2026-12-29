# Démo CrediScore Inclusion : déroulé, discours et questions

Pour Areej (données, DVC, Prefect), Achraf (modèles, MLflow, SHAP, équité,
dérive) et Iyed (API, Docker, Blue/Green, monitoring, CI/CD). Durée visée :
**15 minutes de démo + questions**. Chaque chiffre vient d'un fichier du dépôt
(`docs/rapport/donnees.md`, `modelisation.md`, `reports/metrics.json`) ou
d'une mesure du 29/12 (latence de l'API, champion local, machine au repos).

---

## 0. Préparer (la veille, puis 15 min avant)

| Quoi | Commande | Qui |
|---|---|---|
| Données et modèle local | `poetry run dvc pull` (sinon `poetry run dvc repro`) | Areej |
| MLflow + MinIO de l'équipe | `docker compose up -d`, puis vérifier http://localhost:5000 (expérience `crediscore`, modèle `crediscore` `@champion`) | Achraf |
| API + page de démo | `$env:CREDISCORE_MODEL_DIR="models"; poetry run uvicorn crediscore.api.main:app --port 8000`, puis ouvrir http://localhost:8000/ui/ | Iyed |
| Pile de serving (option) | `docker build -t crediscore-api .` (long la première fois, ~45 min sur un réseau lent), puis `docker compose --profile serving up -d` : nginx :8080, Prometheus :9090, Grafana :3000 | Iyed |
| Boucle Prefect | MLflow jetable sur le port 5341 + étape 1 (amorçage) lancée **avant** de passer à l'écran : `docs/rapport/walkthrough-areej.md` §2 | Areej |
| Rapport de dérive avec le champion | lot de crise simulé, puis `latest.json` + HTML générés avec `--model` | Achraf |

**Plan B, si une démo en direct casse :** captures de la page `/ui` (trois
profils), de MLflow et de Grafana dans `docs/presentation/` ; les commandes
s'arrêtent toutes avec le nom de l'étape et le code de sortie, et on les
relance.

## 1. Déroulé (15 min)

| Minute | Qui | Écran |
|---|---|---|
| 0:00 | Areej | Slide titre : le problème des dossiers sans historique |
| 1:00 | Areej | DVC (pipeline), simulateur de dérive |
| 3:30 | Achraf | MLflow : 4 modèles, champion ; seuils et coût |
| 6:00 | Iyed | Page `/ui` : trois profils, SHAP ; Swagger ; `/metrics` |
| 8:30 | Achraf | Dérive : rapport Evidently, `latest.json`, équité |
| 10:00 | Areej | Boucle Prefect : alerte → réentraînement → promotion → déploiement |
| 12:30 | Iyed | Blue/Green, Prometheus et Grafana, CI/CD |
| 14:00 | Areej | KPI : atteints et manqués, sans arrondi ; limites |
| 15:00 | Tous | Questions |

---

## 2. Areej : données, DVC, simulateur, Prefect

### Ouverture (1 min)
> « Les systèmes classiques refusent les clients sans historique de crédit :
> les jeunes, les indépendants, le secteur informel. Ces dossiers, qu'on
> appelle *thin files*, représentent 39,4 % de notre jeu de test. Notre
> objectif est d'en accepter davantage, sans augmenter les pertes, et de
> pouvoir expliquer chaque décision. »

### Pipeline de données (2 min 30)
- **À l'écran :** `dvc.yaml` ou `poetry run dvc dag`.
- « Le pipeline a six étapes DVC : `validate`, `featurize`, `split`,
  `holdout`, `production` et les simulations. `dvc.lock` fige le md5 de chaque
  entrée et sortie. Si je change `data.test_size`, seule l'étape `split` est
  relancée. »
- « `validate` contrôle le fichier brut (307 511 lignes, 122 colonnes, 8 % de
  défauts, identifiants uniques). Si un contrôle échoue, il sort en code 1 et
  plus rien ne tourne. »
- « `featurize` tire un échantillon stratifié de 100 000 lignes, corrige la
  valeur sentinelle `DAYS_EMPLOYED = 365243` et calcule 8 variables dérivées :
  ratios d'endettement, âge, ancienneté, nombre de scores externes manquants,
  indicateur *thin file*. **C'est la même fonction qui tourne dans l'API** :
  un test vérifie que les deux chemins donnent les mêmes colonnes. »
- « Pour éviter les fuites, j'ai découpé trois jeux disjoints : train/test
  (80 000 / 20 000), un *hold-out* de 20 000 lignes pour la promotion, et un
  réservoir de production de 3 lots de 10 000 lignes que personne n'a
  jamais lus. »
- « La CI n'a pas accès à MinIO : une fixture de 5 000 lignes est commitée. »

### Simulateur de dérive (1 min)
- « Il y a trois scénarios, et la même graine donne toujours le même lot :
  - la **crise économique** : revenus × 0,8, crédits × 1,25 ;
  - la **campagne d'inclusion** : 30 % de moins de 30 ans et 60 % de
    *thin files*, obtenus par *raking*, qui ajuste les deux marges à la fois ;
  - le **concept drift** : 10 % des bons payeurs d'un secteur passent en
    défaut, sans qu'aucune variable ne bouge. Seule la baisse d'AUC le voit. »

### Boucle Prefect (2 min 30)
- **À l'écran :** terminal, puis MLflow (port 5341). Étapes 2 à 4 de
  `walkthrough-areej.md` §2 (l'étape 1 est déjà lancée).
- « Le `monitoring_flow` tourne chaque matin à 6 h. Il prend le dernier lot
  non traité, calcule la dérive avec le champion, archive le rapport JSON et
  HTML dans MLflow, puis déclenche le réentraînement s'il y a une alerte. »
- « Crise : l'alerte se déclenche, mais il n'y a pas de nouvelles données
  étiquetées. La garde md5 dit "mêmes données que le champion", donc on ne
  réentraîne pas pour rien. »
- « Concept drift sur le lot 1 : alerte par l'AUC, réentraînement, mais le
  nouveau modèle coûte plus cher (0,3287 contre 0,3141). La promotion le
  refuse : `kept_champion`. »
- « Lot 2 : le modèle réentraîné est meilleur et moins cher (0,3098). Il est
  promu, puis la tâche `deploy` appelle le script Blue/Green d'Iyed. »

### KPI et limites (1 min, en fin de démo)
- « Atteints : recall 66,9 %, Brier 0,0685, écart selon le sexe 7,7 points,
  4 946 bons payeurs sans historique acceptés contre 0 avec un refus
  systématique, API p95 144 ms, SHAP 45 ms par ligne. »
- « Manqués, et publiés comme tels : AUC 0,747 (cible 0,75), PR-AUC 0,227
  (cible 0,25), coût −9 % au lieu de −15 %. Nous n'avons rien réglé sur le
  test pour les atteindre. »

### Questions probables (Areej)
1. **Pourquoi DVC et pas Git LFS ?** DVC versionne des *pipelines*, pas
   seulement des fichiers : il sait quelle étape relancer quand un paramètre
   change, et `dvc.lock` relie chaque sortie à ses entrées et paramètres.
   Le remote est un bucket MinIO compatible S3.
2. **Comment évitez-vous les fuites de données ?** Trois jeux disjoints
   (train/test, hold-out, réservoir de production). `refresh` refuse tout lot
   qui recoupe le test ou le hold-out, et le test est vérifié pour cela. Le
   test n'est lu qu'une fois pour choisir le modèle, par `evaluate`.
3. **Pourquoi un réservoir de production plutôt que réutiliser le test ?**
   Réentraîner sur des lignes du test, c'est évaluer le modèle sur ce qu'il a
   appris. La relecture indépendante a refusé la première version pour cela.
4. **Qu'est-ce qui empêche de réentraîner en boucle ?** La garde md5 : si les
   données d'entraînement ont le même md5 que celles du champion (tag
   `train_data_hash`), le flow s'arrête (`skipped_same_data`). Une seule
   exécution à la fois (`concurrency_limit: 1`).
5. **Que se passe-t-il si un lot est mauvais ?** `validate_batch` le bloque
   (colonnes, `TARGET` dans {0, 1}, identifiants uniques, aucune fuite) avant
   tout entraînement ; il est marqué traité pour ne pas échouer chaque matin.
6. **Pourquoi pas de retry sur `register` ?** Chaque succès crée une version
   dans le registre : relancer en créerait une deuxième. `deploy` n'est pas
   relancé non plus, parce qu'une bascule n'est pas forcément idempotente.
7. **Où sont les données d'un ancien champion ?** Chaque fichier
   d'entraînement est archivé dans MLflow (expérience `crediscore-data`) et
   retrouvé par son md5, même après un nouveau `dvc pull`.
8. **Définition du *thin file* ?** Au moins 2 des 3 scores externes
   manquants, ou aucune demande au bureau de crédit dans l'année. Une seule
   fonction (`ext_source_flags`) l'utilise partout.

---

## 3. Achraf : modèles, MLflow, seuils, SHAP, équité, dérive

### MLflow et choix du modèle (1 min 30)
- **À l'écran :** MLflow, expérience `crediscore`, « Compare » sur les 4 runs ;
  puis Models → `crediscore`, alias `champion`.
- « Quatre familles de modèles, chacune réglée par Optuna (25 essais, visibles
  comme runs imbriqués), comparées sur une validation découpée dans le train.
  LightGBM est retenu : AUC de validation 0,767 et coût le plus bas, 0,307 par
  dossier. XGBoost a presque la même AUC, mais il coûte plus cher (0,343). »
- « Le modèle servi est un `CalibratedClassifierCV` isotonique autour du
  pipeline complet (prétraitement et modèle) : un seul artefact, journalisé
  dans MLflow avec sa signature. »
- « On utilise des **alias** (`champion`, `challenger`), pas les stages,
  dépréciés dans MLflow. L'API charge toujours `models:/crediscore@champion` :
  déplacer l'alias suffit pour servir un autre modèle, et revenir en arrière
  est immédiat. »

### Seuils et coût métier (1 min)
- « Coûts : un défaut raté vaut 5, un bon client refusé 1, une étude manuelle
  0,3. Trois zones : accepté sous 9,4 %, à étudier jusqu'à 13,3 %, refusé
  au-delà. Les seuils sont optimisés sur la validation et voyagent avec la
  version du modèle (`thresholds.json`). »
- « Sur la baseline, un seul seuil ne détectait que 38 % des défauts ; trois
  zones, avec au plus 15 % de dossiers en étude, en détectent 66,5 %. Le
  champion fait 66,9 %. »

### Dérive et équité (1 min 30, à 8:30)
- **À l'écran :** le HTML Evidently du lot de crise, puis `reports/drift/latest.json`.
- « Crise : le PSI du ratio annuité/revenu vaut 0,68, donc l'alerte se
  déclenche. L'AUC ne baisse pourtant que de 0,009 : le risque réel des
  dossiers n'a pas changé, ce sont les entrées qui bougent. L'acceptation
  baisse quand même de 4,9 points : un impact métier invisible dans l'AUC. »
- « Attention au bandeau Evidently "Dataset Drift is NOT detected" : c'est la
  règle d'Evidently (30 % de colonnes). Notre règle est dans le JSON, et c'est
  le JSON qui fait foi. »
- « Équité : `CODE_GENDER` n'entre jamais dans le modèle, il sert seulement à
  l'audit. Écart selon le sexe : 7,7 points (limite 10). Pour l'âge, la règle
  est de ne jamais faire pire que la baseline + 2 points : 33,1 pour une
  limite de 40,7. Retirer l'âge du modèle **augmente** l'écart et le coût :
  nous le gardons. »

### Questions probables (Achraf)
1. **Pourquoi l'AUC est-elle sous 0,75 ?** On n'utilise que
   `application_train`, sans les tables `bureau` et `previous_application`,
   et un échantillon de 100 000 lignes. La baisse validation → test
   (≈ 0,02) touche les trois modèles mesurés : elle vient du split.
2. **Pourquoi calibrer ?** Les seuils et le coût reposent sur une probabilité :
   elle doit être juste (Brier 0,0685). L'isotonique donne des paliers ; les
   seuils sont donc placés au milieu entre deux paliers, pour qu'un arrondi
   ne change pas la décision.
3. **SHAP explique-t-il la probabilité affichée ?** Non, le modèle avant
   calibration, en log-odds. La calibration est monotone, donc le sens de
   chaque facteur reste juste. C'est dit dans le rapport et sur la page.
4. **Pourquoi l'accuracy n'apparaît-elle nulle part ?** Avec 8 % de défauts,
   prédire « jamais de défaut » donne 92 %. On publie AUC, PR-AUC, Brier,
   recall et coût.
5. **Comment se décide une promotion ?** Sur le même lot (hold-out), chacun
   avec ses seuils : AUC ≥ champion, coût ≤ champion, et les règles d'équité.
   Tout échec ou toute erreur garde l'ancien champion. Ordre des opérations
   pensé pour qu'une panne en cours de route ne laisse jamais un faux champion.
6. **Pourquoi l'âge, et pas le sexe ?** L'âge est un vrai facteur de risque
   (les moins de 30 ans font défaut 2 fois plus) ; le sexe ne l'est pas d'une
   façon qu'on accepte d'utiliser. La règle D5 encadre l'écart d'âge.
7. **Sur le profil « jeune », pourquoi l'âge de 23 ans baisse-t-il le
   risque ?** C'est une contribution *locale* : à profil égal, le modèle
   combine l'âge avec les autres variables (revenu, montant, scores externes).
   À vérifier avant la démo sur plusieurs profils jeunes, pour répondre
   chiffres à l'appui.
8. **Le bug du PSI ?** La première version créait des bins d'un seul point.
   Avec les revenus ronds, un décalage de 1e-9 donnait une fausse alerte
   (PSI 2,9). Trouvé en relecture, corrigé par des bornes placées entre deux
   valeurs réelles, et testé.

---

## 4. Iyed : API, page de démo, Docker, Blue/Green, monitoring, CI/CD

> Ces modules ont été écrits pendant la reprise des lots S5 à S8 (29/12). Iyed
> doit les avoir lus avant l'oral : chaque fichier est cité ci-dessous.

### Page de démo et API (2 min 30, à 6:00)
- **À l'écran :** http://localhost:8000/ui/ (ou :8080 derrière nginx).
- Cliquer **Dossier solide** : « Accepté, 1,7 % de probabilité de défaut. Les
  trois facteurs, ce sont les trois scores externes : ils tirent le risque
  vers le bas (en vert). »
- **Jeune sans historique** : « 9,8 %, à étudier, et la page le signale comme
  dossier sans historique. Avant, ce client était refusé d'office ; ici, un
  conseiller l'étudie. C'est le cœur du projet. »
- **Profil risqué** : « Refusé, 28 %. Scores externes faibles, entourage en
  défaut : la décision est justifiée. »
- « La page appelle `POST /predict`, qui suit exactement le chemin de
  l'entraînement : mêmes fonctions de features, modèle calibré, seuils de la
  version, puis les 3 facteurs SHAP. » (`src/crediscore/api/service.py`)
- **Swagger** (http://localhost:8000/docs) : « Le schéma est strict : envoyer
  `CODE_GENDER` ou un champ inconnu donne une erreur 422. Les variables
  sensibles ne peuvent même pas entrer. » Montrer aussi `/predict/batch`
  (jusqu'à 1 000 dossiers) et `/model-info` (version, seuils).
- « Mesuré sur le champion : p95 de `/predict` à 144 ms (cible 150), SHAP à
  45 ms par ligne (cible 50), lot de 200 dossiers en 2 ms par dossier. »

### Blue/Green, Prometheus, Grafana, CI/CD (1 min 30, à 12:30)
- **À l'écran :** Grafana (http://localhost:3000) si la pile tourne, sinon
  `docker-compose.yml` et le README.
- « Deux copies de l'API, bleue et verte, derrière nginx. Après une promotion,
  le flow d'Areej lance `scripts/deploy_blue_green.py --version <n>` : la
  couleur inactive démarre avec la nouvelle version, on attend que `/health`
  rapporte ce numéro, puis nginx bascule et recharge sa configuration. Si une
  étape échoue, on revient à l'ancienne couleur. » (`src/crediscore/deploy/blue_green.py`)
- « `/metrics` expose les requêtes, la latence, les décisions, et les jauges
  de dérive lues dans le dernier rapport. Grafana affiche la p95 avec la ligne
  des 150 ms, et le PSI par variable avec le seuil de 0,20. »
- « La CI tourne sur chaque push : `black`, `flake8`, `mypy --strict`, plus de
  800 tests avec 75 % de couverture minimum (on est à 96 %), et la
  construction de l'image Docker. Sur chaque PR, CML poste un commentaire avec
  les KPI du modèle. »

### Questions probables (Iyed)
1. **Comment l'API charge-t-elle le modèle ?** Au démarrage, depuis MLflow
   (`models:/crediscore@champion`, résolu en numéro de version) ou un dossier
   local. Si les seuils ou l'unité SHAP ne correspondent pas aux tags de la
   version, l'API refuse de servir (503) plutôt que de décider faux.
2. **Que se passe-t-il si MLflow est en panne au démarrage ?** `/health`
   répond 503 et `/predict` aussi, avec la raison. Le Blue/Green ne bascule
   pas vers une copie qui n'est pas saine.
3. **Pourquoi Blue/Green ?** Zéro interruption : l'ancienne version sert
   jusqu'à ce que la nouvelle réponde avec le bon numéro. Le retour arrière
   consiste à remettre nginx sur l'ancienne couleur.
4. **Pourquoi une image multi-stage ?** L'étape de build a Poetry et les
   outils de construction ; l'image finale n'a que les dépendances
   verrouillées (vérifiées par hash), le paquet, un utilisateur non root et un
   `HEALTHCHECK`. scikit-learn est à la version exacte du lock, sinon le
   modèle sérialisé n'est pas fiable.
5. **Comment la décision est-elle protégée des arrondis ?** Elle est prise sur
   la probabilité en float64 ; l'arrondi à 4 décimales vient après.
6. **Comment testez-vous l'API sans MLflow en CI ?** Un petit modèle est
   entraîné sur la fixture de 5 000 lignes et chargé depuis un dossier ; le
   chargement MLflow est testé sur un registre sqlite temporaire.
7. **Comment les jauges de dérive arrivent-elles dans Prometheus ?** À chaque
   scrape, `/metrics` relit le dernier rapport (contrat 4) : alerte, part de
   dérive, PSI par variable, baisse d'AUC.
8. **Pourquoi la CI a-t-elle été rouge du 25/11 au 29/12 ?** Le cache Poetry
   de `setup-python` était demandé avant d'installer Poetry. Corrigé, et la
   CI se déclenche maintenant aussi sur les branches `feature/**`.

---

## 5. Questions transverses (n'importe lequel d'entre nous)

1. **Quelle est la différence entre data drift et concept drift ?** P(X)
   change (les entrées) contre P(y|X) change (la relation). La crise est une
   dérive des données ; le scénario C est une dérive de concept, que seule
   l'AUC voit. Il faut les deux familles d'indicateurs, et en crédit les
   étiquettes arrivent des mois après l'octroi.
2. **Comment travaillez-vous en équipe ?** Une branche par sujet, des PR
   relues, des contrats écrits entre nous (paramètres, artefact modèle,
   réponse de `/predict`, rapport de dérive). Un plan écrit et relu avant
   chaque lot ; les tests sont écrits avant le code.
3. **Qu'est-ce qui n'est pas fini ?** Les trois KPI manqués (AUC, PR-AUC,
   −15 % de coût). Et, si la pile Blue/Green n'a pas été répétée en direct
   avant l'oral, le dire : elle est vérifiée par les tests et par la CI
   (construction de l'image), pas encore par une bascule réelle.
4. **Et si c'était en production pour de vrai ?** Labels réels en retard
   (suivi des prédictions en attendant), tables `bureau` pour l'AUC, registre
   d'images et secrets gérés, alertes Prometheus vers une astreinte.
