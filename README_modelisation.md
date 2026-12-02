# Guide d'exécution — modélisation

Ce guide complète le [README général](./README.md) et décrit l'ordre d'exécution des phases de modélisation, d'évaluation et de déploiement.

## Pré-requis

Python 3.12+; les versions testées dans cet environnement (Python 3.15.0) sont épinglées dans `requirements.txt` :

```bash
python -m pip install -r requirements.txt
```

## Ordre d'exécution

À partir des CSV présents dans `data/`, exécuter depuis la racine du dépôt :

```bash
python analyse.py
python visualisation.py
python preparation.py
python modelisation.py
python evaluation.py --classify-saved-baseline
python -m unittest discover -v
python deploiement.py
```

`main.py` est une étape facultative si une nouvelle collecte est voulue. Il nécessite Internet et réécrit `data/dataset_voitures_tunisie.csv`; l'ignorer pour conserver la collecte existante.

`modelisation.py` contrôle les données, réalise le split déterministe 75/25, compare les modèles par CV à cinq plis sur l'entraînement, règle KNN/arbre/forêt et sauvegarde le pipeline sélectionné. Pour le snapshot actuel (497 lignes), le split est de 372 lignes d'entraînement et 125 de test. Le jeu test n'est pas utilisé pour le choix du modèle. Le holdout de ce snapshot ayant déjà été évalué et enregistré, `evaluation.py --classify-saved-baseline` ne fait que classer ces métriques enregistrées selon le critère A1; il ne prédit pas à nouveau les 125 observations.

Pour une nouvelle séparation de test réellement indépendante, archivez les résultats précédents et définissez le nouveau protocole avant le test. Le mode normal de `evaluation.py` refuse de rescorrer lorsque `data/resultats_modeles.csv` existe. Ne retirez pas l'ancien résultat sans en conserver une copie.

## Résultats du snapshot actuel

Le Random Forest est sélectionné avec 200 arbres, `max_depth=None`, `min_samples_leaf=1` et `max_features=None` (`random_state=42`, bootstrap et OOB activés). La grille exportée contient 16 configurations.

| Protocole | MAE | RMSE | R² |
|---|---:|---:|---:|
| CV 5 plis, moyenne ± écart-type | 20 264,97 ± 2 767,60 DT | 34 893,89 ± 5 529,67 DT | 0,7617 ± 0,0682 |
| LOO sur l'entraînement | 19 737,45 DT | 34 545,57 DT | 0,7778 |
| OOB Random Forest | — | — | 0,7687 |
| Test réservé, 125 annonces | 21 209,13 DT | 41 788,75 DT | 0,7427 |

La MAE test représente 19,63 % du prix moyen du test. La MAE d'entraînement moyenne est 7 649,56 DT, soit un écart d'environ 12 615,40 DT avec la MAE CV : indice de variance/surapprentissage à interpréter avec prudence. La RMSE test élevée par rapport à la MAE signale quelques grandes erreurs; la plus élevée est celle d'une BMW XM 2026 à 615 000 DT (erreur absolue 352 036,50 DT).

Le critère A1 configurable est provisoirement fixé à 15 % de la médiane des prix de l'entraînement : 75 500 DT × 15 % = **11 325 DT**. La médiane globale de 78 000 DT inclut des prix des observations réservées au holdout; elle n'est donc pas utilisée pour définir ce critère. La MAE CV (20 264,97 DT) et la MAE du holdout historique (21 209,13 DT) dépassent le seuil : **critère d'acceptation non respecté**. Le pipeline reste **démontrable comme prototype avec avertissements**, sans être déclaré prêt pour un usage commercial. Le seuil est une règle de projet provisoire, pas une norme universelle; l'équipe doit l'approuver.

La grille KNN inclut désormais k=19 (heuristique √372 arrondie). Son score CV est 27 301,10 ± 5 046,00 DT; le meilleur candidat KNN reste k=5 à 26 227,69 ± 4 533,27 DT. Cette extension ne change pas la sélection du Random Forest.

## Vérification sur annonces récentes

Le script facultatif `scrape_and_test_mockups.py` scrape des annonces d'une plage de pages spécifiée et les compare aux prix demandés, sans modifier le modèle ni les données d'entraînement. Il vérifie les URLs contre `data/dataset_voitures_tunisie.csv` et échoue si cette vérification est impossible. Les entrées et sorties individuelles sont dans `mockups/`; les agrégats sont dans `reports/`.

Résultat enregistré le 2 décembre 2026 sur cinq annonces distinctes : MAE **10 460 DT**, RMSE **13 691,38 DT**, R² **0,5408**, MAPE **32,62 %**, sans annonce ignorée ou en échec. Deux prédictions signalent une catégorie `model` jamais vue. Cinq observations sur automobile.tn restent un échantillon de diagnostic, pas une validation indépendante suffisante. Le rapport JSON consigne l'empreinte SHA-256 du pipeline, la petite taille de l'échantillon et sa source unique.

Pour collecter et évaluer une nouvelle plage, après avoir entraîné et sauvegardé le modèle :

```bash
python scrape_and_test_mockups.py --start-page 110 --end-page 119
```

La commande nécessite Internet pour collecter de nouvelles annonces. Les mockups existants sont réutilisés pour reconstruire le rapport; si le SHA-256 du pipeline a changé, leurs prédictions sont recalculées localement à partir des annonces enregistrées. Le rapport refuse de combiner des résultats issus de plusieurs versions du pipeline.

## Sorties principales

- `data/comparaison_cv.csv` : MAE, RMSE, R², écarts-types et écarts entraînement/validation de chaque candidat.
- `data/grille_knn.csv` : scores CV de chaque valeur de k, dont k=19.
- `data/grille_random_forest.csv` : toutes les configurations RF testées et leurs scores CV.
- `data/importance_random_forest.csv` : importances agrégées par variable d'origine.
- `data/resultats_modeles.csv` : CV, LOO, OOB RF et métriques du test final du modèle sélectionné, avec le protocole.
- `data/erreurs_test.csv` : cinq plus grandes erreurs du test.
- `reports/real_listing_predictions.csv` et `reports/real_listing_evaluation.json` : prédictions et métriques des annonces récentes; empreinte SHA-256 du pipeline et limites de l'échantillon.
- `mockups/*.json` : données sources et résultats par annonce.
- `models/selected_price_pipeline.joblib` : pipeline complet pour l'inférence.
- `models/model_card.json` : caractéristiques, versions, catégories, plages numériques d'entraînement, métriques et limites; inclut l'empreinte SHA-256 du pipeline et sépare le holdout historique du nouvel entraînement.
- `figures/` : graphiques CV, prédictions/test, erreurs et importances.
- `docs/journal_modelisation.md` : décisions et résultats des étapes A0–C.

Le résultat est consigné dans le journal. Le modèle ne satisfait pas le critère A1, mais peut être présenté comme prototype avec avertissements. La priorité est d'obtenir l'approbation métier du seuil A1 et d'augmenter les annonces avant d'ouvrir un nouveau cycle d'évaluation avec un holdout neuf.
