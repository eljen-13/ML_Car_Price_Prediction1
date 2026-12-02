# Guide d'exécution — modélisation

Ce guide complète le [README général](./README.md) et décrit l'ordre d'exécution des phases de modélisation, d'évaluation et de déploiement.

## Pré-requis

Python 3.10+ et les bibliothèques nécessaires :

```bash
python -m pip install pandas numpy scikit-learn joblib requests beautifulsoup4 matplotlib seaborn
```

## Ordre d'exécution

À partir des CSV présents dans `data/`, exécuter depuis la racine du dépôt :

```bash
python analyse.py
python visualisation.py
python preparation.py
python modelisation.py
python evaluation.py
python -m unittest -v test_deploiement
python -m unittest -v test_real_listing_report
python deploiement.py
```

`main.py` est une étape facultative si une nouvelle collecte est voulue. Il nécessite Internet et réécrit `data/dataset_voitures_tunisie.csv`; l'ignorer pour conserver la collecte existante.

`modelisation.py` contrôle les données, réalise le split déterministe 75/25, compare les modèles par CV à cinq plis sur l'entraînement, règle KNN/arbre/forêt et sauvegarde le pipeline sélectionné. Pour le snapshot actuel (497 lignes), le split est de 372 lignes d'entraînement et 125 de test. Le jeu test n'est pas utilisé pour le choix du modèle. `evaluation.py` charge le pipeline et effectue l'évaluation finale du test réservé. Lancer ensuite les tests de déploiement, puis la démonstration de prédiction.

Exécuter `evaluation.py` une seule fois par modèle/split réservé : le script n'empêche pas de rescorrer le même holdout.

## Résultats du snapshot actuel

Le Random Forest est sélectionné avec 200 arbres, `max_depth=None`, `min_samples_leaf=1` et `max_features=None` (`random_state=42`, bootstrap et OOB activés). La grille exportée contient 16 configurations.

| Protocole | MAE | RMSE | R² |
|---|---:|---:|---:|
| CV 5 plis, moyenne ± écart-type | 20 264,97 ± 2 767,60 DT | 34 893,89 ± 5 529,67 DT | 0,7617 ± 0,0682 |
| LOO sur l'entraînement | 19 737,45 DT | 34 545,57 DT | 0,7778 |
| OOB Random Forest | — | — | 0,7687 |
| Test réservé, 125 annonces | 21 209,13 DT | 41 788,75 DT | 0,7427 |

La MAE test représente 19,63 % du prix moyen du test. La MAE d'entraînement moyenne est 7 649,56 DT, soit un écart d'environ 12 615,40 DT avec la MAE CV : indice de variance/surapprentissage à interpréter avec prudence. La RMSE test élevée par rapport à la MAE signale quelques grandes erreurs; la plus élevée est celle d'une BMW XM 2026 à 615 000 DT (erreur absolue 352 036,50 DT).

Le verdict actuel reste **Améliorer d'abord**. Le seuil 8 775 DT enregistré dans le code d'évaluation correspond à l'ancien snapshot (médiane 58 500 DT). 15 % de la médiane actuelle (78 000 DT) donne 11 700 DT; ce repère n'a pas été appliqué rétroactivement et doit être validé avant une prochaine évaluation.

## Vérification sur annonces récentes

Le script facultatif `scrape_and_test_mockups.py` scrape des annonces d'une plage de pages spécifiée et les compare aux prix demandés, sans modifier le modèle ni les données d'entraînement. Il vérifie les URLs contre `data/dataset_voitures_tunisie.csv` et échoue si cette vérification est impossible. Les entrées et sorties individuelles sont dans `mockups/`; les agrégats sont dans `reports/`.

Résultat enregistré le 2 décembre 2026 sur cinq annonces distinctes : MAE **10 460 DT**, RMSE **13 691,38 DT**, R² **0,5408**, MAPE **32,62 %**, sans annonce ignorée ou en échec. Deux prédictions signalent une catégorie `model` jamais vue. Cinq observations sur automobile.tn restent un échantillon de diagnostic, pas une validation indépendante suffisante.

Pour collecter et évaluer une nouvelle plage, après avoir entraîné et sauvegardé le modèle :

```bash
python scrape_and_test_mockups.py --start-page 110 --end-page 119
```

La commande nécessite Internet. Les mockups existants sont réutilisés pour reconstruire le rapport lors d'une répétition; ils ne sont pas recalculés automatiquement si le modèle change. Pour évaluer un nouveau modèle, archivez ou retirez les anciens mockups avant de collecter un nouvel échantillon.

## Sorties principales

- `data/comparaison_cv.csv` : MAE, RMSE, R², écarts-types et écarts entraînement/validation de chaque candidat.
- `data/grille_random_forest.csv` : toutes les configurations RF testées et leurs scores CV.
- `data/importance_random_forest.csv` : importances agrégées par variable d'origine.
- `data/resultats_modeles.csv` : CV, LOO, OOB RF et métriques du test final du modèle sélectionné, avec le protocole.
- `data/erreurs_test.csv` : cinq plus grandes erreurs du test.
- `reports/real_listing_predictions.csv` et `reports/real_listing_evaluation.json` : prédictions et métriques des annonces récentes.
- `mockups/*.json` : données sources et résultats par annonce.
- `models/selected_price_pipeline.joblib` : pipeline complet pour l'inférence.
- `models/model_card.json` : caractéristiques, versions, catégories d'entraînement, métriques et limites.
- `figures/` : graphiques CV, prédictions/test, erreurs et importances.
- `docs/journal_modelisation.md` : décisions et résultats des étapes A0–C.

Le résultat actuel est consigné dans le journal; le verdict est **Améliorer d'abord**. Le modèle est utilisable pour la démonstration technique, pas comme estimation commerciale fiable. La priorité est de faire valider A1, compléter les choix de validation (dont `sqrt(N)` pour KNN) et augmenter les annonces avant un nouveau cycle.
