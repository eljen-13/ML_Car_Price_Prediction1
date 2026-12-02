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
python deploiement.py
```

`main.py` est une étape facultative si une nouvelle collecte est voulue. Il nécessite Internet et réécrit `data/dataset_voitures_tunisie.csv`; l'ignorer pour conserver la collecte existante.

`modelisation.py` contrôle les données, réalise le split déterministe 75/25, compare les modèles par CV à cinq plis sur l'entraînement, règle KNN/arbre/forêt et sauvegarde le pipeline sélectionné. Le jeu test n'est pas utilisé pour ce choix. `evaluation.py` charge le pipeline et effectue l'évaluation finale du test réservé. Lancer ensuite les tests de déploiement, puis la démonstration de prédiction.

## Sorties principales

- `data/comparaison_cv.csv` : MAE, RMSE, R², écarts-types et écarts entraînement/validation de chaque candidat.
- `data/grille_random_forest.csv` : toutes les configurations RF testées et leurs scores CV.
- `data/importance_random_forest.csv` : importances agrégées par variable d'origine.
- `data/resultats_modeles.csv` : CV, LOO, OOB RF et métriques du test final du modèle sélectionné, avec le protocole.
- `data/erreurs_test.csv` : cinq plus grandes erreurs du test.
- `models/selected_price_pipeline.joblib` : pipeline complet pour l'inférence.
- `models/model_card.json` : caractéristiques, versions, catégories d'entraînement, métriques et limites.
- `figures/` : graphiques CV, prédictions/test, erreurs et importances.
- `docs/journal_modelisation.md` : décisions et résultats des étapes A0–C.

Le résultat actuel est consigné dans le journal; le verdict est **Améliorer d'abord**. Le modèle est utilisable pour la démonstration technique, pas comme estimation commerciale fiable. La priorité est d'augmenter le nombre d'annonces, puis de reprendre la validation.
