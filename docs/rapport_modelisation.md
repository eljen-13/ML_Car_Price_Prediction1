# Rapport de modélisation, évaluation et déploiement

## Objectif

Estimer le prix demandé, en dinars tunisiens (DT), d'une voiture d'occasion à partir de ses caractéristiques. La prédiction est indicative : le prix d'annonce n'est pas nécessairement le prix final de vente.

## Données utilisées

Le jeu préparé `data/dataset_prepare.csv` compte 36 annonces et neuf colonnes : huit variables explicatives (`brand`, `model`, `year`, `mileage_km`, `fuel`, `transmission`, `fiscal_power_cv`, `drivetrain`) et la cible `price_dt`. Les vérifications A0 n'ont trouvé ni valeurs manquantes ni doublons, et les contraintes de validité vérifiées sont respectées. `model` a 28 modalités, ce qui est élevé au regard des 36 lignes.

La médiane des prix est 58 500 DT et leur étendue est de 23 000 à 175 000 DT. L'IQR signale trois prix hauts, deux kilométrages élevés et une année basse (2001); ces observations n'ont pas été retirées automatiquement. Les données proviennent d'un seul site et les champs n'ont pas été confirmés indépendamment auprès des vendeurs.

## Validation et pipeline

La séparation fixe (`test_size=0.25`, `random_state=42`) donne 27 lignes d'entraînement et 9 lignes réservées au test final. Comparaison et réglage utilisent un KFold à cinq plis (`shuffle=True`, graine 42) sur l'entraînement; les plis de validation ont 6, 6, 5, 5 et 5 annonces. Une LOO secondaire est également limitée aux 27 lignes d'entraînement afin de ne pas réutiliser le test.

Schéma du traitement :

```text
Variables numériques ──┬── StandardScaler (régression linéaire)
                       ├── MinMaxScaler (KNN)
                       ├── PolynomialFeatures degré 2 + StandardScaler
                       └── passthrough (arbre, Random Forest, Dummy)
Variables catégorielles ── OneHotEncoder(handle_unknown="ignore")
                                      │
                         ColumnTransformer + modèle
                                      │
                       Pipeline ajusté dans chaque pli
```

Les transformations sont dans le pipeline; elles sont donc ajustées uniquement sur les données d'entraînement de chaque pli. Aucun résultat du jeu de test n'a servi au choix du modèle ou des hyperparamètres.

## Modèles comparés

Les résultats sont la moyenne ± l'écart-type des cinq plis. MAE et RMSE sont en DT.

| Modèle | MAE CV (DT) | RMSE CV (DT) | R² CV |
|---|---:|---:|---:|
| Dummy moyenne | 26 475,13 ± 4 905,05 | 32 196,31 ± 10 095,02 | -0,62 ± 0,75 |
| Régression linéaire | 20 929,27 ± 6 267,69 | 25 519,09 ± 6 418,80 | -0,30 ± 0,99 |
| Polynôme degré 2 | 21 059,81 ± 7 246,14 | 25 464,95 ± 7 400,92 | -0,24 ± 0,91 |
| KNN (`k=2`) | **12 598,33 ± 5 505,31** | **17 180,26 ± 7 934,59** | **0,25 ± 0,87** |
| Arbre de décision | 19 174,00 ± 4 369,81 | 26 481,48 ± 5 324,86 | -0,22 ± 0,75 |
| Random Forest | 17 485,17 ± 3 582,03 | 24 077,18 ± 8 769,05 | -0,05 ± 0,75 |

La sélection applique une règle de simplicité : retenir la famille la plus simple dont la MAE CV est à un écart-type du meilleur score. Le seuil obtenu est 18 103,64 DT; KNN est retenu avec `n_neighbors=2`, Min-Max, `weights="uniform"` et distance Minkowski (`p=2`). Il bat le Dummy en CV. La forêt aléatoire n'est pas la meilleure et n'a pas été choisie par préférence a priori.

## Réglage du Random Forest

`data/grille_random_forest.csv` contient les 144 configurations essayées. La grille couvre `n_estimators` = 100, 300, 500; `max_depth` = 3, 5, 8, None; `min_samples_leaf` = 1, 2, 3, 5; `max_features` = `"sqrt"`, 0,33, None. Meilleure configuration CV : 300 arbres, profondeur sans limite, `min_samples_leaf=1`, `max_features="sqrt"`.

En régression, chaque arbre est entraîné sur un échantillon bootstrap; chaque séparation examine un sous-ensemble aléatoire de variables; la forêt moyenne les prédictions. Son R² OOB est 0,3772. Sa MAE CV est 17 485,17 ± 3 582,03 DT, contre une MAE d'entraînement moyenne de 6 778,99 DT : l'écart d'environ 10 706 DT suggère une forte variance. Le R² OOB positif diffère du R² CV moyen négatif (-0,0527), ce qui souligne l'instabilité du résultat sur ce petit échantillon.

## Résultats finaux

Le pipeline KNN a été choisi uniquement à partir des données d'entraînement, puis évalué une fois sur les neuf lignes réservées :

| Protocole | MAE (DT) | RMSE (DT) | MSE (DT²) | R² |
|---|---:|---:|---:|---:|
| KFold CV, moyenne ± écart-type | 12 598,33 ± 5 505,31 | 17 180,26 ± 7 934,59 | — | 0,2506 ± 0,8683 |
| LOO sur entraînement | 14 100,00 | 19 514,39 | — | 0,6322 |
| Test final (9 annonces) | 25 316,67 | 35 317,78 | 1 247 345 833,33 | 0,4056 |

La MAE du test représente 31,4 % du prix moyen de ces neuf annonces. La MAE CV dépasse le repère proposé A1 de 8 775 DT (15 % de la médiane observée); ce repère doit encore être validé par l'équipe. Le test et la CV/LOO divergent fortement. Le test de neuf lignes est très variable, mais ses erreurs ne permettent pas de conclure à une généralisation suffisamment robuste.

### Figures

- `figures/prix_reel_vs_estime.png` — prix estimés contre prix observés sur le test; la diagonale représente une prédiction parfaite.
- `figures/erreur_absolue_test.png` — erreur absolue en DT en fonction du prix réel.
- `figures/importance_random_forest.png` — importances RF agrégées par variable d'origine, après regroupement des modalités one-hot.
- `figures/mae_validation_croisee.png` — MAE moyenne CV par modèle avec écart-type entre plis.

Les importances RF les plus élevées sont `model` (0,2054), `fuel` (0,1726) et `brand` (0,1702). Elles mesurent la réduction d'impureté de cette forêt; elles ne démontrent ni causalité ni importance universelle.

### Analyse des erreurs et biais-variance

Les cinq plus grandes erreurs absolues du test sont enregistrées dans `data/erreurs_test.csv`. La plus élevée concerne une BMW Serie 3 de 2024 : prix réel 139 500 DT, prédiction 53 500 DT, erreur 86 000 DT. Viennent ensuite une Mercedes Benz Classe C (43 500 DT d'erreur), une Peugeot 3008 (24 500 DT), une Volkswagen Golf 8 (23 950 DT) et une Ssangyong Tivoli (23 000 DT). Ces écarts sont compatibles avec une représentation insuffisante de voitures chères et de certaines combinaisons marque/modèle/année, mais neuf erreurs ne permettent pas d'en identifier la cause avec certitude.

Pour KNN, la MAE d'entraînement moyenne (9 098,59 DT) est inférieure à la MAE CV (12 598,33 DT) d'environ 3 499,74 DT. L'écart n'est pas nul, mais le test beaucoup plus mauvais et la dispersion élevée des plis signalent une généralisation incertaine. Pour le RF, l'écart train-CV est plus grand et constitue un indice de surapprentissage. La petite taille des plis empêche un diagnostic ferme de biais-variance.

## Verdict

**Améliorer d'abord.** KNN est meilleur que la baseline Dummy en CV, mais il ne respecte pas le repère A1 proposé et sa MAE sur le test est élevée. Le Random Forest ne gagne pas selon la MAE CV et montre un important écart train-CV. Le verdict n'est pas une affirmation de qualité prédictive : la cible, la tolérance métier et le repère doivent être validés avec l'équipe.

## Guide de déploiement local

Après avoir entraîné et évalué le modèle, exécuter :

```bash
python -m unittest test_deploiement.py
python deploiement.py
```

Ou utiliser la fonction Python :

```python
from deploiement import predict_price

voiture = {
    "brand": "Volkswagen",
    "model": "Passat",
    "year": 2017,
    "mileage_km": 400000,
    "fuel": "Essence",
    "transmission": "Manuelle",
    "fiscal_power_cv": 7,
    "drivetrain": "Traction",
}
resultat = predict_price(voiture)
```

La fonction renvoie `prix_estime_dt` (arrondi à 100 DT), `erreur_typique_dt` (MAE CV) et `avertissements` pour les catégories jamais vues à l'entraînement. Les tests vérifient les champs manquants, une catégorie inconnue, la fourchette de prix pour un exemple d'entraînement et le rechargement du pipeline dans un processus neuf.

## Limites et suites

Le jeu n'a que 36 annonces (27 pour l'entraînement), provient d'un seul site et contient de nombreuses modalités rares; il s'agit de prix demandés et non de prix de transaction. Le marché peut dériver. Les prédictions sont des estimations ponctuelles et ne remplacent pas une expertise. L'amélioration prioritaire est d'élargir la collecte, notamment en augmentant `MAX_PAGES` dans `main.py`, puis de refaire la validation et l'évaluation sur le jeu enrichi.
