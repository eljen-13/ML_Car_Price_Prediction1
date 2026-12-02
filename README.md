# Prédiction du prix des voitures d’occasion en Tunisie

Projet de prédiction supervisée du prix demandé pour une voiture d’occasion sur le marché tunisien. Il s’appuie sur des annonces du site automobile.tn et suit le cycle **CRISP-DM**. Le modèle produit une estimation indicative en dinars tunisiens (DT); il ne remplace ni une expertise automobile ni une estimation du prix réel de vente.

## Objectif et données

La cible à prédire est `price_dt`. Les variables explicatives sont :

| Variable | Type | Description |
|---|---|---|
| `brand` | Catégorielle | Marque |
| `model` | Catégorielle | Modèle |
| `year` | Numérique | Année de mise en circulation |
| `mileage_km` | Numérique | Kilométrage en kilomètres |
| `fuel` | Catégorielle | Type de carburant |
| `transmission` | Catégorielle | Type de boîte de vitesses |
| `fiscal_power_cv` | Numérique | Puissance fiscale en chevaux fiscaux |
| `drivetrain` | Catégorielle | Type de transmission aux roues |
| `price_dt` | Cible numérique | Prix demandé, en DT |

Le périmètre actuel est un petit jeu d’annonces collectées sur une seule source. Le nombre d’observations et leur composition peuvent changer lors d’une nouvelle collecte. Les valeurs extrêmes et les modèles rares sont donc à interpréter avec prudence.

## Parcours CRISP-DM

CRISP-DM organise le projet en six phases itératives. Les phases peuvent conduire à revoir les précédentes lorsqu’une nouvelle vérification ou évaluation révèle un problème.

### 1. Compréhension du métier (*Business Understanding*)

Définir le besoin, l’utilisateur, l’usage de l’estimation et ce qui constitue une erreur acceptable. Dans ce projet, l’objectif est d’étudier si les caractéristiques disponibles dans les annonces permettent d’estimer leur prix demandé. Le prix demandé n’est pas nécessairement le prix final de transaction.

**À préciser avec l’équipe :** les utilisateurs visés et la tolérance métier à l’erreur de prédiction.

### 2. Compréhension des données (*Data Understanding*)

Collecter les données initiales, comprendre leurs colonnes et examiner leur qualité et leurs distributions.

- `main.py` récupère les annonces d’automobile.tn et écrit `data/dataset_voitures_tunisie.csv`.
- `analyse.py` affiche un aperçu, les dimensions, les types, les valeurs manquantes, les doublons, les statistiques numériques et certaines répartitions.
- `visualisation.py` produit des graphiques descriptifs dans `figures/`.

Ces scripts constituent une exploration initiale; la vérification d’exactitude doit idéalement être confirmée par comparaison avec les annonces sources.

### 3. Préparation des données (*Data Preparation*)

`preparation.py` transforme le jeu brut en jeu destiné à la modélisation, `data/dataset_prepare.csv`. Il retire les URL dupliquées et les lignes contenant des valeurs manquantes, applique des contrôles simples (`1950 ≤ year ≤ 2026`, `mileage_km ≥ 0`, `fiscal_power_cv > 0`, `price_dt > 0`), puis conserve les huit variables explicatives et la cible décrites plus haut.

Les contrôles du journal signalent des valeurs atypiques avec la règle IQR, mais une valeur extrême ne doit pas être supprimée automatiquement : elle doit d’abord être vérifiée et justifiée.

### 4. Modélisation (*Modeling*)

`modelisation.py` vérifie le jeu préparé puis sépare les données avec un jeu de test de 25 % (`random_state=42`). Les modèles sont comparés sur cinq plis K-fold dans le seul jeu d’entraînement. Les transformations sont intégrées aux pipelines et donc ajustées à l’intérieur des plis : standardisation pour les modèles linéaires, Min-Max pour KNN, aucune mise à l’échelle pour les arbres et la forêt. Les catégories sont encodées par one-hot avec prise en charge des catégories inconnues.

Les candidats comparés sont DummyRegressor, régression linéaire et polynomiale de degré 2, KNN, arbre de décision et Random Forest. KNN, arbre et forêt sont réglés par recherche en grille sur les plis d’entraînement. La grille complète de la forêt est enregistrée. Un Leave-One-Out secondaire est calculé uniquement sur l’entraînement pour garder le jeu de test indépendant. Le script choisit parmi les modèles dont la MAE CV est à un écart-type du meilleur, en privilégiant la famille la plus simple. La forêt utilise le bootstrap, un sous-ensemble aléatoire d’attributs par séparation, la moyenne des prédictions et le score OOB.

### 5. Évaluation (*Evaluation*)

`evaluation.py` charge le pipeline sélectionné et évalue ses prédictions sur le test réservé, une fois la modélisation terminée. Il rapporte CV, LOO, OOB pour la forêt et les métriques du test, puis enregistre les résultats dans `data/resultats_modeles.csv`. Le test ne sert pas au choix du modèle ou de ses hyperparamètres.

- **MAE (DT)** : moyenne des écarts absolus entre prédictions et prix observés.
- **RMSE (DT)** : erreur quadratique moyenne ramenée à la même unité; elle pénalise davantage les grandes erreurs.
- **R²** : part de la variation des prix expliquée par le modèle; ce n’est pas un taux de précision.

Une seule séparation avec peu d’observations de test donne une mesure très variable. Le protocole A2 réserve neuf observations au test final et utilise la validation croisée sur les 27 observations d’entraînement pour comparer les modèles. La section A1 propose un seuil de MAE relative de 15 % à valider avec l’équipe; ce n’est pas encore un objectif métier approuvé.

### 6. Déploiement (*Deployment*)

Le déploiement rendrait le modèle utilisable : sauvegarde du pipeline complet, fonction de prédiction, validation des entrées, documentation des limites et vérifications de reproductibilité.

`deploiement.py` charge le pipeline sauvegardé, valide les champs et valeurs d’entrée, prévient si une catégorie n’a pas été vue à l’entraînement et renvoie le prix arrondi au 100 DT le plus proche avec la MAE CV comme erreur typique. `test_deploiement.py` vérifie les cas d’entrée et le rechargement dans un nouveau processus. Cette estimation reste indicative, vu la taille et la couverture limitées des données.

## Structure du dépôt

```text
.
├── main.py                         # Collecte des annonces
├── analyse.py                      # Contrôles et statistiques descriptives
├── visualisation.py                # Graphiques exploratoires
├── preparation.py                  # Nettoyage et création du jeu préparé
├── modelisation.py                 # Comparaison CV, réglage et sauvegarde du pipeline
├── evaluation.py                   # Évaluation finale sur le test réservé et figures
├── deploiement.py                  # Validation des entrées et fonction de prédiction
├── test_deploiement.py             # Tests de déploiement
├── README_modelisation.md          # Guide d'exécution des phases Modeling–Deployment
├── data/
│   ├── dataset_voitures_tunisie.csv # Données brutes collectées
│   └── dataset_prepare.csv          # Données pour la modélisation
├── models/                          # Pipeline entraîné et fiche modèle
├── figures/                         # Graphiques générés
└── docs/
    ├── journal_modelisation.md      # Journal de modélisation, évaluation et déploiement
    └── decisions.md                 # Décisions principales du projet
```

Les fichiers `data/` et `figures/` contiennent les sorties de la collecte et des analyses; une nouvelle exécution peut les remplacer ou les mettre à jour.

## Installation et exécution

Utiliser Python 3 et installer les bibliothèques nécessaires aux scripts :

```bash
python -m pip install pandas numpy scikit-learn joblib requests beautifulsoup4 matplotlib seaborn
```

Depuis la racine du dépôt, l’ordre de traitement est :

```bash
python main.py
python analyse.py
python visualisation.py
python preparation.py
python modelisation.py
python evaluation.py
python -m unittest test_deploiement.py
python deploiement.py
```

`main.py` nécessite une connexion Internet et interroge automobile.tn. Il réécrit le fichier brut lorsqu’il collecte des annonces; ne le lancer que si une nouvelle collecte est voulue. Pour travailler sur les CSV déjà présents sans relancer la collecte, commencer par `python analyse.py`, puis exécuter les scripts suivants dans l’ordre.

Les étapes `evaluation.py`, les tests et `deploiement.py` nécessitent que `modelisation.py` ait créé le pipeline et la fiche modèle.

### Faire une prédiction

La fonction `predict_price` de `deploiement.py` accepte un dictionnaire avec `brand`, `model`, `year`, `mileage_km`, `fuel`, `transmission`, `fiscal_power_cv` et `drivetrain`. Exemple d’appel en Python :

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
print(predict_price(voiture))
```

Le résultat contient `prix_estime_dt`, `erreur_typique_dt` (MAE CV) et `avertissements`. Une catégorie absente de l’entraînement produit un avertissement. Ne pas se fier à l’estimation pour un modèle rare, une voiture hors des caractéristiques observées, ou une décision de vente sans vérification indépendante.

### Fichiers produits

- `main.py` : `data/dataset_voitures_tunisie.csv`
- `preparation.py` : `data/dataset_prepare.csv`
- `visualisation.py` : graphiques exploratoires `figures/01_distribution_prix.png`, `figures/02_annee_prix.png`, `figures/03_kilometrage_prix.png` et `figures/04_repartition_carburant.png`
- `modelisation.py` : `data/comparaison_cv.csv`, `data/grille_random_forest.csv`, `data/importance_random_forest.csv`, `models/selected_price_pipeline.joblib` et `models/model_card.json`
- `evaluation.py` : `data/resultats_modeles.csv`, `data/erreurs_test.csv`, `figures/prix_reel_vs_estime.png`, `figures/erreur_absolue_test.png`, `figures/mae_validation_croisee.png` et `figures/importance_random_forest.png`

## État d’avancement

- **A0 — contrôle préliminaire :** documenté dans `docs/journal_modelisation.md`; les constats sont attachés au fichier préparé examiné.
- **A1 — critères de succès :** proposition de MAE relative à valider avec l’équipe, consignée dans le journal.
- **A2 — stratégie de validation :** séparation et protocoles CV documentés dans le journal et vérifiés par `modelisation.py`.
- **A3 à C — modélisation, évaluation et déploiement :** implémentés, vérifiés et documentés. Le modèle retenu est KNN (`k=2`), avec MAE CV de **12 598 ± 5 505 DT** et MAE test de **25 317 DT** sur 9 annonces. Le verdict est **Améliorer d'abord** : le seuil A1 proposé de 8 775 DT n’est pas atteint, et l’échantillon est trop petit pour une mise en production fiable.
- **Amélioration prioritaire :** recueillir davantage d’annonces (augmenter `MAX_PAGES` dans `main.py`) puis refaire le protocole de validation.

## Limites à garder en tête

- Jeu de données de petite taille, issu d’un seul site; les résultats peuvent varier fortement selon les annonces présentes.
- Les prix observés sont des prix demandés et peuvent différer des prix de vente.
- Les marques et modèles rares sont peu représentés; leur prédiction n’est pas étayée par beaucoup d’exemples.
- Le marché évolue avec le temps, ce qui peut rendre les données historiques moins représentatives.
- Un modèle basé sur les exemples observés ne justifie pas une estimation fiable hors de leur domaine; toute utilisation doit afficher ces réserves.
