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

Le snapshot actuellement préparé contient 497 annonces, issues d’un seul site; le fichier brut en contient 500. Le nombre d’observations et leur composition peuvent changer lors d’une nouvelle collecte. La médiane du prix demandé est de 78 000 DT (étendue : 17 900 à 615 000 DT). Malgré cet enrichissement, les modèles rares et les valeurs extrêmes restent à interpréter avec prudence.

## Parcours CRISP-DM

CRISP-DM organise le projet en six phases itératives. Les phases peuvent conduire à revoir les précédentes lorsqu’une nouvelle vérification ou évaluation révèle un problème.

### 1. Compréhension du métier (*Business Understanding*)

Définir le besoin, l’utilisateur, l’usage de l’estimation et ce qui constitue une erreur acceptable. Dans ce projet, l’objectif est d’étudier si les caractéristiques disponibles dans les annonces permettent d’estimer leur prix demandé. Le prix demandé n’est pas nécessairement le prix final de transaction.

**À préciser avec l’équipe :** les utilisateurs visés et la tolérance métier à l’erreur de prédiction. Le critère A1 actuel est provisoire et attend une validation métier.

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

`modelisation.py` vérifie le jeu préparé puis sépare les données avec un jeu de test de 25 % (`random_state=42`), soit 372 lignes d’entraînement et 125 de test pour le snapshot actuel. Les modèles sont comparés sur cinq plis K-fold dans le seul jeu d’entraînement. Les transformations sont intégrées aux pipelines et donc ajustées à l’intérieur des plis : standardisation pour les modèles linéaires, Min-Max pour KNN, aucune mise à l’échelle pour les arbres et la forêt. Les catégories sont encodées par one-hot avec prise en charge des catégories inconnues.

Les candidats comparés sont DummyRegressor, régression linéaire et polynomiale de degré 2, KNN, arbre de décision et Random Forest. KNN, arbre et forêt sont réglés par recherche en grille sur les plis d’entraînement. Un Leave-One-Out secondaire est calculé uniquement sur l’entraînement pour garder le jeu de test indépendant. Le choix du modèle suit la règle à un écart-type implémentée dans le script; le résultat actuel retient le Random Forest. Sa recherche exportée contient 16 configurations. La forêt utilise le bootstrap, un sous-ensemble d’attributs par séparation, la moyenne des prédictions et le score OOB.

### 5. Évaluation (*Evaluation*)

`evaluation.py` charge le pipeline sélectionné et évalue ses prédictions sur le test réservé, une fois la modélisation terminée. Il rapporte CV, LOO, OOB pour la forêt et les métriques du test, puis enregistre les résultats dans `data/resultats_modeles.csv`. Le test ne sert pas au choix du modèle ou de ses hyperparamètres.

- **MAE (DT)** : moyenne des écarts absolus entre prédictions et prix observés.
- **RMSE (DT)** : erreur quadratique moyenne ramenée à la même unité; elle pénalise davantage les grandes erreurs.
- **R²** : part de la variation des prix expliquée par le modèle; ce n’est pas un taux de précision.

Le holdout enregistré contient 125 annonces. Il n'est pas réévalué lors de la mise à jour actuelle. Le critère A1 configurable est provisoirement **15 % de la médiane des prix d'entraînement** : 75 500 DT × 15 % = **11 325 DT**. La médiane globale de 78 000 DT inclut des observations réservées au holdout; elle n'est donc pas utilisée pour fixer ce critère. Ce seuil est une règle de projet, pas une norme universelle, et doit être approuvé par l'équipe. La MAE CV (20 264,97 DT) et la MAE du holdout historique (21 209,13 DT) le dépassent : le critère d'acceptation n'est pas respecté.

L'acceptation du modèle est séparée de son statut de démonstration : le modèle ne passe pas A1, mais peut être présenté comme **prototype avec avertissements**. Cela ne signifie pas qu'il est prêt pour un usage commercial.

### 6. Déploiement (*Deployment*)

Le déploiement rend le modèle appelable localement : pipeline complet sauvegardé, fonction de prédiction, validation des entrées, avertissements sur les modalités inconnues et vérifications de reproductibilité.

`deploiement.py` charge le pipeline sauvegardé, valide les champs et valeurs d’entrée, avertit pour les catégories inconnues ou les caractéristiques numériques hors des plages vues à l'entraînement, et renvoie le prix arrondi au 100 DT le plus proche avec la MAE CV comme erreur moyenne historique (pas un intervalle garanti). La fiche modèle est vérifiée contre l'empreinte SHA-256 du pipeline et ses hyperparamètres. Cette estimation reste indicative, vu la taille et la couverture limitées des données.

## Structure du dépôt

```text
.
├── main.py                         # Collecte des annonces
├── analyse.py                      # Contrôles et statistiques descriptives
├── visualisation.py                # Graphiques exploratoires
├── preparation.py                  # Nettoyage et création du jeu préparé
├── modelisation.py                 # Comparaison CV, réglage et sauvegarde du pipeline
├── evaluation.py                   # Évaluation finale sur le test réservé et figures
├── evaluation_criteria.json        # Critère A1 configurable, provisoire
├── evaluation_criteria.py          # Validation et calcul du seuil A1
├── requirements.txt                # Dépendances directes épinglées
├── deploiement.py                  # Validation des entrées et fonction de prédiction
├── test_deploiement.py             # Tests de déploiement
├── scrape_and_test_mockups.py      # Évaluation complémentaire sur des annonces récentes
├── README_modelisation.md          # Guide d'exécution des phases Modeling–Deployment
├── test_real_listing_report.py     # Tests hors ligne du rapport d'annonces
├── data/
│   ├── dataset_voitures_tunisie.csv # Données brutes collectées
│   └── dataset_prepare.csv          # Données pour la modélisation
│   └── grille_knn.csv               # Résultats CV des valeurs k testées
├── mockups/                         # Annonces récentes et résultats individuels
├── reports/                         # Résultats agrégés sur ces annonces
├── models/                          # Pipeline entraîné et fiche modèle
├── figures/                         # Graphiques générés
└── docs/
    ├── journal_modelisation.md      # Journal de modélisation, évaluation et déploiement
    ├── decisions.md                 # Décisions principales du projet
    └── rapport_modelisation.md      # Rapport des résultats actuels
```

Les fichiers `data/` et `figures/` contiennent les sorties de la collecte et des analyses; une nouvelle exécution peut les remplacer ou les mettre à jour.

## Installation et exécution

Utiliser Python 3.12 ou supérieur. Les versions exactes testées dans cet environnement (Python 3.15.0) sont listées dans `requirements.txt` :

```bash
python -m pip install -r requirements.txt
```

Depuis la racine du dépôt, l’ordre de traitement est :

```bash
python main.py
python analyse.py
python visualisation.py
python preparation.py
python modelisation.py
python evaluation.py --classify-saved-baseline
python -m unittest discover -v
python deploiement.py
```

`main.py` nécessite une connexion Internet et interroge automobile.tn. Il réécrit le fichier brut lorsqu’il collecte des annonces; ne le lancer que si une nouvelle collecte est voulue. Pour travailler sur les CSV déjà présents sans relancer la collecte, commencer par `python analyse.py`, puis exécuter les scripts suivants dans l’ordre.

Le holdout actuel a déjà été évalué et son résultat est conservé dans `data/resultats_modeles.csv`. `python evaluation.py --classify-saved-baseline` applique uniquement le critère A1 aux métriques enregistrées, sans recalculer les prédictions. Le mode normal de `evaluation.py` refuse de rescorrer si ce CSV existe. Pour un prochain cycle, définir A1 avant l'évaluation et utiliser un holdout neuf; conserver une copie des résultats historiques. Les tests et `deploiement.py` nécessitent que `modelisation.py` ait créé le pipeline et la fiche modèle.

### Évaluation complémentaire sur annonces récentes

`scrape_and_test_mockups.py` collecte des annonces de pages choisies (par défaut 110–119), évite les URLs présentes dans le jeu d'entraînement, puis teste le modèle sauvegardé sans le réentraîner. Cette commande nécessite Internet et écrit dans `mockups/` et `reports/`; elle ne modifie pas les CSV d'entraînement :

```bash
python scrape_and_test_mockups.py --start-page 110 --end-page 119
```

Le relevé courant porte sur cinq annonces distinctes du jeu d'entraînement : MAE **10 460 DT**, RMSE **13 691,38 DT**, R² **0,5408** et erreur absolue en pourcentage moyenne (MAPE) **32,62 %**. Cet échantillon de cinq annonces, issu de la même source web, est uniquement un contrôle complémentaire et ne remplace ni la CV ni le holdout. Les rapports enregistrent l'empreinte SHA-256 du pipeline; une prédiction mise en cache est recalculée localement si cette empreinte change, et un rapport refuse de mélanger plusieurs versions du modèle.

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

Le résultat contient `prix_estime_dt` (arrondi au 100 DT), `erreur_typique_dt` (MAE CV), `avertissements` et `modele`. Une catégorie absente de l’entraînement produit un avertissement. Ne pas se fier à l’estimation pour un modèle rare, une voiture hors des caractéristiques observées, ou une décision de vente sans vérification indépendante.

### Fichiers produits

- `main.py` : `data/dataset_voitures_tunisie.csv`
- `preparation.py` : `data/dataset_prepare.csv`
- `visualisation.py` : graphiques exploratoires `figures/01_distribution_prix.png`, `figures/02_annee_prix.png`, `figures/03_kilometrage_prix.png` et `figures/04_repartition_carburant.png`
- `modelisation.py` : `data/comparaison_cv.csv`, `data/grille_knn.csv`, `data/grille_random_forest.csv`, `data/importance_random_forest.csv`, `models/selected_price_pipeline.joblib` et `models/model_card.json`
- `evaluation.py` : pour un holdout neuf autorisé, métriques dont médiane des erreurs absolues, résumé des résidus et performance par tranches définies depuis l'entraînement; le mode de classement du holdout existant ne modifie que les colonnes de verdict

## État d’avancement

- **A0 — contrôle préliminaire :** le snapshot préparé compte 497 lignes; aucun manque, doublon exact ou violation des contrôles de validité ne subsiste. Les constats IQR sont dans le journal.
- **A1 — critères de succès :** `evaluation_criteria.json` définit provisoirement 15 % × 75 500 DT (médiane de l'entraînement uniquement) = 11 325 DT; approbation de l'équipe requise.
- **A2 — stratégie de validation :** split 372/125, K-fold à cinq plis et LOO sur l’entraînement, graine 42.
- **A3 à C — modélisation, évaluation et déploiement :** le Random Forest est retenu (200 arbres, profondeur non limitée, `min_samples_leaf=1`, `max_features=None`). MAE CV **20 264,97 ± 2 767,60 DT**, MAE LOO **19 737,45 DT**, R² OOB **0,7687** et MAE test **21 209,13 DT** sur 125 annonces. Le verdict est **Améliorer d'abord**; l’écart d’entraînement-CV est important et les erreurs restent élevées pour certains véhicules coûteux.
- **Vérification complémentaire :** cinq nouvelles annonces ont été testées sans réentraînement; les métriques sont enregistrées sous `reports/`. La taille de l'échantillon ne permet pas de conclure à une performance générale.
- **État de finalisation :** les phases Modeling, Evaluation (sur les métriques holdout existantes) et Deployment sont implémentées et testées. La MAE CV et la MAE holdout dépassent le seuil provisoire : acceptation non atteinte. Le prototype est démontrable avec avertissements; il ne doit pas être présenté comme prêt pour la production ou un usage commercial.
- **Amélioration prioritaire :** élargir la collecte (le scraper est configuré avec `MAX_PAGES=100`) et documenter les critères A1 avec l’équipe avant un prochain cycle complet.

## Limites à garder en tête

- Jeu de taille encore limitée (497 lignes), issu d’un seul site; les résultats peuvent varier selon les annonces présentes et le découpage.
- Les prix observés sont des prix demandés et peuvent différer des prix de vente.
- Les marques et modèles rares sont peu représentés; leur prédiction n’est pas étayée par beaucoup d’exemples.
- Le marché évolue avec le temps, ce qui peut rendre les données historiques moins représentatives.
- Un modèle basé sur les exemples observés ne justifie pas une estimation fiable hors de leur domaine; toute utilisation doit afficher ces réserves.
