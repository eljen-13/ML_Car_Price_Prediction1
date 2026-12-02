# Journal de modélisation

## Étape A0 : contrôle préliminaire du jeu de données
- **Date / commit :** 2026-12-02 / non applicable
- **Phase CRISP-DM :** Modeling
- **Objectif :** Vérifier le fichier préparé avant toute modélisation et identifier les limites de qualité qui pourraient influencer l'évaluation.
- **Actions :** Lecture seule de `data/dataset_prepare.csv`; vérification du schéma, des types, des valeurs manquantes, des doublons, des contraintes simples, des statistiques numériques, des modalités catégorielles et des valeurs atypiques par la règle IQR.
- **Décisions et justification :** Aucun enregistrement n'est supprimé sur la seule base d'une valeur extrême. L'IQR sert à signaler des observations à examiner, pas à prouver une erreur (Ch.3 : qualité des données et effets des valeurs aberrantes).
- **Paramètres :** Fichier de 36 lignes et 9 colonnes. Colonnes attendues : `brand`, `model`, `year`, `mileage_km`, `fuel`, `transmission`, `fiscal_power_cv`, `drivetrain`, `price_dt`. `year`, `mileage_km`, `fiscal_power_cv` et `price_dt` sont des entiers; les cinq variables catégorielles sont textuelles.
- **Résultats :**
  - 0 valeur manquante, 0 ligne dupliquée, 0 prix nul/négatif, 0 année hors de 1950–2026, 0 kilométrage négatif et 0 puissance fiscale non positive.
  - Descriptif numérique (n = 36) :

    | Variable | Moyenne | Écart-type | Min. | Q1 | Médiane | Q3 | Max. |
    |---|---:|---:|---:|---:|---:|---:|---:|
    | `year` | 2018,03 | 5,37 | 2001 | 2016 | 2019,5 | 2022 | 2025 |
    | `mileage_km` | 149 972,58 | 82 241,12 | 20 000 | 99 125 | 140 500 | 175 500 | 400 000 |
    | `fiscal_power_cv` | 7,58 | 2,32 | 4 | 6 | 7 | 9 | 15 |
    | `price_dt` | 67 411,11 DT | 37 388,59 DT | 23 000 DT | 40 000 DT | 58 500 DT | 78 875 DT | 175 000 DT |

  - Cardinalités : `brand` 17, `model` 28, `fuel` 5, `transmission` 2, `drivetrain` 3. La variable `model` est de cardinalité élevée par rapport à 36 annonces.
  - Bornes IQR : `price_dt` [-18 312,5; 137 187,5] DT, avec 3 valeurs supérieures (Mercedes Benz Classe C 2022 : 175 000 DT; BMW Serie 3 2024 : 139 500 DT; Volvo Xc40 2024 : 165 000 DT); `mileage_km` [-15 437,5; 290 062,5], avec 400 000 km (Volkswagen Passat 2017) et 291 000 km (BMW Serie 3 2001); `year` [2007; 2031], avec l'année 2001 (BMW Serie 3, 28 000 DT).
- **Interprétation :** La complétude, l'unicité et les contraintes de validité vérifiées sont satisfaisantes dans ce fichier. Les observations signalées sont plausibles à première vue, mais restent à confirmer; notamment, une voiture ancienne à prix bas n'est pas automatiquement une erreur. La cohérence sémantique et l'exactitude des annonces ne peuvent pas être garanties à partir du CSV seul.
- **Risques / problèmes :** Échantillon très petit, forte cardinalité de `model`, modalités possiblement représentées par une seule annonce. Les prix sont des prix demandés et non des prix de vente; la provenance automobile.tn ne suffit pas à vérifier l'exactitude de chaque champ.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** A1 — proposer et faire valider les critères de succès avant de consulter le jeu de test.

## Étape A1 : proposition des critères de succès
- **Date / commit :** 2026-12-02 / non applicable
- **Phase CRISP-DM :** Modeling
- **Objectif :** Définir les critères d'évaluation avant toute consultation du jeu de test, afin que le choix final soit fondé sur une règle annoncée à l'avance.
- **Actions :** Proposition de critères à valider avec l'équipe; aucune métrique de modèle n'a été calculée et le jeu de test n'a pas été consulté.
- **Décisions et justification :** Utiliser la MAE comme mesure principale, car elle exprime l'erreur typique directement en DT (Ch.4). Comparer les modèles sur la même validation croisée, avec moyenne et écart-type, et conserver le DummyRegressor comme référence minimale (Ch.2 : validation croisée; Ch.4 : métriques et modèles de régression). Le test sera évalué une seule fois à la fin.
- **Paramètres :** Proposition de seuil de MAE ≤ 15 % de la médiane observée, soit 8 775 DT (0,15 × 58 500 DT). Ce seuil est une recommandation de travail, **à valider avec l'équipe**, et non une exigence métier déjà approuvée.
- **Résultats :** Aucun résultat de modèle à cette étape. Critères proposés :
  1. La MAE moyenne en CV doit être inférieure à celle du DummyRegressor; les modèles du cours sont comparés selon le même protocole.
  2. La MAE doit être interprétée en DT et en pourcentage de la médiane; le seuil indicatif de 8 775 DT sert de repère de précision à confirmer par l'équipe.
  3. Rapporter l'écart-type des plis CV. Examiner les résultats OOB du Random Forest et le test final pour repérer les désaccords; un écart marqué doit entraîner une réserve ou une décision d'améliorer le modèle, pas une affirmation de bonne généralisation.
  4. Ne conclure à un déploiement qu'en tenant compte des critères validés, des baselines et de l'incertitude liée au petit échantillon; le Random Forest n'a pas à gagner si les résultats ne le justifient pas.
- **Interprétation :** Ces critères mesurent à la fois une précision compréhensible et un gain par rapport à une prédiction triviale. La dispersion CV et les estimations OOB aident à interpréter la stabilité, tandis que le très petit test final ne doit pas décider seul.
- **Risques / problèmes :** Le seuil de MAE doit être confirmé par l'équipe métier; le niveau d'erreur acceptable dépend de l'usage prévu. Les résultats restent fragiles avec 36 annonces et ne démontreront pas la performance sur les marques/modèles rares.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** A2 — appliquer le protocole de validation sans utiliser le test pour sélectionner les modèles ou hyperparamètres.

## Étape A2 : stratégie de validation
- **Date / commit :** 2026-12-02 / non applicable
- **Phase CRISP-DM :** Modeling
- **Objectif :** Réserver une séparation finale indépendante et définir les validations utilisées pour comparer les modèles, en limitant le biais d'une estimation fondée sur un unique petit test.
- **Actions :** `modelisation.py` fixe la séparation, construit les stratégies K-fold et Leave-One-Out sur les seules lignes d'entraînement, puis affiche leurs effectifs. Aucun modèle n'est ajusté et aucune métrique n'est calculée à cette étape.
- **Décisions et justification :** Séparation aléatoire 75/25 avec `random_state=42`, comme prescrit par le protocole (Ch.2). La comparaison et le réglage ultérieurs se feront sur cinq plis K-fold mélangés avec la même graine, uniquement dans les données d'entraînement. La LOO est également limitée à l'entraînement : faire la LOO sur le jeu complet utiliserait des observations réservées au test avant l'évaluation finale, en contradiction avec la règle de garder le test intact jusqu'à la fin (Ch.2 : hold-out, K-fold et Leave-One-Out).
- **Paramètres :** `test_size=0.25`, `random_state=42`, `KFold(n_splits=5, shuffle=True, random_state=42)`, `LeaveOneOut()` sur les lignes d'entraînement.
- **Résultats :** 36 lignes au total; 27 lignes d'entraînement et 9 lignes réservées au test final. Les cinq plis CV de l'entraînement ont des jeux de validation de tailles `[6, 6, 5, 5, 5]`; la LOO d'entraînement comporte 27 plis. Ces résultats décrivent les tailles de partition, pas la performance d'un modèle.
- **Interprétation :** La séparation permet d'évaluer ultérieurement la généralisation sur des observations non utilisées pour la sélection. La validation croisée donne plusieurs évaluations sur l'entraînement, mais les plis restent petits; la variabilité des métriques devra être rapportée. Le test demeure réservé à l'étape d'évaluation finale.
- **Risques / problèmes :** Avec seulement 27 observations d'entraînement, chaque pli de validation n'en contient que 5 ou 6. La LOO est une estimation secondaire sur l'entraînement et ne remplace ni la CV de sélection ni le test final.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** A3 — construire le prétraitement dans des pipelines pour ajuster les transformations séparément dans chaque pli et éviter les fuites de données.

## Étape A3 : prétraitement sans fuite de données
- **Date / commit :** 2026-12-02 / non applicable
- **Phase CRISP-DM :** Modeling
- **Objectif :** Intégrer le traitement des variables dans les modèles afin que chaque pli ajuste ses transformations uniquement sur ses propres données d'entraînement.
- **Actions :** `modelisation.py` définit `build_pipeline` avec `ColumnTransformer` et `Pipeline`; l'encodage catégoriel et la transformation numérique sont ainsi réajustés à chaque pli CV.
- **Décisions et justification :** `OneHotEncoder(handle_unknown="ignore")` recode les catégories et tolère les catégories absentes d'un pli (Ch.1 et Ch.3). La régression linéaire et le polynomial utilisent `StandardScaler`; KNN utilise `MinMaxScaler` car il dépend des distances; l'arbre et la forêt ne mettent pas les nombres à l'échelle car leurs séparations sont par seuils (Ch.3 et Ch.4). Le polynomial est limité au degré 2 pour réduire le risque de surapprentissage avec peu d'observations (Ch.4).
- **Paramètres :** Variables numériques : `year`, `mileage_km`, `fiscal_power_cv`; catégorielles : `brand`, `model`, `fuel`, `transmission`, `drivetrain`. Validation à 5 plis, sur 27 lignes d'entraînement seulement.
- **Résultats :** Les pipelines ont été ajustés par `cross_validate` et `GridSearchCV` sans erreur; le test de 9 lignes n'a pas été utilisé dans cette phase.
- **Interprétation :** Les encodeurs et scalers sont ajustés à l'intérieur des plis, ce qui empêche que les statistiques du pli de validation influencent son entraînement. Les modalités inconnues sont ignorées par l'encodeur au lieu de faire échouer la prédiction.
- **Risques / problèmes :** Les variables `model` et `brand` ont beaucoup de modalités par rapport à la taille de l'échantillon; le one-hot peut donc produire des colonnes très peu représentées.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** A4 — comparer les modèles de régression autorisés avec les mêmes métriques et plis.

## Étape A4 : comparaison des modèles
- **Date / commit :** 2026-12-02 / non applicable
- **Phase CRISP-DM :** Modeling
- **Objectif :** Comparer des baselines et des candidats du cours sur une validation identique et sélectionner un modèle selon les résultats, sans consulter le test.
- **Actions :** `modelisation.py` compare DummyRegressor, régression linéaire, régression polynomiale degré 2, KNN, arbre de décision et Random Forest. Les résultats complets sont enregistrés dans `data/comparaison_cv.csv`.
- **Décisions et justification :** MAE est le critère principal, car son unité est le DT; RMSE pénalise davantage les grandes erreurs et R² décrit la variance expliquée, pas une « précision » (Ch.4). La sélection retient le modèle le plus simple parmi ceux dont la MAE CV se trouve à un écart-type du meilleur score; cette règle évite de surinterpréter de petits écarts avec cinq plis. Tous les candidats utilisent le même KFold entraînement (Ch.2).
- **Paramètres :** `KFold(n_splits=5, shuffle=True, random_state=42)`, 27 lignes d'entraînement. KNN essaie `k` = 2, 3, 5, 6, 9 et 12; le `k=5` est proche de √27. L'arbre explore `max_depth` = 3, 5, 8 ou illimité et `min_samples_leaf` = 1, 2, 3 ou 5.
- **Résultats :** Moyenne ± écart-type entre plis :

  | Modèle | MAE CV (DT) | RMSE CV (DT) | R² CV |
  |---|---:|---:|---:|
  | Dummy moyenne | 26 475,13 ± 4 905,05 | 32 196,31 ± 10 095,02 | -0,62 ± 0,75 |
  | Régression linéaire | 20 929,27 ± 6 267,69 | 25 519,09 ± 6 418,80 | -0,30 ± 0,99 |
  | Polynôme degré 2 | 21 059,81 ± 7 246,14 | 25 464,95 ± 7 400,92 | -0,24 ± 0,91 |
  | KNN | **12 598,33 ± 5 505,31** | **17 180,26 ± 7 934,59** | **0,25 ± 0,87** |
  | Arbre de décision | 19 174,00 ± 4 369,81 | 26 481,48 ± 5 324,86 | -0,22 ± 0,75 |
  | Random Forest | 17 485,17 ± 3 582,03 | 24 077,18 ± 8 769,05 | -0,05 ± 0,75 |

  La limite de sélection « meilleur + un écart-type » est 18 103,64 DT. KNN est retenu plutôt que la forêt, car sa MAE CV est la meilleure et il est classé plus simple dans cette zone de scores proches. Ses hyperparamètres retenus sont `n_neighbors=2`, `weights="uniform"` et la distance Minkowski (`p=2`).
- **Interprétation :** KNN améliore la MAE CV par rapport au Dummy, mais son écart-type (5 505 DT) est important et le R² varie fortement entre plis. Le Random Forest, candidat principal, ne gagne pas selon la MAE CV; il n'est pas retenu au seul motif qu'il est le modèle demandé.
- **Risques / problèmes :** Cinq plis de seulement 5 ou 6 observations produisent des métriques instables. Le réglage et l'estimation de sélection utilisent les mêmes plis; les scores CV restent une estimation incertaine, pas une garantie de performance.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** A5 — documenter la grille, l'OOB et le diagnostic biais-variance de la forêt.

## Étape A5 : réglage et diagnostic du Random Forest
- **Date / commit :** 2026-12-02 / non applicable
- **Phase CRISP-DM :** Modeling
- **Objectif :** Évaluer en détail la forêt aléatoire, ses hyperparamètres de cours et son estimation OOB, même si elle n'est pas retenue.
- **Actions :** `modelisation.py` effectue une recherche par grille, exporte les 144 configurations dans `data/grille_random_forest.csv` et rapporte le score OOB.
- **Décisions et justification :** Chaque arbre est entraîné sur un échantillon bootstrap tiré avec remise; à chaque nœud, la forêt considère un sous-ensemble aléatoire de variables, puis moyenne les prédictions des arbres en régression (Ch.4). La CV choisit la configuration par MAE négative, exprimée en DT; le score OOB fournit une estimation supplémentaire issue des observations non retenues dans les bootstraps.
- **Paramètres :** `n_estimators` = 100, 300, 500; `max_depth` = 3, 5, 8, None; `min_samples_leaf` = 1, 2, 3, 5; `max_features` = `"sqrt"`, 0,33, None; `random_state=42`; `oob_score=True`. Meilleure configuration CV : 300 arbres, profondeur sans limite, `min_samples_leaf=1`, `max_features="sqrt"`.
- **Résultats :** Meilleure configuration RF : MAE CV 17 485,17 ± 3 582,03 DT, RMSE CV 24 077,18 ± 8 769,05 DT, R² CV -0,0527 ± 0,7503 et R² OOB 0,3772. Sa MAE moyenne d'entraînement est 6 778,99 DT, soit environ 10 706,18 DT sous la MAE CV.
- **Interprétation :** L'écart train-CV élevé est un signe de variance/surapprentissage pour la configuration RF retenue par la grille. Le R² OOB positif ne concorde pas avec le R² CV moyen négatif; avec 27 observations, cet écart invite à la prudence. La forêt ne surpasse pas KNN sur la MAE CV.
- **Risques / problèmes :** Le score OOB est lui aussi estimé sur très peu d'observations. Les hyperparamètres gagnants dans une petite grille ne constituent pas une preuve de généralisation.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** A6 — agréger les importances one-hot par variable originale et préparer l'évaluation finale.

## Étape A6 : importance des variables
- **Date / commit :** 2026-12-02 / non applicable
- **Phase CRISP-DM :** Modeling
- **Objectif :** Rendre l'importance de la forêt interprétable au niveau des variables d'origine, malgré l'encodage one-hot.
- **Actions :** `modelisation.py` agrège les importances des colonnes encodées et écrit `data/importance_random_forest.csv`; `evaluation.py` produit `figures/importance_random_forest.png`.
- **Décisions et justification :** L'importance par réduction d'impureté est une méthode embarquée étudiée au cours (Ch.3). Les importances des modalités one-hot sont additionnées par variable source avant interprétation. Aucun attribut n'est retiré en fonction du test.
- **Paramètres :** Importances du meilleur RF ajusté sur les seules 27 observations d'entraînement; valeurs agrégées de 0 à 1.
- **Résultats :** Importances agrégées : `model` 0,2054; `fuel` 0,1726; `brand` 0,1702; `mileage_km` 0,1294; `year` 0,1122; `fiscal_power_cv` 0,1038; `transmission` 0,0677; `drivetrain` 0,0386.
- **Interprétation :** Ces valeurs décrivent les réductions d'impureté de cette forêt, pas un effet causal ni une importance universelle. Les modalités rares et la petite taille limitent la stabilité de ce classement.
- **Risques / problèmes :** Le grand nombre de modalités de `model` et `brand` peut favoriser leur importance; ces scores ne justifient pas de supprimer une caractéristique sans nouvelle validation.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** B — évaluer une seule fois le pipeline sélectionné sur les neuf lignes réservées.

## Étape B : évaluation finale
- **Date / commit :** 2026-12-02 / non applicable
- **Phase CRISP-DM :** Evaluation
- **Objectif :** Mesurer une dernière fois la performance du pipeline choisi sur des annonces qui n'ont servi ni au réglage ni à la sélection.
- **Actions :** `evaluation.py` charge le pipeline KNN entraîné, calcule ses prédictions sur le test réservé, enregistre `data/resultats_modeles.csv` et `data/erreurs_test.csv`, met à jour la fiche modèle et crée les graphiques d'évaluation. Le script d'évaluation a été exécuté une fois.
- **Décisions et justification :** Le test n'est évalué qu'après sélection, conformément au hold-out du cours (Ch.2). MAE, RMSE, MSE et R² sont rapportés (Ch.4). La décision est comparée à la proposition A1 de 8 775 DT (15 % de la médiane 58 500 DT), qui reste à valider avec l'équipe.
- **Paramètres :** 27 lignes d'entraînement, 9 lignes de test; même split `test_size=0.25`, `random_state=42`. Le modèle retenu est KNN avec `n_neighbors=2`.
- **Résultats :** CV entraînement : MAE 12 598,33 ± 5 505,31 DT; RMSE 17 180,26 ± 7 934,59 DT; R² 0,2506 ± 0,8683. LOO entraînement : MAE 14 100,00 DT, RMSE 19 514,39 DT, R² 0,6322. OOB du RF : R² 0,3772. Test final : MAE 25 316,67 DT, RMSE 35 317,78 DT, MSE 1 247 345 833,33 DT², R² 0,4056; MAE / moyenne des prix test = 31,4 %.
- **Interprétation :** La MAE CV dépasse le repère A1 de 8 775 DT, même si KNN améliore la baseline Dummy en CV. La MAE de test est nettement supérieure à la MAE CV et à la LOO; neuf lignes rendent le test très variable, mais cet écart ne permet pas de revendiquer une bonne généralisation. La MAE est l'écart absolu moyen en DT; la RMSE accentue les grosses erreurs; le R² exprime la part de variance expliquée et n'est pas une précision. Pour KNN, l'écart entre MAE train CV (9 098,59 DT) et MAE validation CV (12 598,33 DT) est d'environ 3 499,74 DT; le test révèle en plus des erreurs élevées sur des annonces chères.
- **Risques / problèmes :** Les cinq plus grandes erreurs du test sont :

  | Marque / modèle | Année | Prix réel (DT) | Prix prédit (DT) | Erreur absolue (DT) |
  |---|---:|---:|---:|---:|
  | BMW Serie 3 | 2024 | 139 500 | 53 500 | 86 000 |
  | Mercedes Benz Classe C | 2022 | 175 000 | 131 500 | 43 500 |
  | Peugeot 3008 | 2022 | 70 000 | 45 500 | 24 500 |
  | Volkswagen Golf 8 | 2021 | 90 000 | 113 950 | 23 950 |
  | Ssangyong Tivoli | 2018 | 42 000 | 65 000 | 23 000 |

  L'erreur BMW est particulièrement élevée; quelques exemples ne suffisent pas à apprendre les configurations coûteuses. Le test de neuf lignes est trop petit pour stabiliser le verdict.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** C — rendre le pipeline accessible par une fonction locale et tester son chargement et ses entrées.

## Étape C : déploiement local
- **Date / commit :** 2026-12-02 / non applicable
- **Phase CRISP-DM :** Deployment
- **Objectif :** Fournir une interface locale simple à la prédiction et rendre les limites et catégories d'entraînement visibles.
- **Actions :** Pipeline sauvegardé dans `models/selected_price_pipeline.joblib`; fiche créée dans `models/model_card.json`; `deploiement.py` expose `load_model`, `validate_car` et `predict_price`; tests dans `test_deploiement.py`; guide d'utilisation dans `README.md`.
- **Décisions et justification :** Sérialiser preprocessing et estimateur ensemble pour assurer la cohérence entre entraînement et inférence. Les champs obligatoires, types et bornes sont validés en français; toute catégorie non vue pendant l'entraînement déclenche un avertissement. Aucun service web ni conteneur n'est ajouté (Ch.1 : rendre la connaissance utilisable).
- **Paramètres :** Estimation arrondie à 100 DT; erreur typique affichée = MAE CV du modèle retenu, 12 598,33 DT; avertissements comparés aux modalités vues dans les 27 lignes d'entraînement.
- **Résultats :** Les quatre tests de déploiement passent : rechargement dans un nouveau processus avec prédiction identique, message clair pour champ manquant, avertissement sur une marque inconnue, et estimation d'un exemple d'entraînement dans l'étendue des prix d'entraînement. La démonstration a produit 37 500 DT pour Volkswagen Passat 2017 et 45 500 DT pour Fiat Fiorino 2020.
- **Interprétation :** Le pipeline est techniquement utilisable localement, mais le verdict d'évaluation reste **Améliorer d'abord**; les démonstrations ne constituent pas une validation métier.
- **Risques / problèmes :** Jeu minuscule, annonces issues d'une seule source, prix demandés et non transactions, catégories rares, dérive du marché et erreurs importantes sur des annonces chères. Les prédictions ne doivent pas être utilisées comme expertise ou décision commerciale autonome.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** Augmenter la collecte (notamment `MAX_PAGES` dans `main.py`), puis reprendre la validation et l'évaluation avec davantage d'annonces.
