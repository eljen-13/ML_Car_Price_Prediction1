# Journal de modélisation

## État du journal

Ce journal décrit le snapshot courant de 497 lignes et les artefacts produits depuis l'entraînement seul. Les 125 observations réservées n'ont pas été réévaluées. Le seuil A1 est maintenant configurable dans `evaluation_criteria.json`, calculé à partir de la médiane des 372 prix d'entraînement et toujours en attente d'approbation par l'équipe.

## Étape A0 : contrôle préliminaire du jeu de données actuel
- **Date / commit :** 2026-12-02 / snapshot de travail courant
- **Phase CRISP-DM :** Modeling
- **Objectif :** Vérifier les dimensions, le schéma et les contrôles de qualité du fichier préparé avant d'interpréter les résultats du modèle.
- **Actions :** Contrôle lecture seule de `data/dataset_voitures_tunisie.csv`, `data/dataset_prepare.csv` et du code de `preparation.py`.
- **Décisions et justification :** Les valeurs IQR sont signalées, pas supprimées automatiquement; une valeur extrême n'est pas nécessairement une erreur (Ch.3).
- **Paramètres :** Brut : 500 lignes, 11 colonnes. Après préparation : 497 lignes et 9 colonnes. Types préparés : catégories textuelles, `year`, `mileage_km`, `price_dt` entiers et `fiscal_power_cv` flottant.
- **Résultats :**
  - Le brut contient une ligne avec une valeur manquante; aucune URL dupliquée. Les contrôles numériques n'ont rejeté aucune ligne. Deux doublons exacts sur les variables ML sont retirés; le jeu final a 0 valeur manquante, 0 doublon et 0 violation des bornes testées.
  - Descriptif des variables numériques :

    | Variable | Moyenne | Écart-type | Min. | Q1 | Médiane | Q3 | Max. |
    |---|---:|---:|---:|---:|---:|---:|---:|
    | `year` | 2019,48 | 5,08 | 1974 | 2017 | 2021 | 2023 | 2026 |
    | `mileage_km` | 116 984,65 | 83 995,99 | 0 | 56 000 | 99 000 | 160 000 | 536 158 |
    | `fiscal_power_cv` | 9,09 | 5,02 | 4 | 6 | 8 | 10 | 43 |
    | `price_dt` | 103 212,44 DT | 75 806,94 DT | 17 900 DT | 48 000 DT | 78 000 DT | 136 000 DT | 615 000 DT |

  - Cardinalités : `brand` 43, `model` 200, `fuel` 8, `transmission` 2, `drivetrain` 3.
  - Bornes IQR : `price_dt` [-84 000; 268 000] DT, avec 17 valeurs hautes; `mileage_km` [-100 000; 316 000], avec 11 valeurs hautes; `year` [2008; 2032], avec 9 années basses. Exemple signalé : Bmw Xm 2026 à 615 000 DT; il n'est pas supprimé pour son seul caractère extrême.
- **Interprétation :** Complétude, unicité et validité des champs testés sont satisfaisantes dans le fichier préparé. La variable `model` a une cardinalité élevée pour 497 lignes. La cohérence sémantique et l'exactitude des annonces ne sont pas vérifiables à partir des seuls CSV.
- **Risques / problèmes :** Une seule source de prix demandés; les annonces et les valeurs atypiques ne sont pas confirmées auprès des vendeurs. Certaines modalités restent rares.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** A1 — clarifier la portée du seuil historique et proposer un repère pour un prochain cycle.

## Étape A1 : critère de succès provisoire
- **Date / commit :** 2026-12-02 / critère paramétré dans `evaluation_criteria.json`
- **Phase CRISP-DM :** Modeling
- **Objectif :** Définir un critère d'acceptation explicite sans utiliser les cibles du holdout pour régler sa référence.
- **Actions :** Suppression du seuil historique codé en dur de 8 775 DT; ajout de `evaluation_criteria.json` et d'un chargeur validé dans `evaluation_criteria.py`.
- **Décisions et justification :** `MAX_RELATIVE_MAE = 0,15` et MAE comparée au seuil calculé sur une référence de prix. La médiane complète de 78 000 DT inclut des prix réservés au test; la médiane de l'entraînement seul est retenue pour respecter l'indépendance du holdout (Ch.2 et Ch.4).
- **Paramètres :** `REFERENCE_MEDIAN_PRICE_DT = 75 500 DT`; `A1_MAE_THRESHOLD_DT = 0,15 × 75 500 = 11 325 DT`. Statut : provisoire, en attente d'approbation de l'équipe.
- **Résultats :** La MAE CV enregistrée est 20 264,97 DT; la MAE du holdout historique est 21 209,13 DT. Les deux dépassent le seuil de 11 325 DT.
- **Interprétation :** Le critère d'acceptation est **non respecté**. Le modèle reste démontrable comme prototype avec avertissements; cela ne signifie pas qu'il est prêt pour un usage commercial.
- **Risques / problèmes :** Le seuil est une règle définie pour le projet, pas une norme universelle; son acceptation métier reste à confirmer.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** Faire approuver le critère avant un nouveau holdout.

## Étape A2 : stratégie de validation
- **Date / commit :** 2026-12-02 / snapshot de travail courant
- **Phase CRISP-DM :** Modeling
- **Objectif :** Garder un test indépendant et estimer la stabilité sur l'entraînement par validation croisée.
- **Actions :** `modelisation.py` effectue le split et définit KFold et Leave-One-Out sur l'entraînement.
- **Décisions et justification :** Split aléatoire 75/25, KFold à cinq plis mélangés et LOO uniquement sur l'entraînement (Ch.2). Le test est réservé à l'étape Evaluation.
- **Paramètres :** `test_size=0.25`, `random_state=42`, KFold `n_splits=5`, `shuffle=True`, `random_state=42`; LOO sur 372 lignes.
- **Résultats :** 497 lignes au total : 372 entraînement et 125 test. Les plis CV valident respectivement 75, 75, 74, 74 et 74 lignes. L'évaluation du test est consignée dans les sorties courantes.
- **Interprétation :** Le test de 125 lignes est plus informatif que l'ancien test de 9, mais ne supprime pas l'incertitude d'une seule séparation.
- **Risques / problèmes :** Une seule source et de nombreuses modalités catégorielles limitent la représentativité.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** A3 — décrire les transformations apprises à l'intérieur des pipelines.

## Étape A3 : prétraitement sans fuite
- **Date / commit :** 2026-12-02 / snapshot de travail courant
- **Phase CRISP-DM :** Modeling
- **Objectif :** Ajuster les transformations dans les plis d'entraînement plutôt qu'avant le split.
- **Actions :** Pipelines `ColumnTransformer` + `Pipeline` dans `modelisation.py`.
- **Décisions et justification :** One-hot pour les catégories; standardisation pour les modèles linéaires/polynomiaux, Min-Max pour KNN et pas de mise à l'échelle pour arbre/forêt (Ch.3 et Ch.4).
- **Paramètres :** Numériques : `year`, `mileage_km`, `fiscal_power_cv`; catégorielles : `brand`, `model`, `fuel`, `transmission`, `drivetrain`. `OneHotEncoder(handle_unknown="ignore")`.
- **Résultats :** Les transformations sont intégrées aux pipelines de comparaison et réglage; le test n'est pas utilisé pour les ajuster.
- **Interprétation :** Les statistiques de mise à l'échelle et les modalités sont apprises au sein de chaque pli.
- **Risques / problèmes :** Le nombre de modalités rares augmente la dimension encodée par one-hot.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** A4 — comparer les six candidats et retenir selon la MAE CV.

## Étape A4 : comparaison des modèles
- **Date / commit :** 2026-12-02 / sorties actuelles de `modelisation.py`
- **Phase CRISP-DM :** Modeling
- **Objectif :** Comparer les baselines et candidats du cours sur les mêmes plis.
- **Actions :** Export de `data/comparaison_cv.csv`; candidats : Dummy, linéaire, polynomial degré 2, KNN, arbre et Random Forest.
- **Décisions et justification :** MAE comme critère principal; RMSE et R² en mesures complémentaires. R² n'est pas un taux de précision (Ch.4). La règle de sélection à un écart-type est celle codée dans `modelisation.py`.
- **Paramètres :** Cinq plis CV sur 372 lignes d'entraînement; graine 42.
- **Résultats :** Moyenne ± écart-type :

  | Modèle | MAE CV (DT) | RMSE CV (DT) | R² CV |
  |---|---:|---:|---:|
  | Dummy moyenne | 55 620,55 ± 3 120,35 | 73 038,06 ± 7 609,23 | -0,01 ± 0,01 |
  | Régression linéaire | 28 039,68 ± 2 443,60 | 43 080,11 ± 6 407,77 | 0,65 ± 0,05 |
  | Polynôme degré 2 | 27 068,88 ± 6 371,99 | 47 852,42 ± 22 213,25 | 0,53 ± 0,39 |
  | KNN | 26 227,69 ± 4 533,27 | 41 329,73 ± 8 056,35 | 0,67 ± 0,09 |
  | Arbre de décision | 26 063,21 ± 1 708,26 | 42 566,83 ± 3 895,31 | 0,65 ± 0,06 |
  | Random Forest | **20 264,97 ± 2 767,60** | **34 893,89 ± 5 529,67** | **0,76 ± 0,07** |

  Le Random Forest est retenu; sa MAE CV est inférieure à la baseline Dummy et aux autres candidats.
- **Actions complémentaires :** La grille KNN ajoute k=19 et sauvegarde chaque score dans `data/grille_knn.csv`. Meilleur KNN : k=5, MAE 26 227,69 ± 4 533,27 DT; k=19 : MAE 27 301,10 ± 5 046,00 DT. Le nouvel essai ne modifie pas la sélection RF.
- **Interprétation :** Le RF gagne sur la MAE CV dans ce snapshot; cela ne suffit pas à démontrer sa performance sur le marché futur.
- **Risques / problèmes :** Les scores restent dépendants du découpage, des annonces collectées et du réglage testé.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** A5 — documenter la grille RF et les indicateurs OOB.

## Étape A5 : réglage et diagnostic du Random Forest
- **Date / commit :** 2026-12-02 / sorties actuelles de `modelisation.py`
- **Phase CRISP-DM :** Modeling
- **Objectif :** Régler les paramètres de la forêt et comparer CV, OOB et score d'entraînement.
- **Actions :** Recherche sur grille et export dans `data/grille_random_forest.csv`.
- **Décisions et justification :** Bootstrap avec remise, sous-ensemble de caractéristiques pour les séparations et moyenne des prédictions des arbres; l'OOB donne une estimation complémentaire (Ch.4).
- **Paramètres :** 16 configurations : arbres 100/200; profondeur 5/None; feuille minimale 1/3; `max_features` `"sqrt"`/None; `random_state=42`; OOB activé. Meilleur réglage : 200 arbres, profondeur None, feuille 1, `max_features=None`.
- **Résultats :** RF CV MAE 20 264,97 ± 2 767,60 DT, RMSE 34 893,89 ± 5 529,67 DT, R² 0,7617 ± 0,0682; R² OOB 0,7687. MAE train moyenne 7 649,56 DT.
- **Interprétation :** L'écart train-CV d'environ 12 615,40 DT indique un risque de variance/surapprentissage. Les R² CV et OOB sont proches, mais la cohérence de ces indicateurs n'annule pas ce gap.
- **Risques / problèmes :** La grille actuelle est de 16 configurations, moins large que les 144 valeurs envisagées initialement; le meilleur réglage n'est donc qu'un optimum dans cette grille.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** A6 — agréger les importances one-hot par variable originale.

## Étape A6 : importance des variables
- **Date / commit :** 2026-12-02 / sorties actuelles de `modelisation.py`
- **Phase CRISP-DM :** Modeling
- **Objectif :** Lire l'importance de la forêt au niveau des variables initiales plutôt que des colonnes one-hot.
- **Actions :** Agrégation dans `data/importance_random_forest.csv`; figure dans `figures/importance_random_forest.png`.
- **Décisions et justification :** Méthode embarquée par réduction d'impureté, avec importances des modalités regroupées par variable d'origine (Ch.3).
- **Paramètres :** Forêt ajustée sur les seules 372 lignes d'entraînement.
- **Résultats :** `fiscal_power_cv` 0,3490; `mileage_km` 0,3271; `year` 0,0752; `model` 0,0705; `fuel` 0,0574; `drivetrain` 0,0433; `transmission` 0,0396; `brand` 0,0379.
- **Interprétation :** Les deux premières variables dominent l'importance impurity-based de cette forêt; ce classement n'est ni causal ni nécessairement stable.
- **Risques / problèmes :** Catégories peu représentées et importances de réduction d'impureté peuvent rendre le classement fragile.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** B — interpréter le résultat du test réservé et les erreurs enregistrées.

## Étape B : évaluation finale
- **Date / commit :** 2026-12-02 / sorties courantes de `evaluation.py`
- **Phase CRISP-DM :** Evaluation
- **Objectif :** Mesurer une fois le modèle retenu sur les 125 annonces réservées après la sélection.
- **Actions :** Résultats repris de `data/resultats_modeles.csv` et `data/erreurs_test.csv`; aucune nouvelle exécution de `evaluation.py` pendant cette mise à jour documentaire.
- **Décisions et justification :** Rapport MAE, RMSE, MSE et R² (Ch.4); comparaison au CV/LOO/OOB et au critère A1 (Ch.2).
- **Paramètres :** Random Forest retenu; 372 entraînement, 125 test; protocole et graine inchangés.
- **Résultats :** CV MAE 20 264,97 ± 2 767,60 DT, RMSE 34 893,89 ± 5 529,67 DT, R² 0,7617 ± 0,0682. LOO entraînement : MAE 19 737,45 DT, RMSE 34 545,57 DT, R² 0,7778. OOB RF : R² 0,7687. Test : MAE 21 209,13 DT, RMSE 41 788,75 DT, MSE 1 746 299 413,33 DT², R² 0,7427; MAE / prix moyen du test = 19,63 %.
- **Interprétation :** CV, LOO, OOB et le résultat holdout historique ont des R² proches. La RMSE test supérieure à la RMSE CV et les erreurs extrêmes montrent que quelques annonces difficiles pénalisent davantage la RMSE. Le critère A1 actuel n'est pas atteint; le statut de démonstration prototype est distinct.
- **Risques / problèmes :** Cinq plus grandes erreurs :

  | Marque / modèle | Année | Prix réel (DT) | Prix prédit (DT) | Erreur absolue (DT) |
  |---|---:|---:|---:|---:|
  | Bmw Xm | 2026 | 615 000 | 262 963,50 | 352 036,50 |
  | Audi A5 Berline | 2026 | 185 000 | 328 060,00 | 143 060,00 |
  | Land Rover Range Rover Evoque | 2021 | 205 000 | 119 684,00 | 85 316,00 |
  | Volkswagen Id.4 | 2025 | 125 000 | 201 570,00 | 76 570,00 |
  | Audi Q3 Sportback | 2026 | 210 000 | 143 604,90 | 66 395,10 |

  Le prix BMW XM dépasse le maximum des cibles d'entraînement (470 000 DT); le Random Forest ne peut pas extrapoler au-delà de sa plage d'apprentissage.
- **Risques / problèmes :** Le holdout de 125 lignes a déjà été utilisé dans l'évaluation antérieure. Il n'a pas été réévalué après l'ajout de k=19 ou du nouveau seuil.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** B1 — reclasser les métriques existantes sans recalculer les prédictions.

## Étape B1 : critère A1 et protection du holdout existant
- **Date / commit :** 2026-12-02 / mise à jour de `evaluation.py`
- **Phase CRISP-DM :** Evaluation
- **Objectif :** Séparer acceptation du modèle et démonstration du prototype, sans rescorrer le même jeu test.
- **Actions :** Ajout de `--classify-saved-baseline`, qui applique le critère aux métriques déjà enregistrées; le mode normal refuse une seconde évaluation si `data/resultats_modeles.csv` existe.
- **Décisions et justification :** L'acceptation dépend du respect du seuil A1 en CV et sur le holdout; le statut de démonstration est indiqué séparément. La mise à jour n'a recalculé aucune prédiction du test (Ch.2).
- **Paramètres :** Seuil A1 provisoire : 11 325 DT; référence training-only : 75 500 DT.
- **Résultats :** `model_acceptance_status = critere_non_respecte`; `prototype_deployment_status = demonstrable_avec_avertissements`. Les nombres MAE/RMSE/R² sauvegardés n'ont pas été modifiés.
- **Interprétation :** Le script conserve les métriques historiques tout en rendant explicite que le modèle échoue au critère de projet mais peut être présenté comme prototype.
- **Risques / problèmes :** La médiane absolue des erreurs et le résumé des résidus ne sont pas disponibles pour le holdout historique; les calculer aurait nécessité de le rescorrer. Le code les produira pour un nouveau holdout autorisé.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** Utiliser un holdout neuf avant une prochaine évaluation complète.

## Étape B2 : contrôle sur annonces récentes
- **Date / commit :** 2026-12-02 / rapport externe local
- **Phase CRISP-DM :** Evaluation
- **Objectif :** Comparer le pipeline déjà entraîné à des prix demandés sur des annonces récentes qui n'appartiennent pas au CSV utilisé pour l'entraînement.
- **Actions :** `scrape_and_test_mockups.py` enregistre les annonces et résultats dans `mockups/` et `reports/`; les cinq URLs ont été vérifiées absentes du jeu brut d'entraînement. Les prédictions ont été recalculées localement avec le pipeline sauvegardé et correspondent au CSV.
- **Décisions et justification :** Traiter ces observations comme une vérification complémentaire, sans réentraînement et sans les confondre avec le holdout; elles proviennent de la même source et restent peu nombreuses (Ch.2).
- **Paramètres :** 5 annonces d'automobile.tn, page de collecte 110, date du rapport 2026-12-02; modèle Random Forest existant.
- **Résultats :** 5 prédictions réussies, 0 ignorée/échouée; MAE 10 460 DT, RMSE 13 691,38 DT, R² 0,5408, MAPE 32,62 %, médiane d'erreur absolue 10 100 DT. Erreurs absolues : 600 DT (T Roc), 15 200 DT (Transit Custom), 1 900 DT (Juke), 24 500 DT (Passat), 10 100 DT (Peugeot 301). Deux avertissements de modèle jamais vu : `Transit Custom` et `301`.
- **Interprétation :** La MAE est inférieure à celle du holdout, mais cinq exemples ne suffisent pas à établir une meilleure généralisation. La MAPE élevée vient des erreurs relatives importantes sur plusieurs prix bas.
- **Risques / problèmes :** Même site source, n=5 et annonces de prix demandés. Le rapport est un diagnostic externe, pas une validation métier; les résultats doivent rester séparés de la CV et du holdout.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** C — vérifier le déploiement local, puis compléter les critères A1 et les choix de protocole avant un nouveau cycle.

## Étape C : déploiement local
- **Date / commit :** 2026-12-02 / tests après alignement du contrat de sortie
- **Phase CRISP-DM :** Deployment
- **Objectif :** Fournir une fonction locale de prédiction avec validation d'entrée, avertissements et artefacts reproductibles.
- **Actions :** `deploiement.py` charge le pipeline et la fiche modèle; `test_deploiement.py` vérifie le contrat et les cas d'usage.
- **Décisions et justification :** Pipeline complet sérialisé; validation des entrées; avertissements pour catégories inconnues et valeurs numériques hors plage; empreinte SHA-256, classe et hyperparamètres vérifiés au chargement; prix arrondi au 100 DT; la MAE CV est présentée comme erreur historique, non comme intervalle garanti (Ch.1).
- **Paramètres :** Pipeline RF, 372 lignes d'entraînement; plages numériques `year` 1974–2026, `mileage_km` 0–536 158 km, `fiscal_power_cv` 4–43.
- **Résultats :** Les 20 tests de la suite passent : validations de champs, valeurs négatives/invalides, NaN/infini, catégories inconnues, avertissements hors plage, arrondi, vérification d'intégrité avant désérialisation, cohérence fiche/pipeline et rechargement en processus neuf; les tests hors ligne du rapport d'annonces passent aussi. La fonction renvoie `prix_estime_dt`, `erreur_typique_dt`, `avertissements` et `modele`.
- **Interprétation :** Le pipeline est techniquement appelable localement, mais le verdict d'évaluation reste **Améliorer d'abord**; les tests de fonction ne valident pas la qualité métier.
- **Risques / problèmes :** Les catégories jamais vues, les modèles rares, la dérive de marché et l'absence d'extrapolation limitent l'usage.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** Faire valider les critères A1, élargir les données (augmenter `MAX_PAGES` dans `main.py`) puis reprendre un nouveau cycle CRISP-DM.

## Étape C1 : audit de l'intégrité et de la traçabilité
- **Date / commit :** 2026-12-02 / audit local de `32d230b5e4ca0ad21b400d5da306c398fbba3e4e`
- **Phase CRISP-DM :** Evaluation et Deployment
- **Objectif :** Vérifier l'attribution des résultats enregistrés aux artefacts exacts et empêcher qu'une version de modèle soit confondue avec une autre.
- **Actions :** Vérification du hash avant le chargement joblib et du schéma du pipeline; ajout du SHA-256 aux prédictions et rapports d'annonces; recalcul hors ligne des mockups anciens; attribution du holdout historique à l'empreinte sauvegardée dans la fiche précédente; ajout de `requirements.txt` avec les versions installées dans l'environnement vérifié.
- **Décisions et justification :** Le pipeline actuel a le même SHA-256 que celui de la fiche du commit parent qui contenait les métriques de holdout. Cette empreinte est enregistrée avec le holdout historique. Les cinq mockups ont été recalculés depuis leurs données locales; aucun scraping, réentraînement ou rescoring du holdout n'a été effectué.
- **Paramètres :** Environnement de vérification : Python 3.15.0; dépendances directes épinglées dans `requirements.txt`; pipeline SHA-256 `91f611333b603a7039b483561c7854a46381437f04339c1a40b5b10663cb622d`.
- **Résultats :** `python -m unittest discover -v` : 20 tests réussis. `python -m compileall -q .` et `git diff --check` se terminent avec le code 0. Dataset : 497 lignes, split 372/125, médiane train 75 500 DT; A1 11 325 DT. CV RF : MAE 20 264,97 ± 2 767,60 DT, RMSE 34 893,89 ± 5 529,67 DT, R² 0,7617 ± 0,0682. Holdout historique non rescored : MAE 21 209,13 DT, RMSE 41 788,75 DT, R² 0,7427. Annonces récentes séparées : 5/5, MAE 10 460 DT, RMSE 13 691,38 DT, R² 0,5408.
- **Interprétation :** Le critère A1 reste non respecté (`critere_non_respecte`), alors que le prototype demeure démontrable avec avertissements. L'écart entre MAE train (7 649,56 DT) et CV (20 264,97 DT) signale un risque de variance, sans suffire à lui seul à prouver le surapprentissage.
- **Risques / problèmes :** Les cinq annonces proviennent d'automobile.tn et forment un petit contrôle complémentaire; les dépendances sont épinglées mais n'ont été exercées que sur Python 3.15.0. Le seuil A1 reste en attente d'approbation de l'équipe.
- **Pistes hors cours :** Aucune.
- **Prochaine étape :** Faire approuver A1, élargir les annonces, puis définir un protocole et un nouveau holdout avant une prochaine évaluation complète.
