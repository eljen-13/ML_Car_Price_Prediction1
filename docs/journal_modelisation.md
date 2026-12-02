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
- **Prochaine étape :** A2 — fixer le protocole de validation sans utiliser le test pour sélectionner les modèles ou hyperparamètres.
