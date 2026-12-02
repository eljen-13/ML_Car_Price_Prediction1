# Rapport de modélisation, évaluation et déploiement

## Objectif

Estimer le prix demandé, en dinars tunisiens (DT), d'une voiture d'occasion en Tunisie à partir des informations de son annonce. La sortie est indicative : un prix demandé n'est pas nécessairement le prix final de vente.

## Données et contrôles

Le snapshot de [data/dataset_prepare.csv](../data/dataset_prepare.csv) contient 497 lignes et neuf colonnes : huit variables explicatives (`brand`, `model`, `year`, `mileage_km`, `fuel`, `transmission`, `fiscal_power_cv`, `drivetrain`) et la cible `price_dt`. Le fichier brut compte 500 lignes; la préparation a retiré une ligne incomplète et deux doublons exacts du jeu de variables ML. Aucun doublon d'URL ni enregistrement numérique invalide n'a été relevé. Le jeu préparé ne contient ni valeur manquante, ni doublon, ni violation des contrôles de validité.

Les cardinalités des variables catégorielles sont : `brand` 43, `model` 200, `fuel` 8, `transmission` 2 et `drivetrain` 3. La cardinalité de `model` reste élevée relativement à 497 observations. Le prix médian est de 78 000 DT, la moyenne de 103 212,44 DT et l'étendue de 17 900 à 615 000 DT.

La règle IQR signale 17 prix au-dessus de 268 000 DT, 11 kilométrages au-dessus de 316 000 km et 9 années sous 2008. Ces signalements ne sont pas des preuves d'erreur : aucune ligne n'a été supprimée pour la seule raison qu'elle était atypique. Les contrôles couvrent la complétude, la validité et l'unicité; l'exactitude et la cohérence sémantique des annonces ne peuvent pas être confirmées sans vérifier les pages sources.

## Validation et pipeline

Le split déterministe (`test_size=0.25`, `random_state=42`) donne 372 lignes d'entraînement et 125 lignes réservées au test final. La comparaison et le réglage utilisent un KFold à cinq plis (`shuffle=True`, graine 42) uniquement sur l'entraînement; la LOO rapportée est également limitée aux 372 lignes d'entraînement. Le test a été évalué après la sélection du modèle. La présente mise à jour documentaire reprend les sorties enregistrées et ne relance pas cette évaluation.

```text
Variables numériques ─┬─ StandardScaler (linéaire et polynomial)
                      ├─ MinMaxScaler (KNN)
                      └─ passthrough (Dummy, arbre, Random Forest)
Variables catégorielles ── OneHotEncoder(handle_unknown="ignore")
                                      │
                         ColumnTransformer + modèle
                                      │
               Pipeline ajusté dans chaque pli de validation
```

Le prétraitement est dans les pipelines afin que chaque pli ajuste ses transformations sur ses seules données d'entraînement. Les modèles comparés sont DummyRegressor, régression linéaire, polynomial degré 2, KNN, arbre de décision et Random Forest. La MAE est le critère principal de comparaison; RMSE et R² sont également rapportés.

## Comparaison des modèles

Les valeurs sont la moyenne ± l'écart-type des cinq plis. Les erreurs sont en DT.

| Modèle | MAE CV (DT) | RMSE CV (DT) | R² CV |
|---|---:|---:|---:|
| Dummy moyenne | 55 620,55 ± 3 120,35 | 73 038,06 ± 7 609,23 | -0,01 ± 0,01 |
| Régression linéaire | 28 039,68 ± 2 443,60 | 43 080,11 ± 6 407,77 | 0,65 ± 0,05 |
| Polynôme degré 2 | 27 068,88 ± 6 371,99 | 47 852,42 ± 22 213,25 | 0,53 ± 0,39 |
| KNN | 26 227,69 ± 4 533,27 | 41 329,73 ± 8 056,35 | 0,67 ± 0,09 |
| Arbre de décision | 26 063,21 ± 1 708,26 | 42 566,83 ± 3 895,31 | 0,65 ± 0,06 |
| **Random Forest** | **20 264,97 ± 2 767,60** | **34 893,89 ± 5 529,67** | **0,76 ± 0,07** |

Le Random Forest a la plus faible MAE CV et bat la baseline Dummy. Avec la règle de sélection à un écart-type du code courant, aucun autre candidat n'entre dans la zone de tolérance du meilleur score; la forêt est donc retenue.

## Réglage du Random Forest

[data/grille_random_forest.csv](../data/grille_random_forest.csv) contient les 16 configurations présentes dans le code : `n_estimators` = 100 ou 200; `max_depth` = 5 ou None; `min_samples_leaf` = 1 ou 3; `max_features` = `"sqrt"` ou None. Cette grille est plus étroite que les 144 configurations envisagées initialement; ses résultats ne couvrent donc pas toutes ces alternatives.

Configuration retenue : 200 arbres, profondeur non limitée, `min_samples_leaf=1`, `max_features=None`, bootstrap activé, `oob_score=True` et `random_state=42`. En régression, chaque arbre est ajusté sur un échantillon bootstrap, les séparations utilisent le nombre d'attributs permis par `max_features`, et les prédictions des arbres sont moyennées. La MAE CV est 20 264,97 ± 2 767,60 DT; le R² OOB est 0,7687. Le R² OOB, le R² CV (0,7617) et le R² LOO (0,7778) sont proches, sans constituer une garantie de performance future.

La MAE moyenne d'entraînement est 7 649,56 DT, soit environ 12 615,40 DT de moins que la MAE CV. Cet écart est un indice de variance/surapprentissage. Il coexiste avec des estimations CV, OOB et LOO proches; le diagnostic doit donc rester nuancé.

## Évaluation finale

Le résultat du test final (125 annonces), extrait de [data/resultats_modeles.csv](../data/resultats_modeles.csv), est :

| Protocole | MAE (DT) | RMSE (DT) | MSE (DT²) | R² |
|---|---:|---:|---:|---:|
| CV entraînement, moyenne ± écart-type | 20 264,97 ± 2 767,60 | 34 893,89 ± 5 529,67 | — | 0,7617 ± 0,0682 |
| LOO entraînement | 19 737,45 | 34 545,57 | — | 0,7778 |
| Test réservé, 125 annonces | 21 209,13 | 41 788,75 | 1 746 299 413,33 | 0,7427 |

La MAE du test équivaut à 19,63 % du prix moyen de ce test. CV, LOO, OOB et test ont des R² comparables; la RMSE test, supérieure à la RMSE CV, indique que quelques grandes erreurs pèsent davantage que l'erreur typique. La MAE est l'écart absolu moyen en DT, la RMSE pénalise plus fortement les grandes erreurs et R² exprime la part de variance expliquée, pas un taux de précision.

### Critères A1 et verdict

Le seuil de 8 775 DT encore utilisé par `evaluation.py` provenait de 15 % de la médiane de l'ancien snapshot (58 500 DT). Sur le snapshot actuel, 15 % de la médiane de 78 000 DT correspond à 11 700 DT. Ce dernier chiffre est un repère recalculé à valider avec l'équipe avant un prochain cycle; il n'a pas été appliqué rétroactivement après l'évaluation du test. La MAE CV et la MAE test dépassent les deux seuils, et la conclusion ne change pas.

**Verdict : Améliorer d'abord.** Le modèle améliore nettement le Dummy en CV et les estimations de validation sont cohérentes entre elles, mais l'erreur absolue reste importante, le gap entraînement-CV est marqué et les performances dépendent d'annonces issues d'une seule source.

### Contrôle complémentaire sur de nouvelles annonces

Le script `scrape_and_test_mockups.py` a évalué cinq annonces récupérées sur automobile.tn le 2 décembre 2026. Leurs cinq URLs ne figurent pas dans le CSV d'entraînement; les prédictions enregistrées ont été recalculées localement avec le pipeline courant et correspondent aux valeurs du rapport. Les cinq annonces ont une prédiction réussie, sans ligne ignorée ou en échec.

| Marque / modèle | Prix demandé (DT) | Prix estimé (DT) | Erreur absolue (DT) | Erreur absolue (%) |
|---|---:|---:|---:|---:|
| Volkswagen T Roc | 74 000 | 74 600 | 600 | 0,81 |
| Ford Transit Custom | 57 000 | 72 200 | 15 200 | 26,67 |
| Nissan Juke | 62 000 | 60 100 | 1 900 | 3,06 |
| Volkswagen Passat | 29 000 | 53 500 | 24 500 | 84,48 |
| Peugeot 301 | 21 000 | 31 100 | 10 100 | 48,10 |

Métriques agrégées : MAE **10 460 DT**, RMSE **13 691,38 DT**, R² **0,5408**, erreur absolue en pourcentage moyenne (MAPE) **32,62 %**, médiane des erreurs absolues **10 100 DT**. Deux lignes ont un avertissement de modèle jamais vu (`Transit Custom`, `301`). Les résultats complets sont dans [reports/real_listing_predictions.csv](../reports/real_listing_predictions.csv), [reports/real_listing_evaluation.json](../reports/real_listing_evaluation.json) et les fichiers correspondants de [mockups/](../mockups/).

Ce contrôle est une vérification complémentaire sur seulement cinq annonces récentes et issues de la même source; il ne remplace ni la CV ni le holdout et ne permet pas une conclusion stable sur la généralisation. La MAPE élevée, malgré une MAE inférieure à celle du holdout, reflète notamment de grandes erreurs relatives sur les annonces moins chères.

### Figures

- [figures/prix_reel_vs_estime.png](../figures/prix_reel_vs_estime.png) — prix estimés contre prix observés sur le test; la diagonale indique une prédiction parfaite.
- [figures/erreur_absolue_test.png](../figures/erreur_absolue_test.png) — erreurs absolues du test en DT selon le prix réel.
- [figures/mae_validation_croisee.png](../figures/mae_validation_croisee.png) — MAE moyenne CV de chaque candidat.
- [figures/importance_random_forest.png](../figures/importance_random_forest.png) — importances RF agrégées au niveau des variables d'origine.

Les importances agrégées les plus élevées sont `fiscal_power_cv` (0,3490) et `mileage_km` (0,3271), suivies de `year` (0,0752) et `model` (0,0705). Elles décrivent la réduction d'impureté de cette forêt; elles ne prouvent ni causalité ni importance universelle.

### Analyse des erreurs

Les cinq plus grandes erreurs, enregistrées dans [data/erreurs_test.csv](../data/erreurs_test.csv), sont :

| Marque / modèle | Année | Prix réel (DT) | Prix prédit (DT) | Erreur absolue (DT) |
|---|---:|---:|---:|---:|
| Bmw Xm | 2026 | 615 000 | 262 963,50 | 352 036,50 |
| Audi A5 Berline | 2026 | 185 000 | 328 060,00 | 143 060,00 |
| Land Rover Range Rover Evoque | 2021 | 205 000 | 119 684,00 | 85 316,00 |
| Volkswagen Id.4 | 2025 | 125 000 | 201 570,00 | 76 570,00 |
| Audi Q3 Sportback | 2026 | 210 000 | 143 604,90 | 66 395,10 |

La BMW XM à 615 000 DT dépasse le prix maximal observé en entraînement (470 000 DT). Une forêt d'arbres ne peut pas extrapoler au-delà de la plage de cibles apprise; cette prédiction illustre cette limite. Les erreurs importantes sur des annonces haut de gamme et les modalités rares suggèrent un manque d'exemples comparables, sans permettre d'attribuer chaque erreur à une cause unique.

## Déploiement local

Le pipeline complet est sauvegardé dans `models/selected_price_pipeline.joblib`; `models/model_card.json` décrit les variables, catégories d'entraînement, hyperparamètres, métriques et limites. La fonction `predict_price` de `deploiement.py` renvoie `prix_estime_dt` (arrondi au 100 DT), `erreur_typique_dt` (MAE CV), `avertissements` et le nom du modèle (`modele`). Elle valide les champs et avertit lorsqu'une catégorie n'a pas été vue à l'entraînement.

```python
from deploiement import predict_price

voiture = {
    "brand": "Volkswagen",
    "model": "Passat",
    "year": 2017,
    "mileage_km": 160000,
    "fuel": "Essence",
    "transmission": "Manuelle",
    "fiscal_power_cv": 7,
    "drivetrain": "Traction",
}
print(predict_price(voiture))
```

Exécuter `python -m unittest -v test_deploiement` pour vérifier le rechargement dans un processus neuf, les champs manquants, les catégories inconnues, la plage des prix et l'arrondi. L'interface CLI est disponible par `python deploiement.py --sample` ou `python deploiement.py --check`.

## Limites et prochaines étapes

- 497 annonces provenant d'une seule source; plusieurs marques et modèles restent rares.
- Les données représentent des prix demandés et non des prix de transaction.
- Le marché peut évoluer, et l'échantillon peut ne pas représenter les annonces futures.
- Le modèle n'extrapole pas au-delà des prix observés pendant l'entraînement et une catégorie jamais vue rend la prédiction moins fiable.
- La priorité est d'élargir la collecte (scraper actuellement configuré avec `MAX_PAGES=100`), puis de fixer les critères A1 avec l'équipe avant un nouveau cycle de modélisation et d'évaluation.

## État de finalisation

Le pipeline, l'évaluation enregistrée, le modèle persistant et le déploiement local fonctionnent; les sept tests actuels passent. Le projet reste toutefois **incomplet au regard de toutes les exigences initiales** :

1. Aucun seuil A1 n'a été validé par l'équipe. `evaluation.py` utilise encore 8 775 DT, calculé sur l'ancien snapshot; le seuil indicatif actuel de 11 700 DT n'a pas été appliqué après coup.
2. `KNN_GRID` teste `k` = 2, 3, 5, 6, 9 et 12; l'heuristique actuelle `sqrt(372) ≈ 19` n'y figure pas.
3. La LOO est calculée sur les 372 lignes d'entraînement, pas sur tout le jeu préparé comme le demandait le protocole initial. Ce choix protège le holdout, mais reste une divergence à arbitrer/documenter avec l'équipe.
4. Les messages d'erreur et une partie de l'interface de `deploiement.py` sont encore en anglais, alors que les messages destinés à l'utilisateur doivent être en français.
5. `evaluation.py` ne bloque pas une seconde exécution sur le même holdout. Ne pas la relancer pour ce contrôle documentaire; au prochain cycle, définir A1 avant le test et traiter le holdout une seule fois.
6. La validation sur annonces récentes ne porte que sur cinq observations; elle ne suffit pas à démontrer une qualité commerciale.

La suite recommandée est de faire valider A1 et le protocole LOO, d'ajouter le candidat KNN correspondant à `sqrt(N)`, de franciser les messages utilisateur, puis de lancer un nouveau cycle complet avec un test réservé neuf et davantage d'annonces.
