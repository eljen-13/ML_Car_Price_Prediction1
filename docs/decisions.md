# Journal des décisions

## ADR-001 — Garder un jeu de test indépendant
- **Décision :** réserver 25 % des lignes au test final avec `random_state=42`; n'utiliser que l'entraînement pour la comparaison et le réglage. Sur le snapshot courant de 497 lignes, cela donne 372 lignes d'entraînement et 125 de test.
- **Alternatives considérées :** choisir les modèles en fonction du score du test ou utiliser toutes les données pour la validation croisée.
- **Motif :** éviter de sélectionner un modèle en fonction du test. La validation croisée à cinq plis et la LOO sont limitées à l'entraînement, compte tenu de la petite taille du jeu (Ch.2).

## ADR-002 — Ajuster le prétraitement dans les pipelines
- **Décision :** appliquer le prétraitement dans un `Pipeline` et un `ColumnTransformer` au sein de chaque pli.
- **Alternatives considérées :** encoder ou mettre à l'échelle une seule fois avant le split.
- **Motif :** éviter la fuite d'information des plis de validation vers l'entraînement. Standardisation pour les modèles linéaires, Min-Max pour KNN, aucune mise à l'échelle pour les arbres; one-hot pour les catégories (Ch.3).

## ADR-003 — Comparer uniquement les méthodes du cours
- **Décision :** comparer une baseline Dummy, les modèles linéaire et polynomial de degré 2, KNN, l'arbre de décision et la forêt aléatoire.
- **Alternatives considérées :** algorithmes et méthodes d'optimisation non couverts par le cours.
- **Motif :** respecter le périmètre pédagogique et comparer plusieurs familles de régression avec le même protocole (Ch.4).

## ADR-004 — Régler et évaluer la forêt par CV et OOB
- **Décision :** rechercher les hyperparamètres de la forêt par grille sur CV à cinq plis et rapporter son score OOB; sauvegarder toutes les configurations essayées. La grille courante contient 16 configurations.
- **Alternatives considérées :** choisir une configuration manuellement ou selon le test.
- **Motif :** évaluer de façon reproductible le nombre d'arbres, leur taille et le nombre d'attributs proposés à chaque séparation; le bootstrap et l'OOB sont les concepts de forêt vus au cours (Ch.4). La grille actuelle est plus étroite que les 144 configurations envisagées initialement; ce périmètre réduit doit rester visible lors de l'interprétation.

## ADR-005 — Préférer un modèle simple lorsque les scores sont proches
- **Décision :** identifier les candidats dont la MAE CV est à un écart-type du meilleur score, puis retenir la famille la plus simple selon un ordre fixé dans le code.
- **Alternatives considérées :** choisir systématiquement la plus petite MAE CV, ou favoriser la forêt parce qu'elle est le candidat principal.
- **Motif :** ne pas surinterpréter les écarts avec cinq plis et un jeu de taille limitée; retenir le Random Forest seulement si les résultats le justifient.
- **Résultat actuel :** le Random Forest est retenu par la règle implémentée. Sa MAE CV est 20 264,97 ± 2 767,60 DT; les MAE CV des autres candidats sont plus élevées (KNN : 26 227,69 ± 4 533,27 DT; arbre : 26 063,21 ± 1 708,26 DT; régression linéaire : 28 039,68 ± 2 443,60 DT).

## ADR-006 — Déployer le pipeline complet avec ses limites
- **Décision :** sauvegarder le prétraitement et le modèle ensemble; documenter les catégories observées et la MAE CV; avertir pour les catégories inconnues.
- **Alternatives considérées :** sauvegarder seulement l'estimateur ou produire un point d'accès web.
- **Motif :** garantir que l'inférence utilise les mêmes transformations qu'à l'entraînement et éviter une interface ou une infrastructure hors du besoin actuel.
- **Résultat actuel :** `predict_price` expose les clés françaises, renvoie la MAE CV de 20 264,97 DT et arrondit le prix estimé au 100 DT. Les tests de rechargement, validation, catégorie inconnue, plage et arrondi sont exécutés sur le pipeline courant.
- **Réserve :** le pipeline fonctionne localement, mais l'évaluation recommande « Améliorer d'abord »; le code de prédiction ne signifie pas que le modèle est validé pour un usage commercial.

## ADR-007 — Ne pas déplacer rétroactivement le seuil A1
- **Décision :** conserver dans les résultats présents le seuil de 8 775 DT utilisé par `evaluation.py`; signaler séparément que 15 % de la médiane actuelle (78 000 DT) vaut 11 700 DT.
- **Alternatives considérées :** remplacer le seuil après consultation des métriques du jeu de test ou conserver l'ancien chiffre sans expliquer son origine.
- **Motif :** un critère d'acceptation doit être fixé et validé avant l'évaluation finale. Le nouveau repère de 11 700 DT est une proposition pour un prochain cycle, pas un critère appliqué rétroactivement.
- **Résultat :** le verdict reste « Améliorer d'abord » avec les deux seuils; l'équipe doit valider un critère métier avant la prochaine évaluation.

## ADR-008 — Traiter les annonces récentes comme contrôle complémentaire
- **Décision :** conserver les cinq prédictions récentes dans `mockups/` et `reports/`, séparées du test holdout et des données d'entraînement.
- **Alternatives considérées :** fusionner ces annonces aux données d'entraînement avant leur évaluation, ou présenter cinq résultats comme une mesure de généralisation définitive.
- **Motif :** les URLs vérifiées ne se trouvent pas dans le CSV brut d'entraînement; elles apportent un contrôle sur des annonces récentes sans réentraîner le modèle. Leur petit nombre et leur source unique limitent cependant les conclusions.
- **Résultat :** 5/5 prédictions réussies; MAE 10 460 DT, RMSE 13 691,38 DT, R² 0,5408 et MAPE 32,62 %. Ces chiffres ne remplacent pas le holdout ni la CV.
