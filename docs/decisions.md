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

## ADR-004 — Régler les candidats par CV et OOB
- **Décision :** rechercher les hyperparamètres de KNN, de l'arbre et de la forêt par grille sur CV à cinq plis; sauvegarder les configurations KNN et RF et rapporter le score OOB de la forêt. La grille RF contient 16 configurations; KNN teste k = 2, 3, 5, 6, 9, 12 et 19.
- **Alternatives considérées :** choisir une configuration manuellement ou selon le test.
- **Motif :** évaluer de façon reproductible le nombre d'arbres, leur taille et le nombre d'attributs proposés à chaque séparation; le bootstrap et l'OOB sont les concepts de forêt vus au cours (Ch.4). La grille actuelle est plus étroite que les 144 configurations envisagées initialement; ce périmètre réduit doit rester visible lors de l'interprétation.
- **Résultat KNN :** k=19 obtient une MAE CV de 27 301,10 ± 5 046,00 DT; le meilleur candidat KNN reste k=5 à 26 227,69 ± 4 533,27 DT. La sélection du Random Forest ne change pas.

## ADR-005 — Préférer un modèle simple lorsque les scores sont proches
- **Décision :** identifier les candidats dont la MAE CV est à un écart-type du meilleur score, puis retenir la famille la plus simple selon un ordre fixé dans le code.
- **Alternatives considérées :** choisir systématiquement la plus petite MAE CV, ou favoriser la forêt parce qu'elle est le candidat principal.
- **Motif :** ne pas surinterpréter les écarts avec cinq plis et un jeu de taille limitée; retenir le Random Forest seulement si les résultats le justifient.
- **Résultat actuel :** le Random Forest est retenu par la règle implémentée. Sa MAE CV est 20 264,97 ± 2 767,60 DT; les MAE CV des autres candidats sont plus élevées (KNN : 26 227,69 ± 4 533,27 DT; arbre : 26 063,21 ± 1 708,26 DT; régression linéaire : 28 039,68 ± 2 443,60 DT).

## ADR-006 — Déployer le pipeline complet avec vérification d'intégrité
- **Décision :** sauvegarder le prétraitement et le modèle ensemble; documenter les catégories et plages numériques observées; vérifier l'empreinte SHA-256, la classe et les hyperparamètres du pipeline; avertir pour les entrées hors domaine.
- **Alternatives considérées :** sauvegarder seulement l'estimateur ou produire un point d'accès web.
- **Motif :** garantir que l'inférence utilise les mêmes transformations qu'à l'entraînement et éviter une interface ou une infrastructure hors du besoin actuel.
- **Résultat actuel :** `predict_price` expose les clés françaises, renvoie la MAE CV de 20 264,97 DT comme référence historique (pas un intervalle garanti) et arrondit au 100 DT. Les plages numériques d'entraînement sont sauvegardées dans la fiche modèle; les valeurs inhabituelles valides déclenchent un avertissement, pas un rejet.
- **Réserve :** le pipeline fonctionne localement, mais l'évaluation recommande « Améliorer d'abord »; le code de prédiction ne signifie pas que le modèle est validé pour un usage commercial.

## ADR-007 — Configurer A1 sans utiliser la référence du holdout
- **Décision :** centraliser `MAX_RELATIVE_MAE=0,15` et la médiane de référence dans `evaluation_criteria.json`. Utiliser provisoirement la médiane de l'entraînement seul (75 500 DT), soit un seuil de 11 325 DT; laisser le statut en attente d'approbation.
- **Alternatives considérées :** conserver le seuil historique de 8 775 DT ou utiliser la médiane globale de 78 000 DT, qui comprend les observations réservées au holdout.
- **Motif :** le seuil de 11 325 DT découle exclusivement de l'entraînement (split déterministe 372/125), ce qui évite d'utiliser les cibles du test pour définir A1. Le seuil est une règle de projet, pas une norme universelle; le choix métier revient à l'équipe.
- **Résultat :** la MAE CV de 20 264,97 DT et la MAE holdout enregistrée de 21 209,13 DT dépassent le seuil. Acceptation non atteinte; prototype démontrable avec avertissements.

## ADR-009 — Ne pas réévaluer le holdout enregistré
- **Décision :** protéger le résultat existant contre une seconde évaluation. `evaluation.py` refuse le mode normal si `data/resultats_modeles.csv` existe; `--classify-saved-baseline` ne fait que classer les métriques sauvegardées.
- **Alternatives considérées :** relancer les prédictions sur le même split ou remplacer le CSV précédent par les résultats du pipeline réentraîné.
- **Motif :** préserver l'indépendance du holdout et son résultat historique. Une prochaine évaluation complète exige un holdout neuf et un critère défini en amont (Ch.2).
- **Résultat :** les valeurs MAE/RMSE/R² du holdout restent inchangées; l'état A1 et le statut de démonstration sont explicites et distincts.

## ADR-008 — Traiter les annonces récentes comme contrôle complémentaire
- **Décision :** conserver les cinq prédictions récentes dans `mockups/` et `reports/`, séparées du test holdout et des données d'entraînement.
- **Alternatives considérées :** fusionner ces annonces aux données d'entraînement avant leur évaluation, ou présenter cinq résultats comme une mesure de généralisation définitive.
- **Motif :** les URLs vérifiées ne se trouvent pas dans le CSV brut d'entraînement; elles apportent un contrôle sur des annonces récentes sans réentraîner le modèle. Leur petit nombre et leur source unique limitent cependant les conclusions.
- **Résultat :** 5/5 prédictions réussies; MAE 10 460 DT, RMSE 13 691,38 DT, R² 0,5408 et MAPE 32,62 %. Ces chiffres ne remplacent pas le holdout ni la CV.

## ADR-010 — Attribuer chaque résultat au pipeline exact
- **Décision :** conserver le SHA-256 du pipeline avec le holdout historique et chaque prédiction d'annonce récente. Recalculer les mockups locaux lorsque leur empreinte est ancienne et refuser les rapports qui mélangent plusieurs versions.
- **Alternatives considérées :** réutiliser toute prédiction enregistrée sans vérifier sa version ou supprimer manuellement les anciens mockups après chaque entraînement.
- **Motif :** rendre les résultats historiques auditables et éviter de présenter des prédictions d'un ancien modèle comme celles du modèle courant.
- **Résultat :** le holdout historique est attribué à son empreinte d'origine; les cinq mockups existants sont recalculés hors ligne et le rapport identifie l'artefact utilisé.
