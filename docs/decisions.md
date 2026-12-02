# Journal des décisions

## ADR-001 — Garder un jeu de test indépendant
- **Décision :** réserver 25 % des lignes au test final avec `random_state=42`; n'utiliser que l'entraînement pour la comparaison et le réglage.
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
- **Décision :** rechercher les hyperparamètres de la forêt par grille sur CV à cinq plis et rapporter son score OOB; sauvegarder toutes les configurations essayées.
- **Alternatives considérées :** choisir une configuration manuellement ou selon le test.
- **Motif :** évaluer de façon reproductible le nombre d'arbres, leur taille et le nombre d'attributs proposés à chaque séparation; le bootstrap et l'OOB sont les concepts de forêt vus au cours (Ch.4).

## ADR-005 — Préférer un modèle simple lorsque les scores sont proches
- **Décision :** identifier les candidats dont la MAE CV est à un écart-type du meilleur score, puis retenir la famille la plus simple selon un ordre fixé dans le code.
- **Alternatives considérées :** choisir systématiquement la plus petite MAE CV, ou favoriser la forêt parce qu'elle est le candidat principal.
- **Motif :** ne pas surinterpréter de petits écarts avec cinq plis et un jeu minuscule; retenir le Random Forest seulement si les résultats le justifient.
- **Résultat :** KNN (`k=2`) est retenu; sa MAE CV est 12 598,33 ± 5 505,31 DT, contre 17 485,17 ± 3 582,03 DT pour le Random Forest.

## ADR-006 — Déployer le pipeline complet avec ses limites
- **Décision :** sauvegarder le prétraitement et le modèle ensemble; documenter les catégories observées et la MAE CV; avertir pour les catégories inconnues.
- **Alternatives considérées :** sauvegarder seulement l'estimateur ou produire un point d'accès web.
- **Motif :** garantir que l'inférence utilise les mêmes transformations qu'à l'entraînement et éviter une interface ou une infrastructure hors du besoin actuel.
- **Réserve :** le pipeline fonctionne localement, mais l'évaluation recommande « Améliorer d'abord »; le code de prédiction ne signifie pas que le modèle est validé pour un usage commercial.
