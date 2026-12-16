# Olist : analyse commerciale et assistant bilingue

## Objectif et méthode

L'objectif est d'expliquer une variation des ventes à partir de données vérifiables, en français et en chinois, et de proposer des vérifications plutôt que d'inventer une cause. Le projet sépare la préparation statistique, les outils MCP locaux en lecture seule et l'interface Streamlit. Le [sujet d'origine](../Projet%20-%20Fouille%20de%20donn%C3%A9es.ipynb) reste inchangé.

Les notebooks 01–07 partent des tables sources. La jointure directe des lignes d’articles, des paiements et des avis multipliait certaines lignes ; agréger les paiements et les avis au niveau commande empêche qu'une commande à plusieurs lignes soit comptée plusieurs fois. L'exploration des avis en portugais examine aussi les doublons, la longueur, le vocabulaire du seul ensemble d’entraînement et les négations avant de choisir la représentation du texte.

## Résultats

| Analyse | Résultat et interprétation |
|---|---|
| Ventes | 96 478 commandes admissibles ; 13 221 498,11 BRL de marchandises hors port. À São Paulo, juin 2018 est inférieur à mai de 84 031,42 BRL. La variation se décompose entre volume et panier moyen sans identifier de cause. |
| Prévision quotidienne | Sur 56 jours de test chronologique, le XGBoost choisi sur validation atteint 5 406,50 BRL de MAE et 19,17 % de WAPE, contre 24,67 % pour le naïf saisonnier à sept jours. Cette comparaison porte sur la période historique, pas sur les ventes d’aujourd'hui. |
| Avis et sentiment V2 | Les avis d’entraînement font dix mots en médiane ; garder les mots présents dans au moins deux avis conserve 97,8 % des occurrences. Le SVM V2 ajusté pour la classe neutre atteint 0,677 de macro-F1 et 0,317 de F1 neutre sur des étiquettes de test dérivées des notes. |
| Paniers | 723 commandes sur 96 478 comprennent plusieurs catégories connues. Le lift d'une paire linge de bain / confort maison passe de 1,23 en découverte à 0,58 en test temporel : pas de recommandation de lot sur cette base. |
| Clients et livraison | Les cohortes de réachat à 30, 60 et 90 jours écartent les clients sans durée de suivi suffisante. Les analyses de livraison et d'évaluation affichent des dénominateurs différents ; la concomitance ne constitue pas un effet causal. |

Sources reproductibles : `sales_summary.csv`, `ml_forecast_metrics.csv`, `retrain_v2/v2_test_metrics.csv` (après entraînement V2), notebooks 01 et 07, et preuve MCP du diagnostic mensuel. Les données brutes, les annotations locales et les sorties ne sont pas incluses dans Git.

## Fonctionnement et évaluation

Le tableau de bord propose des filtres, des graphiques et des relances dans la même session. Le modèle conversationnel et les six rôles CrewAI restent deux parcours distincts. Dans le parcours CrewAI, le superviseur, l'ingénieur de données, les analystes ventes, clientèle et satisfaction et le stratège partagent une preuve contrôlée ; les sept tâches laissent une trace des lectures par rôle. Si la couverture est faible, ou si total mensuel et moyenne quotidienne évoluent dans des sens opposés, le superviseur déclenche une seconde lecture MCP bornée au même périmètre. La revue finale ne publie que des identifiants de constats admissibles, rendus et chiffrés localement en français ou en chinois.

Un clone neuf sur Mac Intel a régénéré les tables Olist, les preuves complémentaires et le SVM V2 (avec les annotations locales existantes). Il a reproduit la variation de São Paulo en chinois et en français et la seconde lecture MCP à la fin de la série. La [démonstration](demo.md) sépare trois niveaux : calcul et dialogue sans GPU avec données Olist, exécution réelle de CrewAI et MCP avec substitut de modèle dans les tests, et inférence GPU optionnelle. Les premiers essais GPU des six rôles ont exposé une attribution causale non étayée en français et une sortie non conforme en chinois. La sélection bornée corrige la publication dans les tests locaux ; la validation bilingue sur GPU doit être confirmée séparément.

## Limites et prochaines étapes

- Pas de marge ni de bénéfice sans coûts ; pas de conclusion causale à partir des comparaisons ou des associations. Un mois incomplet ne démontre ni fermeture ni effondrement.
- Les notes constituent des étiquettes faibles. Constituer un jeu de test annoté indépendamment, avec une attention à la classe neutre.
- Le test de prévision est court et les intervalles sont calibrés uniquement à 1–7 jours sur les données historiques. Étendre l'évaluation par fenêtres temporelles.
- Le dialogue ne persiste pas entre sessions ; élargir les tests de reformulation, puis terminer la validation des six rôles sur un GPU avec des questions bilingues et des preuves clairement séparées des données brutes.
