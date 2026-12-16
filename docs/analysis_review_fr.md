# État du projet et limites

Le projet Olist comprend trois modules : les analyses Python reproductibles dans `traditional_analysis/`, les workflows de rôles dans `agent_system/` et le tableau de bord Streamlit dans `dashboard/`.

## Disponible

- Chargement, jointures et contrôles de qualité des commandes et articles.
- Ventes, classements de produits et d’États, comparaisons entre périodes, segmentation RFM et scénarios arithmétiques de prix/volume.
- Cohortes de réachat à 30/60/90 jours avec suivi complet, effectifs et intervalles de Wilson à 95 %.
- Satisfaction et livraison stratifiées, dénominateurs distincts et notes manquantes.
- Anomalies par État/catégorie, décomposition arithmétique des montants et diagnostics des prévisions historiques.
- Sentiment : TF-IDF, SVM linéaire et régression logistique, avec un test chronologique fondé sur les notes.
- Diagnostic mensuel déterministe ; workflow à six rôles dans un ordre fixe et superviseur qui sélectionne les rôles selon des règles de question et de preuve.
- Interface chinois/français, exports CSV localisés et questions françaises sur le vocabulaire métier pris en charge.
- Mise à jour du 16 décembre 2026 : conversation naturelle via une API Qwen2.5-7B-Instruct résidente sur Colab T4. Le client local envoie seulement des requêtes HTTP ; Python construit le tableau chiffré depuis les preuves MCP. Cinq tours réels ont validé accueil, comparaison mensuelle, relance sur le panier, changement d’État en français et limite sur les bénéfices, sans rechargement du modèle.

La comparaison d’octobre 2018 avec le mois précédent, signalée par l’utilisateur, est désormais refusée localement : le journal s’arrête le 17 octobre et ne contient que quatre commandes non admissibles pour octobre. Aucune valeur n’est inventée et aucun appel au modèle n’est fait. La consigne évite de demander un mois pour la conversation générale ; ce comportement reste à réévaluer avec le GPU.

## Rôles

| Identifiant stable | Rôle | Responsabilité |
|---|---|---|
| `supervisor` | Superviseur | Cadrer, organiser les dépendances, vérifier les références |
| `data` | Ingénieur de données | Vérifier sources, couverture et définitions |
| `sales` | Analyste des ventes | Examiner anomalies et erreurs de prévision |
| `customer` | Analyste clients | Examiner cohortes et réachat |
| `satisfaction` | Analyste satisfaction | Examiner notes, livraison et incertitude |
| `strategy` | Stratège commercial | Proposer des actions sourcées à valider |

Le superviseur utilise des règles explicites et un vocabulaire borné, sans compréhension par LLM. Les preuves sont vérifiées avant les analyses. Les recommandations ne sont pas exécutées. Le workflow séquentiel reste disponible comme référence.

## À développer

Le dialogue et l’API GPU sont opérationnels ; l’intégration réelle des six rôles CrewAI à cette API, l’évaluation de questions plus complexes et l’historique persistant restent à développer. Les définitions CrewAI ne prouvent pas qu’une inférence réelle à six rôles a été exécutée.

Les outils et preuves restent locaux. Le serveur Colab charge le modèle une fois et reste actif ; le dialogue ne crée aucun runtime. Des commandes distinctes démarrent, reconnectent ou arrêtent le service.

## Interprétation statistique

Les ventes d’articles excluent les frais de port et ne sont pas un bénéfice. Les commandes multi-catégories ne s’additionnent pas entre catégories. La segmentation d’inactivité RFM ne prédit pas l’attrition. Le réachat cumulé n’est pas une rétention périodique.

Les analyses complémentaires utilisent un instantané global hors ligne, indépendant des filtres métier du haut. Le diagnostic mensuel possède son propre mois de référence et conserve les filtres d’État et de catégorie. Les problèmes locaux ne doivent pas recevoir une réponse issue d’un résultat global.

Les prévisions partent d’une date historique de 2018 ; ce ne sont pas des prévisions de ventes actuelles. Les intervalles sont calibrés sur validation aux horizons de 1 à 7 jours ; les horizons de 8 à 28 jours restent sans intervalle. Le court test ne valide pas une saisonnalité annuelle. Une association livraison/notes ou une décomposition des montants ne démontre pas de causalité.

Le test de sentiment conserve des étiquettes faibles issues des notes. Les 22 annotations humaines de direction ne constituent pas une référence indépendante complète ; l’intensité n’a pas de modèle prédictif.

Ce texte est une synthèse française de l’état actuel. L’évaluation historique détaillée, avec les correspondances au cours, reste dans `analysis_review.md`.


### Mise à jour : analyse traditionnelle
Les cahiers 01–07 couvrent la qualité et les jointures, les ventes, la segmentation RFM, le réachat, la livraison, la prévision, les anomalies et les scénarios. Le tableau de bord utilise uniquement le sentiment V2 : quelques étiquettes humaines corrigent l’entraînement, mais le test chronologique reste fondé sur les notes. Un test humain indépendant renforcerait cette évaluation. MCP fonctionne localement pour le diagnostic mensuel CrewAI et le dialogue Colab ; la validation GPU des six rôles reste à faire.
