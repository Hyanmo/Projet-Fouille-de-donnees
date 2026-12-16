# Analyse Olist et assistant à six rôles

[Rapport de projet](docs/rapport_final.md) · [Démonstration chinois/français](docs/demo.md) · [Schéma d’architecture](docs/architecture.md)

Conception d’un assistant intelligent multi-agents pour l’analyse et le pilotage des ventes.

[中文](README.md) · Français · [Guide chinois/français](docs/zh_fr_language_switch.md)

Le système analyse les ventes du jeu public Olist dans un tableau de bord Streamlit. L’assistant utilise par défaut Qwen2.5-7B-Instruct sur un GPU Colab T4 pour comprendre les questions et les relances en chinois ou en français. Le modèle sélectionne un périmètre borné ; le MCP local calcule et vérifie les statistiques, puis le modèle les explique. Le parcours CrewAI à six rôles reste distinct ; son intégration à ce GPU reste à réaliser.

Cliquez sur **Assistant IA**, puis demandez par exemple « Comment vont les ventes à São Paulo en juin ? », « Et le panier moyen ? », « Explique plus simplement ». Le modèle reçoit les questions, le dialogue récent, les choix de périmètre et les statistiques agrégées, sans commandes brutes, identifiants clients ni avis. Le modèle rédige l’explication qualitative ; Python construit directement le tableau chiffré à partir des preuves validées pour préserver l’association entre indicateurs et valeurs. Le modèle est chargé une fois par le service résident Colab ; le dialogue envoie uniquement des requêtes HTTP, sans créer de runtime ni relancer un script. Le service reste actif jusqu’à son arrêt explicite. Voir le guide du tableau de bord pour les commandes de démarrage et d’arrêt. Le mode de référence à règles reste disponible dans les options. Les bénéfices, la causalité et les prévisions futures ne sont pas établis par ces preuves mensuelles.

## Organisation

- `traditional_analysis/` : préparation des données, statistiques, prévisions, modèles de sentiment, notebooks et tests.
- `agent_system/` : six rôles, routage du superviseur, outils en lecture seule, vérification des preuves et rapports.
- `dashboard/` : interface interactive chinois/français.
- `docs/` : état du projet et conventions de traduction.

Dépendances : tableau de bord → Agents → analyses. Les résultats générés ne sont pas inclus dans Git.

## Lancement

Depuis la racine (Python 3.11 et Make), exécutez **make setup**. Pour une première reproduction, placez les CSV Olist comme indiqué ci-dessous, puis lancez **make setup-data** et **make data**. Avec des résultats déjà générés, passez directement à **make app**. **make test** vérifie les règles et l’interface bilingue. Le parcours à ordre fixe reste disponible en ligne de commande pour les comparaisons.

Les cahiers 01–07 documentent l’exploration, les prévisions et le sentiment V2. La préparation des données et la prévision restent reproductibles sans annotations. Le modèle V2 requiert des annotations locales : voir la documentation de traditional_analysis.

### Installation manuelle

Depuis la racine, avec Python 3.11 :

```bash
python3.11 -m venv traditional_analysis/.venv
traditional_analysis/.venv/bin/python -m pip install -r traditional_analysis/requirements.txt
python3.11 -m venv dashboard/.venv
dashboard/.venv/bin/python -m pip install -r dashboard/requirements.txt
python3.11 -m venv agent_system/.venv
agent_system/.venv/bin/python -m pip install -r agent_system/requirements.txt
```

La voie de règles utilisée par le tableau de bord n’exige pas l’installation de CrewAI. L’environnement Agent isolé est nécessaire pour la voie CrewAI.

## Données et reproduction

Téléchargez les CSV du [jeu Olist sur Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), placez-les dans `traditional_analysis/data/raw/` et consultez `traditional_analysis/data/README.md` pour les fichiers attendus. Les CSV bruts, archives, résultats, environnements, clés et poids de modèles sont exclus de Git.

```bash
traditional_analysis/.venv/bin/python traditional_analysis/run_analysis.py
traditional_analysis/.venv/bin/python traditional_analysis/run_supplement.py
dashboard/.venv/bin/python -m streamlit run dashboard/app.py --server.address=127.0.0.1
```

Ouvrez `http://127.0.0.1:8501`, puis **语言 / Langue → Français** dans le menu latéral. Les contrôles conservent leurs valeurs lors du changement de langue. Le pipeline de soumission ne dépend pas des anciens essais. Il sélectionne un modèle de prévision et un classifieur de sentiment (TF-IDF, SVM ou régression logistique). Les notes ne constituent pas une annotation humaine indépendante.

Exemple de question : **Quel est le taux de réachat des clients à 30 jours ?** Les règles de routage prennent en charge un vocabulaire français limité et normalisent les accents. Les questions hors périmètre demandent une clarification ou renvoient une limite explicite.

## Limites

Les ventes ne sont pas un bénéfice ; les associations ne démontrent pas de causalité. Les prévisions sont historiques. Les étiquettes de sentiment sont principalement faibles. Les analyses complémentaires globales ne suivent pas les filtres locaux. Les recommandations ne sont pas exécutées.

Les identifiants, schémas JSON, faits et empreintes des sources restent stables. Les archives de recherche et notebooks conservent leur langue d’origine ; l’état français du projet est dans `docs/analysis_review_fr.md`.
