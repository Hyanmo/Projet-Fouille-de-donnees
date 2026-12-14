# 数据来源 / Source des données

数据集 / Jeu de données : [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

官方页面的 **Context / Attention / Data Schema** 提供业务背景、订单可包含多个商品及不同卖家履约的提醒，以及表关系图：[官方表关系图](https://i.imgur.com/HRhd2Y0.png)、[官方说明 API](https://www.kaggle.com/api/v1/datasets/view/olistbr/brazilian-ecommerce)。已于 2026-12-14 核对。

本项目使用下面列出的 8 张表，不加载官方的 `olist_geolocation_dataset.csv`，地区分析使用城市与州字段。中文表说明与字段释义是项目整理；本地行数、键唯一性、缺失和连接结果由 [01 数据说明、探查与清洗](../01_data_preparation.ipynb) 实测，清洗与分析筛选规则属于项目口径。

下载并解压到此目录下的 `raw/`，保持原始 CSV 文件名。不要提交原始数据或 ZIP；`source_manifest.json` 保存已有下载的来源和 SHA-256，供核对，不是自动下载器。

Téléchargez et extrayez les CSV dans `raw/`, sans changer leurs noms. Les fichiers bruts et ZIP ne sont pas versionnés. `source_manifest.json` documente la provenance et les empreintes du téléchargement historique.

需要的文件 / Fichiers attendus :

- `olist_customers_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_order_reviews_dataset.csv`
- `olist_orders_dataset.csv`
- `olist_products_dataset.csv`
- `olist_sellers_dataset.csv`
- `product_category_name_translation.csv`

从项目根目录运行 / Depuis la racine :

```bash
traditional_analysis/.venv/bin/python traditional_analysis/run_analysis.py
traditional_analysis/.venv/bin/python traditional_analysis/run_supplement.py
```

提交版复现流程见 `traditional_analysis/README.md`。默认看板不会在后台训练，缺少结果时明确提示。

Pour reproduire la version de soumission, consultez `traditional_analysis/README.md`. Le tableau de bord ne lance pas d’entraînement en arrière-plan.
