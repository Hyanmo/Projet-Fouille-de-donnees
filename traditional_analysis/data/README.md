# 数据来源 / Source des données

数据集 / Jeu de données : [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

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

高级调参和 V2 重训见 `traditional_analysis/README.md`。默认看板不会在后台训练，缺少结果时明确提示。

Pour le réglage avancé et le réentraînement V2, consultez `traditional_analysis/README.md`. Le tableau de bord ne lance pas d’entraînement en arrière-plan.
