"""French vocabulary normalization for the existing bounded Chinese rule router.

This is explicit vocabulary matching, not machine translation or LLM reasoning.
The original question remains in run.json; only routing uses the normalized text.
"""
import re
import unicodedata


def normalize_question(question):
    text = ''.join(c for c in unicodedata.normalize('NFD', question.lower())
                   if unicodedata.category(c) != 'Mn').replace('’', "'")
    rules = [
        (r"\b(?:ne\s+|n')?(?:analyse[rz]?|etudie[rz]?|examine[rz]?)\s+pas\b", '不分析'),
        (r'\b(?:sans|pas de|aucune?)\b', '不分析'),
        (r'\b(?:et aussi|mais|et)\b', '；'),
        (r'\b(?:benefices?|profits?|marges?)\b', '利润'),
        (r'\belasticite(?: des prix)?\b', '价格弹性'),
        (r"\b(?:probabilite (?:de |d')?(?:churn|attrition)|risque de churn)\b", '流失概率'),
        (r"\b(?:aujourd'hui|demain|temps reel)\b", '实时'),
        (r'\b(?:sentiments?|texte des commentaires)\b', '情感'),
        (r"\b(?:chiffre d'affaires total|total des ventes|montant total des ventes)\b", '总销售额'),
        (r'\b(?:uniquement|seulement|filtrer|categorie precise|etat precis)\b', '只看'),
        (r"\b(?:dans|pour) (?:la categorie|l'etat|le mois)\b", '筛选'),
        (r'\banalyse (?:globale|complete)\b', '综合分析'),
        (r'\b(?:previsions?|prediction|predictions|backtest|couverture des intervalles)\b', '预测'),
        (r'\b(?:taux de reachat|reachats?|retention|cohortes?|suivi|fidelite)\b', '复购'),
        (r'\bclients?\b', '客户分析'),
        (r'\b(?:livraisons?|logistique|retards?|satisfaction|notes? faibles|mauvaises notes|evaluations?|notes?)\b', '配送'),
        (r'\b(?:qualite des donnees|donnees manquantes|sources?|couverture des donnees|couverture du calendrier)\b', '数据质量'),
        (r'\b(?:baiss\w*|diminution|anomalies?|chute)\b', '下降'),
        (r'\b(?:ventes?|revenus?)\b', '销售'),
        (r'\b(?:conseils?|recommandations?|strategies?|amelior\w*|optimis\w*|actions?)\b', '建议'),
        (r'\b(?:pourquoi|causes?|raisons?|enquet\w*)\b', '为什么'),
        (r'\bjours?\b', '天'),
    ]
    for pattern, replacement in rules:
        text = re.sub(pattern, replacement, text)
    # Put French negation at the start of its clause, as required by the router.
    clauses = re.split(r'([，,。；;！？!?])', text)
    for i in range(0, len(clauses), 2):
        if '不分析' in clauses[i]:
            clauses[i] = '不分析' + clauses[i].replace('不分析', '')
    return ''.join(clauses)
