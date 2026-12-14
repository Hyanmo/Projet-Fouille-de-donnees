"""Small exact Apriori miner for positive item presence in Olist order baskets."""
from collections import Counter
from itertools import combinations


def apriori(baskets, min_count, *, max_size=3):
    """Count frequent sets up to size three; prune if any subset is infrequent."""
    if type(min_count) is not int or min_count < 1 or max_size not in (1, 2, 3):
        raise ValueError("min_count must be a positive integer; max_size must be 1–3")
    transactions = [tuple(sorted(set(basket))) for basket in baskets]
    counts = Counter((item,) for basket in transactions for item in basket)
    previous = {key: n for key, n in counts.items() if n >= min_count}
    frequent = dict(previous)
    for size in range(2, max_size + 1):
        if not previous:
            break
        allowed = {key[0] for key in frequent if len(key) == 1}
        counts = Counter()
        for basket in transactions:
            for candidate in combinations((item for item in basket if item in allowed), size):
                if all(subset in previous for subset in combinations(candidate, size - 1)):
                    counts[candidate] += 1
        previous = {key: n for key, n in counts.items() if n >= min_count}
        frequent.update(previous)
    return frequent


def _metrics(both, left, right, total):
    return {"count": both, "support": both / total, "confidence": both / left if left else None,
            "lift": (both * total) / (left * right) if left and right else None}


def association_rules(frequent, total):
    """Directed rules, with single-item consequents, from all frequent sets."""
    if total < 1:
        return []
    rules = []
    for itemset, both in sorted(frequent.items()):
        if len(itemset) < 2:
            continue
        for item in itemset:
            consequent = (item,)
            antecedent = tuple(value for value in itemset if value != item)
            rules.append({"antecedent": antecedent, "consequent": consequent,
                          **_metrics(both, frequent[antecedent], frequent[consequent], total)})
    return rules


def verify_rule(baskets, antecedent, consequent):
    """Evaluate an already chosen rule on exactly the provided baskets."""
    a, b = set(antecedent), set(consequent)
    total = left = right = both = 0
    for transaction in baskets:
        basket = set(transaction)
        hit_a, hit_b = a <= basket, b <= basket
        total += 1
        left += hit_a
        right += hit_b
        both += hit_a and hit_b
    return _metrics(both, left, right, total) if total else {
        "count": 0, "support": None, "confidence": None, "lift": None}
