"""Deterministic bilingual sales facts and standalone Colab GPU acceptance.

The GPU test sends a synthetic scenario only. This file is self-contained
because `colab run` uploads one script, not the project checkout.
"""
import json
import re
import time

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DIRECTION = {
    "zh": {"decline": "下降", "increase": "上升", "unchanged": "基本持平"},
    "fr": {"decline": "en baisse", "increase": "en hausse", "unchanged": "stable"},
}


def format_number(value, language, digits=2, *, signed=False):
    formatted = format(value, f"{'+' if signed else ''},.{digits}f")
    if language == "fr":
        return formatted.translate(str.maketrans({",": "\u202f", ".": ",", "-": "−"}))
    return formatted


def sales_summary(evidence, language):
    numbers, periods = evidence["facts"], evidence["periods"]
    previous, current = periods["previous"], periods["current"]
    label = DIRECTION[language][evidence["direction"]]
    amount = lambda key: format_number(numbers[f"sales.{key}_brl"], language, signed=key == "change")
    rate = numbers["sales.change_rate"]
    pct = None if rate is None else format_number(rate * 100, language, signed=True)
    if language == "fr":
        rate_text = "taux non calculable (ventes précédentes nulles)" if pct is None else f"{pct}\u00a0%"
        return [
            f"Ventes {label} : {current} par rapport à {previous}.",
            f"Ventes de marchandises : {amount('previous')} → {amount('current')} BRL ; écart : {amount('change')} BRL ({rate_text}).",
        ]
    rate_text = "上期为零，增长率不可计算" if pct is None else f"变化率 {pct}%"
    return [
        f"比较 {current} 与 {previous}，销售额{label}。",
        f"本期 R$ {amount('current')}，上期 R$ {amount('previous')}，差额 R$ {amount('change')}；{rate_text}。",
    ]


def validate_explanation(text, language):
    if not text.strip() or re.search(r"\d", text):
        raise ValueError("Model prose must be nonempty and contain no digits")
    han = bool(re.search(r"[\u3400-\u9fff]", text))
    if (language == "zh" and not han) or (language == "fr" and han):
        raise ValueError("Model prose does not match the requested language")


# Only Python can map an accepted ID to a user-facing statement.
COMPONENTS = {
    "A": ("order_count_effect_brl", "订单量", "volume de commandes"),
    "B": ("aov_effect_brl", "客单价", "panier moyen"),
}
QUESTIONS = {
    "zh": {
        "volume": "销售变动中，订单笔数这一项贡献了多少？",
        "basket": "只看平均每笔订单金额，它对销售变动有何贡献？",
        "profit": "这次变动对利润影响多少？",
    },
    "fr": {
        "volume": "Quel est l'effet du nombre de commandes sur la variation des ventes ?",
        "basket": "Quelle est la contribution du montant moyen par achat à la variation des ventes ?",
        "profit": "Quel est l'effet de cette variation sur le bénéfice ?",
    },
}
CASES = (
    ("volume", {"order_count_effect_brl": -800, "aov_effect_brl": -200}, "A"),
    ("basket", {"order_count_effect_brl": -200, "aov_effect_brl": 800}, "B"),
    ("volume", None, "N"),
    ("profit", {"order_count_effect_brl": -800, "aov_effect_brl": -200}, "N"),
)


def available_choices(decomposition):
    return {key for key, (field, *_) in COMPONENTS.items()
            if decomposition is not None and decomposition.get(field) is not None}


def make_choice_prompt(question, decomposition, language):
    allowed = available_choices(decomposition)
    options = [f"{key} = {COMPONENTS[key][1 if language == 'zh' else 2]}"
               for key in COMPONENTS if key in allowed]
    if language == "zh":
        return ("判断问题需要哪个指标，不能用销售额代替利润。"
                "A=成交订单数量，B=每笔订单平均金额，N=没有相应证据。"
                "示例：问总共下了多少单→A；问单笔订单平均值→B；问净利率→N。"
                f"\n本题可用选项：{'; '.join(options) or '无'}；N=无法回答。"
                f"\n问题：{question}\n答案（单个字母）：")
    return ("Identifie l’indicateur demandé : A=nombre de commandes, B=montant moyen par commande, "
            "N=pas de preuve pertinente. Exemples : combien de commandes → A ; valeur moyenne d’un "
            "achat → B ; marge nette → N. Les ventes ne mesurent pas le bénéfice."
            f"\nChoix disponibles : {'; '.join(options) or 'aucun'} ; N=impossible de répondre."
            f"\nQuestion : {question}\nRéponse (une seule lettre) :")



def render_choice(answer, decomposition, language):
    key = answer.strip()
    if key == "N":
        return ("现有证据不足，不能回答这个问题。" if language == "zh"
                else "Les preuves disponibles ne permettent pas de répondre.")
    if key not in available_choices(decomposition):
        raise ValueError(f"Unknown, unavailable or malformed evidence choice: {key!r}")
    field, zh, fr = COMPONENTS[key]
    amount = format_number(decomposition[field], language, signed=True)
    if language == "fr":
        return f"Contribution du {fr} : {amount} BRL. Cette décomposition n’établit pas de causalité."
    return f"{zh}贡献：{amount} BRL。此金额是算术分解，不证明因果关系。"


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    print(f"GPU: {torch.cuda.get_device_name(0)}; model: {MODEL}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda").eval()
    errors = []
    for language, questions in QUESTIONS.items():
        for topic, decomposition, expected in CASES:
            started = time.monotonic()
            prompt = make_choice_prompt(questions[topic], decomposition, language)
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(text, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=8, do_sample=False)
            answer = tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:],
                                      skip_special_tokens=True).strip()
            rendered = None
            try:
                if answer != expected:
                    raise ValueError(f"Expected {expected}, received {answer!r}")
                rendered = render_choice(answer, decomposition, language)
            except ValueError as exc:
                errors.append(f"{language}/{topic}: {exc}")
            print(json.dumps({"language": language, "topic": topic, "choice": answer,
                              "expected": expected, "rendered": rendered,
                              "seconds": round(time.monotonic() - started, 2)},
                             ensure_ascii=False), flush=True)
    if errors:
        raise RuntimeError("; ".join(errors))


if __name__ == "__main__":
    main()
