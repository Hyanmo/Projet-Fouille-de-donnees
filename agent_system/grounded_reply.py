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


PROMPTS = {
    "zh": "根据已核实的事实：订单量减少，同时客单价下降。用一句中文指出销售下滑的两个组成因素。用自己的话回答，不写数字，不推断因果，不要复述要求。",
    "fr": "Faits vérifiés : le volume de commandes et le panier moyen ont tous deux diminué. En une phrase en français, décris ces deux composantes du recul des ventes. Ne donne aucun chiffre, n'invente aucune cause.",
}
SYNTHETIC = {
    "direction": "decline", "periods": {"previous": "2018-05", "current": "2018-06"},
    "facts": {"sales.previous_brl": 2000, "sales.current_brl": 1000,
              "sales.change_brl": -1000, "sales.change_rate": -.5},
}


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    print(f"GPU: {torch.cuda.get_device_name(0)}; model: {MODEL}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda").eval()
    errors = []
    for language, prompt in PROMPTS.items():
        started = time.monotonic()
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        answer = tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:],
                                  skip_special_tokens=True).strip()
        try:
            validate_explanation(answer, language)
            concepts = ("订单", "客单价") if language == "zh" else ("command", "panier moyen")
            if not all(word in answer.casefold() for word in concepts):
                raise ValueError("Model omitted a supplied component")
        except ValueError as exc:
            errors.append(f"{language}: {exc}")
        print(json.dumps({"language": language, "model_explanation": answer,
                          "python_facts": sales_summary(SYNTHETIC, language),
                          "seconds": round(time.monotonic() - started, 2)},
                         ensure_ascii=False), flush=True)
    if errors:
        raise RuntimeError("; ".join(errors))


if __name__ == "__main__":
    main()
