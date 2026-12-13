"""Colab GPU model smoke test; sends only synthetic prompts, never Olist data."""
import json
import time

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CASES = {
    "zh": "请用一句中文说明：订单数是多少？已核实的事实：共有42笔订单。不要添加其他数字。",
    "fr": "Réponds en une phrase en français : combien de commandes ? Le chiffre vérifié est 42. Ne donne aucun autre chiffre.",
}

def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this smoke test.")
    print(f"GPU: {torch.cuda.get_device_name(0)}; model: {MODEL}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda").eval()
    for lang, prompt in CASES.items():
        started = time.monotonic()
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        answer = tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        print(json.dumps({"language": lang, "answer": answer, "seconds": round(time.monotonic()-started, 2)},
                         ensure_ascii=False), flush=True)
        if "42" not in answer:
            raise RuntimeError(f"The {lang} answer did not repeat the verified order count.")

if __name__ == "__main__":
    main()
