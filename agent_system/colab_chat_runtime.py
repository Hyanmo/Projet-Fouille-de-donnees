"""Loaded once by the resident Colab API process, without access to local Olist data."""
import os

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

OLIST_CHAT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
OLIST_CHAT_WEIGHTS = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
if not torch.cuda.is_available():
    raise RuntimeError("The chat backend requires a CUDA GPU")
print("Loading Olist conversational model", flush=True)
olist_tokenizer = AutoTokenizer.from_pretrained(OLIST_CHAT_WEIGHTS, token=False, trust_remote_code=False)
olist_config = AutoConfig.from_pretrained(OLIST_CHAT_WEIGHTS, token=False, trust_remote_code=False)
olist_config.quantization_config["bnb_4bit_compute_dtype"] = "float16"
olist_model = AutoModelForCausalLM.from_pretrained(
    OLIST_CHAT_WEIGHTS, token=False, trust_remote_code=False, use_safetensors=True, config=olist_config,
    device_map={"": 0}, torch_dtype=torch.float16,
).eval()


def olist_chat_generate(messages, max_tokens=700):
    messages = list(messages)
    while True:
        inputs = olist_tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(olist_model.device)
        if inputs["input_ids"].shape[-1] <= 12000:
            break
        if len(messages) <= 3:
            raise ValueError("Evidence exceeds the model context budget")
        # Preserve current verified evidence and the question; discard oldest turn pairs.
        del messages[1:3]
    with torch.inference_mode():
        generated = olist_model.generate(
            **inputs, max_new_tokens=max_tokens, do_sample=False,
            pad_token_id=olist_tokenizer.eos_token_id)
    return {"text": olist_tokenizer.decode(
        generated[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip(),
        "model": OLIST_CHAT_MODEL, "weights": OLIST_CHAT_WEIGHTS,
        "device": torch.cuda.get_device_name(0)}


print("OLIST_CHAT_READY", flush=True)
