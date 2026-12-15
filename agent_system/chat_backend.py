"""HTTP client only. GPU provisioning and model loading belong to model_service."""
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL = "Qwen/Qwen2.5-7B-Instruct"
WEIGHTS = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
CONNECTION = Path(__file__).with_name("outputs") / "chat_service" / "connection.json"


class ChatUnavailable(RuntimeError):
    pass


def connection():
    try:
        saved = json.loads(CONNECTION.read_text()) if CONNECTION.exists() else {}
        return {"base_url": os.getenv("OLIST_CHAT_BASE_URL") or saved.get("base_url"),
                "api_key": os.getenv("OLIST_CHAT_API_KEY") or saved.get("api_key"),
                "model": os.getenv("OLIST_CHAT_MODEL") or saved.get("model", MODEL)}
    except (OSError, ValueError):
        return {}


class ModelClient:
    """Send OpenAI-compatible requests to an already-running model service."""

    transport = "http"

    def __init__(self):
        self.trace = None

    def generate(self, messages, *, max_tokens=700):
        self.trace = None
        config = connection()
        if not config.get("base_url") or not config.get("api_key"):
            raise ChatUnavailable("Model API has not been configured")
        payload = json.dumps({"model": config["model"], "messages": messages,
                              "max_tokens": max_tokens, "temperature": 0}, ensure_ascii=False).encode()
        request = Request(config["base_url"].rstrip("/") + "/chat/completions", data=payload,
                          headers={"Content-Type": "application/json", "Authorization": "Bearer " + config["api_key"]})
        try:
            with urlopen(request, timeout=120) as response:
                result = json.load(response)
            text = result["choices"][0]["message"]["content"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Missing model text")
            self.trace = {"model": result.get("model", config["model"]),
                          "device": result.get("device", "API"), "weights": result.get("weights"),
                          "transport": "http"}
            return text
        except HTTPError as exc:
            reason = "busy" if exc.code == 429 else "unavailable"
            if exc.code == 503:
                try:
                    if json.load(exc).get("error") == "model_loading":
                        reason = "loading"
                except (ValueError, AttributeError):
                    pass
            raise ChatUnavailable(reason) from exc
        except (URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise ChatUnavailable("Model HTTP API did not return a valid response") from exc
