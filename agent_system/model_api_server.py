"""Loopback-only OpenAI-compatible HTTP service; deploy beside colab_chat_runtime.py."""
import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import uuid

MODEL = "Qwen/Qwen2.5-7B-Instruct"
state = {"status": "loading", "model": MODEL, "model_loads": 0}
generation_lock = threading.Lock()
generate = None
api_key = None


def load_model():
    global generate
    try:
        import colab_chat_runtime as runtime
        generate = runtime.olist_chat_generate
        state.update(status="ready", model_loads=1,
                     device=runtime.torch.cuda.get_device_name(0), weights=runtime.OLIST_CHAT_WEIGHTS)
    except Exception:
        import traceback
        traceback.print_exc()
        state["status"] = "error"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Do not log questions or authorization headers.

    def send_json(self, status, value):
        raw = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def authorized(self):
        return hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + api_key)

    def do_GET(self):
        if not self.authorized():
            return self.send_json(401, {"error": "unauthorized"})
        if self.path == "/healthz":
            return self.send_json(200, state)
        if self.path == "/v1/models":
            return self.send_json(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})
        self.send_json(404, {"error": "not_found"})

    def do_POST(self):
        if not self.authorized():
            return self.send_json(401, {"error": "unauthorized"})
        if self.path != "/v1/chat/completions":
            return self.send_json(404, {"error": "not_found"})
        if state["status"] != "ready":
            return self.send_json(503, {"error": "model_" + state["status"]})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 196608:
                raise ValueError("Body too large")
            packet = json.loads(self.rfile.read(length))
            messages, tokens = packet["messages"], packet.get("max_tokens", 700)
            if (packet.get("model") != MODEL or type(tokens) is not int or not 1 <= tokens <= 1200
                    or not isinstance(messages, list) or not 1 <= len(messages) <= 24):
                raise ValueError("Invalid request")
            if any(not isinstance(m, dict) or m.get("role") not in {"system", "user", "assistant"}
                   or not isinstance(m.get("content"), str) for m in messages):
                raise ValueError("Invalid messages")
            if sum(len(m["content"]) for m in messages) > 60000:
                raise ValueError("Messages too long")
        except (ValueError, KeyError, TypeError):
            return self.send_json(400, {"error": "invalid_request"})
        if not generation_lock.acquire(timeout=10):
            return self.send_json(429, {"error": "model_busy"})
        try:
            output = generate(messages, max_tokens=tokens)
            self.send_json(200, {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion",
                                "created": int(time.time()), **{k: output[k] for k in ("model", "device", "weights")},
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": output["text"]},
                                             "finish_reason": "stop"}]})
        except Exception:
            self.send_json(500, {"error": "inference_failed"})
        finally:
            generation_lock.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--secret", required=True)
    args = parser.parse_args()
    api_key = json.loads(Path(args.secret).read_text())["api_key"]
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    threading.Thread(target=load_model, daemon=True).start()
    print("OLIST_API_LISTENING 127.0.0.1:8000", flush=True)
    server.serve_forever()
