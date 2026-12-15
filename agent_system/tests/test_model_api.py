import io
import json
import unittest
from unittest.mock import Mock, patch

from agent_system import model_api_server as api
from agent_system.chat_backend import MODEL, WEIGHTS


class Socket:
    def __init__(self, request):
        self.request = request
        self.output = io.BytesIO()

    def makefile(self, *args):
        return io.BytesIO(self.request)

    def sendall(self, value):
        self.output.write(value)


def request(method, path, packet=None, authorized=True):
    body = json.dumps(packet).encode() if packet is not None else b""
    headers = [f"{method} {path} HTTP/1.0", "Host: localhost", f"Content-Length: {len(body)}"]
    if authorized:
        headers.append("Authorization: Bearer test-only")
    socket = Socket(("\r\n".join(headers) + "\r\n\r\n").encode() + body)
    api.Handler(socket, ("127.0.0.1", 1234), Mock())
    head, body = socket.output.getvalue().split(b"\r\n\r\n", 1)
    return int(head.split()[1]), json.loads(body)


class ModelAPITests(unittest.TestCase):
    def test_auth_loading_and_invalid_request_do_not_call_model(self):
        with patch.object(api, "api_key", "test-only"), patch.object(api, "generate") as generate:
            self.assertEqual(request("GET", "/healthz", authorized=False)[0], 401)
            with patch.dict(api.state, status="loading"):
                self.assertEqual(request("POST", "/v1/chat/completions", {})[0], 503)
            with patch.dict(api.state, status="ready"):
                self.assertEqual(request("POST", "/v1/chat/completions", {
                    "model": MODEL, "messages": [{"role": "tool", "content": "execute code"}]
                })[0], 400)
            generate.assert_not_called()

    def test_successive_requests_use_same_resident_model(self):
        result = dict(text="你好", model=MODEL, weights=WEIGHTS, device="Tesla T4")
        packet = dict(model=MODEL, messages=[dict(role="user", content="你好")], max_tokens=50)
        with patch.object(api, "api_key", "test-only"), patch.dict(api.state, status="ready", model_loads=1), \
             patch.object(api, "generate", return_value=result) as generate, \
             patch.object(api, "load_model", side_effect=AssertionError("Never load from an HTTP request")):
            for _ in range(2):
                status, output = request("POST", "/v1/chat/completions", packet)
                self.assertEqual(status, 200)
                self.assertEqual(output["choices"][0]["message"]["content"], "你好")
            self.assertEqual(generate.call_count, 2)
            self.assertEqual(request("GET", "/healthz")[1]["model_loads"], 1)

    def test_start_reuses_ready_service(self):
        from agent_system.model_service import start
        with patch("agent_system.model_service.health", return_value={"status": "ready", "model_loads": 1}), \
             patch("agent_system.model_service.cli_run", side_effect=AssertionError("Do not reprovision")):
            start()


if __name__ == "__main__":
    unittest.main()
