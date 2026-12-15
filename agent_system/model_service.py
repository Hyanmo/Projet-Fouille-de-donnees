"""Start/inspect/stop the resident Colab model API; never called by a chat turn."""
import argparse
import json
import os
from pathlib import Path
import secrets
import shlex
import signal
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen
from uuid import uuid4

from .chat_backend import CONNECTION, MODEL
from .colab_selector import executable

DIRECTORY = CONNECTION.parent
SESSION = "olist-model-api"
REMOTE = "/content/olist_chat_api"


def read_config():
    return json.loads(CONNECTION.read_text()) if CONNECTION.exists() else {}


def save_config(config):
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=DIRECTORY, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(config, stream)
    os.chmod(temporary, 0o600)
    os.replace(temporary, CONNECTION)


def health():
    config = read_config()
    if not config:
        return {"status": "not_configured"}
    try:
        request = Request(config["base_url"].removesuffix("/v1") + "/healthz",
                          headers={"Authorization": "Bearer " + config["api_key"]})
        with urlopen(request, timeout=5) as response:
            return json.load(response)
    except (OSError, ValueError):
        return {"status": "unreachable"}


def cli_run(binary, *args, timeout=90):
    return subprocess.run([binary, *args], check=True, text=True, timeout=timeout,
                          capture_output=True).stdout


def open_tunnel(config, binary):
    pid = config.get("tunnel_pid")
    if pid:
        command = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
        if "127.0.0.1:8011:127.0.0.1:8000" in command and SESSION in command:
            os.kill(pid, signal.SIGTERM)
            time.sleep(.5)
    alias = SESSION + "-" + uuid4().hex[:8]
    control = "/tmp/" + alias + ".sock"
    command = ["ssh", "-N", "-T", "-M", "-S", control,
               "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
               "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
               "-o", "StrictHostKeyChecking=accept-new", "-o", f"HostKeyAlias={alias}",
               "-o", f'UserKnownHostsFile="{DIRECTORY / "known_hosts"}"',
               "-o", "ProxyCommand=" + shlex.join([binary, "ssh", "--proxy-mode", "-s", SESSION]),
               "-L", "127.0.0.1:8011:127.0.0.1:8000", "root@colab-runtime"]
    with (DIRECTORY / "tunnel.log").open("a") as log:
        tunnel = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                  start_new_session=True)
    config.update(tunnel_pid=tunnel.pid, control_socket=control)
    save_config(config)
    print("API tunnel started at http://127.0.0.1:8011/v1; model stays on Colab.", flush=True)


def start():
    current = health()
    if current.get("status") in {"ready", "loading"}:
        print(json.dumps(current, ensure_ascii=False))
        return
    binary = executable()
    if not binary:
        raise RuntimeError("Colab CLI is missing")
    config = read_config()
    if not config:
        config = {"base_url": "http://127.0.0.1:8011/v1", "api_key": secrets.token_urlsafe(32),
                  "model": MODEL, "session": SESSION}
        save_config(config)
    try:
        cli_run(binary, "status", "-s", SESSION)
        print("Reusing the resident Colab runtime", flush=True)
    except subprocess.CalledProcessError:
        print("Allocating the resident T4 runtime", flush=True)
        cli_run(binary, "new", "-s", SESSION, "--gpu", "T4", timeout=180)
    cli_run(binary, "ssh", "-s", SESSION, "--", "mkdir", "-p", REMOTE)
    for name in ("colab_chat_runtime.py", "model_api_server.py"):
        cli_run(binary, "upload", "-s", SESSION, str(Path(__file__).with_name(name)), f"{REMOTE}/{name}")
    # This task-generated secret secures only this API, not a Google/HF account.
    cli_run(binary, "upload", "-s", SESSION, str(CONNECTION), f"{REMOTE}/secret.json")
    bootstrap = f"""set -eu
chmod 600 {REMOTE}/secret.json
if test -f {REMOTE}/server.pid && kill -0 "$(cat {REMOTE}/server.pid)" 2>/dev/null; then
  echo MODEL_API_ALREADY_STARTED
else
  nohup bash -c 'python3 -m pip install -q "transformers>=4.46,<5" "accelerate>=1,<2" "bitsandbytes>=0.45,<1" && exec python3 -u {REMOTE}/model_api_server.py --secret {REMOTE}/secret.json' >{REMOTE}/server.log 2>&1 </dev/null &
  echo $! > {REMOTE}/server.pid
  echo MODEL_API_STARTED
fi
"""
    print(cli_run(binary, "ssh", "-s", SESSION, "--", "bash", "-lc", bootstrap), flush=True)
    # The proxy is a single persistent encrypted connection. Chat requests use HTTP only.
    open_tunnel(config, binary)


def stop():
    config = read_config()
    if not config:
        return
    binary = executable()
    if not binary:
        raise RuntimeError("Colab CLI is missing; cannot confirm runtime release")
    cli_run(binary, "stop", "-s", config["session"])
    pid = config.get("tunnel_pid")
    if pid:
        command = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
        if "127.0.0.1:8011:127.0.0.1:8000" in command and SESSION in command:
            os.kill(pid, signal.SIGTERM)
    print("Resident Colab API stopped", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "status", "stop", "tunnel"))
    args = parser.parse_args()
    if args.action == "start":
        start()
    elif args.action == "stop":
        stop()
    elif args.action == "tunnel":
        open_tunnel(read_config(), executable())
    else:
        print(json.dumps(health(), ensure_ascii=False))
