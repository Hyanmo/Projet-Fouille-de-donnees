"""One bounded, local conversation checkpoint; never serialize Streamlit state."""
import json
import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4

from agent_system.chat_backend import connection
from agent_system.diagnosis import DiagnosisRequest, validate_evidence
from agent_system.monthly_chat import request_key

STORE = Path(__file__).resolve().parent / "outputs" / "chat" / "last.json"
MAX_BYTES = 1_000_000
ANSWER_FIELDS = {"text", "source", "reason", "model_calls", "mcp", "chart", "gpu", "facts", "scope", "topics", "processing_trace"}
EVIDENCE_FIELDS = {"schema_version", "request", "question", "direction", "periods", "scope", "facts",
                   "decomposition", "warnings", "limits", "sources", "validation"}


def data_stamp(outputs):
    return tuple((name, (Path(outputs) / name).stat().st_mtime_ns, (Path(outputs) / name).stat().st_size)
                 for name in ("orders_prepared.csv", "items_prepared.csv") if (Path(outputs) / name).exists())


def scope_request(scope):
    return DiagnosisRequest(scope["month"], tuple(scope["states"]), tuple(scope["categories"]))


def new_session(request, mode):
    return dict(id=uuid4().hex, key=request_key(request), mode=mode, turns=[], snapshot=None,
                request=dict(month=request.month, states=list(request.states), categories=list(request.categories)))


def active_scope(session):
    snapshot = session.get("snapshot")
    if snapshot:
        return snapshot["evidence"]["request"]
    for _, answer in reversed(session["turns"]):
        if answer.get("scope"):
            return answer["scope"]
    return session["request"]


def _scrub(value, secret):
    if isinstance(value, dict):
        return {k: _scrub(v, secret) for k, v in value.items()
                if k.lower() not in {"api_key", "token", "access_token", "refresh_token", "authorization", "password"}}
    if isinstance(value, (tuple, list)):
        return [_scrub(v, secret) for v in value]
    if isinstance(value, str):
        if secret:
            value = value.replace(secret, "[REDACTED]")
        value = re.sub(r"(?i)Bearer\s+\S+", "Bearer [REDACTED]", value)
        return re.sub(r'''(?i)((?:api_key|access_token|refresh_token|password|token)\s*[:=]\s*)[^\s,;}]+''',
                      r"\1[REDACTED]", value)
    return value


def save_session(session, outputs):
    snapshot = session.get("snapshot")
    if snapshot:
        snapshot = {k: snapshot[k] for k in ("key", "mcp", "stamp") if k in snapshot}
        snapshot["evidence"] = {k: v for k, v in session["snapshot"]["evidence"].items() if k in EVIDENCE_FIELDS}
    payload = dict(version=1, id=session["id"], mode=session["mode"], request=active_scope(session),
                   turns=[(q, {k: v for k, v in a.items() if k in ANSWER_FIELDS}) for q, a in session["turns"][-20:]],
                   snapshot=snapshot, stamp=data_stamp(outputs))
    raw = json.dumps(_scrub(payload, connection().get("api_key")), ensure_ascii=False, allow_nan=False).encode()
    if len(raw) > MAX_BYTES:
        raise ValueError("Conversation checkpoint too large")
    STORE.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=STORE.parent, delete=False) as stream:
            temporary = Path(stream.name)
            os.chmod(temporary, 0o600)
            stream.write(raw)
        os.replace(temporary, STORE)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def load_session(outputs, catalog):
    """Reject damaged checkpoints and discard reusable evidence after a data change."""
    if not STORE.exists():
        return None
    if STORE.stat().st_size > MAX_BYTES:
        raise ValueError("Conversation checkpoint too large")
    saved = json.loads(STORE.read_text(encoding="utf-8"))
    if saved["version"] != 1 or saved["mode"] not in {"model", "rules"}:
        raise ValueError("Unsupported checkpoint")
    request = scope_request(saved["request"])
    if (request.month not in catalog["months"] or set(request.states) - set(catalog["states"])
            or set(request.categories) - set(catalog["categories"])):
        raise ValueError("Saved scope outside current catalog")
    if not isinstance(saved["turns"], list) or len(saved["turns"]) > 20:
        raise ValueError("Invalid dialogue")
    for question, answer in saved["turns"]:
        if not isinstance(question, str) or not isinstance(answer["text"], str) or answer["source"] not in {
            "mcp", "snapshot", "guard", "gpu", "gpu_abstained", "gpu_unavailable", "model", "model_error"}:
            raise ValueError("Invalid turn")
        for field in ("model_calls", "chart"):
            if field not in answer:
                raise ValueError("Incomplete turn")
    session = new_session(request, saved["mode"])
    session.update(id=saved["id"], turns=saved["turns"])
    snapshot = saved["snapshot"]
    if snapshot:
        e = snapshot["evidence"]
        verified = validate_evidence(e)
        if e["validation"] != verified or e["request"] != saved["request"]:
            raise ValueError("Saved evidence scope or validation mismatch")
        snapshot["key"] = (snapshot["key"][0], tuple(snapshot["key"][1]), tuple(snapshot["key"][2]))
        if snapshot["key"] != request_key(request):
            raise ValueError("Saved snapshot scope mismatch")
        if "stamp" in snapshot:
            snapshot["stamp"] = tuple(tuple(row) for row in snapshot["stamp"])
        if tuple(tuple(row) for row in saved["stamp"]) == data_stamp(outputs):
            session["snapshot"] = snapshot
    return session
