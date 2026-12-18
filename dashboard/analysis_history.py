"""Bounded local analytical snapshots. No source-data, model or credential access."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from agent_system.diagnosis import validate_evidence

STORE = Path(__file__).resolve().parent / "outputs/chat/analyses.json"
MAX_BYTES = 2_000_000
MAX_ENTRIES = 20
METRICS = (
    ("sales.current_brl", "销售额", "Ventes", "BRL", None),
    ("sales.current_orders", "订单数", "Commandes", "orders", None),
    ("sales.current_aov_brl", "客单价", "Panier moyen", "BRL/order", "sales.current_orders"),
    ("satisfaction.current_rating", "平均评分", "Note moyenne", "/5", "satisfaction.current_reviewed_orders"),
    ("satisfaction.current_late_rate", "延误率", "Taux de retard", "%", "satisfaction.current_valid_delivery_orders"),
)
SCOPES = ("valid_sales_only", "currency", "revenue", "rating_denominator", "late_rate_denominator")


def verified(evidence):
    json.dumps(evidence, allow_nan=False)
    if evidence.get("schema_version") != "1.0" or evidence.get("validation") != validate_evidence(evidence):
        raise ValueError("Unverified evidence")
    request = evidence["request"]
    from dashboard.chat_store import scope_request
    scope_request(request)
    if evidence["periods"]["current"] != request["month"]:
        raise ValueError("Period mismatch")
    # Explicit finite checks: the upstream conservation validator alone accepts NaN.
    for key in ("sales.current_brl", "sales.previous_brl", "sales.change_brl"):
        if not number(evidence["facts"][key]):
            raise ValueError("Invalid sales")
    return evidence


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def candidate(session):
    if not session.get("snapshot") or not session.get("turns"):
        raise ValueError("No completed analysis")
    if session["turns"][-1][1].get("source") not in {"model", "mcp", "snapshot"}:
        raise ValueError("Incomplete analysis")
    e = verified(session["snapshot"]["evidence"])
    # Strict allowlist: never persist dialogue, MCP traces, paths, clients or settings.
    saved = dict(schema_version=e["schema_version"], request=deepcopy(e["request"]),
                 periods=deepcopy(e["periods"]),
                 data_revision=(hashlib.sha256(json.dumps(session["snapshot"]["stamp"], sort_keys=True).encode()).hexdigest()
                                if session["snapshot"].get("stamp") else None),
                 scope={k: deepcopy(e["scope"].get(k)) for k in SCOPES},
                 facts={k: e["facts"].get(k) for metric in METRICS for k in (metric[0], metric[4]) if k},
                 warnings=bool(e.get("warnings")))
    raw = json.dumps(saved, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    return dict(id=hashlib.sha256(raw).hexdigest(), saved_at=datetime.now(timezone.utc).isoformat(), **saved)


def load():
    if not STORE.exists():
        return []
    if STORE.stat().st_size > MAX_BYTES:
        raise ValueError("History too large")
    payload = json.loads(STORE.read_text(encoding="utf-8"))
    entries = payload["entries"]
    if payload["version"] != 1 or not isinstance(entries, list) or len(entries) > MAX_ENTRIES:
        raise ValueError("Invalid history")
    for entry in entries:
        unsigned = {k: v for k, v in entry.items() if k not in {"id", "saved_at"}}
        digest = hashlib.sha256(json.dumps(unsigned, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if digest != entry["id"] or entry["schema_version"] != "1.0":
            raise ValueError("Damaged history")
        from dashboard.chat_store import scope_request
        scope_request(entry["request"])
        if entry["periods"]["current"] != entry["request"]["month"]:
            raise ValueError("Period mismatch")
        for field in ("scope", "facts"):
            if not isinstance(entry[field], dict):
                raise ValueError("Invalid history fields")
    return entries


def save(session):
    entry = candidate(session)
    entries = load()
    if any(item["id"] == entry["id"] for item in entries):
        return False
    if len(entries) >= MAX_ENTRIES:
        raise ValueError("History full")
    raw = json.dumps(dict(version=1, entries=entries + [entry]), ensure_ascii=False, allow_nan=False).encode()
    if len(raw) > MAX_BYTES:
        raise ValueError("History too large")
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
    return True


def value(entry, metric):
    key, _, _, unit, denominator = metric
    result = entry["facts"].get(key)
    if not number(result):
        return None
    if "BRL" in unit and entry["scope"].get("currency") != "BRL":
        return None  # The evidence keys explicitly encode BRL; never relabel them.
    if key == "sales.current_brl":
        count = entry["facts"].get("sales.current_orders")
        if not number(count) or count <= 0:
            return None
    expected = {"satisfaction.current_rating": ("rating_denominator", "有评分订单"),
                "satisfaction.current_late_rate": ("late_rate_denominator", "valid_delivery订单")}
    if key in expected:
        field, definition = expected[key]
        if entry["scope"].get(field) != definition:
            return None
    if denominator:
        count = entry["facts"].get(denominator)
        if not number(count) or count <= 0:
            return None
    return result


def same_basis(left, right):
    return (left["schema_version"] == right["schema_version"]
            and left.get("data_revision") is not None and left.get("data_revision") == right.get("data_revision")
            and all(left["scope"].get(k) is not None and left["scope"].get(k) == right["scope"].get(k) for k in SCOPES)
            and all(sorted(left["request"][k]) == sorted(right["request"][k]) for k in ("states", "categories"))
            and not left["warnings"] and not right["warnings"])
