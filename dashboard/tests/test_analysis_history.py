"""Synthetic acceptance through dashboard/app.py; no Olist reads or GPU."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd
from streamlit.testing.v1 import AppTest
from agent_system.diagnosis import DiagnosisRequest, build_evidence, validate_evidence
from agent_system.tests.test_diagnosis import fixture
from dashboard import analysis_history as store, chat_store

ROOT = Path(__file__).resolve().parents[2]


def evidence(month="2018-06", states=("SP",), categories=()):
    orders, items = fixture()
    orders.loc[orders.order_id == "d", "customer_state"] = "SP"
    e = build_evidence(orders, items, DiagnosisRequest(month, states, categories))
    e["validation"] = validate_evidence(e)
    return e


def session(e=None):
    e = e or evidence()
    r = chat_store.scope_request(e["request"])
    s = chat_store.new_session(r, "model")
    s["turns"] = [("synthetic", dict(text="synthetic", source="model", model_calls=1, chart=None))]
    s["snapshot"] = dict(key=s["key"], evidence=e, stamp=[("synthetic", 1, 100)])
    return s


class AnalysisHistoryTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        for target, path in (("dashboard.analysis_history.STORE", self.directory / "analyses.json"),
                             ("dashboard.chat_store.STORE", self.directory / "last.json")):
            p = patch(target, path)
            p.start()
            self.addCleanup(p.stop)

    def test_roundtrip_dedup_validation_bounds_and_corruption(self):
        s = session()
        s["turns"][0][1]["text"] = "token=DO_NOT_PERSIST"
        self.assertTrue(store.save(s))
        self.assertFalse(store.save(s))
        self.assertEqual(len(store.load()), 1)
        self.assertEqual(store.STORE.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("DO_NOT_PERSIST", store.STORE.read_text())
        self.assertNotIn('"order_id"', store.STORE.read_text())
        before = store.STORE.read_bytes()
        with patch.object(store, "MAX_ENTRIES", 1):
            with self.assertRaises(ValueError):
                store.save(session(evidence("2018-07")))
        self.assertEqual(store.STORE.read_bytes(), before)
        bad = deepcopy(s)
        bad["snapshot"]["evidence"]["facts"]["sales.change_brl"] = 999
        with self.assertRaises(ValueError):
            store.save(bad)
        bad = deepcopy(s)
        bad["turns"][-1][1]["source"] = "model_error"
        with self.assertRaises(ValueError):
            store.save(bad)
        payload = json.loads(store.STORE.read_text())
        payload["entries"][0]["facts"]["sales.current_brl"] = 0
        store.STORE.write_text(json.dumps(payload))
        corrupted = store.STORE.read_bytes()
        with self.assertRaises(ValueError):
            store.save(s)
        self.assertEqual(store.STORE.read_bytes(), corrupted)

    def test_missing_units_denominators_and_scope_are_safe(self):
        a = store.candidate(session())
        b = deepcopy(a)
        a["warnings"] = b["warnings"] = False
        self.assertTrue(store.same_basis(a, b))
        b["data_revision"] = None
        self.assertFalse(store.same_basis(a, b))
        b = deepcopy(a)
        b["request"]["states"] = ["RJ"]
        self.assertFalse(store.same_basis(a, b))
        b = deepcopy(a)
        b["scope"]["currency"] = "USD"
        self.assertFalse(store.same_basis(a, b))
        self.assertIsNone(store.value(b, store.METRICS[0]))
        b = deepcopy(a)
        b["scope"]["late_rate_denominator"] = "all_orders"
        self.assertFalse(store.same_basis(a, b))
        b["facts"]["satisfaction.current_valid_delivery_orders"] = 0
        self.assertIsNone(store.value(b, store.METRICS[-1]))
        b["facts"].pop("sales.current_brl")
        self.assertIsNone(store.value(b, store.METRICS[0]))
        b["facts"]["sales.current_brl"] = 0
        self.assertEqual(store.value(b, store.METRICS[0]), 0)
        b["facts"]["sales.current_orders"] = 0
        self.assertIsNone(store.value(b, store.METRICS[0]))
        b["facts"]["satisfaction.current_valid_delivery_orders"] = 1
        b["facts"]["satisfaction.current_late_rate"] = 0
        self.assertIsNone(store.value(b, store.METRICS[-1]), "Unsupported denominator is not relabelled")

    def test_actual_dashboard_entry_bilingual_save_reopen_compare_isolation(self):
        # Replace the dashboard loader itself: even its BI shell sees only synthetic rows.
        orders, items = fixture()
        bounds = orders.iloc[[0, -1]].copy()
        bounds["order_id"] = ["bound-start", "bound-end"]
        bounds["purchase_date"] = pd.to_datetime(["2017-01-01", "2018-07-31"])
        orders = pd.concat([orders, bounds], ignore_index=True)
        backend = Mock(transport="http", trace=dict(model="synthetic", device="none"))

        async def synthetic_mcp(request, *args, **kwargs):
            return evidence(request.month, request.states, request.categories), {"calls": []}

        def forbidden(*args, **kwargs):
            raise AssertionError("Unexpected source/credential access")

        with patch("traditional_analysis.olist_analysis.business_metrics.load_dashboard_data", return_value=(orders, items)), patch(
            "pandas.read_csv", side_effect=forbidden), patch(
            "agent_system.conversation.monthly_evidence", side_effect=synthetic_mcp) as mcp, patch(
            "dashboard.monthly_chat_view.health", return_value={"status": "unreachable"}), patch(
            "dashboard.monthly_chat_view.connection", return_value={}), patch(
            "dashboard.chat_store.connection", return_value={}):
            for lang in ("zh", "fr"):
                with self.subTest(lang=lang):
                    store.STORE.unlink(missing_ok=True)
                    def open_app():
                        app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=30).run()
                        app.selectbox(key="ui_language").select(lang).run()
                        app.button(key="bi_assistant").click().run()
                        self.assertFalse(app.exception, [e.message for e in app.exception])
                        return app
                    def ask(app, month, states, categories):
                        backend.generate.side_effect = [json.dumps(dict(action="monthly", scope=dict(
                            month=month, states=states, categories=categories))), '"overview"',
                            json.dumps(dict(text="Résultat synthétique" if lang == "fr" else "合成结果"))]
                        app.session_state["chat_model_backend"] = backend
                        app.chat_input(key="monthly_chat_question").set_value("Comparez les ventes" if lang == "fr" else "比较销售额").run()
                        self.assertFalse(app.exception, [e.message for e in app.exception])
                        self.assertEqual(app.session_state["monthly_chat"]["turns"][-1][1]["source"], "model")
                    app = open_app()
                    self.assertTrue(app.button(key="save_analysis").disabled)
                    ask(app, "2018-06", ["SP"], ["X"])
                    calls = backend.generate.call_count
                    app.button(key="save_analysis").click().run()
                    self.assertEqual(backend.generate.call_count, calls)
                    first = store.load()[0]
                    app.button(key="new_monthly_chat").click().run()
                    ask(app, "2018-07", ["RJ"], ["Y"])
                    app.button(key="save_analysis").click().run()
                    self.assertEqual(len(store.load()), 2)
                    saved_bytes = store.STORE.read_bytes()
                    calls, mcp_calls = backend.generate.call_count, mcp.call_count
                    reopened = open_app()
                    self.assertEqual(store.STORE.read_bytes(), saved_bytes)
                    ids = [e["id"] for e in store.load()]
                    reopened.multiselect(key="compare_analyses").set_value(ids).run()
                    self.assertFalse(reopened.exception, [e.message for e in reopened.exception])
                    self.assertTrue(reopened.warning)
                    self.assertEqual(len(reopened.metric), 14)  # 4 BI + 5 per snapshot
                    self.assertTrue(any(m.value == "—" for m in reopened.metric))
                    self.assertEqual(reopened.session_state["monthly_chat"]["turns"], [])
                    self.assertIsNone(reopened.session_state["monthly_chat"]["snapshot"])
                    self.assertEqual(backend.generate.call_count, calls)
                    self.assertEqual(mcp.call_count, mcp_calls)
                    artifact_dir = os.getenv("OLIST_HISTORY_EVIDENCE_DIR")
                    if artifact_dir:
                        target = Path(artifact_dir)
                        target.mkdir(parents=True, exist_ok=True)
                        (target / f"ui-{lang}.json").write_text(json.dumps(dict(
                            entry="dashboard/app.py → bi_assistant", language=lang,
                            synthetic_only=True, saved=store.load(),
                            metrics=[dict(label=m.label, value=m.value, delta=m.delta) for m in reopened.metric],
                            captions=[c.value for c in reopened.caption],
                            warnings=[w.value for w in reopened.warning],
                            selected=ids,
                            model_calls_before_compare=calls, model_calls_after_compare=backend.generate.call_count,
                            mcp_calls_before_compare=mcp_calls, mcp_calls_after_compare=mcp.call_count,
                            active_dialogue_turns=len(reopened.session_state["monthly_chat"]["turns"])
                        ), ensure_ascii=False, indent=2), encoding="utf-8")
                    before_corruption = store.STORE.read_bytes()
                    store.STORE.write_text("{broken")
                    reopened.run()
                    self.assertFalse(reopened.exception, [e.message for e in reopened.exception])
                    self.assertTrue(reopened.warning)
                    self.assertEqual(store.STORE.read_text(), "{broken")
                    store.STORE.write_bytes(before_corruption)
                    reopened.run()
                    # Incompatible definitions are surfaced in the actual panel.
                    for field, altered in (("currency", "USD"), ("late_rate_denominator", "all_orders")):
                        changed = evidence("2018-07", ("RJ",), ("Y",))
                        changed["scope"][field] = altered
                        store.save(session(changed))
                        ids = [first["id"], store.load()[-1]["id"]]
                        reopened.multiselect(key="compare_analyses").set_value(ids).run()
                        self.assertFalse(reopened.exception, [e.message for e in reopened.exception])
                        self.assertTrue(reopened.warning)
                        self.assertTrue(any(m.value == "—" for m in reopened.metric))
                    reopened.multiselect(key="states").set_value(["RJ"]).run()
                    reopened.multiselect(key="categories").set_value(["Y"]).run()
                    reopened.selectbox(key="diagnosis_month").select("2018-05").run()
                    self.assertIsNone(reopened.session_state["monthly_chat"]["snapshot"])
                    self.assertEqual(store.load()[0], first)
                    self.assertTrue(reopened.button(key="save_analysis").disabled)
                    self.assertEqual(backend.generate.call_count, calls)
                    self.assertEqual(mcp.call_count, mcp_calls)


if __name__ == "__main__":
    unittest.main()
