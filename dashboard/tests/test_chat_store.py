"""Local persistence acceptance: synthetic evidence + model double, no GPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest
from agent_system.diagnosis import DiagnosisRequest, build_evidence, validate_evidence
from agent_system.tests.test_diagnosis import fixture
from dashboard import chat_store

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "traditional_analysis/outputs"
CATALOG = dict(months=["2018-05", "2018-06", "2018-07"], states=["SP", "RJ"], categories=["X", "Y"])


class ChatStoreTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.file = self.directory / "last.json"
        store = patch("dashboard.chat_store.STORE", self.file)
        store.start()
        self.addCleanup(store.stop)

    def evidence(self, request):
        orders, items = fixture()
        orders.loc[orders.order_id == "d", "customer_state"] = "SP"
        evidence = build_evidence(orders, items, request)
        evidence["validation"] = validate_evidence(evidence)
        # Fixture is deliberately tiny; UI acceptance exercises complete-month behaviour.
        evidence["warnings"] = []
        return evidence

    def session(self, mode="model"):
        request = DiagnosisRequest("2018-06", ("SP",))
        session = chat_store.new_session(request, mode)
        session["turns"] = [("合成问题", dict(text="合成回答", source="model", model_calls=1, chart=None))]
        session["snapshot"] = dict(key=session["key"], evidence=self.evidence(request), mcp={"calls": []},
                                   stamp=chat_store.data_stamp(self.directory))
        return session

    def test_roundtrip_bounds_redaction_and_data_change(self):
        session = self.session()
        session["turns"] *= 25
        session["turns"][-1] = ("api_key=SECRET_VALUE Bearer SECRET_BEARER", session["turns"][-1][1])
        session["backend"] = object()
        chat_store.save_session(session, self.directory)
        raw = self.file.read_text()
        self.assertNotIn("SECRET_VALUE", raw)
        self.assertNotIn("SECRET_BEARER", raw)
        self.assertNotIn('"backend"', raw)
        self.assertNotIn('"order_id"', raw)
        self.assertNotIn('"customer_unique_id"', raw)
        self.assertEqual(self.file.stat().st_mode & 0o777, 0o600)
        restored = chat_store.load_session(self.directory, CATALOG)
        self.assertEqual(len(restored["turns"]), 20)
        self.assertEqual(restored["snapshot"]["key"], session["key"])
        self.assertEqual(restored["snapshot"]["stamp"], ())
        (self.directory / "orders_prepared.csv").write_text("synthetic changed source")
        restored = chat_store.load_session(self.directory, CATALOG)
        self.assertIsNone(restored["snapshot"])
        self.assertEqual(len(restored["turns"]), 20)

    def test_corruption_and_scope_mismatch_rejected(self):
        self.file.write_text('{bad json')
        with self.assertRaises(ValueError):
            chat_store.load_session(self.directory, CATALOG)
        chat_store.save_session(self.session(), self.directory)
        raw = json.loads(self.file.read_text())
        raw["snapshot"]["evidence"]["request"]["month"] = "2018-07"
        self.file.write_text(json.dumps(raw))
        with self.assertRaises(ValueError):
            chat_store.load_session(self.directory, CATALOG)

    @unittest.skipUnless((OUT / "orders_prepared.csv").exists(), "Requires dashboard outputs")
    def test_single_entry_reopen_followup_new_and_month_change_bilingual(self):
        for lang in ("zh", "fr"):
            with self.subTest(lang=lang):
                self.file.unlink(missing_ok=True)
                backend = Mock(transport="http", trace=dict(model="local-double", device="synthetic"))
                def packets(month, topic="overview"):
                    return [json.dumps(dict(action="monthly", scope=dict(month=month, states=["SP"], categories=[]))),
                            json.dumps(topic), json.dumps(dict(finding_ids=["sales_total"] if topic == "overview" else ["aov_negative"]), ensure_ascii=False)]
                backend.generate.side_effect = packets("2018-06")
                async def synthetic_mcp(request, *args, **kwargs):
                    return self.evidence(request), {"calls": [dict(tool="monthly_diagnosis", parameters=dict(
                        month=request.month, states=list(request.states), categories=list(request.categories)))]}
                with patch("agent_system.conversation.monthly_evidence", side_effect=synthetic_mcp) as mcp, patch(
                    "dashboard.monthly_chat_view.health", return_value={"status": "unreachable"}):
                    def open_app():
                        app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=45).run()
                        app.selectbox(key="ui_language").select(lang).run()
                        app.button(key="bi_assistant").click().run()
                        self.assertFalse(app.exception, [e.message for e in app.exception])
                        return app
                    def ask(app, prompt):
                        app.chat_input(key="monthly_chat_question").set_value(prompt).run()
                        self.assertFalse(app.exception, [e.message for e in app.exception])
                        return app.session_state["monthly_chat"]["turns"][-1][1]
                    app = open_app()
                    app.session_state["chat_model_backend"] = backend
                    answer = ask(app, "Comparez les ventes de 2018-06 à São Paulo" if lang == "fr" else "比较2018-06圣保罗销售额")
                    self.assertIn("50", answer["text"])
                    initial = app.session_state["monthly_chat"]
                    original_bytes = self.file.read_bytes()
                    reopened = open_app()
                    self.assertEqual(self.file.read_bytes(), original_bytes, "Opening must not overwrite saved dialogue")
                    self.assertEqual(reopened.session_state["monthly_chat"]["turns"], [])
                    reopened.button(key="restore_monthly_chat").click().run()
                    self.assertFalse(reopened.exception, [e.message for e in reopened.exception])
                    restored = reopened.session_state["monthly_chat"]
                    self.assertEqual(restored["id"], initial["id"])
                    self.assertEqual(restored["snapshot"]["key"], initial["snapshot"]["key"])
                    self.assertEqual(restored["turns"][0][0], initial["turns"][0][0])
                    self.assertEqual(reopened.multiselect(key="states").value, [])
                    backend.generate.side_effect = packets("2018-06", "aov")
                    reopened.session_state["chat_model_backend"] = backend
                    ask(reopened, "Et le panier moyen ?" if lang == "fr" else "那客单价呢？")
                    self.assertEqual(mcp.call_count, 1, "Restored unchanged evidence should be reused")
                    self.assertEqual(len(reopened.session_state["monthly_chat"]["turns"]), 2)
                    backend.generate.side_effect = packets("2018-07")
                    changed = ask(reopened, "Comparez les ventes de 2018-07" if lang == "fr" else "明确改为2018-07销售额")
                    self.assertEqual(changed["scope"]["month"], "2018-07")
                    self.assertEqual(mcp.call_count, 2)
                    self.assertEqual(reopened.session_state["monthly_chat"]["snapshot"]["evidence"]["facts"]["sales.current_brl"], 1000)
                    self.assertNotEqual(changed["text"], answer["text"])
                    reopened.button(key="new_monthly_chat").click().run()
                    fresh = reopened.session_state["monthly_chat"]
                    self.assertNotEqual(fresh["id"], initial["id"])
                    self.assertEqual(fresh["turns"], [])
                    self.assertIsNone(fresh["snapshot"])
                    backend.generate.side_effect = [json.dumps(dict(action="chat", message="Bonjour" if lang == "fr" else "你好"))]
                    ask(reopened, "Bonjour" if lang == "fr" else "你好")
                    sent = backend.generate.call_args.args[0]
                    self.assertFalse(any(initial["turns"][0][0] in item["content"] for item in sent))
                    reopened.selectbox(key="diagnosis_month").select("2018-05").run()
                    self.assertEqual(reopened.session_state["monthly_chat"]["turns"], [])
                    self.assertIsNone(reopened.session_state["monthly_chat"]["snapshot"])
                    self.assertEqual(chat_store.load_session(OUT, dict(CATALOG, categories=[]))["turns"], [])
