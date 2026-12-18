from pathlib import Path
import unittest
import json
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory

from streamlit.testing.v1 import AppTest
from agent_system.monthly_chat import route

ROOT = Path(__file__).resolve().parents[2]


class MonthlyChatTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = patch("dashboard.chat_store.STORE", Path(directory.name) / "last.json")
        self.store.start()
        self.addCleanup(self.store.stop)

    @unittest.skipUnless((ROOT / "traditional_analysis/outputs/orders_prepared.csv").exists(),
                         "Requires generated Olist data")
    def test_default_model_mode_and_natural_scope_with_real_mcp(self):
        app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=45).run()
        app.button(key="bi_assistant").click().run()
        self.assertEqual(app.selectbox(key="assistant_backend").value, "model")
        backend = Mock(transport="http", trace=dict(model="test-double", device="test"))
        backend.generate.side_effect = [
            json.dumps(dict(action="monthly", scope=dict(month="2018-06", states=["SP"], categories=[]))),
            "overview",
            json.dumps(dict(finding_ids=["sales_total"])),
            json.dumps(dict(action="chat", message="当然，我可以讲得更直白一些。")),
        ]
        app.session_state["chat_model_backend"] = backend
        app.chat_input(key="monthly_chat_question").set_value("帮我看看六月圣保罗卖得咋样").run()
        self.assertFalse(app.exception, [e.message for e in app.exception])
        first = app.session_state["monthly_chat"]["turns"][-1][1]
        self.assertEqual(first["source"], "model")
        self.assertIn("-84,031.42", first["text"])
        self.assertEqual(first["mcp"]["calls"][0]["parameters"]["states"], ["SP"])
        self.assertEqual(app.multiselect(key="states").value, [])
        app.chat_input(key="monthly_chat_question").set_value("讲得简单点").run()
        self.assertFalse(app.exception)
        messages = backend.generate.call_args.args[0]
        self.assertIn("帮我看看六月圣保罗", messages[1]["content"])
        self.assertEqual(len(app.session_state["monthly_chat"]["turns"]), 2)

    def test_strict_scope_and_unsupported_metrics(self):
        for question, intent in [
            ("比较这个月的销售额", "summary"), ("Compare les ventes de ce mois", "summary"),
            ("那客单价呢？", "B"), ("Et le panier moyen ?", "B"),
            ("订单笔数贡献了多少？", "A"), ("Et le nombre de commandes ?", "A"),
            ("Compare les ventes de ce mois à Rio", "scope"),
            ("比较这个月的销售额以及预测", "scope"),
            ("订单量导致下滑了吗？", "causality"),
            ("Le délai a-t-il causé la baisse ?", "causality"),
            ("那利润呢？", "profit"), ("Quelle est la marge ?", "profit"),
        ]:
            with self.subTest(question=question):
                self.assertEqual(route(question), intent)

    @unittest.skipUnless((ROOT / "traditional_analysis/outputs/orders_prepared.csv").exists(),
                         "Requires generated Olist data")
    def test_streamlit_mcp_real_olist_bilingual(self):
        for lang, initial, follow, unsupported, numeric in [
            ("zh", "比较这个月的销售额", "那客单价呢？", "那利润呢？", "-84,031.42"),
            ("fr", "Compare les ventes de ce mois", "Et le panier moyen ?", "Quel est le bénéfice ?", "−84\u202f031,42"),
        ]:
            with self.subTest(lang=lang):
                app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=45).run()
                app.selectbox(key="ui_language").select(lang).run()
                app.multiselect(key="states").set_value(["SP"]).run()
                self.assertEqual(app.radio(key="page").value, "销售总览")
                self.assertEqual(len(app.metric), 4)
                self.assertFalse(app.chat_input)
                app.button(key="bi_assistant").click().run()
                app.selectbox(key="assistant_backend").select("rules").run()
                app.selectbox(key="diagnosis_month").select("2018-06").run()
                self.assertFalse(app.exception)
                app.chat_input(key="monthly_chat_question").set_value(initial).run()
                self.assertFalse(app.exception, [e.message for e in app.exception])
                turn = app.session_state["monthly_chat"]["turns"][-1][1]
                self.assertEqual(turn["source"], "mcp")
                self.assertEqual(turn["mcp"]["calls"][0]["tool"], "monthly_diagnosis")
                self.assertEqual(turn["mcp"]["calls"][0]["parameters"]["states"], ["SP"])
                self.assertIn(numeric, turn["text"])
                self.assertTrue(any(numeric in m.value for m in app.markdown))
                self.assertTrue(app.get("plotly_chart"))
                app.chat_input(key="monthly_chat_question").set_value(follow).run()
                turn = app.session_state["monthly_chat"]["turns"][-1][1]
                self.assertEqual((turn["source"], turn["mcp"], turn["facts"]),
                                 ("snapshot", None, ["sales.aov_effect_brl"]))
                app.chat_input(key="monthly_chat_question").set_value(unsupported).run()
                turn = app.session_state["monthly_chat"]["turns"][-1][1]
                self.assertEqual((turn["reason"], turn["model_calls"], turn["mcp"]), ("profit", 0, None))
                app.chat_input(key="monthly_chat_question").set_value(
                    "Compare les ventes de ce mois à Rio" if lang == "fr" else "比较这个月里约的销售额").run()
                self.assertEqual(app.session_state["monthly_chat"]["turns"][-1][1]["reason"], "scope")
                app.selectbox(key="diagnosis_month").select("2018-07").run()
                self.assertEqual(app.session_state["monthly_chat"]["turns"], [])
                self.assertIsNone(app.session_state["monthly_chat"]["snapshot"])
                self.assertFalse(app.exception)
                app.selectbox(key="diagnosis_month").select("2018-09").run()
                app.chat_input(key="monthly_chat_question").set_value(initial).run()
                turn = app.session_state["monthly_chat"]["turns"][-1][1]
                self.assertEqual((turn["reason"], turn["model_calls"]), ("missing", 0))
                self.assertIn("0/30, 11/30", turn["text"])
                self.assertEqual([c["tool"] for c in turn["mcp"]["calls"]],
                                 ["monthly_diagnosis", "monthly_coverage"])
