from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest
from agent_system.monthly_chat import route

ROOT = Path(__file__).resolve().parents[2]


class MonthlyChatTests(unittest.TestCase):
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
