"""Opt-in smoke test of the course demo, using real local Olist data and no GPU."""

from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]


class CourseDemo(unittest.TestCase):
    def test_october_request_does_not_treat_partial_tail_as_full_month(self):
        for lang, prompt in [
            ("zh", "2018-10的销售额与上月对比"),
            ("fr", "Comparez les ventes de 2018-10 au mois précédent."),
        ]:
            with self.subTest(language=lang):
                app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=90).run()
                app.selectbox(key="ui_language").select(lang).run()
                app.button(key="bi_assistant").click().run()
                self.assertEqual(app.selectbox(key="assistant_backend").value, "model")
                with patch("agent_system.conversation.monthly_evidence") as mcp, patch(
                    "agent_system.chat_backend.ModelClient.generate", side_effect=AssertionError("Must not use GPU")
                ) as generate:
                    app.chat_input(key="monthly_chat_question").set_value(prompt).run()
                self.assertFalse(app.exception, [e.message for e in app.exception])
                answer = app.session_state["monthly_chat"]["turns"][-1][1]
                self.assertEqual(answer["reason"], "month_incomplete")
                self.assertIn("2018-10-17", answer["text"])
                self.assertEqual(answer["model_calls"], 0)
                self.assertIsNone(answer["chart"])
                self.assertFalse(answer["facts"])
                mcp.assert_not_called()
                generate.assert_not_called()

    def test_bilingual_conversation_with_real_mcp(self):
        required = ROOT / "traditional_analysis/outputs/orders_prepared.csv"
        self.assertTrue(required.is_file(), "Prepare local Olist data and run make data")
        for lang, compare, followup, profit, change in (
            ("zh", "本月销售额如何变化？", "那客单价呢？", "利润是多少？", "84,031.42"),
            ("fr", "Comment les ventes ont-elles évolué ?", "Et le panier moyen ?",
             "Quel est le bénéfice ?", "84 031,42"),
        ):
            with self.subTest(language=lang):
                app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=90).run()
                app.selectbox(key="ui_language").select(lang).run()
                app.multiselect(key="states").set_value(["SP"]).run()
                app.button(key="bi_assistant").click().run()
                app.selectbox(key="diagnosis_month").select("2018-06").run()
                app.selectbox(key="assistant_backend").select("rules").run()

                def ask(text):
                    app.chat_input(key="monthly_chat_question").set_value(text).run()
                    self.assertFalse(app.exception, [e.message for e in app.exception])
                    answer = app.session_state["monthly_chat"]["turns"][-1][1]
                    self.assertEqual(answer["model_calls"], 0)
                    return answer

                result = ask(compare)
                self.assertEqual(result["source"], "mcp")
                self.assertIn(change, result["text"].replace("\xa0", " ").replace("\u202f", " "))
                self.assertEqual(result["mcp"]["calls"][0]["tool"], "monthly_diagnosis")
                self.assertEqual([row[0] for row in result["chart"]], ["2018-05", "2018-06"])
                follow = ask(followup)
                self.assertEqual(follow["source"], "snapshot")
                self.assertIn("sales.aov_effect_brl", follow["facts"])
                self.assertEqual(ask(profit)["reason"], "profit")
                self.assertEqual(len(app.session_state["monthly_chat"]["turns"]), 3)

                app.selectbox(key="diagnosis_month").select("2018-09").run()
                sparse = ask(compare)
                self.assertEqual(sparse["reason"], "missing")
                self.assertIn("0/30, 11/30", sparse["text"])
                self.assertIn("monthly_coverage", [c["tool"] for c in sparse["mcp"]["calls"]])


if __name__ == "__main__":
    unittest.main()
