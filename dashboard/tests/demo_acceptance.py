"""Opt-in smoke test of the course demo, using real local Olist data and no GPU."""

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]


class CourseDemo(unittest.TestCase):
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
