"""Opt-in real smoke: python -m dashboard.tests.gpu_acceptance (two Colab runs)."""
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]


class GPUAcceptance(unittest.TestCase):
    def test_scoped_bilingual_dialogue(self):
        for lang, initial, follow, unsupported, delta, fact, amount in [
            ("zh", "比较这个月的销售额", "那客单价呢？", "那利润呢？",
             "-84,031.42", "sales.aov_effect_brl", "-32,088.54 BRL"),
            ("fr", "Compare les ventes de ce mois", "Et le nombre de commandes ?",
             "Quel est le bénéfice ?", "−84\u202f031,42", "sales.order_count_effect_brl", "−51\u202f942,88 BRL"),
        ]:
            with self.subTest(language=lang):
                app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=300).run()
                app.selectbox(key="ui_language").select(lang).run()
                app.multiselect(key="states").set_value(["SP"]).run()
                self.assertEqual(app.radio(key="page").value, "销售总览")
                self.assertEqual(len(app.metric), 4)
                self.assertFalse(app.chat_input)
                app.button(key="bi_assistant").click().run()
                app.selectbox(key="diagnosis_month").select("2018-06").run()
                self.assertFalse(app.checkbox(key="monthly_chat_gpu").disabled)
                app.checkbox(key="monthly_chat_gpu").set_value(True).run()
                for question in (initial, follow, unsupported):
                    app.chat_input(key="monthly_chat_question").set_value(question).run()
                    self.assertFalse(app.exception, [e.message for e in app.exception])
                summary, component, guard = [row[1] for row in app.session_state["monthly_chat"]["turns"]]
                self.assertEqual((summary["source"], summary["model_calls"]), ("mcp", 0))
                self.assertIn(delta, summary["text"])
                self.assertEqual(summary["mcp"]["calls"][0]["tool"], "monthly_diagnosis")
                self.assertEqual((component["source"], component["model_calls"]), ("gpu", 1), component)
                self.assertIn("T4", component["gpu"]["device"])
                self.assertIsNone(component["mcp"])
                self.assertEqual(component["facts"], [fact])
                self.assertIn(amount, component["text"])
                self.assertEqual((guard["source"], guard["model_calls"], guard["reason"]),
                                 ("guard", 0, "profit"))


if __name__ == "__main__":
    unittest.main()
