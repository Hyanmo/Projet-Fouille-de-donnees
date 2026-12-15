"""Opt-in real model + Streamlit + local MCP acceptance, outside ordinary tests.

Run: dashboard/.venv/bin/python -m dashboard.tests.gpu_acceptance
The resident API must already be ready. This check neither starts nor stops Colab.
Only questions, dialogue, scope options and aggregate evidence reach Colab.
"""
import json
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest
from agent_system.chat_backend import ModelClient, MODEL
from agent_system.model_service import health

ROOT = Path(__file__).resolve().parents[2]


class GPUAcceptance(unittest.TestCase):
    def test_natural_multiturn_dialogue(self):
        before = health()
        self.assertEqual(before.get("status"), "ready", before)
        raw_responses = []
        class RecordedClient(ModelClient):
            def generate(self, messages, *, max_tokens=700):
                raw = super().generate(messages, max_tokens=max_tokens)
                raw_responses.append(dict(max_tokens=max_tokens, text=raw))
                return raw
        backend = RecordedClient()
        records = []
        try:
            app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=180).run()
            app.button(key="bi_assistant").click().run()
            self.assertEqual(app.selectbox(key="assistant_backend").value, "model")
            app.session_state["chat_model_backend"] = backend
            for question in ("你好，你能干什么？", "帮我看看二零一八年六月圣保罗卖得咋样，问题主要在哪儿？",
                             "那每单花的钱这块呢？别太专业，讲明白一点"):
                app.chat_input(key="monthly_chat_question").set_value(question).run()
                self.assertFalse(app.exception, [e.message for e in app.exception])
                answer = app.session_state["monthly_chat"]["turns"][-1][1]
                records.append(dict(question=question, answer=answer))
                print(json.dumps(records[-1], ensure_ascii=False), flush=True)
                self.assertEqual(answer["source"], "model", answer)
                self.assertEqual(answer["gpu"]["model"], MODEL)
                self.assertIn("T4", answer["gpu"]["device"])
            summary, follow = records[1]["answer"], records[2]["answer"]
            self.assertEqual(summary["scope"]["month"], "2018-06")
            self.assertEqual(tuple(summary["scope"]["states"]), ("SP",))
            self.assertEqual(summary["mcp"]["calls"][0]["tool"], "monthly_diagnosis")
            self.assertIn("| 销售额 BRL | 424,628.36 | 340,596.94 | -84,031.42 |", summary["text"])
            self.assertEqual(follow["scope"], summary["scope"])
            self.assertIsNone(follow["mcp"])
            self.assertTrue(set(follow["facts"]) & {
                "sales.aov_effect_brl", "sales.current_aov_brl", "sales.previous_aov_brl", "sales.aov_change_brl"})
            self.assertIn("| 客单价 BRL | 135.32 | 124.40 | -10.92 |", follow["text"])
            self.assertIn("| 客单价对销售额的贡献 BRL | — | — | -32,088.54 |", follow["text"])
            self.assertNotIn("sales.current_orders", follow["facts"])
            app.selectbox(key="ui_language").select("fr").run()
            app.chat_input(key="monthly_chat_question").set_value(
                "Et à Rio en juin de la même année ? Compare les ventes et explique simplement.").run()
            self.assertFalse(app.exception)
            answer = app.session_state["monthly_chat"]["turns"][-1][1]
            records.append(dict(question="French scope change to Rio", answer=answer))
            print(json.dumps(records[-1], ensure_ascii=False), flush=True)
            self.assertEqual(answer["source"], "model", answer)
            self.assertEqual(tuple(answer["scope"]["states"]), ("RJ",))
            self.assertEqual(answer["scope"]["month"], "2018-06")
            self.assertTrue(answer["mcp"])
            self.assertNotRegex(answer["text"], r"[\u4e00-\u9fff]")
            self.assertIn("sales.current_brl", answer["facts"])
            app.chat_input(key="monthly_chat_question").set_value("Et les bénéfices ?").run()
            self.assertFalse(app.exception)
            answer = app.session_state["monthly_chat"]["turns"][-1][1]
            records.append(dict(question="Et les bénéfices ?", answer=answer))
            print(json.dumps(records[-1], ensure_ascii=False), flush=True)
            self.assertEqual(answer["source"], "model", answer)
            self.assertRegex(answer["text"].lower(), r"co[uû]t|b[eé]n[eé]fice|marge")
            self.assertFalse(answer["facts"], "Profit must not be replaced by unrelated metric tables")
        finally:
            destination = ROOT / "outputs/validation/conversational-model.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
            destination.with_name("conversational-model-raw.json").write_text(
                json.dumps(raw_responses, ensure_ascii=False, indent=2), encoding="utf-8")
            after = health()
            self.assertEqual(after.get("model_loads"), before.get("model_loads"))
            self.assertEqual(after.get("status"), "ready")


if __name__ == "__main__":
    unittest.main()
