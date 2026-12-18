import json
from pathlib import Path
import io
import unittest
from unittest.mock import Mock, patch

from agent_system.chat_backend import ChatUnavailable, ModelClient, MODEL, WEIGHTS
from agent_system.conversation import atomic_facts, business_view, validate_narrative, reply_model, validate_plan
from agent_system.diagnosis import DiagnosisRequest, build_evidence
from test_diagnosis import fixture


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.request = DiagnosisRequest("2018-06")
        self.catalog = dict(months=["2018-05", "2018-06", "2018-07"],
                            states=["SP", "RJ"], categories=["X", "Y"])

    def backend(self, *packets):
        return Mock(trace=dict(model=MODEL, device="Tesla T4"),
                    generate=Mock(side_effect=[json.dumps(p, ensure_ascii=False) for p in packets]))

    def test_colloquial_scope_and_followup_use_model_plan_and_real_evidence(self):
        evidence = build_evidence(*fixture(), DiagnosisRequest("2018-06", ("SP",)))
        backend = self.backend(
            dict(action="monthly", scope=dict(month="2018-06", states=["SP"], categories=[])),
            "overview",
            dict(finding_ids=["coverage_limit"]))
        previous = [("六月圣保罗呢？", dict(text="我们来看圣保罗六月。"))]
        with patch("agent_system.conversation.monthly_evidence", return_value=(evidence, {"calls": []})) as mcp:
            result, snapshot = reply_model("它怎么跌成这样？", self.request, Path("."), "zh",
                                           backend=backend, history=previous, catalog=self.catalog)
        self.assertEqual(result["source"], "model")
        self.assertEqual(result["model_calls"], 3)
        self.assertIn("| 销售额 BRL | 100.00 | 50.00 | -50.00 |", result["text"])
        self.assertEqual(result["scope"]["states"], ("SP",))
        self.assertIn("sales.change_brl", result["facts"])
        self.assertEqual(mcp.call_args.args[0].states, ("SP",))
        self.assertEqual(backend.generate.call_args_list[0].args[0][1]["content"], "六月圣保罗呢？")
        narration = backend.generate.call_args_list[2].args[0][-1]["content"]
        self.assertNotIn('"previous":', narration)
        self.assertNotIn('"current":', narration)
        self.assertIn('"coverage_limit"', narration)
        # A natural follow-up uses the resolved scope and snapshot without a new MCP call.
        backend = self.backend(
            dict(action="monthly", scope=dict(month="2018-06", states=["SP"], categories=[])),
            "aov",
            dict(finding_ids=["coverage_limit"]))
        with patch("agent_system.conversation.monthly_evidence") as mcp:
            result, _ = reply_model("另一项呢，讲简单些", self.request, Path("."), "zh", snapshot,
                                    backend=backend, catalog=self.catalog)
        mcp.assert_not_called()
        self.assertEqual(result["source"], "model")

    def test_greeting_is_real_model_conversation_without_data_access(self):
        backend = self.backend(dict(action="chat", message="你好！你可以直接问我销售、客户或配送的问题。"))
        with patch("agent_system.conversation.monthly_evidence") as mcp:
            result, _ = reply_model("你好，能帮我什么", self.request, Path("."), "zh",
                                    backend=backend, catalog=self.catalog)
        mcp.assert_not_called()
        self.assertEqual(result["model_calls"], 1)
        self.assertEqual(result["source"], "model")

    def test_explicit_month_outside_dataset_has_no_model_or_mcp_calls(self):
        backend = Mock(trace={"device": "stale"})
        old = {"evidence": {"request": {"month": "2018-06", "states": ["SP"], "categories": []}}}
        for lang, question in [
            ("zh", "2018-10的销售额与上月对比"),
            ("zh", "2018年10月销售额与上个月比较"),
            ("fr", "Comparez les ventes de 2018-10 au mois précédent."),
        ]:
            with self.subTest(question=question), patch("agent_system.conversation.monthly_evidence") as mcp:
                answer, snapshot = reply_model(question, self.request, Path("."), lang, old,
                                               backend=backend, catalog=self.catalog)
                self.assertEqual(answer["reason"], "month_outside_data")
                self.assertEqual(answer["model_calls"], 0)
                self.assertIsNone(answer["gpu"])
                self.assertIsNone(answer["chart"])
                self.assertFalse(answer["facts"])
                self.assertIn("2018-07", answer["text"])
                self.assertEqual(answer["scope"]["month"], "2018-06")
                self.assertIs(snapshot, old)
                mcp.assert_not_called()
        backend.generate.assert_not_called()

    def test_tail_month_exists_in_catalog_but_cannot_be_compared(self):
        backend = Mock(trace=None)
        catalog = {**self.catalog, "order_date_bounds": ("2018-05-01", "2018-07-14")}
        result, snapshot = reply_model("2018-07的销售额与上月对比", self.request, Path("."),
                                       "zh", backend=backend, catalog=catalog)
        self.assertEqual(result["reason"], "month_incomplete")
        self.assertIn("2018-07-14", result["text"])
        self.assertEqual(result["model_calls"], 0)
        self.assertIsNone(snapshot)
        backend.generate.assert_not_called()

    def test_in_range_explicit_month_is_not_reasked_or_silently_changed(self):
        evidence = build_evidence(*fixture(), self.request)
        backend = self.backend(
            dict(action="clarify", message="你想比较哪个月？"),
            dict(action="monthly", scope=dict(month="2018-06")),
            "overview", dict(finding_ids=["coverage_limit"]),
        )
        with patch("agent_system.conversation.monthly_evidence", return_value=(evidence, {})) as mcp:
            answer, _ = reply_model("2018-06的销售额与上月对比", DiagnosisRequest("2018-05"),
                                    Path("."), "zh", backend=backend, catalog=self.catalog)
        self.assertIn("-150.00", answer["text"])
        self.assertEqual(answer["scope"]["month"], "2018-06")
        self.assertEqual(mcp.call_args.args[0].month, "2018-06")

    def test_unavailable_never_silently_returns_rule_answer(self):
        backend = Mock(trace=None, generate=Mock(side_effect=ChatUnavailable("offline")))
        result, snapshot = reply_model("比较销售", self.request, Path("."), "zh",
                                       backend=backend, catalog=self.catalog)
        self.assertEqual(result["reason"], "unavailable")
        self.assertIsNone(snapshot)

    def test_bad_plan_is_repaired_and_numeric_hallucination_is_not_published(self):
        evidence = build_evidence(*fixture(), self.request)
        backend = self.backend(
            dict(action="chat"),
            dict(action="monthly", scope=dict(month="2018-06", states=[], categories=[])),
            "overview",
            dict(text="销售额变动 999999 BRL。"),
            dict(finding_ids=["coverage_limit"]))
        with patch("agent_system.conversation.monthly_evidence", return_value=(evidence, {})):
            result, _ = reply_model("发生什么了", self.request, Path("."), "zh",
                                    backend=backend, catalog=self.catalog)
        self.assertEqual(result["source"], "model")
        self.assertEqual(result["model_calls"], 5)
        self.assertNotIn("999999", result["text"])
        self.assertIn("-150.00", result["text"])

    def test_scope_and_reference_rejection(self):
        inherited = validate_plan(dict(action="monthly", scope=dict(month="2018-05")),
                                  DiagnosisRequest("2018-06", ("SP",), ("X",)), self.catalog)
        self.assertEqual(inherited, DiagnosisRequest("2018-05", ("SP",), ("X",)))
        for scope in [dict(month="2030-01", states=[], categories=[]),
                      dict(month="2018-06", states=["../secret"], categories=[]),
                      dict(month="2018-06", states=[], categories=["unknown"]),
                      dict(month="2018-06", states=[], categories=[], path="/etc/passwd")]:
            with self.subTest(scope=scope), self.assertRaises(ValueError):
                validate_plan(dict(action="monthly", scope=scope), self.request, self.catalog)
        for text in ["销售额 [[unknown]]", "利润增加 100 BRL", "Sales 1,000"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                validate_narrative(text)

    def test_french_rendering_and_no_raw_tables_sent(self):
        evidence = build_evidence(*fixture(), self.request)
        observations, text, refs = business_view(evidence, ["overview"], "fr")
        self.assertIn("−150,00", text)
        self.assertIn("200,00", text)
        self.assertIn("50,00", text)
        flattened = atomic_facts(evidence)
        self.assertFalse(any("all_groups" in key for key in flattened))
        self.assertTrue(any("largest_declines" in key for key in flattened))

    def test_per_order_change_is_not_relabelled_as_sales_contribution(self):
        evidence = build_evidence(*fixture(), self.request)
        observations, table, refs = business_view(evidence, ["aov"], "zh")
        self.assertIn("| 客单价 BRL | 100.00 | 50.00 | -50.00 |", table)
        self.assertIn("| 客单价对销售额的贡献 BRL | — | — | -75.00 |", table)
        self.assertNotIn("| 销售额 BRL |", table)
        self.assertEqual(observations[0]["direction"], "decline")
        self.assertIn("sales.aov_effect_brl", refs)

    def test_topic_classification_is_independent_of_scope_plan(self):
        evidence = build_evidence(*fixture(), self.request)
        backend = self.backend(
            dict(action="monthly", scope=dict(month="2018-06", states=[], categories=[]), topics=["satisfaction"]),
            "aov", dict(finding_ids=["coverage_limit"]))
        with patch("agent_system.conversation.monthly_evidence", return_value=(evidence, {})):
            answer, _ = reply_model("那每单花的钱呢", self.request, Path("."), "zh",
                                    backend=backend, catalog=self.catalog)
        self.assertEqual(answer["topics"], ["aov"])
        self.assertIn("sales.current_aov_brl", answer["facts"])
        self.assertNotIn("satisfaction.current_rating", answer["facts"])
        self.assertNotIn("sales.current_orders", answer["facts"])

    def test_profit_question_does_not_read_unrelated_statistics(self):
        backend = self.backend(
            dict(action="monthly", scope=dict(month="2018-06", states=[], categories=[])),
            "profit", )
        backend.generate.side_effect = [*backend.generate.side_effect,
                                        "Les coûts sont incomplets ; impossible de calculer les bénéfices."]
        with patch("agent_system.conversation.monthly_evidence") as mcp:
            answer, _ = reply_model("Et les bénéfices ?", self.request, Path("."), "fr",
                                    backend=backend, catalog=self.catalog)
        mcp.assert_not_called()
        self.assertEqual(answer["source"], "model")
        self.assertEqual(answer["facts"], [])
        self.assertIn("coûts", answer["text"])

    def test_chat_calls_http_only_and_preserves_input_as_data(self):
        output = dict(model=MODEL, weights=WEIGHTS, device="Tesla T4",
                      choices=[dict(message=dict(role="assistant", content="你好"))])
        def respond(*args, **kwargs):
            return io.BytesIO(json.dumps(output).encode())
        config = dict(base_url="http://127.0.0.1:8011/v1", api_key="test-only", model=MODEL)
        with patch("agent_system.chat_backend.connection", return_value=config), \
             patch("agent_system.chat_backend.urlopen", side_effect=respond) as http, \
             patch("subprocess.run", side_effect=AssertionError("Chat must never execute Colab commands")):
            client = ModelClient()
            messages = [dict(role="user", content="你好 '); print(123) #")]
            self.assertEqual(client.generate(messages), "你好")
            self.assertEqual(client.generate(messages), "你好")
            self.assertEqual(http.call_count, 2)
            request = http.call_args.args[0]
            self.assertEqual(request.full_url, config["base_url"] + "/chat/completions")
            self.assertEqual(json.loads(request.data)["messages"], messages)
            self.assertEqual(client.trace["transport"], "http")

    def test_unreachable_http_never_provisions_a_gpu(self):
        from urllib.error import URLError
        config = dict(base_url="http://127.0.0.1:8011/v1", api_key="test-only", model=MODEL)
        with patch("agent_system.chat_backend.connection", return_value=config), \
             patch("agent_system.chat_backend.urlopen", side_effect=URLError("offline")), \
             patch("subprocess.run", side_effect=AssertionError("No GPU provisioning from chat")):
            with self.assertRaises(ChatUnavailable):
                ModelClient().generate([dict(role="user", content="你好")])

    def test_api_loading_and_failed_loading_are_distinguished(self):
        from urllib.error import HTTPError
        config = dict(base_url="http://127.0.0.1:8011/v1", api_key="test-only", model=MODEL)
        for error, expected in [("model_loading", "loading"), ("model_error", "unavailable")]:
            response = HTTPError(config["base_url"], 503, "not ready", {},
                                 io.BytesIO(json.dumps(dict(error=error)).encode()))
            with self.subTest(error=error), patch("agent_system.chat_backend.connection", return_value=config), \
                 patch("agent_system.chat_backend.urlopen", side_effect=response):
                with self.assertRaisesRegex(ChatUnavailable, "^" + expected + "$"):
                    ModelClient().generate([dict(role="user", content="你好")])


if __name__ == "__main__":
    unittest.main()
