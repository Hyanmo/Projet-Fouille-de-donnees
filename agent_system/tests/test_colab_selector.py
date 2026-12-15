import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import Mock, patch

from agent_system.colab_selector import ColabSelector, SelectorUnavailable
from agent_system.diagnosis import DiagnosisRequest
from agent_system.grounded_reply import MODEL
from agent_system.monthly_chat import reply, request_key


class ColabSelectorTests(unittest.TestCase):
    @patch("agent_system.colab_selector.subprocess.run")
    def test_strict_subprocess_protocol(self, run):
        packet = json.dumps(dict(model=MODEL, device="Tesla T4", choice="B"))
        run.return_value.stdout = "other logging\nOLIST_SELECTOR " + packet
        select = ColabSelector("/usr/local/bin/colab")
        self.assertEqual(select("safe prompt"), "B")
        args, kwargs = run.call_args
        self.assertEqual(args[0][-2:], ["--select", "safe prompt"])
        self.assertNotIn("--keep", args[0])
        self.assertTrue(kwargs["check"])
        self.assertEqual(select.trace, {"model": MODEL, "device": "Tesla T4"})
        run.return_value.stdout += "\nOLIST_SELECTOR " + packet
        with self.assertRaises(SelectorUnavailable):
            ColabSelector("/usr/local/bin/colab")("safe prompt")

    @patch("agent_system.colab_selector.subprocess.run")
    def test_failed_runtime_is_cleaned_up_by_name(self, run):
        run.side_effect = [subprocess.TimeoutExpired("colab", 240), Mock()]
        with self.assertRaises(SelectorUnavailable):
            ColabSelector("/usr/local/bin/colab")("safe prompt")
        start, stop = [call.args[0] for call in run.call_args_list]
        self.assertEqual(stop, [start[0], "stop", "-s", start[start.index("--session") + 1]])

    def test_real_values_and_scope_are_not_sent_and_wrong_choice_refuses(self):
        request = DiagnosisRequest("2018-06", ("SP",))
        evidence = dict(facts={}, warnings=[], decomposition={
            "order_count_effect_brl": -21085.92, "aov_effect_brl": -62945.5
        })
        snapshot = dict(key=request_key(request), evidence=evidence)
        selector = Mock(return_value="B", trace={"model": MODEL, "device": "Tesla T4"})
        expected = "Et le panier moyen ?"
        result, _ = reply(expected, request, Path("."), "fr", snapshot, selector=selector)
        sent = selector.call_args.args[0]
        self.assertNotIn("62945", sent)
        self.assertNotIn("21085", sent)
        self.assertNotIn("2018-06", sent)
        self.assertEqual(result["source"], "gpu")
        self.assertIn("−62\u202f945,50 BRL", result["text"])
        selector.return_value = "A"
        wrong, _ = reply(expected, request, Path("."), "fr", snapshot, selector=selector)
        self.assertEqual(wrong["source"], "gpu_abstained")
        self.assertNotIn(" BRL", wrong["text"])
        selector.reset_mock()
        for question in (expected + " à Rio", "Quel est le bénéfice ?", "La livraison est-elle la cause ?"):
            result, _ = reply(question, request, Path("."), "fr", snapshot, selector=selector)
            self.assertEqual((result["source"], result["model_calls"]), ("guard", 0))
        selector.assert_not_called()

    def test_unavailable_runtime_is_not_rule_answer(self):
        request = DiagnosisRequest("2018-06")
        snapshot = dict(key=request_key(request), evidence=dict(
            facts={}, warnings=[], decomposition={"aov_effect_brl": -90.0}))
        selector = Mock(side_effect=SelectorUnavailable("runtime failure"))
        result, _ = reply("那客单价呢？", request, Path("."), "zh", snapshot, selector=selector)
        self.assertEqual((result["source"], result["model_calls"]), ("gpu_unavailable", None))
        self.assertNotIn(" BRL", result["text"])
