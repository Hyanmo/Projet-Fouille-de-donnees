import unittest

from agent_system.grounded_reply import available_choices, make_choice_prompt, render_choice


class ChoiceTests(unittest.TestCase):
    def setUp(self):
        self.parts = {"order_count_effect_brl": -84000.50, "aov_effect_brl": 1250}

    def test_localizes_fixed_terms_sign_and_noncausality(self):
        zh = render_choice("A", self.parts, "zh")
        fr = render_choice("B", self.parts, "fr")
        self.assertIn("订单量贡献：-84,000.50", zh)
        self.assertIn("不证明因果关系", zh)
        self.assertIn("panier moyen : +1\u202f250,00", fr)
        self.assertIn("n’établit pas de causalité", fr)

    def test_unknown_or_freeform_response_is_rejected(self):
        for bad in ("A, B", "B because of marketing", "", "C", "a"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_choice(bad, self.parts, "fr")

    def test_missing_component_is_not_offered_or_rendered(self):
        parts = {"order_count_effect_brl": 0, "aov_effect_brl": None}
        self.assertEqual(available_choices(parts), {"A"})
        self.assertNotIn("B =", make_choice_prompt("Question", parts, "fr"))
        with self.assertRaises(ValueError):
            render_choice("B", parts, "fr")
        with self.assertRaises(ValueError):
            render_choice("A", None, "zh")
        self.assertIn("证据不足", render_choice("N", None, "zh"))
        self.assertIn("ne permettent pas", render_choice("N", self.parts, "fr"))

    def test_guard_does_not_call_model_for_unusable_evidence(self):
        from agent_system.grounded_reply import answer_component

        def forbidden(prompt):
            self.fail("Model was called without relevant evidence")

        for lang in ("zh", "fr"):
            for evidence, matches, reason in (
                (None, True, "missing_evidence"),
                ({"order_count_effect_brl": float("nan"), "aov_effect_brl": True},
                 True, "missing_evidence"),
                (self.parts, False, "scope_mismatch"),
            ):
                with self.subTest(lang=lang, reason=reason):
                    result = answer_component("test", evidence, lang, forbidden, scope_matches=matches)
                    self.assertEqual((result["source"], result["reason"], result["model_calls"]),
                                     ("guard", reason, 0))

    def test_model_choice_and_guard_have_distinct_attribution(self):
        from agent_system.grounded_reply import answer_component

        for choice, source, calls in (("A", "model", 1), ("N", "model", 1),
                                       ("A+B", "guard", 1), (None, "guard", 1)):
            with self.subTest(choice=choice):
                result = answer_component("test", self.parts, "zh", lambda prompt: choice,
                                          scope_matches=True)
                self.assertEqual((result["source"], result["model_calls"]), (source, calls))
        result = answer_component("test", {"aov_effect_brl": 0}, "fr", lambda prompt: "B",
                                  scope_matches=True)
        self.assertIn("+0,00 BRL", result["rendered"])
