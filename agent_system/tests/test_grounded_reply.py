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
