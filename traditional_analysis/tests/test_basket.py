import unittest

from olist_analysis.basket import apriori, association_rules, verify_rule


class BasketTests(unittest.TestCase):
    def test_duplicates_do_not_inflate_support_and_empty_baskets_count(self):
        baskets = [['a', 'a', 'b'], ['a'], ['c'], []]
        counts = apriori(baskets, 1)
        self.assertEqual(counts[('a',)], 2)
        rule = next(r for r in association_rules(counts, len(baskets)) if r['antecedent'] == ('a',))
        self.assertEqual(rule['support'], .25)
        self.assertEqual(rule['confidence'], .5)
        self.assertEqual(rule['lift'], 2)

    def test_filters_by_count_and_generates_larger_sets(self):
        baskets = [['a', 'b', 'c'], ['a', 'b', 'c'], ['a', 'd']]
        frequent = apriori(baskets, 2)
        self.assertEqual(frequent[('a', 'b', 'c')], 2)
        self.assertNotIn(('d',), frequent)
        self.assertNotIn(('a', 'b', 'c'), apriori(baskets, 2, max_size=2))
        self.assertTrue(any(r['antecedent'] == ('a', 'b') for r in association_rules(frequent, 3)))

    def test_holdout_with_unseen_consequent_marks_undefined_lift(self):
        report = verify_rule([['a'], ['a'], ['c']], ('a',), ('b',))
        self.assertEqual(report, {'count': 0, 'support': 0., 'confidence': 0., 'lift': None})
        self.assertIsNone(verify_rule([], ('a',), ('b',))['support'])
