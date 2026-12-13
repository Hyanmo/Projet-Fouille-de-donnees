"""Check minimum observation and post-LR recovery instead of arbitrary early exits."""
import unittest
from olist_analysis.textcnn import early_stop_ready


class EarlyStopTests(unittest.TestCase):
    def test_minimum_training_and_patience_are_both_required(self):
        config = {'min_epochs': 10, 'patience': 8, 'lr_grace_epochs': 5}
        self.assertFalse(early_stop_ready(9, 8, config))
        self.assertFalse(early_stop_ready(10, 7, config))
        self.assertTrue(early_stop_ready(10, 8, config))

    def test_lr_reduction_guarantees_five_subsequent_epochs(self):
        config = {'min_epochs': 10, 'patience': 10, 'lr_grace_epochs': 5}
        self.assertFalse(early_stop_ready(14, 12, config, last_lr_drop=10))
        self.assertTrue(early_stop_ready(15, 13, config, last_lr_drop=10))
        self.assertFalse(early_stop_ready(15, 13, config, last_lr_drop=15))


if __name__ == '__main__':
    unittest.main()
