"""GRU regression checks for packed sequence order and saved training state."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from olist_analysis.textcnn import encode
from olist_analysis.textrnn import TextGRU, GRUClassifier, train_gru


class GRUTests(unittest.TestCase):
    def test_padding_and_batch_sorting_do_not_change_predictions(self):
        torch.manual_seed(42)
        model = TextGRU(10).eval()
        tokens = encode(['produto bom', 'produto', '', 'bom produto bom produto'], {'produto': 2, 'bom': 3})
        extended = torch.cat([tokens, torch.zeros((4, 20), dtype=torch.long)], dim=1)
        order = torch.tensor([2, 0, 3, 1])
        with torch.no_grad():
            original = model(tokens)
            torch.testing.assert_close(original, model(extended))
            torch.testing.assert_close(original, model(tokens[order])[order.argsort()])
        self.assertTrue(torch.isfinite(original).all())

    def test_checkpoint_round_trip_preserves_predictions(self):
        texts = ['produto bom', 'produto ruim', 'produto normal']*4
        labels = ['positive', 'negative', 'neutral']*4
        classifier, history, _ = train_gru(texts, labels, epochs=1)
        self.assertTrue(np.isfinite(history[0]['training_loss']))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'gru.pt'
            classifier.save(path)
            restored = GRUClassifier.load(path)
            np.testing.assert_array_equal(classifier.predict(texts), restored.predict(texts))

    def test_validation_training_restores_best_epoch(self):
        texts = ['produto bom', 'produto ruim', 'produto normal']*4
        labels = ['positive', 'negative', 'neutral']*4
        with patch('olist_analysis.textcnn.f1_score', side_effect=[0.8, 0.7, 0.6]):
            selected, history, _ = train_gru(texts, labels, texts[:3], labels[:3], config={'max_epochs': 3})
        self.assertEqual(selected.epochs, 1)
        self.assertEqual(len(history), 3)
        first_epoch, _, _ = train_gru(texts, labels, epochs=1)
        for key, tensor in selected.model.state_dict().items():
            torch.testing.assert_close(tensor, first_epoch.model.state_dict()[key])


if __name__ == '__main__':
    unittest.main()
