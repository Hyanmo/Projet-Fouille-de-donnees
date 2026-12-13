"""TextCNN checks: training-only vocabulary, padding, and checkpoint fidelity."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from olist_analysis.textcnn import build_vocabulary, encode, TextCNN, TextCNNClassifier, train_textcnn


class TextCNNTests(unittest.TestCase):
    def test_unknown_tokens_do_not_expand_training_vocabulary(self):
        vocabulary = build_vocabulary(['produto bom', 'produto bom'])
        before = dict(vocabulary)
        ids = encode(['palavra_nova'], vocabulary)
        self.assertEqual(ids[0, 0].item(), 1)
        self.assertEqual(vocabulary, before)
        self.assertNotIn('palavra_nova', vocabulary)

    def test_extra_padding_does_not_change_logits(self):
        torch.manual_seed(42)
        model = TextCNN(10).eval()
        tokens = encode(['produto bom', 'produto', ''], {'produto': 2, 'bom': 3})
        extended = torch.cat([tokens, torch.zeros((3, 20), dtype=torch.long)], dim=1)
        with torch.no_grad():
            torch.testing.assert_close(model(tokens), model(extended))
        self.assertTrue(torch.isfinite(model(tokens)).all())

    def test_trained_checkpoint_preserves_predictions(self):
        texts = ['produto bom', 'produto ruim', 'produto normal']*4
        labels = ['positive', 'negative', 'neutral']*4
        classifier, history, _ = train_textcnn(texts, labels, epochs=1)
        self.assertEqual(len(history), 1)
        self.assertTrue(np.isfinite(history[0]['training_loss']))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'cnn.pt'
            classifier.save(path)
            restored = TextCNNClassifier.load(path)
            np.testing.assert_array_equal(classifier.predict(texts), restored.predict(texts))
            self.assertEqual(classifier.vocabulary, restored.vocabulary)


if __name__ == '__main__':
    unittest.main()
