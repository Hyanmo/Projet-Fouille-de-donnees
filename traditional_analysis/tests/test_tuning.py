"""Initialization, best-epoch restoration and LR replay checks for tuning."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from olist_analysis.textrnn import TextGRU, train_gru
from olist_analysis.textcnn import initialize_sequence_weights
from olist_analysis.tuning import train_mlp
from olist_analysis.sentiment import vectorizer


class TuningTests(unittest.TestCase):
    def test_custom_initialization_preserves_padding_and_orthogonal_gates(self):
        torch.manual_seed(42)
        model = TextGRU(1000)
        initialize_sequence_weights(model, 'small_embedding_gated')
        torch.testing.assert_close(model.embedding.weight[0], torch.zeros(32))
        self.assertAlmostEqual(model.embedding.weight[1:].std().item(), 0.05, delta=0.003)
        for gate in model.gru.weight_hh_l0.chunk(3, dim=0):
            torch.testing.assert_close(gate.T @ gate, torch.eye(32), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(model.gru.bias_ih_l0[32:64], torch.ones(32))

    def test_refit_replays_validation_learning_rates_without_validation_data(self):
        texts = ['produto bom', 'produto ruim', 'produto normal']*4
        labels = ['positive', 'negative', 'neutral']*4
        config = {'scheduler': 'plateau', 'lr_patience': 0, 'max_epochs': 4, 'patience': 4}
        with patch('olist_analysis.textcnn.f1_score', side_effect=[0.2, 0.2, 0.2, 0.3]):
            selected, history, _ = train_gru(texts, labels, texts[:3], labels[:3], config=config)
        schedule = [row['learning_rate'] for row in history]
        np.testing.assert_allclose(schedule, [0.001, 0.001, 0.0005, 0.00025])
        replayed, _, _ = train_gru(texts, labels, epochs=4,
            config={**config, 'learning_rate_schedule': schedule})
        for key, tensor in selected.model.state_dict().items():
            torch.testing.assert_close(tensor, replayed.model.state_dict()[key])

    def test_mlp_restores_validation_best_epoch(self):
        texts = ['produto bom', 'produto ruim', 'produto normal']*4
        labels = np.asarray(['positive', 'negative', 'neutral']*4)
        x = vectorizer().fit_transform(texts)
        config = {'seed': 42, 'learning_rate': 0.001, 'max_epochs': 3, 'patience': 2}
        with patch('olist_analysis.tuning.scores', side_effect=[{'macro_f1': 0.8}, {'macro_f1': 0.7}, {'macro_f1': 0.6}]):
            selected, history, epoch, _ = train_mlp(x, labels, config, validation_x=x, validation_y=labels)
        self.assertEqual(epoch, 1)
        self.assertEqual(len(history), 3)
        first_epoch, _, _, _ = train_mlp(x, labels, config, epochs=1)
        for a, b in zip(selected.coefs_, first_epoch.coefs_):
            np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    unittest.main()
