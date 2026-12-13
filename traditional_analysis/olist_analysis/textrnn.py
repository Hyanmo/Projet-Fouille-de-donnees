"""A small gated recurrent network (GRU) for ordered Portuguese review tokens."""
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from .textcnn import TextCNNClassifier, _train_sequence_model

CONFIG = {'max_vocabulary': 10000, 'sequence_length': 64, 'embedding_dim': 32,
          'hidden_size': 32, 'dropout': 0.3, 'batch_size': 128,
          'learning_rate': 0.001, 'max_epochs': 10, 'patience': 2, 'seed': 42}


class TextGRU(nn.Module):
    def __init__(self, vocabulary_size, embedding_dim=32, hidden_size=32, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(embedding_dim, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, 3)

    def forward(self, token_ids):
        lengths = token_ids.ne(0).sum(dim=1).clamp(min=1).cpu()
        # Packing prevents padding from changing the final recurrent hidden state.
        embedded = self.embedding(token_ids)
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.output(self.dropout(hidden[-1]))


class GRUClassifier(TextCNNClassifier):
    @classmethod
    def load(cls, path):
        checkpoint = torch.load(Path(path), map_location='cpu', weights_only=True)
        config = checkpoint['config']
        model = TextGRU(len(checkpoint['vocabulary'])+2, config['embedding_dim'],
                        config['hidden_size'], config['dropout'])
        model.load_state_dict(checkpoint['state_dict'])
        return cls(model, checkpoint['vocabulary'], config, checkpoint['epochs'])


def _make_gru(vocabulary_size, config):
    return TextGRU(vocabulary_size, config['embedding_dim'], config['hidden_size'], config['dropout'])


def train_gru(texts, labels, validation_texts=None, validation_labels=None,
              epochs=None, config=None):
    return _train_sequence_model(
        texts, labels, validation_texts, validation_labels, epochs=epochs,
        config={**CONFIG, **(config or {})}, model_factory=_make_gru,
        classifier_type=GRUClassifier, model_name='GRU')
