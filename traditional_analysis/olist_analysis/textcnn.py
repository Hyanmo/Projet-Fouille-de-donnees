"""Small CPU TextCNN: a training-only word vocabulary and ordered token IDs."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import random
import re
import unicodedata
import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score

LABELS = ['negative', 'neutral', 'positive']
CONFIG = {'max_vocabulary': 10000, 'sequence_length': 64, 'embedding_dim': 32,
          'filters': 16, 'kernels': (3, 4, 5), 'dropout': 0.3,
          'batch_size': 128, 'learning_rate': 0.001, 'max_epochs': 10,
          'patience': 2, 'seed': 42}


def tokenize(text):
    text = ''.join(c for c in unicodedata.normalize('NFKD', str(text).lower())
                   if not unicodedata.combining(c))
    return re.findall(r'(?u)\b\w+\b', text)


def build_vocabulary(texts, max_vocabulary=10000):
    if max_vocabulary < 2:
        raise ValueError('Vocabulary requires PAD and UNK slots')
    counts = Counter(token for text in texts for token in tokenize(text))
    words = sorted((w for w in counts if counts[w] >= 2), key=lambda w: (-counts[w], w))
    return {word: index+2 for index, word in enumerate(words[:max_vocabulary-2])}


def encode(texts, vocabulary, sequence_length=64):
    if sequence_length < max(CONFIG['kernels']):
        raise ValueError('Sequence length must accommodate all convolution kernels')
    rows = []
    for text in texts:
        ids = [vocabulary.get(w, 1) for w in tokenize(text)[:sequence_length]]
        ids = ids or [1]
        rows.append(ids + [0]*(sequence_length-len(ids)))
    return torch.tensor(rows, dtype=torch.long).reshape(-1, sequence_length)


class TextCNN(nn.Module):
    def __init__(self, vocabulary_size, embedding_dim=32, filters=16,
                 kernels=(3, 4, 5), dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_dim, padding_idx=0)
        self.convolutions = nn.ModuleList(nn.Conv1d(embedding_dim, filters, k) for k in kernels)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(filters*len(kernels), len(LABELS))

    def forward(self, token_ids):
        lengths = token_ids.ne(0).sum(dim=1)
        embedded = self.embedding(token_ids).transpose(1, 2)
        pooled = []
        for convolution in self.convolutions:
            activation = torch.relu(convolution(embedded))
            valid_windows = (lengths-convolution.kernel_size[0]+1).clamp(min=1)
            positions = torch.arange(activation.shape[2], device=activation.device)
            mask = positions.unsqueeze(0) >= valid_windows.unsqueeze(1)
            activation = activation.masked_fill(mask.unsqueeze(1), torch.finfo(activation.dtype).min)
            pooled.append(activation.max(dim=2).values)
        return self.output(self.dropout(torch.cat(pooled, dim=1)))


class TextCNNClassifier:
    def __init__(self, model, vocabulary, config, epochs):
        self.model = model
        self.vocabulary = vocabulary
        self.config = config
        self.epochs = epochs

    def predict(self, texts):
        tokens = encode(texts, self.vocabulary, self.config['sequence_length'])
        predictions = []
        self.model.eval()
        with torch.no_grad():
            for batch in tokens.split(self.config['batch_size']):
                predictions.extend(self.model(batch).argmax(dim=1).tolist())
        return np.asarray([LABELS[i] for i in predictions], dtype=object)

    def save(self, path):
        torch.save({'state_dict': self.model.state_dict(), 'vocabulary': self.vocabulary,
                    'config': self.config, 'epochs': self.epochs, 'labels': LABELS}, path)

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(Path(path), map_location='cpu', weights_only=True)
        config = checkpoint['config']
        model = TextCNN(len(checkpoint['vocabulary'])+2, config['embedding_dim'],
                        config['filters'], tuple(config['kernels']), config['dropout'])
        model.load_state_dict(checkpoint['state_dict'])
        return cls(model, checkpoint['vocabulary'], config, checkpoint['epochs'])



def initialize_sequence_weights(model, scheme='default'):
    """Optional controlled initialization; default preserves existing baselines."""
    if scheme == 'default':
        return
    if scheme != 'small_embedding_gated':
        raise ValueError(f'Unknown initialization: {scheme}')
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, nn.Embedding):
                nn.init.normal_(layer.weight, mean=0., std=0.05)
                if layer.padding_idx is not None:
                    layer.weight[layer.padding_idx].zero_()
            elif isinstance(layer, nn.Conv1d):
                nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.GRU):
                for name, parameter in layer.named_parameters(recurse=False):
                    if 'weight_ih' in name:
                        for gate in parameter.chunk(3, dim=0):
                            nn.init.xavier_uniform_(gate)
                    elif 'weight_hh' in name:
                        for gate in parameter.chunk(3, dim=0):
                            nn.init.orthogonal_(gate)
                    else:
                        nn.init.zeros_(parameter)
                        # PyTorch gate order is reset, update, new.
                        if 'bias_ih' in name:
                            parameter[layer.hidden_size:2*layer.hidden_size].fill_(1.)



def early_stop_ready(epoch, stale_epochs, config, last_lr_drop=None):
    if epoch < config.get('min_epochs', 0) or stale_epochs < config['patience']:
        return False
    return last_lr_drop is None or epoch-last_lr_drop >= config.get('lr_grace_epochs', 0)


def _train_sequence_model(texts, labels, validation_texts=None, validation_labels=None,
                          epochs=None, config=None, model_factory=None,
                          classifier_type=TextCNNClassifier, model_name='TextCNN'):
    config = dict(config)
    if (validation_texts is None) != (validation_labels is None):
        raise ValueError('Both validation texts and labels must be supplied')
    if epochs is None and validation_texts is None:
        raise ValueError('Fixed refit epochs or a validation set is required')
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    vocabulary = build_vocabulary(texts, config['max_vocabulary'])
    x = encode(texts, vocabulary, config['sequence_length'])
    y = torch.tensor([LABELS.index(label) for label in labels], dtype=torch.long)
    counts = torch.bincount(y, minlength=len(LABELS)).float()
    weights = torch.where(counts > 0, len(y)/(len(LABELS)*counts.clamp(min=1)), 0.)
    model = model_factory(len(vocabulary)+2, config)
    initialize_sequence_weights(model, config.get('initialization', 'default'))
    classifier = classifier_type(model, vocabulary, config, 0)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'],
                                 weight_decay=config.get('weight_decay', 1e-4))
    replay = config.get('learning_rate_schedule')
    if replay is not None and (validation_texts is not None or len(replay) != epochs):
        raise ValueError('Replay schedule must match fixed refit epochs, without a validation set')
    scheduler_name = config.get('scheduler', 'none')
    if scheduler_name not in ['none', 'plateau']:
        raise ValueError('Unknown learning-rate scheduler')
    scheduler = None
    if scheduler_name == 'plateau' and validation_texts is not None:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=config.get('lr_patience', 1),
            threshold=1e-4, threshold_mode='abs', min_lr=1e-5,
            cooldown=config.get('lr_cooldown', 0))
    history, best_state, best_score, best_epoch, stale = [], None, -1., 0, 0
    last_lr_drop = None
    start = perf_counter()
    for epoch in range(1, (epochs if epochs is not None else config['max_epochs'])+1):
        clock = perf_counter()
        if replay is not None:
            for group in optimizer.param_groups:
                group['lr'] = replay[epoch-1]
        learning_rate = optimizer.param_groups[0]['lr']
        model.train()
        total_loss = 0.
        permutation = torch.randperm(len(x))
        for indexes in permutation.split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x[indexes]), y[indexes])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.)
            optimizer.step()
            total_loss += loss.item()*len(indexes)
        row = {'epoch': epoch, 'training_loss': total_loss/len(x), 'learning_rate': learning_rate}
        if validation_texts is not None:
            prediction = classifier.predict(validation_texts)
            score = f1_score(validation_labels, prediction, labels=LABELS, average='macro', zero_division=0)
            row['validation_macro_f1'] = score
            if score > best_score+1e-4:
                best_score, best_epoch, stale = score, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
        if scheduler is not None:
            scheduler.step(score)
            if optimizer.param_groups[0]['lr'] < learning_rate:
                last_lr_drop = epoch
        row['stale_epochs'] = stale
        row['last_lr_drop'] = last_lr_drop
        row['epoch_seconds'] = perf_counter()-clock
        history.append(row)
        print(f'{model_name} epoch {epoch}: loss={row["training_loss"]:.4f}'
              + (f', validation macro F1={score:.4f}' if validation_texts is not None else '')
              + f', {row["epoch_seconds"]:.1f}s', flush=True)
        if validation_texts is not None and early_stop_ready(epoch, stale, config, last_lr_drop):
            break
    if validation_texts is not None:
        model.load_state_dict(best_state)
        classifier.epochs = best_epoch
    else:
        classifier.epochs = epochs
    return classifier, history, perf_counter()-start



def _make_textcnn(vocabulary_size, config):
    return TextCNN(vocabulary_size, config['embedding_dim'], config['filters'],
                   tuple(config['kernels']), config['dropout'])


def train_textcnn(texts, labels, validation_texts=None, validation_labels=None,
                  epochs=None, config=None):
    return _train_sequence_model(
        texts, labels, validation_texts, validation_labels, epochs=epochs,
        config={**CONFIG, **(config or {})}, model_factory=_make_textcnn,
        classifier_type=TextCNNClassifier, model_name='TextCNN')
