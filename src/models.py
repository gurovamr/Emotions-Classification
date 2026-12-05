"""Neural emotion classifiers."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.text_input import PAD_ID


class BiGRUClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes=6, embedding_dim=128, hidden_dim=64, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden_dim, num_classes)

    def encode_sequence(self, tokens, lengths):
        """Return both directions' hidden states at each token position."""
        embeddings = self.embedding(tokens)
        packed = pack_padded_sequence(embeddings, lengths, batch_first=True, enforce_sorted=False)
        states, _ = self.gru(packed)
        states, _ = pad_packed_sequence(states, batch_first=True, total_length=tokens.size(1))
        return states

    def forward(self, tokens, lengths):
        states = self.encode_sequence(tokens, lengths)
        mask = tokens.ne(PAD_ID).unsqueeze(-1)
        pooled = (states * mask).sum(dim=1) / mask.sum(dim=1)
        return self.classifier(self.dropout(pooled))
