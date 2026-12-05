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


class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes=6, embedding_dim=128, num_layers=2,
                 num_heads=4, feedforward_dim=256, max_length=64, dropout=0.3,
                 use_positions=True):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.positions = nn.Embedding(max_length, embedding_dim) if use_positions else None
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=num_heads, dim_feedforward=feedforward_dim,
            dropout=dropout, activation="relu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, tokens, lengths):
        """Use token IDs for masking and accept lengths for the shared training API."""
        padding = tokens.eq(PAD_ID)
        embeddings = self.embedding(tokens)
        if self.positions is not None:
            positions = torch.arange(tokens.size(1), device=tokens.device)
            embeddings = embeddings + self.positions(positions.masked_fill(padding, 0))
        states = self.encoder(self.dropout(embeddings), src_key_padding_mask=padding)
        pooled = states.masked_fill(padding.unsqueeze(-1), 0).sum(dim=1)
        pooled = pooled / (~padding).sum(dim=1, keepdim=True).clamp_min(1)
        return self.classifier(self.dropout(pooled))
