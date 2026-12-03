
import torch
import torch.nn as nn

from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence
)


class ReviewClassifier(nn.Module):

    def __init__(self, vocab_size, embedding_dim=128,
                 num_classes=3, dropout=0.3):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=0
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            embedding_dim, num_classes
        )

    def forward(self, x):

        mask = (x != 0).unsqueeze(-1)

        embedded = self.embedding(x)

        pooled = (
            (embedded * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )

        return self.fc(self.dropout(pooled))


class LSTMClassifier(nn.Module):

    def __init__(self, vocab_size, embedding_dim=128,
                 hidden_dim=128, num_classes=3,
                 dropout=0.3):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=0
        )

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden_dim, num_classes
        )

    def forward(self, x):

        lengths = (x != 0).sum(dim=1).clamp(min=1)

        embedded = self.embedding(x)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed)

        return self.fc(
            self.dropout(hidden[-1])
        )


class BiLSTMAttentionClassifier(nn.Module):

    def __init__(self, vocab_size, embedding_dim=128,
                 hidden_dim=128, num_classes=3,
                 dropout=0.3):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=0
        )

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.attention = nn.Linear(
            2 * hidden_dim, 1
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            2 * hidden_dim, num_classes
        )

    def forward(self, x, return_attention=False):

        mask = x != 0

        lengths = mask.sum(dim=1).clamp(min=1)

        embedded = self.embedding(x)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_output, _ = self.lstm(packed)

        output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=x.size(1)
        )

        scores = self.attention(output).squeeze(-1)

        scores = scores.masked_fill(
            ~mask, float("-inf")
        )

        weights = torch.softmax(scores, dim=1)

        context = (
            output * weights.unsqueeze(-1)
        ).sum(dim=1)

        logits = self.fc(
            self.dropout(context)
        )

        if return_attention:
            return logits, weights

        return logits


class TransformerClassifier(nn.Module):

    def __init__(self, vocab_size, embedding_dim=128,
                 num_heads=4, num_layers=2,
                 ff_dim=256, max_length=200,
                 num_classes=3, dropout=0.3):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=0
        )

        self.position_embedding = nn.Embedding(
            max_length, embedding_dim
        )

        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )

        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            enable_nested_tensor=False
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            embedding_dim, num_classes
        )

    def forward(self, x):

        mask = x == 0

        positions = torch.arange(
            x.size(1), device=x.device
        ).unsqueeze(0)

        embedded = (
            self.embedding(x)
            + self.position_embedding(positions)
        )

        encoded = self.encoder(
            embedded,
            src_key_padding_mask=mask
        )

        valid = (~mask).unsqueeze(-1)

        pooled = (
            (encoded * valid).sum(dim=1)
            / valid.sum(dim=1).clamp(min=1)
        )

        return self.fc(self.dropout(pooled))
