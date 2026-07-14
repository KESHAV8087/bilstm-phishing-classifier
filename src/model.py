"""Bi-LSTM model for character-level phishing URL classification.

The architecture is deliberately small (~209K parameters) to match the data scale
(~35K training URLs). Every layer choice is documented with the reasoning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BiLSTMPhishingClassifier(nn.Module):
    """Character-level bidirectional LSTM for phishing URL classification.

    Architecture (input to output):
        1. Embedding:    char_id (int)       -> dense vector   [B, L]      -> [B, L, E]
        2. Bi-LSTM:      sequence of vectors -> hidden states  [B, L, E]   -> [B, L, 2H]
        3. Pooling:      max over time dim   -> single vector  [B, L, 2H]  -> [B, 2H]
        4. Dropout:      regularization
        5. Linear:       2H -> 1 logit       (binary classification)

    Shapes use B = batch size, L = seq length (default 200), E = embed dim,
    H = hidden dim. The Bi-LSTM doubles the hidden state dimension because
    it concatenates the forward and backward hidden states at every position.

    Args:
        vocab_size: Number of tokens in the character vocabulary (including
            PAD and UNK). Default 165 matches the training-set vocab from
            the shipped artifacts.
        embed_dim: Dimension of character embeddings. Default 64.
        hidden_dim: Hidden dimension of each LSTM direction. Default 128.
            Total representation per position is 2 * hidden_dim after
            bidirectional concatenation.
        num_layers: Number of stacked LSTM layers. Default 1. More layers
            would risk overfitting on this data scale.
        dropout: Dropout rate applied after max-pooling. Default 0.3.
        pad_idx: Index of the padding token. Default 0. The embedding for
            this index is fixed at zero and not learned.
    """

    def __init__(
        self,
        vocab_size: int = 165,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ):
        super().__init__()

        # padding_idx=0 means the embedding for <PAD> is fixed at zero and never
        # updated. Padded positions contribute nothing to downstream computation.
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,     # input shape (B, L, E) instead of (L, B, E)
            bidirectional=True,   # forward + backward passes, outputs concatenated
            dropout=0.0,          # dropout between LSTM layers; only meaningful if num_layers > 1
        )

        self.dropout = nn.Dropout(dropout)

        # 2 * hidden_dim because bidirectional concatenates forward + backward states
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: LongTensor of shape (batch_size, seq_len) with token IDs.

        Returns:
            Tensor of shape (batch_size,) with raw logits. Apply
            torch.sigmoid() to get phishing probabilities.
        """
        # x: (B, L) integer token IDs
        emb = self.embedding(x)                  # (B, L, embed_dim)
        lstm_out, _ = self.lstm(emb)             # (B, L, 2*hidden_dim)

        # Max-pool over time: for each of the 2H features, take the max activation
        # across all L timesteps. This gives a single fixed-size vector per URL
        # regardless of length, and lets the model focus on the most informative
        # position rather than averaging signal away or biasing toward the sequence end.
        pooled, _ = lstm_out.max(dim=1)          # (B, 2*hidden_dim)

        out = self.dropout(pooled)
        logits = self.fc(out).squeeze(-1)        # (B,) - one logit per example
        return logits

    def count_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model_from_config(config: dict) -> BiLSTMPhishingClassifier:
    """Construct a model matching the shipped config.json."""
    return BiLSTMPhishingClassifier(
        vocab_size=config["vocab_size"],
        embed_dim=config["embed_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    )
