"""Model definitions for baseline and meta-learning training.

This file provides a PyTorch implementation of an LSTM-based regressor
with an attention mechanism and a separate static feature branch.

Classes:
  - LSTMAttentionRegressor: expected constructor args used by training
    scripts in this project.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMAttentionRegressor(nn.Module):
    """LSTM + Attention regressor that also uses static features.

    Constructor args (kept compatible with training scripts):
      - dynamic_input_dim: number of features per time-step
      - static_input_dim: number of static features
      - lstm_hidden_dim: hidden dimension for LSTM
      - lstm_layers: number of LSTM layers
      - attn_dim: dimension used inside attention scoring
      - fc_hidden_dim: hidden units in final fully-connected part
      - dropout: dropout probability
    """

    def __init__(
        self,
        dynamic_input_dim: int,
        static_input_dim: int,
        lstm_hidden_dim: int = 128,
        lstm_layers: int = 1,
        attn_dim: int = 64,
        fc_hidden_dim: int = 128,
        dropout: float = 0.3,
    ):  # noqa: D401
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=dynamic_input_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=False,
        )

        # Attention: project LSTM outputs to attention space
        self.attn_proj = nn.Linear(lstm_hidden_dim, attn_dim)
        self.attn_vector = nn.Linear(attn_dim, 1, bias=False)

        # Combine context vector with static features
        combined_dim = lstm_hidden_dim + static_input_dim

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(combined_dim, fc_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(fc_hidden_dim, fc_hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(fc_hidden_dim // 2, 1),
        )

    def forward(self, x_seq: torch.Tensor, x_static: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass.

        Args:
          - x_seq: Tensor of shape (batch, seq_len, dynamic_input_dim)
          - x_static: Tensor of shape (batch, static_input_dim)

        Returns:
          - y_pred: Tensor of shape (batch, 1)
        """
        # LSTM outputs: (batch, seq_len, hidden)
        outputs, _ = self.lstm(x_seq)

        # Attention scores
        proj = torch.tanh(self.attn_proj(outputs))  # (batch, seq_len, attn_dim)
        scores = self.attn_vector(proj).squeeze(-1)  # (batch, seq_len)
        weights = F.softmax(scores, dim=1).unsqueeze(-1)  # (batch, seq_len, 1)

        # Context vector: weighted sum over time
        context = torch.sum(outputs * weights, dim=1)  # (batch, hidden)

        if x_static is None:
            # If static features not provided, use zeros
            static = torch.zeros(context.size(0), 0, device=context.device)
        else:
            static = x_static

        # Concatenate context and static features
        combined = torch.cat([context, static], dim=1)

        y_pred = self.fc(combined)
        return y_pred


__all__ = ["LSTMAttentionRegressor"]