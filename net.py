"""
Connect4Net — a small policy + value network for the AlphaZero-style engine.
Input : 2 planes (current player stones, opponent stones) over a 6x7 board.
Output: policy logits over 7 columns, and a scalar value in [-1, 1].
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROWS, COLS = 6, 7


class Connect4Net(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(2, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv3 = nn.Conv2d(channels, channels, 3, padding=1)
        # policy head
        self.p_conv = nn.Conv2d(channels, 2, 1)
        self.p_fc = nn.Linear(2 * ROWS * COLS, COLS)
        # value head
        self.v_conv = nn.Conv2d(channels, 1, 1)
        self.v_fc1 = nn.Linear(ROWS * COLS, 64)
        self.v_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        p = F.relu(self.p_conv(x)).flatten(1)
        p = self.p_fc(p)
        v = F.relu(self.v_conv(x)).flatten(1)
        v = F.relu(self.v_fc1(v))
        v = torch.tanh(self.v_fc2(v))
        return p, v


def encode(board: tuple, player: int) -> np.ndarray:
    """Board (42-tuple) -> [2, 6, 7] float array from `player`'s perspective."""
    opp = 3 - player
    cur = np.array([1.0 if c == player else 0.0 for c in board], dtype=np.float32)
    oth = np.array([1.0 if c == opp else 0.0 for c in board], dtype=np.float32)
    return np.stack([cur, oth]).reshape(2, ROWS, COLS)
