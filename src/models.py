"""Three forecaster families: LSTM, a spatio-temporal GNN, and a Transformer.

All take X:(B, win, N) and predict next-step traffic for all N cells: (B, N).
Kept small so training runs on 2 CPU cores in a few minutes.
"""
import numpy as np
import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):
    """Per-cell shared LSTM (the architecture with the most existing attack evidence)."""
    def __init__(self, n_cells, hidden=64, layers=1):
        super().__init__()
        self.n = n_cells
        self.lstm = nn.LSTM(input_size=n_cells, hidden_size=hidden,
                            num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, n_cells)

    def forward(self, x):               # x:(B,win,N)
        out, _ = self.lstm(x)
        return self.head(out[:, -1])    # (B,N)


class STGCN(nn.Module):
    """Light spatio-temporal GNN: temporal 1-D conv, then graph diffusion over cells.

    Adjacency is fixed (distance-based), passed in as a normalized (N,N) matrix.
    """
    def __init__(self, n_cells, adj, hidden=64, win=12):
        super().__init__()
        self.register_buffer("adj", torch.tensor(adj, dtype=torch.float32))
        self.tconv = nn.Conv1d(n_cells, hidden, kernel_size=3, padding=1)
        self.gw = nn.Linear(hidden, hidden)
        self.act = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(hidden, n_cells)

    def forward(self, x):               # x:(B,win,N)
        b = x.shape[0]
        h = self.tconv(x.transpose(1, 2))          # (B,hidden,win)
        h = self.act(h)
        h = self.pool(h).squeeze(-1)               # (B,hidden)
        # graph diffusion: mix cell signals through adjacency via the shared feature space
        # project to per-cell, diffuse, project back
        node = x[:, -1, :]                          # (B,N) last-step per cell
        diff = node @ self.adj                      # (B,N) neighbour-smoothed
        g = self.act(self.gw(h))                    # (B,hidden)
        out = self.head(g) + 0.5 * diff             # combine temporal + spatial
        return out


class TransformerForecaster(nn.Module):
    """Small Transformer encoder over the time window (PatchTST-style, simplified)."""
    def __init__(self, n_cells, d_model=64, heads=4, layers=2, win=12):
        super().__init__()
        self.inp = nn.Linear(n_cells, d_model)
        self.pos = nn.Parameter(torch.randn(1, win, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads,
                                         dim_feedforward=2 * d_model,
                                         batch_first=True, dropout=0.0)
        self.enc = nn.TransformerEncoder(enc, num_layers=layers)
        self.head = nn.Linear(d_model, n_cells)

    def forward(self, x):               # x:(B,win,N)
        h = self.inp(x) + self.pos[:, :x.shape[1]]
        h = self.enc(h)
        return self.head(h[:, -1])


def distance_adjacency(lng, lat, sigma=0.05, k=8):
    """Gaussian kernel on geographic distance, row-normalized, k nearest kept."""
    n = len(lng)
    P = np.stack([lng, lat], 1)
    d2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    A = np.exp(-d2 / (2 * sigma ** 2))
    # keep k nearest per row
    for i in range(n):
        idx = np.argsort(-A[i])
        A[i, idx[k + 1:]] = 0.0
    A = A / (A.sum(1, keepdims=True) + 1e-8)
    return A.astype(np.float32)
