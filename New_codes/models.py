"""Seq2point backbones (change groups 7 and 9), all about 17K parameters.

build_model(name) is used by every stage, so the whole detect -> cluster ->
learn pipeline runs for any backbone just by changing --backbone.

The LNN is the same Euler cell as before (same parameter names, so old
checkpoints still load), but the input projection is computed for all time
steps in one call instead of once per step, which is the same maths and faster.
"""

import math

import torch
import torch.nn as nn


class LiquidTimeLayer(nn.Module):
    def __init__(self, input_size, hidden_size, dt=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.dt = dt
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.tau = nn.Parameter(torch.ones(hidden_size))
        self.rec_weights = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        nn.init.xavier_uniform_(self.rec_weights)


class LiquidNetworkModel(nn.Module):
    """h <- h + dt * (-h / tau + tanh(W_in x_t + h W_rec)), output = fc(h_T)."""

    def __init__(self, input_size=1, hidden_size=128, output_size=1, dt=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.liquid_layer = LiquidTimeLayer(input_size, hidden_size, dt)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        layer = self.liquid_layer
        u = layer.input_proj(x)                       # (B, T, H), all steps at once
        h = x.new_zeros(x.size(0), self.hidden_size)
        tau = layer.tau.unsqueeze(0)
        for t in range(x.size(1)):
            f = torch.tanh(u[:, t] + h @ layer.rec_weights)
            h = h + (-h / tau + f) * layer.dt
        return self.fc(h)


class LSTMSeq2Point(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, 1, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(0, max_len).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        if d > 1:
            pe[:, 1::2] = torch.cos(pos * div[:d // 2])
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class TransformerSeq2Point(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.ip = nn.Linear(1, d)
        self.pe = PositionalEncoding(d)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 54, 0.1, batch_first=True), 2)
        self.fc = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, x):
        x = self.pe(self.ip(x))
        return self.fc(self.tf(x)[:, x.size(1) // 2, :])


class CfCSeq2Point(nn.Module):
    """Closed-form continuous-time cell (pip install ncps): no ODE steps, much faster than the Euler LNN."""

    def __init__(self, units=64):
        super().__init__()
        from ncps.torch import CfC
        self.rnn = CfC(1, units, batch_first=True, return_sequences=False)
        self.fc = nn.Linear(units, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out)


BACKBONES = {
    'lnn': lambda: LiquidNetworkModel(1, 128, 1, 0.1),
    'lstm': lambda: LSTMSeq2Point(64),
    'transformer': lambda: TransformerSeq2Point(32),
    'cfc': lambda: CfCSeq2Point(64),
}


def build_model(name):
    if name not in BACKBONES:
        raise SystemExit(f'unknown backbone {name}; choose from {list(BACKBONES)}')
    return BACKBONES[name]()


def n_params(model):
    return sum(p.numel() for p in model.parameters())
