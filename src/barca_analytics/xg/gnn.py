"""Shot GNN: GATv2 message passing over the freeze-frame, symmetry-aware.

Architecture
------------
* node encoder MLP -> 3 x [GATv2Conv(edge features) + residual + LayerNorm]
* readout = [shooter-node embedding || attention-pooled graph embedding || context MLP(event features)]
* head MLP -> logit
* reflection invariance: random mirroring during training, exact frame averaging (identity + mirror) at inference

Inspired by TacticAI (Wang et al. 2024, geometric deep learning on set pieces) and GNN work on tracking data
(Sahasrabudhe & Bekkers 2023), adapted to single-frame shot situations.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv
from torch_geometric.nn.aggr import AttentionalAggregation

from .graphs import EDGE_COLS, NODE_COLS, reflect_batch


class ShotGNN(nn.Module):
    def __init__(self, ctx_dim: int, hidden: int = 64, heads: int = 4, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(len(NODE_COLS), hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.convs = nn.ModuleList(
            GATv2Conv(hidden, hidden // heads, heads=heads, edge_dim=len(EDGE_COLS), dropout=dropout)
            for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.pool = AttentionalAggregation(gate_nn=nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1)))
        self.ctx = nn.Sequential(nn.Linear(ctx_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.dropout = dropout

    def forward(self, data, return_attention: bool = False):
        h = self.enc(data.x)
        attn = None
        for conv, norm in zip(self.convs, self.norms):
            if return_attention:
                out, attn = conv(h, data.edge_index, data.edge_attr, return_attention_weights=True)
            else:
                out = conv(h, data.edge_index, data.edge_attr)
            h = norm(h + nn.functional.gelu(out))
        shooter = h[data.ptr[:-1]]
        pooled = self.pool(h, data.batch)
        z = torch.cat([shooter, pooled, self.ctx(data.ctx)], dim=1)
        logit = self.head(z).squeeze(-1)
        return (logit, attn) if return_attention else logit

    def predict_logit_fa(self, data):
        """Frame-averaged logit over {identity, reflection}: exactly reflection invariant."""
        return 0.5 * (self(data) + self(reflect_batch(data)))


def _run_epoch(model, loader, opt, device, pos_weight=None):
    model.train()
    lossf = nn.BCEWithLogitsLoss()
    total = 0.0
    for b in loader:
        b = b.to(device)
        if torch.rand(1).item() < 0.5:
            b = reflect_batch(b)
        opt.zero_grad()
        loss = lossf(model(b), b.y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item() * b.num_graphs
    return total / len(loader.dataset)


@torch.no_grad()
def predict(model, graphs, device="cpu", batch_size: int = 1024) -> np.ndarray:
    model.eval()
    out = []
    for b in DataLoader(graphs, batch_size=batch_size):
        b = b.to(device)
        out.append(torch.sigmoid(model.predict_logit_fa(b)).cpu().numpy())
    return np.concatenate(out)


def fit(train_graphs, val_graphs, ctx_dim: int, seed: int = 0, epochs: int = 40, patience: int = 6,
        lr: float = 1.5e-3, weight_decay: float = 1e-4, batch_size: int = 512, device: str | None = None,
        verbose: bool = False, **model_kw):
    """Train with early stopping on validation log loss; returns the best model (on CPU)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ShotGNN(ctx_dim, **model_kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    yv = np.array([g.y.item() for g in val_graphs])
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        tr = _run_epoch(model, loader, opt, device)
        pv = np.clip(predict(model, val_graphs, device), 1e-6, 1 - 1e-6)
        vl = float(-np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv)))
        sched.step(vl)
        if verbose:
            print(f"    epoch {ep:02d} train {tr:.4f} val {vl:.4f}", flush=True)
        if vl < best - 1e-5:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.cpu(), best
