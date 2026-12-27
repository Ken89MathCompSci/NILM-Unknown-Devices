"""One training loop for every seq2point model (change group 3).

* Targets are given in watts and scaled inside, so callers never mix units.
* The kept epoch is the one with the lowest validation MAE IN WATTS. Scaled MSE
  hid the ~10 W OFF-state offset that collapsed F1 in the first run.
* Early stopping and the learning-rate schedule follow the same measure.
"""

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score

from config import device
from models import build_model


def fit_target_scaler(y_w):
    return {'mean': float(np.mean(y_w)), 'std': float(max(np.std(y_w), 1e-3))}


@torch.no_grad()
def predict_watts(model, X, scaler, batch_size=1024):
    """Run a model on normalised windows; return clipped predictions in watts."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        out.append(model(X[i:i + batch_size].to(device)).float().cpu().numpy().reshape(-1))
    p = np.concatenate(out) if out else np.zeros(0)
    return np.clip(p * scaler['std'] + scaler['mean'], 0, None)


def metrics(y_true, y_pred, on_threshold=10.0):
    y_true, y_pred = np.asarray(y_true, float).ravel(), np.asarray(y_pred, float).ravel()
    if len(y_true) == 0:
        return {}
    t, p = (y_true > on_threshold).astype(int), (y_pred > on_threshold).astype(int)
    e_true, e_pred = np.clip(y_true, 0, None).sum(), np.clip(y_pred, 0, None).sum()
    return {'mae': float(np.mean(np.abs(y_true - y_pred))),
            'rmse': float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
            'energy_error': float(abs(e_true - e_pred) / (e_true + 1e-8)),
            'f1': float(f1_score(t, p, zero_division=0)),
            'precision': float(precision_score(t, p, zero_division=0)),
            'recall': float(recall_score(t, p, zero_division=0)),
            'on_fraction': float(t.mean()), 'n': int(len(t))}


def train_seq2point(cfg, X_tr, y_tr_w, X_val, y_val_w, on_threshold, weights=None, label=''):
    """Train a fresh cfg.backbone model. Returns (model, target_scaler, info)."""
    model = build_model(cfg.backbone).to(device)
    run_model = torch.compile(model) if cfg.compile else model
    scaler = fit_target_scaler(y_tr_w)
    y_tr = torch.tensor((np.asarray(y_tr_w) - scaler['mean']) / scaler['std'], dtype=torch.float32).view(-1, 1)
    w = torch.ones(len(y_tr), 1) if weights is None else torch.tensor(weights, dtype=torch.float32).view(-1, 1)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_tr, y_tr, w),
                                         batch_size=cfg.batch_size, shuffle=True, drop_last=len(y_tr) > cfg.batch_size)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.5, patience=5)

    best = {'val_mae': float('inf'), 'epoch': 0, 'state': None}
    history = {'train_loss': [], 'val_mae': [], 'val_f1': []}
    t0, wait = time.time(), 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tot = 0.0
        for xb, yb, wb in loader:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            opt.zero_grad()
            loss = (wb * (run_model(xb) - yb) ** 2).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            tot += loss.item()
        pred = predict_watts(run_model, X_val, scaler)
        m = metrics(y_val_w, pred, on_threshold)
        history['train_loss'].append(tot / max(len(loader), 1))
        history['val_mae'].append(m['mae'])
        history['val_f1'].append(m['f1'])
        sched.step(m['mae'])
        improved = m['mae'] < best['val_mae'] - 1e-4
        if improved:
            best = {'val_mae': m['mae'], 'val_f1': m['f1'], 'epoch': epoch, 'state': copy.deepcopy(model.state_dict())}
            wait = 0
        else:
            wait += 1
        if epoch == 1 or improved or epoch % 10 == 0:
            print(f"    {label} ep {epoch:3d}  loss {history['train_loss'][-1]:.4f}  "
                  f"val MAE {m['mae']:7.1f} W  F1 {m['f1']:.3f}{'  *' if improved else ''}")
        if wait >= cfg.patience:
            print(f'    {label} early stop at epoch {epoch} (best {best["epoch"]})')
            break
    model.load_state_dict(best['state'])
    info = {'best_epoch': best['epoch'], 'epochs_run': epoch, 'val_mae': best['val_mae'],
            'val_f1': best.get('val_f1'), 'train_seconds': time.time() - t0,
            'n_train': int(len(y_tr)), 'history': history}
    return model, scaler, info


def save_model(path, model, scaler, info, backbone):
    torch.save({'state': model.state_dict(), 'scaler': scaler, 'info': info, 'backbone': backbone}, path)


def load_model(path):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck['backbone']).to(device)
    model.load_state_dict(ck['state'])
    model.eval()
    return model, ck['scaler'], ck['info']
