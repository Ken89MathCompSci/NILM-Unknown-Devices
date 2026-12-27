"""Residual detection with a label-free threshold (change group 4).

residual = aggregate(midpoint) - sum of the known models' predictions, clipped at 0.

The threshold is NOT chosen with the unknown appliance's labels. It is the
cfg.threshold_quantile quantile of the residual on A-val, where the unknown
appliance is absent, so it fixes the false-alarm rate of the known models
(0.99 -> about 1 % of windows without the unknown are flagged).

With real mains the residual also contains loads nobody metered. --background
rolling subtracts a slow rolling low quantile of the residual (about one day)
before thresholding.  Labels are used below only to REPORT detection quality.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from train import predict_watts


def known_predictions(models, split):
    return {name: predict_watts(m, split.X, sc) for name, (m, sc) in models.items()}


def residual(split, preds):
    total = np.sum(list(preds.values()), axis=0) if preds else np.zeros(len(split))
    return np.clip(split.agg_mid - total, 0, None)


def remove_background(r, cfg):
    if not cfg.use_background or len(r) == 0:
        return r
    base = pd.Series(r).rolling(cfg.background_windows, center=True, min_periods=1).quantile(cfg.background_quantile)
    return np.clip(r - base.values, 0, None)


def calibrate_threshold(score_a_val, cfg):
    return float(np.quantile(score_a_val, cfg.threshold_quantile))


def detection_report(score, unknown_on, threshold):
    det = score > threshold
    tp, fp = int((det & unknown_on).sum()), int((det & ~unknown_on).sum())
    fn, tn = int((~det & unknown_on).sum()), int((~det & ~unknown_on).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    both = unknown_on.any() and (~unknown_on).any()
    return {'auc': float(roc_auc_score(unknown_on.astype(int), score)) if both else None,
            'precision': prec, 'recall': rec, 'f1': 2 * prec * rec / max(prec + rec, 1e-8),
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'flagged': int(det.sum()), 'windows': int(len(det)),
            'unknown_on_windows': int(unknown_on.sum()),
            'score_unknown_on_mean': float(score[unknown_on].mean()) if unknown_on.any() else None,
            'score_unknown_off_mean': float(score[~unknown_on].mean()) if (~unknown_on).any() else None}


def false_alarms_by_known(split, score, threshold, cfg):
    """Share of windows where only known appliance X is ON (unknown OFF) that get flagged."""
    det = score > threshold
    unk_off = split.y[cfg.unknown] <= cfg.thr(cfg.unknown)
    out = {}
    for name in cfg.known:
        m = unk_off & (split.y[name] > cfg.thr(name))
        out[name] = float(det[m].mean()) if m.any() else None
    return out
