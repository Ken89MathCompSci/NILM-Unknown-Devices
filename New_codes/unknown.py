"""Model for the discovered appliance (change group 6).

--unknown-mode cluster (the main result; no unknown labels anywhere):
    positives  = B windows in the selected cluster, plus flagged B windows close
                 to its centre (within the cfg.expand_quantile quantile of the
                 members' distances); target = residual at the midpoint (watts)
    negatives  = B windows with a residual below a quarter of the threshold; target 0 W
    self-training: after each fit, B windows the model calls ON (above the unknown's ON threshold)
                 that also have a residual above half the threshold join the
                 positives, and a fresh model is trained (cfg.self_train_rounds times)
    validation = the last 20 % of B in time, with the same pseudo-labels

--unknown-mode oracle (upper bound): the same B windows, but with the true
    submeter power as the target.

Both are tested on period C against the true submeter power, raw and "gated"
(output kept only where the residual detector fires).
"""

import numpy as np

from train import metrics, predict_watts, train_seq2point


def _fit(cfg, B, idx, y, is_pos, label):
    cut = int(0.8 * len(B))
    fit, val = idx < cut, idx >= cut
    if val.sum() < 10 or fit.sum() < 10:   # B too small to split by time: hold out a random 20 %
        val = np.zeros(len(idx), bool)
        val[np.random.permutation(len(idx))[:max(1, len(idx) // 5)]] = True
        fit = ~val
    f_idx, f_y, f_pos = idx[fit], y[fit], is_pos[fit]
    n_pos, n_neg = int(f_pos.sum()), int((~f_pos).sum())
    reps = int(np.clip(np.ceil(n_neg / max(n_pos, 1)), 1, cfg.max_oversample)) if n_pos else 1
    sel = np.concatenate([np.repeat(np.where(f_pos)[0], reps), np.where(~f_pos)[0]])
    w = np.where(f_pos[sel], cfg.on_weight, 1.0)
    return train_seq2point(cfg, B.X[f_idx[sel]], f_y[sel], B.X[idx[val]], y[val], cfg.thr(cfg.unknown),
                           weights=w, label=label)


def _negatives(score_B, thr, exclude, n, rng):
    cand = np.setdiff1d(np.where(score_B < 0.25 * thr)[0], exclude)
    return rng.choice(cand, min(len(cand), n), replace=False) if len(cand) else cand


def train_unknown(cfg, B, score_B, thr, disc_state, rng):
    truth = B.y[cfg.unknown]
    on_thr = cfg.thr(cfg.unknown)
    info = {'mode': cfg.unknown_mode, 'rounds': []}

    if cfg.unknown_mode == 'oracle':
        pos = np.where(truth > on_thr)[0]
        neg = rng.choice(np.where(truth <= on_thr)[0],
                         min(int((truth <= on_thr).sum()), max(4 * len(pos), 2000)), replace=False)
        idx = np.concatenate([pos, neg])
        y = truth[idx]
        model, sc, tinfo = _fit(cfg, B, idx, y, y > on_thr, 'unknown(oracle)')
        info['rounds'].append({'positives': int(len(pos)), 'negatives': int(len(neg)), 'train': _slim(tinfo)})
        return model, sc, info

    if cfg.unknown_mode != 'cluster':
        raise SystemExit(f'--unknown-mode must be cluster or oracle, not {cfg.unknown_mode}')

    fi, labels, F, cen = disc_state['flag_idx'], disc_state['labels'], disc_state['F_flag'], disc_state['centroid']
    d = np.linalg.norm(F - cen, axis=1)
    member = np.isin(fi, disc_state['members'])
    radius = np.quantile(d[member], cfg.expand_quantile)
    pos = np.union1d(disc_state['members'], fi[d <= radius])
    info['initial_members'] = int(member.sum())

    model = sc = None
    for r in range(cfg.self_train_rounds + 1):
        if r > 0:
            pred = predict_watts(model, B.X, sc)
            new = np.where((pred > on_thr) & (score_B > 0.5 * thr))[0]
            grown = np.union1d(pos, new)
            if len(grown) == len(pos):
                print(f'    self-training round {r}: no new positives, stopping')
                break
            pos = grown
        neg = _negatives(score_B, thr, pos, max(4 * len(pos), 2000), rng)
        idx = np.concatenate([pos, neg])
        y = np.concatenate([score_B[pos], np.zeros(len(neg))])
        is_pos = np.concatenate([np.ones(len(pos), bool), np.zeros(len(neg), bool)])
        print(f'    round {r}: {len(pos)} pseudo-positive, {len(neg)} negative windows')
        model, sc, tinfo = _fit(cfg, B, idx, y, is_pos, f'unknown(r{r})')
        on = truth[pos] > on_thr
        info['rounds'].append({'positives': int(len(pos)), 'negatives': int(len(neg)),
                               # quality of the pseudo-labels, from ground truth (reporting only)
                               'pseudo_precision': float(on.mean()) if len(pos) else None,
                               'pseudo_recall': float(on.sum() / max((truth > on_thr).sum(), 1)),
                               'pseudo_target_mae': float(np.mean(np.abs(score_B[pos] - truth[pos]))) if len(pos) else None,
                               'train': _slim(tinfo)})
    return model, sc, info


def evaluate_unknown(cfg, model, sc, C, score_C, thr):
    """Scores on period C. 'residual_baseline' needs no training: it predicts the residual
    itself where the detector fires and 0 W elsewhere. The learned model is only worth
    having if 'gated' beats it."""
    pred = predict_watts(model, C.X, sc)
    gated = np.where(score_C > thr, pred, 0.0)
    resid_base = np.where(score_C > thr, score_C, 0.0)
    truth = C.y[cfg.unknown]
    t = cfg.thr(cfg.unknown)
    return {'raw': metrics(truth, pred, t), 'gated': metrics(truth, gated, t),
            'residual_baseline': metrics(truth, resid_base, t),
            'zero_baseline_mae': float(np.mean(np.abs(truth))), 'on_threshold_w': t}, gated


def energy_report(C, preds_C, unknown_pred):
    agg = C.agg_mid
    known = np.sum(list(preds_C.values()), axis=0)

    def rep(total):
        return {'explained': float(1 - np.clip(agg - total, 0, None).sum() / agg.sum()),
                'predicted_over_aggregate': float(total.sum() / agg.sum()),
                'mean_residual_w': float(np.clip(agg - total, 0, None).mean())}
    return {'before': rep(known), 'after': rep(known + unknown_pred)}


def _slim(tinfo):
    return {k: v for k, v in tinfo.items() if k != 'history'}
