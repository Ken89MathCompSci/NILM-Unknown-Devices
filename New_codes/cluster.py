"""Clustering of flagged windows and label-free choice of the unknown cluster (change group 5).

Features (--features), so the Siamese ablation is one option:
    raw      standardised profile: known predictions, residual, aggregate (no training)
    event    shape of the window: residual, residual share, largest up/down steps,
             ON duration around the midpoint, variability
    siamese  embedding of the raw profile from a contrastive encoder trained on
             known-appliance windows of A-val, with class-balanced pairs

k is chosen by silhouette score (no labels). The unknown cluster is chosen by a
label-free rule (--select-rule):
    residual_share  mean residual / aggregate of the cluster
    novelty         distance of the cluster centre to the nearest known-appliance prototype
    combined        z(residual_share) + z(novelty)
The prototypes come from A-val windows where exactly one known appliance is ON;
known appliances are labelled in period A, so this uses no unknown labels.

Ground-truth labels are used only for the reported scores (ARI, NMI, purity,
whether the rule picked the purest cluster).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from config import device


# ----------------------------------------------------------------------------- features

def raw_profiles(preds, known, score, agg_mid):
    return np.column_stack([preds[k] for k in known] + [score, agg_mid])


def event_features(win_w, score, agg_mid):
    mid = win_w.shape[1] // 2
    d = np.diff(win_w, axis=1)
    level = agg_mid - score / 2                               # half-way between "without" and "with" the event
    on = win_w >= level[:, None]
    right = np.cumprod(on[:, mid:], axis=1).sum(axis=1)       # contiguous ON samples from the midpoint onwards
    left = np.cumprod(on[:, :mid][:, ::-1], axis=1).sum(axis=1)
    return np.column_stack([score, score / (agg_mid + 1.0), d.max(axis=1), -d.min(axis=1),
                            left + right, win_w.std(axis=1)])


class ProfileEncoder(nn.Module):
    def __init__(self, input_dim, embedding_dim=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                                 nn.Linear(64, embedding_dim))

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


def train_siamese(ref_X, ref_y, cfg, rng, steps_per_epoch=100, batch=256, margin=1.0):
    """Contrastive encoder with class-balanced pairs. Returns (encoder, separation on held-out windows).

    On the unit sphere distances are at most 2, so the old margin of 2.0 asked
    every different-class pair to be antipodal; margin 1.0 is reachable.
    """
    classes = sorted(set(ref_y))
    tr, te = {}, {}
    for c in classes:
        idx = rng.permutation(np.where(ref_y == c)[0])
        cut = max(1, int(0.8 * len(idx)))
        tr[c], te[c] = idx[:cut], idx[cut:] if len(idx) > cut else idx[:cut]
    Xt = torch.tensor(ref_X, dtype=torch.float32, device=device)
    enc = ProfileEncoder(ref_X.shape[1]).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)

    def sample_pairs(pool, n):
        a_cls = rng.choice(len(classes), n)
        same = rng.random(n) < 0.5
        b_cls = np.where(same, a_cls, (a_cls + rng.integers(1, len(classes), n)) % len(classes))
        return draw(pool, a_cls), draw(pool, b_cls), same

    def draw(pool, cls):
        out = np.empty(len(cls), dtype=np.int64)
        for j, c in enumerate(classes):
            m = cls == j
            out[m] = rng.choice(pool[c], m.sum())
        return out

    for _ in range(cfg.siamese_epochs * steps_per_epoch):
        a, b, same = sample_pairs(tr, batch)
        dist = F.pairwise_distance(enc(Xt[a]), enc(Xt[b]))
        s = torch.tensor(same, dtype=torch.float32, device=device)
        loss = (s * dist.pow(2) + (1 - s) * F.relu(margin - dist).pow(2)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    enc.eval()
    with torch.no_grad():
        a, b, same = sample_pairs(te, 4000)
        dist = F.pairwise_distance(enc(Xt[a]), enc(Xt[b])).cpu().numpy()
    sep = {'same_dist': float(dist[same].mean()), 'diff_dist': float(dist[~same].mean())}
    sep['ratio'] = sep['diff_dist'] / max(sep['same_dist'], 1e-8)
    return enc, sep


def embed(enc, X):
    with torch.no_grad():
        return enc(torch.tensor(X, dtype=torch.float32, device=device)).cpu().numpy()


# ----------------------------------------------------------------------------- clustering

def choose_k(Z, cfg, seed):
    n = len(Z)
    best = None
    for k in range(cfg.k_min, min(cfg.k_max, n - 1) + 1):
        lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z)
        if len(set(lab)) < 2:
            continue
        s = silhouette_score(Z, lab)
        if best is None or s > best[1]:
            best = (k, s, lab)
    if best is None:  # too few windows to cluster
        return 1, None, np.zeros(n, dtype=int)
    return best


def _z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / v.std() if len(v) > 1 and v.std() > 0 else np.zeros_like(v)


def select_cluster(labels, Z, share, prototypes, cfg):
    n = len(labels)
    min_size = max(3, int(cfg.min_cluster_frac * n))
    ids = list(np.unique(labels))
    eligible = np.array([(labels == c).sum() >= min_size for c in ids])
    if not eligible.any():
        eligible[:] = True
    cents = np.array([Z[labels == c].mean(axis=0) for c in ids])
    sh = np.array([share[labels == c].mean() for c in ids])
    nov = np.array([min(np.linalg.norm(cen - p) for p in prototypes.values()) for cen in cents]) \
        if prototypes else np.zeros(len(ids))
    score = np.full(len(ids), -np.inf)
    e = eligible
    score[e] = {'residual_share': sh[e], 'novelty': nov[e], 'combined': _z(sh[e]) + _z(nov[e])}[cfg.select_rule]
    j = int(np.argmax(score))
    table = [{'cluster': int(c), 'size': int((labels == c).sum()), 'eligible': bool(eligible[i]),
              'residual_share': float(sh[i]), 'novelty': float(nov[i]),
              'score': float(score[i]) if eligible[i] else None} for i, c in enumerate(ids)]
    return int(ids[j]), cents[j], table


def window_labels(split, cfg):
    """Ground truth per window (reporting only): the unknown if ON, else the strongest known appliance."""
    out = []
    for i in range(len(split)):
        if split.y[cfg.unknown][i] > cfg.thr(cfg.unknown):
            out.append(cfg.unknown)
            continue
        on = {k: split.y[k][i] / cfg.thr(k) for k in cfg.known if split.y[k][i] > cfg.thr(k)}
        out.append(max(on, key=on.get) if on else 'background')   # strongest relative to its threshold
    return np.array(out)


def discover(cfg, data, A_val, preds_A, score_A, B, preds_B, score_B, flagged, rng):
    """Cluster the flagged B windows and pick the unknown cluster without labels."""
    known = cfg.known
    # reference windows: exactly one known appliance ON in A-val (known appliances are labelled in A)
    on = np.column_stack([A_val.y[k] > cfg.thr(k) for k in known])
    single = on.sum(axis=1) == 1
    ref_idx = np.where(single)[0]
    ref_y = np.array([known[j] for j in on[ref_idx].argmax(axis=1)])
    keep = np.isin(ref_y, [c for c in set(ref_y) if (ref_y == c).sum() >= 5])
    ref_idx, ref_y = ref_idx[keep], ref_y[keep]

    fi = np.where(flagged)[0]
    if len(fi) < 3:
        raise SystemExit(f'only {len(fi)} windows flagged in period B; nothing to cluster')
    raw_ref = raw_profiles({k: v[ref_idx] for k, v in preds_A.items()}, known, score_A[ref_idx], A_val.agg_mid[ref_idx])
    raw_flag = raw_profiles({k: v[fi] for k, v in preds_B.items()}, known, score_B[fi], B.agg_mid[fi])
    out = {'features': cfg.features, 'n_flagged': int(len(fi)), 'n_reference': int(len(ref_idx)),
           'reference_classes': {c: int((ref_y == c).sum()) for c in sorted(set(ref_y))}}

    if cfg.features == 'raw':
        F_ref, F_flag = raw_ref, raw_flag
    elif cfg.features == 'event':
        F_ref = event_features(data.window_watts(A_val.subset(ref_idx)), score_A[ref_idx], A_val.agg_mid[ref_idx])
        F_flag = event_features(data.window_watts(B.subset(fi)), score_B[fi], B.agg_mid[fi])
    elif cfg.features == 'siamese':
        sc = StandardScaler().fit(np.vstack([raw_ref, raw_flag]))
        if len(set(ref_y)) < 2:
            raise SystemExit('siamese features need at least 2 known classes with reference windows')
        enc, sep = train_siamese(sc.transform(raw_ref), ref_y, cfg, rng)
        out['siamese_separation'] = sep
        print(f"  Siamese held-out distances: same {sep['same_dist']:.3f}, different {sep['diff_dist']:.3f} "
              f"(ratio {sep['ratio']:.2f})")
        if sep['ratio'] < 1.2:
            print('  WARNING: the encoder barely separates known classes (ratio < 1.2)')
        F_ref, F_flag = embed(enc, sc.transform(raw_ref)), embed(enc, sc.transform(raw_flag))
    else:
        raise SystemExit(f'--features must be raw, event or siamese, not {cfg.features}')

    if cfg.features != 'siamese':
        sc = StandardScaler().fit(np.vstack([F_ref, F_flag]) if len(F_ref) else F_flag)
        F_ref = sc.transform(F_ref) if len(F_ref) else F_ref
        F_flag = sc.transform(F_flag)
    prototypes = {c: F_ref[ref_y == c].mean(axis=0) for c in sorted(set(ref_y))}
    if not prototypes:
        print('  WARNING: no A-val window with exactly one known appliance ON: novelty score unavailable')

    k, sil, labels = choose_k(F_flag, cfg, cfg.seed)
    share = score_B[fi] / (B.agg_mid[fi] + 1.0)
    sel, centroid, table = select_cluster(labels, F_flag, share, prototypes, cfg)
    members = labels == sel

    # --- reporting with ground truth (never fed back) ---
    truth = window_labels(B.subset(fi), cfg)
    is_unk = truth == cfg.unknown
    purity = {int(c): float(is_unk[labels == c].mean()) for c in np.unique(labels)}
    for row in table:
        row['purity'] = purity[row['cluster']]
        row['composition'] = {str(a): int(b) for a, b in zip(*np.unique(truth[labels == row['cluster']], return_counts=True))}
    oracle = max([r for r in table if r['eligible']], key=lambda r: r['purity'])['cluster']  # purest choosable
    out.update({'k': int(k), 'silhouette': sil, 'select_rule': cfg.select_rule, 'selected_cluster': sel,
                'clusters': table, 'ari': float(adjusted_rand_score(truth, labels)),
                'nmi': float(normalized_mutual_info_score(truth, labels)),
                'selected_size': int(members.sum()), 'selected_purity': purity[sel],
                'selected_recall': float((members & is_unk).sum() / max(is_unk.sum(), 1)),
                'oracle_cluster': int(oracle), 'rule_picked_purest': bool(oracle == sel)})
    return out, {'flag_idx': fi, 'labels': labels, 'members': fi[members], 'F_flag': F_flag, 'centroid': centroid}
