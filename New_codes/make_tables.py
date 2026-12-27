"""Build every results table from the runs' results.json files (change group 8).

    python make_tables.py                 # reads <base>/runs/**/results.json
    python make_tables.py --base-dir D:/nilm

Writes <base>/runs/all_runs.csv (one row per run) and <base>/runs/tables.md
(mean ± std over seeds, n = number of runs), and prints the tables.
No number is typed in by hand: if a run is missing, its cell is missing.
Paired Wilcoxon tests compare LNN with each other backbone on matched runs
(same house, mains, unknown, seed, features, mode); they need scipy.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from config import default_base_dir

KEYS = ['dataset', 'house', 'mains', 'unknown', 'backbone', 'seed', 'features', 'unknown_mode']


def flatten(r):
    c, det, clu, unk, en = r['config'], r['detection'], r['clustering'], r['unknown_model'], r['energy_C']
    row = {k: c[k] for k in KEYS}
    row.update({
        'threshold_w': det['threshold_w'],
        'det_auc': det['C']['auc'], 'det_f1': det['C']['f1'],
        'det_precision': det['C']['precision'], 'det_recall': det['C']['recall'],
        'clu_k': clu['k'], 'clu_ari': clu['ari'], 'clu_nmi': clu['nmi'],
        'clu_purity': clu['selected_purity'], 'clu_recall': clu['selected_recall'],
        'clu_rule_ok': float(clu['rule_picked_purest']),
        'siamese_ratio': (clu.get('siamese_separation') or {}).get('ratio'),
        'unk_mae_raw': unk['C']['raw']['mae'], 'unk_f1_raw': unk['C']['raw']['f1'],
        'unk_mae': unk['C']['gated']['mae'], 'unk_f1': unk['C']['gated']['f1'],
        'unk_energy_err': unk['C']['gated']['energy_error'], 'unk_zero_mae': unk['C']['zero_baseline_mae'],
        # no-training baseline: the residual itself where the detector fires (older runs lack it)
        'resid_mae': (unk['C'].get('residual_baseline') or {}).get('mae'),
        'resid_f1': (unk['C'].get('residual_baseline') or {}).get('f1'),
        'pseudo_precision': (unk['train']['rounds'][-1] or {}).get('pseudo_precision'),
        'explained_before': en['before']['explained'], 'explained_after': en['after']['explained'],
        'pred_over_agg_before': en['before']['predicted_over_aggregate'],
        'pred_over_agg_after': en['after']['predicted_over_aggregate'],
        'known_mae': np.mean([m['C']['mae'] for m in r['known_models'].values()]),
        'known_f1': np.mean([m['C']['f1'] for m in r['known_models'].values()]),
        'minutes': r['timings_s']['total'] / 60,
    })
    for name, m in r['known_models'].items():
        row[f'known_f1_{name}'] = m['C']['f1']
        row[f'known_mae_{name}'] = m['C']['mae']
    return row


def fmt(s):
    s = pd.to_numeric(s, errors='coerce').dropna()
    if s.empty:
        return '-'
    if len(s) == 1:
        return f'{s.iloc[0]:.3f} (1)'
    return f'{s.mean():.3f} ± {s.std(ddof=1):.3f} ({len(s)})'


def md(t):
    try:
        return t.to_markdown()
    except ImportError:  # pandas needs the 'tabulate' package for markdown
        return t.to_string()


def table(df, rows, cols, metric):
    if df.empty:
        return '_no runs_\n'
    t = df.groupby(rows + cols)[metric].apply(fmt).unstack(cols) if cols else df.groupby(rows)[metric].apply(fmt).to_frame(metric)
    return md(t) + '\n'


def multi(df, rows, metrics):
    if df.empty:
        return '_no runs_\n'
    t = df.groupby(rows).agg({m: fmt for m in metrics})
    return md(t) + '\n'


def paired_tests(df, metrics):
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return '_scipy not installed: no paired tests_\n'
    match = [k for k in KEYS if k != 'backbone']
    lines = ['| metric | LNN vs | pairs | mean diff (LNN − other) | Wilcoxon p |', '|---|---|---|---|---|']
    lnn = df[df.backbone == 'lnn']
    for other in sorted(set(df.backbone) - {'lnn'}):
        m = lnn.merge(df[df.backbone == other], on=match, suffixes=('_lnn', '_o'))
        for metric in metrics:
            a, b = pd.to_numeric(m[f'{metric}_lnn'], errors='coerce'), pd.to_numeric(m[f'{metric}_o'], errors='coerce')
            ok = a.notna() & b.notna()
            d = (a - b)[ok]
            if len(d) < 2 or np.allclose(d, 0):
                p = '-'
            else:
                p = f'{wilcoxon(a[ok], b[ok]).pvalue:.3g}'
            lines.append(f'| {metric} | {other} | {len(d)} | {d.mean():+.3f} | {p} |' if len(d) else
                         f'| {metric} | {other} | 0 | - | - |')
    return '\n'.join(lines) + '\n'


def vs_baseline(df):
    d = df.dropna(subset=['resid_f1'])
    if d.empty:
        return '_no runs with the residual baseline (runs made before it was added)_\n'
    lines = ['| model | runs | F1: learned − baseline | MAE: learned − baseline (W) | runs where learned F1 is higher |',
             '|---|---|---|---|---|']
    for bb, g in d.groupby('backbone'):
        df1, dmae = g.unk_f1 - g.resid_f1, g.unk_mae - g.resid_mae
        lines.append(f'| {bb} | {len(g)} | {df1.mean():+.3f} | {dmae.mean():+.1f} | {(df1 > 0).sum()}/{len(g)} |')
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base-dir', default=None)
    args, _ = p.parse_known_args()
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    runs_dir = os.path.join(args.base_dir or default_base_dir(), 'runs')
    files = sorted(glob.glob(os.path.join(runs_dir, '**', 'results.json'), recursive=True))
    if not files:
        raise SystemExit(f'no results.json under {runs_dir}')
    rows = []
    for f in files:
        with open(f) as fh:
            rows.append(flatten(json.load(fh)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(runs_dir, 'all_runs.csv'), index=False)

    out = [f'# Results ({len(df)} runs)\n', 'Cells: mean ± std over seeds (number of runs). '
           'All test numbers are on period C.\n']
    for (ds, house, mains), g in df.groupby(['dataset', 'house', 'mains']):
        cl = g[g.unknown_mode == 'cluster']
        # detection and the known models do not depend on the clustering features or the
        # unknown-model mode: keep one row per (unknown, backbone, seed) so no run counts twice
        det = g.drop_duplicates(subset=['unknown', 'backbone', 'seed'])
        out.append(f'\n## {ds} house {house}, {mains} aggregate\n')
        out.append('\n### 1. Detection of the unknown appliance: ROC AUC\n')
        out.append(table(det, ['unknown'], ['backbone'], 'det_auc'))
        out.append('\n### 2. Detection F1 (label-free threshold)\n')
        out.append(table(det, ['unknown'], ['backbone'], 'det_f1'))
        out.append('\n### 3. Clustering of flagged windows\n')
        out.append(multi(cl, ['backbone', 'features'], ['clu_ari', 'clu_purity', 'clu_recall', 'clu_rule_ok',
                                                         'siamese_ratio']))
        out.append('\n### 4. Unknown-appliance model, gated (cluster = discovered, oracle = true labels), '
                   'vs the residual baseline (resid_*, no training) and predicting 0 W (unk_zero_mae)\n')
        out.append(multi(g, ['backbone', 'features', 'unknown_mode'], ['unk_mae', 'unk_f1', 'resid_mae', 'resid_f1',
                                                                        'unk_energy_err', 'unk_zero_mae',
                                                            'pseudo_precision']))
        out.append('\n### 5. Unknown-model F1 by held-out appliance\n')
        out.append(table(cl, ['unknown', 'features'], ['backbone'], 'unk_f1'))
        out.append('\n### 6. Energy on period C (before -> after adding the unknown model)\n')
        out.append(multi(cl, ['backbone', 'features'], ['explained_before', 'explained_after',
                                            'pred_over_agg_before', 'pred_over_agg_after']))
        out.append('\n### 7. Known-appliance models (mean over the known appliances)\n')
        out.append(multi(det, ['backbone'], ['known_mae', 'known_f1']))
        out.append('\n### 8. Paired tests\n')
        out.append(paired_tests(det, ['det_auc', 'det_f1', 'known_f1']))
        out.append(paired_tests(cl, ['clu_purity', 'unk_f1', 'unk_mae']))
        out.append('\n### 9. Does the learned unknown model beat the residual baseline? (same runs)\n')
        out.append(vs_baseline(cl))
    text = '\n'.join(out)
    with open(os.path.join(runs_dir, 'tables.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)
    print(f"\nWrote {os.path.join(runs_dir, 'tables.md')} and all_runs.csv")


if __name__ == '__main__':
    main()
