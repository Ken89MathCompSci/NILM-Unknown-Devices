"""One complete run: known models -> residual detection -> clustering -> unknown model -> results.json.

    python run_experiment.py --house 1 --unknown microwave --backbone lnn --seed 0
    python run_experiment.py --unknown kettle --backbone lstm --features event --unknown-mode oracle

Needs <base>/channels/<dataset>_h<house>.npz from prepare_data.py.
Every number a paper table uses is written to the run's results.json;
make_tables.py builds the tables from those files only.

Run folder:  <base>/runs/<dataset>_h<house>/<mains>/unknown=<u>/<backbone>/seed<s>/
                 known/<appliance>.pt            known models (reused by every variant below)
                 <features>_<unknown_mode>/      results.json, unknown_model.pt, figures
"""

import argparse
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from cluster import discover
from config import add_config_args, banner, config_from_args, device, git_commit, set_seed, to_jsonable, write_json
from data import Data, oversample_indices
from detect import (calibrate_threshold, detection_report, false_alarms_by_known, known_predictions,
                    remove_background, residual)
from models import build_model, n_params
from train import load_model, metrics, save_model, train_seq2point
from unknown import energy_report, evaluate_unknown, train_unknown


def train_known_models(cfg, data, rng):
    out_dir = os.path.join(cfg.model_dir, 'known')
    os.makedirs(out_dir, exist_ok=True)
    A_tr, A_val = data.splits['A_train'], data.splits['A_val']
    models, info = {}, {}
    for name in cfg.known:
        path = os.path.join(out_dir, f'{name}.pt')
        if cfg.resume and os.path.exists(path):
            m, sc, inf = load_model(path)
            print(f'  {name}: loaded {path}')
        else:
            idx = oversample_indices(A_tr.y[name], cfg, rng, cfg.thr(name))
            print(f'  {name}: {len(idx):,} training windows '
                  f'({(A_tr.y[name][idx] > cfg.thr(name)).mean():.0%} ON above {cfg.thr(name):.0f} W after oversampling)')
            m, sc, inf = train_seq2point(cfg, A_tr.X[idx], A_tr.y[name][idx], A_val.X, A_val.y[name],
                                         cfg.thr(name), label=name)
            save_model(path, m, sc, inf, cfg.backbone)
        models[name] = (m, sc)
        info[name] = {k: v for k, v in inf.items() if k != 'history'}
    return models, info


def main(argv=None):
    p = add_config_args(argparse.ArgumentParser(description=__doc__,
                                                formatter_class=argparse.RawDescriptionHelpFormatter))
    args, _ = p.parse_known_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    cfg = config_from_args(args)
    if cfg.resume and os.path.exists(cfg.results_path):
        print(f'Already done: {cfg.results_path}')
        return
    set_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    os.makedirs(cfg.run_dir, exist_ok=True)
    t_start = time.time()
    timings = {}
    print(f'Device: {device}   run: {cfg.run_dir}')
    print(f'Backbone {cfg.backbone}: {n_params(build_model(cfg.backbone)):,} parameters')

    banner('DATA (chronological periods)')
    t = time.time()
    data = Data(cfg)
    data.print_summary()
    A_val, B, C = data.splits['A_val'], data.splits['B'], data.splits['C']
    timings['data'] = time.time() - t

    banner('KNOWN-APPLIANCE MODELS (trained on A-train, kept by A-val MAE in watts)')
    t = time.time()
    models, known_info = train_known_models(cfg, data, rng)
    timings['known_models'] = time.time() - t

    preds = {s: known_predictions(models, data.splits[s]) for s in ('A_val', 'B', 'C')}
    known_test = {}
    for name in cfg.known:
        known_test[name] = {'A_val': metrics(A_val.y[name], preds['A_val'][name], cfg.thr(name)),
                            'C': metrics(C.y[name], preds['C'][name], cfg.thr(name))}
        m = known_test[name]['C']
        print(f'  {name:<11} test (C): MAE {m["mae"]:6.1f} W  F1 {m["f1"]:.3f}  '
              f'P {m["precision"]:.3f}  R {m["recall"]:.3f}')

    banner('RESIDUAL DETECTION (threshold from A-val, no unknown labels)')
    score = {s: remove_background(residual(data.splits[s], preds[s]), cfg) for s in ('A_val', 'B', 'C')}
    thr = calibrate_threshold(score['A_val'], cfg)
    on = {s: data.splits[s].y[cfg.unknown] > cfg.thr(cfg.unknown) for s in ('B', 'C')}
    detection = {'threshold_w': thr, 'method': f'A-val residual quantile {cfg.threshold_quantile}',
                 'background_removed': cfg.use_background,
                 'B': detection_report(score['B'], on['B'], thr), 'C': detection_report(score['C'], on['C'], thr),
                 'C_false_alarm_by_known': false_alarms_by_known(C, score['C'], thr, cfg)}
    print(f'  threshold {thr:.1f} W')
    for s in ('B', 'C'):
        d = detection[s]
        auc = f"{d['auc']:.3f}" if d['auc'] is not None else 'n/a'
        print(f"  {s}: AUC {auc}  P {d['precision']:.3f}  R {d['recall']:.3f}  F1 {d['f1']:.3f}  "
              f"flagged {d['flagged']}/{d['windows']}")

    banner(f'CLUSTERING FLAGGED B WINDOWS (features={cfg.features}, rule={cfg.select_rule})')
    t = time.time()
    flagged = score['B'] > thr
    clustering, disc_state = discover(cfg, data, A_val, preds['A_val'], score['A_val'], B, preds['B'], score['B'],
                                      flagged, rng)
    timings['clustering'] = time.time() - t
    print(f"  k={clustering['k']}  ARI {clustering['ari']:.3f}  NMI {clustering['nmi']:.3f}")
    for row in clustering['clusters']:
        tag = ' <- selected' if row['cluster'] == clustering['selected_cluster'] else ''
        print(f"   cluster {row['cluster']}: n={row['size']:<4} share {row['residual_share']:.2f}  "
              f"novelty {row['novelty']:.2f}  purity {row['purity']:.2f}{tag}")
    print(f"  selected purity {clustering['selected_purity']:.3f}, recall {clustering['selected_recall']:.3f}, "
          f"rule picked purest: {clustering['rule_picked_purest']}")

    banner(f'UNKNOWN-APPLIANCE MODEL (mode={cfg.unknown_mode})')
    t = time.time()
    u_model, u_sc, u_info = train_unknown(cfg, B, score['B'], thr, disc_state, rng)
    timings['unknown_model'] = time.time() - t
    save_model(os.path.join(cfg.run_dir, 'unknown_model.pt'), u_model, u_sc, {}, cfg.backbone)
    u_eval, gated_C = evaluate_unknown(cfg, u_model, u_sc, C, score['C'], thr)
    energy = energy_report(C, preds['C'], gated_C)
    for k in ('raw', 'gated', 'residual_baseline'):
        m = u_eval[k]
        print(f"  test (C) {k:<17}: MAE {m['mae']:6.1f} W  F1 {m['f1']:.3f}  P {m['precision']:.3f}  "
              f"R {m['recall']:.3f}  energy err {m['energy_error']:.1%}")
    print(f"  zero-prediction MAE {u_eval['zero_baseline_mae']:.1f} W")
    print(f"  energy explained {energy['before']['explained']:.1%} -> {energy['after']['explained']:.1%};  "
          f"predicted/aggregate {energy['before']['predicted_over_aggregate']:.1%} -> "
          f"{energy['after']['predicted_over_aggregate']:.1%}")

    _figures(cfg, score, on, thr, C, gated_C)
    timings['total'] = time.time() - t_start
    results = {'config': vars(cfg) | {'known': cfg.known}, 'git_commit': git_commit(), 'device': str(device),
               'params': n_params(build_model(cfg.backbone)), 'data': data.info,
               'known_models': {n: {'train': known_info[n], **known_test[n]} for n in cfg.known},
               'detection': detection, 'clustering': clustering,
               'unknown_model': {'train': u_info, 'C': u_eval}, 'energy_C': energy, 'timings_s': timings}
    write_json(cfg.results_path, results)
    print(f'\nSaved {cfg.results_path}  ({timings["total"] / 60:.1f} min)')


def _figures(cfg, score, on, thr, C, gated_C):
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    hi = np.quantile(np.concatenate([score['B'], score['C']]), 0.995) + 1
    bins = np.linspace(0, hi, 80)
    ax[0].hist(score['A_val'], bins, alpha=.6, density=True, label='A-val (unknown absent)')
    ax[0].hist(score['B'][on['B']], bins, alpha=.6, density=True, label=f'B, {cfg.unknown} ON')
    ax[0].axvline(thr, color='k', ls='--', label=f'threshold {thr:.0f} W')
    ax[0].set_title('Residual'); ax[0].legend()
    n = min(1500, len(C))
    ax[1].plot(score['C'][:n], lw=.7, label='residual'); ax[1].plot(C.y[cfg.unknown][:n], lw=.7, label='true')
    ax[1].axhline(thr, color='k', ls='--', lw=.7); ax[1].set_title(f'Period C: residual vs true {cfg.unknown}')
    ax[1].legend()
    ax[2].plot(C.y[cfg.unknown][:n], lw=.7, label='true'); ax[2].plot(gated_C[:n], lw=.7, label='unknown model (gated)')
    ax[2].set_title('Period C: unknown-appliance model'); ax[2].legend()
    for a in ax:
        a.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.run_dir, 'overview.png'), dpi=120)
    plt.close('all')


if __name__ == '__main__':
    main()
