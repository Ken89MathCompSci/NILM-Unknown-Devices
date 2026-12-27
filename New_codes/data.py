"""Chronological, leakage-free windows (change group 2).

The recording is cut in time order into four periods BEFORE any window is built:

    A-train | A-val | B (discovery) | C (test)

* Every window lies entirely inside one period and never spans a recording gap,
  so no sample is shared between periods.
* Only A-train is oversampled (ON windows repeated); A-val, B and C keep the
  natural ON/OFF ratio.
* "The unknown appliance arrives after period A": in period A the aggregate
  does not contain it (synthetic: sum of the known submeters; real: mains minus
  the unknown submeter). In B and C the aggregate is the full one.
* The mains scaler is fitted on A-train only.
"""

import os
from dataclasses import dataclass

import numpy as np
import torch

PERIODS = ['A_train', 'A_val', 'B', 'C']


@dataclass
class Split:
    name: str
    starts: np.ndarray        # first sample index of each window
    X: torch.Tensor           # (N, window, 1) normalised aggregate
    agg_mid: np.ndarray       # aggregate at the window midpoint, watts
    y: dict                   # appliance -> its true power at the midpoint, watts

    def __len__(self):
        return len(self.starts)

    def subset(self, idx):
        return Split(self.name, self.starts[idx], self.X[idx], self.agg_mid[idx],
                     {k: v[idx] for k, v in self.y.items()})


def load_channels(path):
    z = np.load(path)
    period = int(z['sample_period']) if 'sample_period' in z.files else 60
    apps = {k: z[k].astype(np.float32) for k in z.files if k not in ('timestamps', 'sample_period', 'mains')}
    mains = z['mains'].astype(np.float32) if 'mains' in z.files else None
    return z['timestamps'], period, apps, mains


def window_starts(lo, hi, window, stride, cum_breaks):
    s = np.arange(lo, hi - window + 1, stride)
    if len(s) == 0:
        return s
    no_gap = cum_breaks[s + window - 1] - cum_breaks[s] == 0
    return s[no_gap]


class Data:
    def __init__(self, cfg):
        ts, period, apps, mains = load_channels(cfg.channels_path)
        if cfg.unknown not in apps:
            raise SystemExit(f'{cfg.unknown} is not in {cfg.channels_path}')
        missing = [a for a in cfg.appliances if a not in apps]
        if missing:
            print(f'  Not in this house, dropped: {missing}')
            cfg.appliances = [a for a in cfg.appliances if a in apps]
        self.cfg = cfg
        n = len(ts)
        breaks = np.zeros(n, dtype=np.int64)
        breaks[1:] = np.diff(ts) != period
        cum = np.cumsum(breaks)

        cuts = np.round(np.cumsum([0] + list(cfg.periods)) * n).astype(int)
        self.bounds = {p: (int(cuts[i]), int(cuts[i + 1])) for i, p in enumerate(PERIODS)}
        b_start = self.bounds['B'][0]

        known_sum = np.sum([apps[a] for a in cfg.known], axis=0)
        if cfg.mains == 'synthetic':
            full, agg_a = known_sum + apps[cfg.unknown], known_sum
        elif cfg.mains == 'real':
            if mains is None:
                raise SystemExit(f'{cfg.channels_path} has no mains channel; rerun prepare_data.py with --mains true')
            full, agg_a = mains, np.clip(mains - apps[cfg.unknown], 0, None)
        else:
            raise SystemExit(f'--mains must be synthetic or real, not {cfg.mains}')
        agg = np.where(np.arange(n) < b_start, agg_a, full).astype(np.float32)

        lo, hi = self.bounds['A_train']
        self.mains_scaler = {'mean': float(agg[lo:hi].mean()), 'std': float(agg[lo:hi].std() + 1e-6)}
        self.agg = agg
        self.agg_norm = ((agg - self.mains_scaler['mean']) / self.mains_scaler['std']).astype(np.float32)
        self.apps = apps
        self.mid = cfg.window // 2

        self.splits = {}
        for p in PERIODS:
            stride = cfg.stride if p == 'A_train' else cfg.eval_stride
            starts = window_starts(*self.bounds[p], cfg.window, stride, cum)
            self.splits[p] = self._make(p, starts)

        self.info = {
            'channels_file': os.path.basename(cfg.channels_path), 'samples': int(n), 'sample_period_s': period,
            'days': float((ts[-1] - ts[0]) / 86400), 'gaps': int(breaks.sum()),
            'known': cfg.known, 'unknown': cfg.unknown,
            'periods': {p: {'start': _date(ts[self.bounds[p][0]]), 'end': _date(ts[self.bounds[p][1] - 1]),
                            'windows': len(self.splits[p]),
                            'unknown_on_windows': int((self.splits[p].y[cfg.unknown] > cfg.thr(cfg.unknown)).sum())}
                        for p in PERIODS},
            'mains_scaler': self.mains_scaler,
            'on_thresholds_w': {a: cfg.thr(a) for a in cfg.appliances},
        }

    def _make(self, name, starts):
        views = np.lib.stride_tricks.sliding_window_view(self.agg_norm, self.cfg.window)
        X = torch.from_numpy(np.ascontiguousarray(views[starts])).unsqueeze(-1)
        midx = starts + self.mid
        return Split(name, starts, X, self.agg[midx].astype(np.float64),
                     {a: self.apps[a][midx].astype(np.float64) for a in self.cfg.appliances})

    def window_watts(self, split):
        """Aggregate windows of a split in watts, (N, window)."""
        return split.X.squeeze(-1).numpy() * self.mains_scaler['std'] + self.mains_scaler['mean']

    def print_summary(self):
        i = self.info
        print(f"  {i['samples']:,} samples over {i['days']:.0f} days, {i['gaps']:,} gaps")
        print(f"  known: {i['known']}   unknown: {i['unknown']}   mains: {self.cfg.mains}")
        for p, d in i['periods'].items():
            print(f"  {p:<8} {d['start']} .. {d['end']}  {d['windows']:>7,} windows, "
                  f"{d['unknown_on_windows']:,} with {self.cfg.unknown} ON")


def oversample_indices(y, cfg, rng, threshold):
    """ON-oversampling for one appliance in A-train (the only split that is oversampled)."""
    on = np.where(y > threshold)[0]
    off = np.where(y <= threshold)[0]
    if len(on) == 0 or len(off) == 0:
        return np.arange(len(y))
    total = len(y)
    target_on = min(int(total * cfg.oversample_ratio), len(on) * cfg.max_oversample)
    target_off = min(total - int(total * cfg.oversample_ratio), len(off))
    on_s = rng.choice(on, target_on, replace=len(on) < target_on)
    off_s = rng.choice(off, target_off, replace=False)
    return np.concatenate([on_s, off_s])


def _date(t):
    return str(np.datetime64(int(t), 's'))
