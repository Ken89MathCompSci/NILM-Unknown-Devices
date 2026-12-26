"""Write a small fake channels file, to test the code without UK-DALE.

    python make_fake_data.py --base-dir ./fake --days 60
    python run_experiment.py --base-dir ./fake --dataset fake --epochs 3 --siamese-epochs 1

The appliances follow simple patterns (fridge cycles, short kettle and
microwave bursts, long washer and dishwasher programmes), plus a mains channel
with a background load and a gap in the recording. The numbers it gives mean nothing.
"""

import argparse
import os

import numpy as np

from config import channels_path


def bursts(n, rng, per_day, length, power, spm):
    x = np.zeros(n, np.float32)
    for s in rng.choice(n, int(per_day * n / spm), replace=False):
        L = int(rng.integers(*length))
        x[s:s + L] = power * rng.uniform(0.9, 1.1)
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base-dir', required=True)
    p.add_argument('--dataset', default='fake')
    p.add_argument('--house', type=int, default=1)
    p.add_argument('--days', type=int, default=60)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    spm = 1440                                  # samples per day at 60 s
    n = a.days * spm
    t = np.arange(n)
    fridge = np.where((t % 60) < 20, 85.0, 1.0).astype(np.float32) + rng.normal(0, 2, n).astype(np.float32)
    kettle = bursts(n, rng, 5, (2, 5), 2400, spm)
    microwave = bursts(n, rng, 3, (2, 8), 1200, spm)
    washer = bursts(n, rng, 0.4, (60, 120), 450, spm)
    washer += bursts(n, rng, 0.4, (10, 20), 1800, spm) * (washer > 0)
    dish = bursts(n, rng, 0.5, (60, 100), 120, spm)
    dish += bursts(n, rng, 0.5, (15, 25), 2000, spm) * (dish > 0)
    apps = {'fridge': fridge, 'kettle': kettle, 'washer': washer, 'dishwasher': dish, 'microwave': microwave}
    apps = {k: np.clip(v, 0, None).astype(np.float32) for k, v in apps.items()}
    unmetered = 150 + 50 * np.sin(2 * np.pi * t / spm) + bursts(n, rng, 4, (10, 60), 300, spm)
    mains = (sum(apps.values()) + unmetered + rng.normal(0, 5, n)).astype(np.float32)

    ts = 1_400_000_000 + 60 * t.astype(np.int64)
    keep = np.ones(n, bool)
    keep[n // 3: n // 3 + 500] = False          # a recording gap
    out = {'timestamps': ts[keep], 'sample_period': np.int64(60), 'mains': np.clip(mains, 0, None)[keep]}
    out.update({k: v[keep] for k, v in apps.items()})
    path = channels_path(a.base_dir, a.dataset, a.house)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **out)
    print(f'saved {path}: {keep.sum():,} samples')


if __name__ == '__main__':
    main()
