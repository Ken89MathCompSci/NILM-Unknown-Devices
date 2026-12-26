"""Step 0: read a nilmtk HDF5 file once and save each house's channels as .npz.

    python prepare_data.py --h5 <base>/datasets/raw/ukdale.h5 --dataset ukdale --houses 1 2 5

Writes <base>/channels/<dataset>_h<house>.npz holding:
    timestamps   int64 seconds (UTC), one per sample, sample_period apart where there are no gaps
    <appliance>  float32 watts for every appliance found (fridge, kettle, washer, dishwasher, microwave)
    mains        float32 watts of the house's mains meter (if --mains is on and the house has one)

With --mains false it writes <dataset>_h<house>_submeters.npz instead. Without the
mains, the channels are not cut to the dates the mains meter covers, so more days
are kept; synthetic-aggregate runs use this file automatically when it exists.

Unlike the old stage 1, it reads ALL of each meter's data (every nilmtk chunk),
not only the first chunk, and it keeps the mains meter for --mains real runs.
Only this script needs nilmtk; every other script reads the .npz files.
"""

import argparse
import os

import numpy as np

from config import APPLIANCE_TYPES, channels_path, default_base_dir


def find_meter(elec, types):
    for m in elec.meters:
        for a in (m.appliances or []):
            if a.type.get('type', '') in types:
                return m
    return None


def as_series(data):
    import pandas as pd
    if isinstance(data, pd.DataFrame):
        data = data.iloc[:, 0]
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--h5', default=None, help='nilmtk .h5 file (default <base>/datasets/raw/<dataset>.h5)')
    p.add_argument('--dataset', default='ukdale')
    p.add_argument('--houses', type=int, nargs='+', default=[1])
    p.add_argument('--appliances', nargs='+', default=list(APPLIANCE_TYPES))
    p.add_argument('--sample-period', type=int, default=60)
    p.add_argument('--mains', type=lambda v: v.lower() in ('1', 'true', 'yes'), default=True,
                   help='also read the mains meter (true/false, default true)')
    p.add_argument('--base-dir', default=None)
    args, _ = p.parse_known_args()

    from nilmtk import DataSet  # only this script needs nilmtk

    base = args.base_dir or default_base_dir()
    h5 = args.h5 or os.path.join(base, 'datasets', 'raw', f'{args.dataset}.h5')
    if not os.path.exists(h5):
        raise SystemExit(f'nilmtk file not found: {h5}')
    ds = DataSet(h5)

    for house in args.houses:
        print(f'\n=== {args.dataset} house {house} ===')
        elec = ds.buildings[house].elec
        series = {}
        for name in args.appliances:
            meter = find_meter(elec, APPLIANCE_TYPES[name])
            if meter is None:
                print(f'  {name}: not in this house, skipped')
                continue
            s = as_series(meter.power_series_all_data(sample_period=args.sample_period))
            series[name] = s
            print(f'  {name}: {len(s):,} samples, {s.index[0]} .. {s.index[-1]}')

        if args.mains:
            try:
                s = as_series(elec.mains().power_series_all_data(sample_period=args.sample_period))
                series['mains'] = s
                print(f'  mains: {len(s):,} samples, {s.index[0]} .. {s.index[-1]}')
            except Exception as e:  # some houses have no usable mains meter
                print(f'  mains: could not be read ({e}); real-mains runs will not work for this house')

        # Keep timestamps present in every channel. Missing appliance samples
        # inside that range are NaN -> 0; rows with no mains reading are dropped.
        idx = None
        for s in series.values():
            idx = s.index if idx is None else idx.intersection(s.index)
        if 'mains' in series:
            idx = idx[~np.isnan(series['mains'].reindex(idx).values.astype(float))]
        out = {'timestamps': (idx.asi8 // 10 ** 9).astype(np.int64),
               'sample_period': np.int64(args.sample_period)}
        for name, s in series.items():
            v = np.nan_to_num(s.reindex(idx).values.astype(np.float64), nan=0.0)
            out[name] = np.clip(v, 0, 5000 if name != 'mains' else 30000).astype(np.float32)

        span_days = (out['timestamps'][-1] - out['timestamps'][0]) / 86400
        gaps = int((np.diff(out['timestamps']) != args.sample_period).sum())
        print(f'  aligned: {len(idx):,} samples over {span_days:.0f} days, {gaps:,} gaps')
        path = channels_path(base, args.dataset, house, '' if 'mains' in series else 'submeters')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, **out)
        print(f'  saved {path} ({os.path.getsize(path) / 2 ** 20:.1f} MB)')


if __name__ == '__main__':
    main()
