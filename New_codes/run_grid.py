"""Run the experiment grid (change group 8): houses x unknown appliance x backbone x seed (x variants).

    python run_grid.py --houses 1 2 --unknowns fridge kettle washer dishwasher microwave \
                       --backbones lnn lstm transformer --seeds 0 1 2

Each combination runs run_experiment.py in its own process. A combination whose
results.json already exists is skipped, so after a Colab disconnect just run
the same command again. Any other option (for example --epochs 50) is passed
through to every run.  --dry-run only lists what would run.
"""

import argparse
import itertools
import os
import subprocess
import sys

import numpy as np

from config import DEFAULT_APPLIANCES, RunConfig, default_base_dir

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base-dir', default=None)
    p.add_argument('--dataset', default='ukdale')
    p.add_argument('--houses', type=int, nargs='+', default=[1])
    p.add_argument('--mains', nargs='+', default=['synthetic'])
    p.add_argument('--unknowns', nargs='+', default=DEFAULT_APPLIANCES)
    p.add_argument('--backbones', nargs='+', default=['lnn', 'lstm', 'transformer'])
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--features', nargs='+', default=['raw'])
    p.add_argument('--unknown-modes', nargs='+', default=['cluster', 'oracle'])
    p.add_argument('--dry-run', action='store_true')
    args, passthrough = p.parse_known_args()
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    base = args.base_dir or default_base_dir()

    combos = list(itertools.product(args.houses, args.mains, args.unknowns, args.backbones, args.seeds,
                                    args.features, args.unknown_modes))
    todo, failed, skipped, contents = [], set(), set(), {}
    for house, mains, unk, bb, seed, feat, mode in combos:
        cfg = RunConfig(base_dir=base, dataset=args.dataset, house=house, mains=mains, unknown=unk,
                        backbone=bb, seed=seed, features=feat, unknown_mode=mode)
        path = cfg.channels_path
        if path not in contents:
            contents[path] = set(np.load(path).files) if os.path.exists(path) else None
        if contents[path] is None:
            skipped.add(f'house {house}, {mains}: {path} not found (run prepare_data.py)')
            continue
        if unk not in contents[path] or (mains == 'real' and 'mains' not in contents[path]):
            skipped.add(f'house {house}, {mains}, unknown={unk}: not in {os.path.basename(path)}')
            continue
        if not os.path.exists(cfg.results_path):
            todo.append(cfg)
    for s in sorted(skipped):
        print(f'  skipped {s}')
    print(f'{len(todo)} runs to run')

    for i, cfg in enumerate(todo, 1):
        cmd = [sys.executable, os.path.join(HERE, 'run_experiment.py'), '--base-dir', base,
               '--dataset', cfg.dataset, '--house', str(cfg.house), '--mains', cfg.mains,
               '--unknown', cfg.unknown, '--backbone', cfg.backbone, '--seed', str(cfg.seed),
               '--features', cfg.features, '--unknown-mode', cfg.unknown_mode] + passthrough
        print(f'\n[{i}/{len(todo)}] {" ".join(cmd[2:])}', flush=True)
        if args.dry_run:
            continue
        if subprocess.call(cmd) != 0:
            failed.add(cfg.run_dir)
            print(f'  FAILED: {cfg.run_dir}')
    if failed:
        print(f'\n{len(failed)} runs failed:')
        for f in sorted(failed):
            print(f'  {f}')
        sys.exit(1)


if __name__ == '__main__':
    main()
