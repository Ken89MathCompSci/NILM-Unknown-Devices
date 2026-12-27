"""Run configuration, seeding, folder layout and small shared helpers.

One run = one (dataset, house, mains mode, unknown appliance, backbone, seed,
clustering features, unknown-model mode).  Every option is a field of RunConfig
and can be set on the command line as --field-name.
"""

import argparse
import dataclasses
import json
import os
import random
import subprocess
from dataclasses import dataclass, field

import numpy as np
import torch

# Canonical appliance name -> the nilmtk appliance types that count as it.
# House 1 of UK-DALE calls them 'fridge freezer', 'washer dryer'; house 2 and
# REFIT call them 'fridge', 'washing machine'.
APPLIANCE_TYPES = {
    'fridge': ['fridge freezer', 'fridge', 'freezer'],
    'kettle': ['kettle'],
    'washer': ['washer dryer', 'washing machine'],
    'dishwasher': ['dish washer'],
    'microwave': ['microwave'],
}
DEFAULT_APPLIANCES = list(APPLIANCE_TYPES)

# Watts above which an appliance counts as ON. A single 10 W threshold made the
# house 5 microwave (50 W standby) and washer (15 W standby) "ON" ~90 % of the
# time; these are the per-appliance values commonly used in NILM papers.
ON_THRESHOLDS = {'fridge': 50.0, 'kettle': 2000.0, 'washer': 20.0, 'dishwasher': 10.0, 'microwave': 200.0}
DEFAULT_ON_THRESHOLD = 10.0   # for appliances not in the table

# The preprocessed channels shipped inside the repo (used when <base>/channels has none)
REPO_CHANNELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'NILM-workdir', 'channels')

COLAB_BASE_DIR = '/content/drive/MyDrive/Colab Notebooks/NILM-trainings-capstone-project'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@dataclass
class RunConfig:
    base_dir: str = ''
    # --- what to run ---
    dataset: str = 'ukdale'
    house: int = 1
    mains: str = 'synthetic'          # synthetic: sum of submeters | real: the house's mains meter
    unknown: str = 'microwave'        # held-out appliance; all other appliances are "known"
    appliances: list = field(default_factory=lambda: list(DEFAULT_APPLIANCES))
    backbone: str = 'lnn'             # lnn | lstm | transformer | cfc
    seed: int = 0
    # --- windows and chronological periods ---
    window: int = 100
    stride: int = 20                  # stride for training windows (period A-train)
    eval_stride: int = 20             # stride for A-val, B and C
    on_threshold: float = 0.0         # > 0: one threshold for every appliance; 0: per-appliance ON_THRESHOLDS
    # fractions of the recording, in time order: A-train, A-val, B (discovery), C (test)
    periods: list = field(default_factory=lambda: [0.5, 0.1, 0.2, 0.2])
    oversample_ratio: float = 0.5     # ON share after oversampling (A-train only)
    max_oversample: int = 10
    # --- training (shared by every model) ---
    epochs: int = 100
    patience: int = 15
    batch_size: int = 128
    lr: float = 1e-3
    grad_clip: float = 1.0
    compile: bool = False             # torch.compile the model (PyTorch 2, GPU)
    # --- detection ---
    threshold_quantile: float = 0.99  # quantile of A-val residuals (unknown absent) -> 1 % false alarms
    background: str = 'auto'          # none | rolling | auto (rolling for real mains)
    background_windows: int = 72      # rolling window, in windows (72 x 20 min = 1 day)
    background_quantile: float = 0.1
    # --- clustering ---
    features: str = 'raw'             # raw | event | siamese
    k_min: int = 2
    k_max: int = 8
    select_rule: str = 'combined'     # residual_share | novelty | combined
    min_cluster_frac: float = 0.05
    siamese_epochs: int = 30
    # --- unknown-appliance model ---
    unknown_mode: str = 'cluster'     # cluster: pseudo-labels from the discovered cluster | oracle: true labels
    self_train_rounds: int = 2
    expand_quantile: float = 0.9
    on_weight: float = 1.0
    # --- bookkeeping ---
    resume: bool = True

    def thr(self, name):
        """ON threshold (watts) of one appliance."""
        if self.on_threshold > 0:
            return self.on_threshold
        return ON_THRESHOLDS.get(name, DEFAULT_ON_THRESHOLD)

    @property
    def known(self):
        return [a for a in self.appliances if a != self.unknown]

    @property
    def use_background(self):
        return self.background == 'rolling' or (self.background == 'auto' and self.mains == 'real')

    @property
    def channels_path(self):
        """The channels file for this run.

        Synthetic runs prefer the submeters-only file (not cut to the dates the
        mains meter covers, so it keeps more days). Each file is looked for in
        <base>/channels first, then in the repo's own NILM-workdir/channels, so a
        fresh clone runs with the default --base-dir (Drive on Colab) and no copying.
        """
        names = ['submeters', ''] if self.mains == 'synthetic' else ['']
        dirs = [os.path.join(self.base_dir, 'channels'), REPO_CHANNELS_DIR]
        for variant in names:
            for d in dirs:
                p = channels_path(os.path.dirname(d), self.dataset, self.house, variant)
                if os.path.exists(p):
                    return p
        return channels_path(self.base_dir, self.dataset, self.house)

    @property
    def model_dir(self):
        """Known-appliance models: shared by every clustering / unknown-model variant."""
        return os.path.join(self.base_dir, 'runs', f'{self.dataset}_h{self.house}', self.mains,
                            f'unknown={self.unknown}', self.backbone, f'seed{self.seed}')

    @property
    def run_dir(self):
        return os.path.join(self.model_dir, f'{self.features}_{self.unknown_mode}')

    @property
    def results_path(self):
        return os.path.join(self.run_dir, 'results.json')


def channels_path(base_dir, dataset, house, variant=''):
    """<dataset>_h<house>.npz (submeters + mains) or <dataset>_h<house>_submeters.npz (no mains)."""
    return os.path.join(base_dir, 'channels', f"{dataset}_h{house}{'_' + variant if variant else ''}.npz")


def default_base_dir():
    try:
        from google.colab import drive
    except ImportError:
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'NILM-workdir')
    if not os.path.isdir('/content/drive/MyDrive'):
        try:
            drive.mount('/content/drive')
        except Exception as e:
            raise SystemExit("Google Drive is not mounted. Run this in a notebook cell first:\n"
                             "    from google.colab import drive\n    drive.mount('/content/drive')\n"
                             f"(mount error: {e})")
    return COLAB_BASE_DIR


def _str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('1', 'true', 'yes', 'y'):
        return True
    if v.lower() in ('0', 'false', 'no', 'n'):
        return False
    raise argparse.ArgumentTypeError(f'expected true/false, got {v}')


def add_config_args(parser):
    """Add one --option per RunConfig field."""
    defaults = RunConfig()
    for f in dataclasses.fields(RunConfig):
        default = getattr(defaults, f.name)
        flag = '--' + f.name.replace('_', '-')
        if isinstance(default, bool):
            parser.add_argument(flag, type=_str2bool, default=default)
        elif isinstance(default, list):
            elem = type(default[0]) if default else str
            parser.add_argument(flag, type=elem, nargs='+', default=default)
        else:
            parser.add_argument(flag, type=type(default), default=default)
    return parser


def config_from_args(args):
    kw = {f.name: getattr(args, f.name) for f in dataclasses.fields(RunConfig)}
    cfg = RunConfig(**kw)
    if not cfg.base_dir:
        cfg.base_dir = default_base_dir()
    if cfg.unknown not in cfg.appliances:
        raise SystemExit(f'--unknown {cfg.unknown} is not in --appliances {cfg.appliances}')
    if abs(sum(cfg.periods) - 1) > 1e-6 or len(cfg.periods) != 4:
        raise SystemExit('--periods needs 4 fractions (A-train A-val B C) that sum to 1')
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=os.path.dirname(os.path.abspath(__file__)),
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(to_jsonable(obj), f, indent=2)
    os.replace(tmp, path)  # atomic: a crashed run never leaves a half-written results.json


def banner(text, width=78):
    print('=' * width)
    print(text)
    print('=' * width)
