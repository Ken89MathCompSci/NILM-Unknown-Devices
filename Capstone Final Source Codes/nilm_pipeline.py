"""
Unknown Appliance Discovery in NILM with Liquid Neural Networks
================================================================

Single-file version of notebooks nb1 ... nb6. Each notebook is one stage:

    1  Preprocessing        (nb1)  UK-DALE house 1 -> synthetic aggregates, seq2point windows
    2  LNN-K training       (nb2)  one LNN per known appliance
    3  Residual detection   (nb3)  r = agg - sum(LNN-K), Youden threshold, flagged windows
    4  Siamese clustering   (nb4)  profile embeddings + K-Means / Spectral clustering
    5  LNN-U training       (nb5)  model for the unknown appliance, before/after disaggregation
    6  Benchmark            (nb6)  LSTM vs Transformer vs LNN residual detection

Every stage reads the files the previous stage saved, so stages can be run
one at a time (for example after a crash), as long as they run in order once.

Usage
-----
    python nilm_pipeline.py                         # all stages, 1..6
    python nilm_pipeline.py --stages 3 4 5          # only some stages
    python nilm_pipeline.py --base-dir D:/nilm      # choose the data/model folder

Folder layout under --base-dir (created as needed):

    datasets/raw/ukdale.h5            <- put the UK-DALE file here (needed by stage 1)
    datasets/preprocessed_ukdale/     <- stage 1 output
    models/lnn_k/                     <- stage 2 output (stage 5 adds microwave/)
    models/residual_detection/        <- stage 3 output
    models/siamese_clustering/        <- stage 4 output
    models/lnn_u/                     <- stage 5 output
    models/benchmarks/                <- stage 6 output

On Google Colab, Drive is mounted and --base-dir defaults to
/content/drive/MyDrive/Colab Notebooks/NILM-trainings-capstone-project,
the folder the notebooks used.

Dependencies: torch, numpy, pandas, scikit-learn, matplotlib, tqdm, and
nilmtk (stage 1 only): pip install git+https://github.com/nilmtk/nilmtk.git

Differences from the notebooks (behaviour is otherwise unchanged):
  * Stage 2 saves LNN-K models to models/lnn_k (nb2 used datasets/models/lnn_k,
    which nb3-nb6 could not find), and nb2's stray preprocessing config cell
    (which used the undefined COLAB variable) is dropped.
  * Figures are saved to disk and closed instead of shown.
  * The model classes and metric function are defined once and shared.
  * nb1's OFF-index loop rebuilt a set on every iteration; it is now built once
    (same result, much faster).
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
import warnings
from collections import Counter
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import (adjusted_rand_score, f1_score, mean_absolute_error,
                             normalized_mutual_info_score, precision_score,
                             recall_score, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

warnings.filterwarnings('ignore')

# =============================================================================
# Shared configuration
# =============================================================================

COLAB_BASE_DIR = '/content/drive/MyDrive/Colab Notebooks/NILM-trainings-capstone-project'

HOUSE_ID = 1
KNOWN_APPLIANCES = ['fridge freezer', 'kettle', 'washer dryer', 'dish washer']
UNKNOWN_APPLIANCE = 'microwave'
UNKNOWN_LABEL = 'U1'
ALL_APPLIANCES = KNOWN_APPLIANCES + [UNKNOWN_APPLIANCE]
ON_THRESHOLD = 10.0

MODEL_PARAMS = {'input_size': 1, 'hidden_size': 128, 'output_size': 1, 'dt': 0.1}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Paths:
    def __init__(self, base_dir):
        self.base = base_dir
        self.h5_file = os.path.join(base_dir, 'datasets', 'raw', 'ukdale.h5')
        self.data = os.path.join(base_dir, 'datasets', 'preprocessed_ukdale')
        self.lnn_k = os.path.join(base_dir, 'models', 'lnn_k')
        self.residual = os.path.join(base_dir, 'models', 'residual_detection')
        self.siamese = os.path.join(base_dir, 'models', 'siamese_clustering')
        self.lnn_u = os.path.join(base_dir, 'models', 'lnn_u')
        self.benchmark = os.path.join(base_dir, 'models', 'benchmarks')

    def seq2point(self, name):
        return os.path.join(self.data, f"house{HOUSE_ID}_{name.replace(' ', '_')}_seq2point.pt")

    @property
    def eval_data(self):
        return os.path.join(self.data, f'house{HOUSE_ID}_evaluation_data.pt')


def banner(text, width=80):
    print(f"{'=' * width}")
    print(text)
    print(f"{'=' * width}")


def save_fig(path):
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Figure: {path}")


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


# =============================================================================
# Shared models, dataset and metrics
# =============================================================================

class LiquidTimeLayer(nn.Module):
    def __init__(self, input_size, hidden_size, dt=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.dt = dt
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.tau = nn.Parameter(torch.ones(hidden_size))
        self.rec_weights = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        nn.init.xavier_uniform_(self.rec_weights)
        self.tanh = nn.Tanh()

    def forward(self, x, hidden=None):
        if hidden is None:
            hidden = torch.zeros(x.size(0), self.hidden_size, device=x.device)
        f_t = self.tanh(self.input_proj(x) + torch.matmul(hidden, self.rec_weights))
        dh = (-hidden / self.tau.unsqueeze(0) + f_t) * self.dt
        return hidden + dh


class LiquidNetworkModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dt=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.liquid_layer = LiquidTimeLayer(input_size, hidden_size, dt)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        hidden = None
        for t in range(x.size(1)):
            hidden = self.liquid_layer(x[:, t, :], hidden)
        return self.fc(hidden)


class NILMDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def compute_metrics(y_true, y_pred, threshold=ON_THRESHOLD):
    y_t, y_p = y_true.flatten(), y_pred.flatten()
    mae = mean_absolute_error(y_t, y_p)
    rmse = np.sqrt(np.mean((y_t - y_p) ** 2))
    energy_true = np.sum(np.clip(y_t, 0, None))
    energy_pred = np.sum(np.clip(y_p, 0, None))
    energy_err = np.abs(energy_true - energy_pred) / (energy_true + 1e-8)
    y_tb = (y_t > threshold).astype(int)
    y_pb = (y_p > threshold).astype(int)
    return {'mae': float(mae), 'rmse': float(rmse), 'energy_error': float(energy_err),
            'f1': float(f1_score(y_tb, y_pb, zero_division=0)),
            'precision': float(precision_score(y_tb, y_pb, zero_division=0)),
            'recall': float(recall_score(y_tb, y_pb, zero_division=0))}


@torch.no_grad()
def predict_watts(model, X, scaler, batch_size=512):
    """Run a seq2point model on normalised windows; return clipped predictions in watts."""
    model.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        p = model(X[i:i + batch_size].to(device)).cpu().numpy().squeeze()
        p_w = np.clip(p * scaler['std'] + scaler['mean'], 0, None)
        if p_w.ndim == 0:
            p_w = np.array([float(p_w)])
        preds.extend(p_w.tolist())
    return np.array(preds)


def load_lnn_k_models(paths, appliance_scalers, names=KNOWN_APPLIANCES, verbose=True):
    models, scalers, metrics = {}, {}, {}
    for name in names:
        cp_path = os.path.join(paths.lnn_k, name.replace(' ', '_'), 'lnn_k_best.pt')
        cp = torch.load(cp_path, map_location=device, weights_only=False)
        model = LiquidNetworkModel(**cp['model_params']).to(device)
        model.load_state_dict(cp['model_state_dict'])
        model.eval()
        models[name] = model
        scalers[name] = appliance_scalers[name]
        metrics[name] = cp.get('metrics', {})
        if verbose:
            m = metrics[name]
            print(f"  {name}: MAE={m.get('mae', 0):.1f}W, F1={m.get('f1', 0):.3f}")
    return models, scalers, metrics


# =============================================================================
# Stage 1: preprocessing (nb1)
# =============================================================================

def stage1_preprocessing(paths):
    import pandas as pd
    from nilmtk import DataSet

    OUTPUT_DIR = paths.data
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    WINDOW_SIZE = 100
    STRIDE = 20
    RESAMPLE_FREQ = '60S'
    MAX_SEQUENCES = 500000
    TRAIN_RATIO, VAL_RATIO = 0.7, 0.15
    OVERSAMPLE_ON_RATIO = 0.5
    MAX_OVERSAMPLE_FACTOR = 10

    banner("SYNTHETIC AGGREGATE PREPROCESSING")
    print(f"  Known: {KNOWN_APPLIANCES}")
    print(f"  Unknown: {UNKNOWN_APPLIANCE}")
    print(f"  synthetic_agg_known = sum({len(KNOWN_APPLIANCES)} known)")
    print(f"  synthetic_agg_full  = known + {UNKNOWN_APPLIANCE}")

    # --- Load all appliance channels ---
    print("\nLoading individual appliance channels from UK-DALE...\n")
    if not os.path.exists(paths.h5_file):
        raise FileNotFoundError(f"UK-DALE file not found: {paths.h5_file}")
    dataset = DataSet(paths.h5_file)
    elec = dataset.buildings[HOUSE_ID].elec

    sample_period_int = int(RESAMPLE_FREQ.replace('S', '').replace('T', ''))
    if 'T' in RESAMPLE_FREQ:
        sample_period_int *= 60

    raw_channels = {}
    for name in ALL_APPLIANCES:
        meter = None
        for m in elec.meters:
            if m.appliances and m.appliances[0].type.get('type', '') == name:
                meter = m
                break
        if meter is None:
            print(f"  ERROR: '{name}' not found!")
            continue
        data = next(meter.load(sample_period=sample_period_int))
        if isinstance(data, pd.DataFrame):
            data = data.iloc[:, 0]
        raw_channels[name] = data
        print(f"  {name}: {len(data):,} samples, "
              f"range [{data.min():.0f}, {data.max():.0f}]W, mean={data.mean():.1f}W")
    print(f"\nLoaded {len(raw_channels)} channels.")

    # --- Time-align ---
    print("Time-aligning all channels...\n")
    common_idx = raw_channels[ALL_APPLIANCES[0]].index
    for name in ALL_APPLIANCES[1:]:
        common_idx = common_idx.intersection(raw_channels[name].index)
    print(f"  Common timestamps: {len(common_idx):,}")
    print(f"  Time span: {common_idx[0]} to {common_idx[-1]}")
    print(f"  Duration: {(common_idx[-1] - common_idx[0]).days} days")

    channels = {}
    for name in ALL_APPLIANCES:
        vals = raw_channels[name].loc[common_idx].values.flatten()
        vals = np.clip(np.nan_to_num(vals, nan=0.0), 0, 5000)
        channels[name] = vals
        print(f"  {name}: mean={vals.mean():.1f}W, max={vals.max():.0f}W, "
              f"ON={(vals > ON_THRESHOLD).mean() * 100:.1f}%")
    N_TOTAL = len(common_idx)
    print(f"\n  Total aligned samples: {N_TOTAL:,}")

    # --- Synthetic aggregates ---
    print("Constructing synthetic aggregates...\n")
    synthetic_agg_known = np.zeros(N_TOTAL)
    for name in KNOWN_APPLIANCES:
        synthetic_agg_known += channels[name]
    synthetic_agg_full = synthetic_agg_known + channels[UNKNOWN_APPLIANCE]

    print("  synthetic_agg_known (4 appliances):")
    print(f"    mean={synthetic_agg_known.mean():.1f}W, std={synthetic_agg_known.std():.1f}W")
    print(f"    range=[{synthetic_agg_known.min():.0f}, {synthetic_agg_known.max():.0f}]W")
    print(f"\n  synthetic_agg_full (4 known + {UNKNOWN_APPLIANCE}):")
    print(f"    mean={synthetic_agg_full.mean():.1f}W, std={synthetic_agg_full.std():.1f}W")
    print(f"    range=[{synthetic_agg_full.min():.0f}, {synthetic_agg_full.max():.0f}]W")
    diff = synthetic_agg_full - synthetic_agg_known
    print(f"\n  Difference (= {UNKNOWN_APPLIANCE} contribution):")
    print(f"    mean={diff.mean():.1f}W, max={diff.max():.0f}W")
    print(f"    non-zero: {(diff > ON_THRESHOLD).sum():,} ({(diff > ON_THRESHOLD).mean() * 100:.1f}%)")

    fig, axes = plt.subplots(3, 1, figsize=(16, 8), sharex=True)
    vis = slice(0, min(5000, N_TOTAL))
    axes[0].plot(synthetic_agg_known[vis], 'b-', lw=0.5)
    axes[0].set_title('Synthetic Aggregate: Known Only'); axes[0].set_ylabel('W'); axes[0].grid(alpha=.3)
    axes[1].plot(synthetic_agg_full[vis], 'k-', lw=0.5)
    axes[1].set_title('Synthetic Aggregate: Full (known + unknown)'); axes[1].set_ylabel('W'); axes[1].grid(alpha=.3)
    axes[2].plot(channels[UNKNOWN_APPLIANCE][vis], 'r-', lw=0.5)
    axes[2].set_title(f'{UNKNOWN_APPLIANCE} (= difference)'); axes[2].set_ylabel('W'); axes[2].grid(alpha=.3)
    plt.tight_layout()
    save_fig(os.path.join(OUTPUT_DIR, 'synthetic_aggregates.png'))

    # --- Scalers ---
    print("Fitting scalers...\n")
    mains_scaler = StandardScaler().fit(synthetic_agg_known.reshape(-1, 1))
    MAINS_SCALER = {'mean': float(mains_scaler.mean_[0]), 'std': float(mains_scaler.scale_[0])}
    print("  Mains scaler (fitted on known-only aggregate):")
    print(f"    mean={MAINS_SCALER['mean']:.1f}W, std={MAINS_SCALER['std']:.1f}W")

    appliance_scalers = {}
    for name in ALL_APPLIANCES:
        sc = StandardScaler().fit(channels[name].reshape(-1, 1))
        appliance_scalers[name] = {'mean': float(sc.mean_[0]), 'std': float(sc.scale_[0])}
        print(f"  {name}: mean={sc.mean_[0]:.1f}W, std={sc.scale_[0]:.1f}W")

    # --- Window builders ---
    def create_seq2point(aggregate, appliance, window_size, stride, on_threshold,
                         oversample_ratio=0.5, max_oversample_factor=10):
        midpoint_offset = window_size // 2
        X_all, y_all, on_idx = [], [], []
        for i in range(0, len(aggregate) - window_size, stride):
            X_all.append(aggregate[i:i + window_size])
            y = appliance[i + midpoint_offset]
            y_all.append(y)
            if y > on_threshold:
                on_idx.append(len(X_all) - 1)
        X_all = np.array(X_all)
        y_all = np.array(y_all).reshape(-1, 1)
        on_idx = np.array(on_idx)
        on_set = set(on_idx.tolist())
        off_idx = np.array([i for i in range(len(X_all)) if i not in on_set])
        n_on, n_off = len(on_idx), len(off_idx)
        print(f"    Raw: {len(X_all)} ({n_on} ON, {n_off} OFF)")
        if n_on == 0 or n_off == 0:
            return X_all, y_all
        total = n_on + n_off
        target_on = min(int(total * oversample_ratio), n_on * max_oversample_factor)
        target_off = min(total - int(total * oversample_ratio), n_off)
        on_s = np.random.choice(on_idx, target_on, replace=(n_on < target_on))
        off_s = np.random.choice(off_idx, target_off, replace=(n_off < target_off))
        all_i = np.concatenate([on_s, off_s])
        np.random.shuffle(all_i)
        print(f"    Balanced: {len(all_i)} ({len(on_s)} ON, {len(off_s)} OFF, "
              f"ratio={100 * len(on_s) / len(all_i):.1f}%)")
        return X_all[all_i], y_all[all_i]

    def create_eval_windows(aggregate, appliance_channels, window_size, stride):
        mid = window_size // 2
        X_all = []
        y_all = {n: [] for n in appliance_channels}
        for i in range(0, len(aggregate) - window_size, stride):
            X_all.append(aggregate[i:i + window_size])
            for n in appliance_channels:
                y_all[n].append(appliance_channels[n][i + mid])
        return np.array(X_all), {n: np.array(v) for n, v in y_all.items()}

    def save_seq2point(name, X, y, aggregate_type, components):
        if len(X) > MAX_SEQUENCES:
            idx = np.random.choice(len(X), MAX_SEQUENCES, replace=False)
            X, y = X[idx], y[idx]
        X_n = (X - MAINS_SCALER['mean']) / MAINS_SCALER['std']
        y_n = (y - appliance_scalers[name]['mean']) / appliance_scalers[name]['std']
        n = len(X_n)
        t_end, v_end = int(n * TRAIN_RATIO), int(n * (TRAIN_RATIO + VAL_RATIO))
        save_dict = {
            'train_data': (torch.FloatTensor(X_n[:t_end]).unsqueeze(-1), torch.FloatTensor(y_n[:t_end])),
            'val_data': (torch.FloatTensor(X_n[t_end:v_end]).unsqueeze(-1), torch.FloatTensor(y_n[t_end:v_end])),
            'test_data': (torch.FloatTensor(X_n[v_end:]).unsqueeze(-1), torch.FloatTensor(y_n[v_end:])),
            'mains_scaler': MAINS_SCALER,
            'appliance_scaler': appliance_scalers[name],
            'metadata': {'appliance_name': name, 'house_id': HOUSE_ID,
                         'window_size': WINDOW_SIZE, 'stride': STRIDE,
                         'on_threshold': ON_THRESHOLD,
                         'aggregate_type': aggregate_type,
                         'aggregate_components': components,
                         'normalized': True, 'oversample_ratio': OVERSAMPLE_ON_RATIO}
        }
        fp = paths.seq2point(name)
        torch.save(save_dict, fp)
        mb = os.path.getsize(fp) / (1024 * 1024)
        print(f"    Train: {t_end}, Val: {v_end - t_end}, Test: {n - v_end}")
        print(f"    Saved: {fp} ({mb:.1f}MB)")
        return {'path': fp, 'size_mb': mb, 'train': t_end, 'val': v_end - t_end, 'test': n - v_end}

    # --- Known appliances (input = agg_known) ---
    banner("PROCESSING KNOWN APPLIANCES")
    results = {}
    for i, name in enumerate(KNOWN_APPLIANCES, 1):
        print(f"\n[{i}/{len(KNOWN_APPLIANCES)}] {name.upper()}")
        print("-" * 60)
        X, y = create_seq2point(synthetic_agg_known, channels[name], WINDOW_SIZE, STRIDE,
                                ON_THRESHOLD, OVERSAMPLE_ON_RATIO, MAX_OVERSAMPLE_FACTOR)
        results[name] = save_seq2point(name, X, y, 'synthetic_known_only', KNOWN_APPLIANCES)

    # --- Unknown appliance (input = agg_full) ---
    banner(f"PROCESSING UNKNOWN: {UNKNOWN_APPLIANCE.upper()} (input = agg_full)")
    X_mw, y_mw = create_seq2point(synthetic_agg_full, channels[UNKNOWN_APPLIANCE], WINDOW_SIZE, STRIDE,
                                  ON_THRESHOLD, OVERSAMPLE_ON_RATIO, MAX_OVERSAMPLE_FACTOR)
    results[UNKNOWN_APPLIANCE] = save_seq2point(UNKNOWN_APPLIANCE, X_mw, y_mw, 'synthetic_full', ALL_APPLIANCES)

    # --- Shared evaluation data ---
    banner("CREATING SHARED EVALUATION DATA")
    EVAL_STRIDE = STRIDE * 2
    X_eval, y_eval = create_eval_windows(synthetic_agg_full, channels, WINDOW_SIZE, EVAL_STRIDE)
    print(f"  Total windows: {len(X_eval):,}")
    for name in ALL_APPLIANCES:
        on_n = (y_eval[name] > ON_THRESHOLD).sum()
        print(f"    {name}: {on_n:,} ON ({on_n / len(X_eval) * 100:.1f}%)")

    X_eval_n = (X_eval - MAINS_SCALER['mean']) / MAINS_SCALER['std']
    n_eval = len(X_eval_n)
    val_s = int(n_eval * TRAIN_RATIO)
    test_s = int(n_eval * (TRAIN_RATIO + VAL_RATIO))
    eval_data = {
        'val': {'X': torch.FloatTensor(X_eval_n[val_s:test_s]).unsqueeze(-1),
                'y': {n: y_eval[n][val_s:test_s] for n in ALL_APPLIANCES}},
        'test': {'X': torch.FloatTensor(X_eval_n[test_s:]).unsqueeze(-1),
                 'y': {n: y_eval[n][test_s:] for n in ALL_APPLIANCES}},
        'mains_scaler': MAINS_SCALER,
        'appliance_scalers': appliance_scalers,
        'known_appliances': KNOWN_APPLIANCES,
        'unknown_appliance': UNKNOWN_APPLIANCE,
        'aggregate_type': 'synthetic_full',
        'metadata': {'window_size': WINDOW_SIZE, 'stride': EVAL_STRIDE, 'on_threshold': ON_THRESHOLD}
    }
    for split in ['val', 'test']:
        mw_on = (eval_data[split]['y'][UNKNOWN_APPLIANCE] > ON_THRESHOLD).sum()
        total = len(eval_data[split]['X'])
        print(f"  {split}: {total} windows, {mw_on} with {UNKNOWN_APPLIANCE} ON ({100 * mw_on / total:.1f}%)")
    torch.save(eval_data, paths.eval_data)
    mb = os.path.getsize(paths.eval_data) / (1024 * 1024)
    print(f"\n  Saved: {paths.eval_data} ({mb:.1f}MB)")

    # --- Summary ---
    banner("PREPROCESSING COMPLETE")
    print("  Approach: SYNTHETIC AGGREGATE")
    print(f"  Mains scaler: mean={MAINS_SCALER['mean']:.1f}W, std={MAINS_SCALER['std']:.1f}W")
    print("\n  Files:")
    total_mb = 0
    for name, r in results.items():
        agg = 'agg_known' if name in KNOWN_APPLIANCES else 'agg_full'
        print(f"    {name}: {r['train']}+{r['val']}+{r['test']} [{agg}] ({r['size_mb']:.1f}MB)")
        total_mb += r['size_mb']
    print(f"    evaluation_data: {len(eval_data['val']['X'])}+{len(eval_data['test']['X'])} [agg_full]")
    print(f"\n  Total: {total_mb + mb:.1f}MB")

    summary = {'approach': 'synthetic_aggregate', 'house_id': HOUSE_ID,
               'known_appliances': KNOWN_APPLIANCES, 'unknown_appliance': UNKNOWN_APPLIANCE,
               'mains_scaler': MAINS_SCALER, 'appliance_scalers': appliance_scalers,
               'window_size': WINDOW_SIZE, 'stride': STRIDE, 'resample_freq': RESAMPLE_FREQ,
               'agg_known_mean': float(synthetic_agg_known.mean()),
               'agg_full_mean': float(synthetic_agg_full.mean()),
               'total_samples': N_TOTAL}
    with open(os.path.join(OUTPUT_DIR, 'preprocessing_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)


# =============================================================================
# Stage 2: LNN-K training (nb2)
# =============================================================================

def stage2_lnn_k_training(paths):
    MODEL_DIR = paths.lnn_k
    os.makedirs(MODEL_DIR, exist_ok=True)

    TRAIN_PARAMS = {'batch_size': 128, 'epochs': 50, 'lr': 0.001,
                    'patience': 10, 'grad_clip': 1.0,
                    'lr_decay': 0.5, 'lr_patience': 5}

    print(f"Training {len(KNOWN_APPLIANCES)} LNN-K models (excluding {UNKNOWN_APPLIANCE})")
    print("Input: synthetic known-only aggregate")
    print(f"LNN params: {sum(p.numel() for p in LiquidNetworkModel(**MODEL_PARAMS).parameters()):,}")

    def train_lnn_k(appliance_name, data_path):
        print()
        banner(f"TRAINING: {appliance_name.upper()}")
        app_dir = os.path.join(MODEL_DIR, appliance_name.replace(' ', '_'))
        os.makedirs(app_dir, exist_ok=True)

        data = load(data_path)
        X_train, y_train = data['train_data']
        X_val, y_val = data['val_data']
        X_test, y_test = data['test_data']
        metadata = data['metadata']
        app_scaler = data['appliance_scaler']
        print(f"  Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
        print(f"  Aggregate type: {metadata.get('aggregate_type', 'unknown')}")

        train_loader = DataLoader(NILMDataset(X_train, y_train), batch_size=TRAIN_PARAMS['batch_size'], shuffle=True)
        val_loader = DataLoader(NILMDataset(X_val, y_val), batch_size=TRAIN_PARAMS['batch_size'], shuffle=False)

        model = LiquidNetworkModel(**MODEL_PARAMS).to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=TRAIN_PARAMS['lr'])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 'min', factor=TRAIN_PARAMS['lr_decay'], patience=TRAIN_PARAMS['lr_patience'])

        history = {'train_loss': [], 'val_loss': [], 'val_mae': [], 'val_f1': []}
        best_val_loss = float('inf')
        patience_counter = 0
        best_epoch = 0
        metrics = {}
        y_test_w = y_test.numpy().squeeze() * app_scaler['std'] + app_scaler['mean']

        for epoch in range(TRAIN_PARAMS['epochs']):
            model.train()
            t_loss = 0
            for X_b, y_b in tqdm(train_loader, desc=f"Ep {epoch + 1}", leave=False):
                X_b, y_b = X_b.to(device), y_b.to(device)
                optimizer.zero_grad()
                loss = criterion(model(X_b), y_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_PARAMS['grad_clip'])
                optimizer.step()
                t_loss += loss.item()
            t_loss /= len(train_loader)

            model.eval()
            v_loss = 0
            all_preds, all_targets = [], []
            with torch.no_grad():
                for X_b, y_b in val_loader:
                    X_b, y_b = X_b.to(device), y_b.to(device)
                    pred = model(X_b)
                    v_loss += criterion(pred, y_b).item()
                    p_w = np.clip(pred.cpu().numpy().squeeze() * app_scaler['std'] + app_scaler['mean'], 0, None)
                    t_w = y_b.cpu().numpy().squeeze() * app_scaler['std'] + app_scaler['mean']
                    all_preds.extend(p_w.tolist() if p_w.ndim > 0 else [float(p_w)])
                    all_targets.extend(t_w.tolist() if t_w.ndim > 0 else [float(t_w)])
            v_loss /= len(val_loader)
            preds_arr, targets_arr = np.array(all_preds), np.array(all_targets)
            val_mae = mean_absolute_error(targets_arr, preds_arr)
            val_f1 = f1_score((targets_arr > ON_THRESHOLD).astype(int),
                              (preds_arr > ON_THRESHOLD).astype(int), zero_division=0)

            history['train_loss'].append(t_loss)
            history['val_loss'].append(v_loss)
            history['val_mae'].append(val_mae)
            history['val_f1'].append(val_f1)

            scheduler.step(v_loss)
            lr = optimizer.param_groups[0]['lr']
            print(f"  Ep {epoch + 1:2d}: T={t_loss:.4f} V={v_loss:.4f} MAE={val_mae:.1f}W "
                  f"F1={val_f1:.3f} LR={lr:.6f}", end='')

            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_epoch = epoch + 1
                patience_counter = 0
                metrics = compute_metrics(y_test_w, predict_watts(model, X_test, app_scaler))
                torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'val_loss': v_loss, 'metrics': metrics,
                            'model_params': MODEL_PARAMS, 'metadata': metadata},
                           os.path.join(app_dir, 'lnn_k_best.pt'))
                print(f" *BEST* MAE={metrics['mae']:.1f}W F1={metrics['f1']:.3f}")
            else:
                patience_counter += 1
                print()
                if patience_counter >= TRAIN_PARAMS['patience']:
                    print(f"  Early stopping at epoch {epoch + 1}")
                    break

        with open(os.path.join(app_dir, 'training_history.json'), 'w') as f:
            json.dump({k: [float(v) for v in vals] for k, vals in history.items()}, f, indent=2)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].plot(history['train_loss'], label='Train'); axes[0].plot(history['val_loss'], label='Val')
        axes[0].axvline(best_epoch - 1, color='r', ls='--', alpha=.5)
        axes[0].set_title('Loss'); axes[0].legend(); axes[0].grid(alpha=.3)
        axes[1].plot(history['val_mae'], 'g'); axes[1].set_title('Val MAE (W)'); axes[1].grid(alpha=.3)
        axes[2].plot(history['val_f1'], 'orange'); axes[2].set_title('Val F1'); axes[2].grid(alpha=.3)
        plt.suptitle(f'{appliance_name} — Best epoch {best_epoch}', fontweight='bold')
        plt.tight_layout()
        save_fig(os.path.join(app_dir, 'training_curves.png'))

        print(f"\n  Best: epoch {best_epoch}, MAE={metrics['mae']:.1f}W, F1={metrics['f1']:.3f}")
        return {'appliance': appliance_name, 'best_epoch': best_epoch, 'metrics': metrics}

    banner("BATCH LNN-K TRAINING (KNOWN APPLIANCES ONLY)")
    results = {}
    for i, name in enumerate(KNOWN_APPLIANCES, 1):
        data_path = paths.seq2point(name)
        if not os.path.exists(data_path):
            print(f"  SKIP: {data_path} not found")
            continue
        print(f"\n[{i}/{len(KNOWN_APPLIANCES)}] {name}")
        results[name] = train_lnn_k(name, data_path)

    print()
    banner("LNN-K TRAINING COMPLETE")
    print(f"\n{'Appliance':<20} {'MAE (W)':<10} {'F1':<8} {'Epoch':<6}")
    print('-' * 50)
    for name, r in results.items():
        m = r['metrics']
        print(f"{name:<20} {m['mae']:<10.1f} {m['f1']:<8.3f} {r['best_epoch']:<6}")
    print(f"\nNote: {UNKNOWN_APPLIANCE} was NOT trained (it is the unknown appliance).")


# =============================================================================
# Stage 3: residual detection (nb3)
# =============================================================================

def stage3_residual_detection(paths):
    OUTPUT_DIR = paths.residual
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Evaluation data: {paths.eval_data}")
    print(f"Known: {KNOWN_APPLIANCES}")
    print(f"Unknown: {UNKNOWN_APPLIANCE}")

    # --- Load data & models ---
    print("Loading evaluation data (synthetic_agg_full windows)...\n")
    eval_data = load(paths.eval_data)
    MAINS_SCALER = eval_data['mains_scaler']
    appliance_scalers = eval_data['appliance_scalers']
    for split in ['val', 'test']:
        print(f"  {split}: {eval_data[split]['X'].shape[0]} windows")
        for name in ALL_APPLIANCES:
            y = eval_data[split]['y'][name]
            on_n = (y > ON_THRESHOLD).sum()
            print(f"    {name}: {on_n} ON ({100 * on_n / len(y):.1f}%)")
    print(f"\n  Mains scaler: mean={MAINS_SCALER['mean']:.1f}W, std={MAINS_SCALER['std']:.1f}W")
    print(f"  Aggregate type: {eval_data['aggregate_type']}")

    print("Loading LNN-K models...\n")
    lnn_models, lnn_scalers, _ = load_lnn_k_models(paths, appliance_scalers)

    def compute_residuals(X_windows):
        """residual = aggregate_midpoint - sum(LNN predictions), all in watts."""
        mid_idx = X_windows.shape[1] // 2
        agg_mid = X_windows[:, mid_idx, 0].numpy() * MAINS_SCALER['std'] + MAINS_SCALER['mean']
        predictions = {name: predict_watts(m, X_windows, lnn_scalers[name]) for name, m in lnn_models.items()}
        total_pred = np.sum(list(predictions.values()), axis=0)
        return np.clip(agg_mid - total_pred, 0, None), predictions, agg_mid

    # --- Residuals ---
    banner("COMPUTING RESIDUALS ON SHARED EVALUATION WINDOWS")
    residual_results = {}
    for split in ['val', 'test']:
        X = eval_data[split]['X']
        residuals, predictions, agg_mid = compute_residuals(X)
        mw_power = eval_data[split]['y'][UNKNOWN_APPLIANCE]
        mw_on = mw_power > ON_THRESHOLD
        residual_results[split] = {'residuals': residuals, 'predictions': predictions,
                                   'agg_mid': agg_mid, 'mw_power': mw_power, 'mw_on': mw_on, 'X': X}
        print(f"  {split} ({len(X)} windows):")
        print(f"    Aggregate: mean={agg_mid.mean():.1f}W")
        print(f"    Sum LNN-K: mean={sum(p.mean() for p in predictions.values()):.1f}W")
        print(f"    Residual: mean={residuals.mean():.1f}W, std={residuals.std():.1f}W")
        print(f"    {UNKNOWN_APPLIANCE} ON: {mw_on.sum()}/{len(mw_on)} ({100 * mw_on.mean():.1f}%)")
        print(f"    Residual when {UNKNOWN_APPLIANCE} ON: mean={residuals[mw_on].mean():.1f}W")
        print(f"    Residual when {UNKNOWN_APPLIANCE} OFF: mean={residuals[~mw_on].mean():.1f}W\n")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, split in zip(axes, ['val', 'test']):
        r = residual_results[split]
        ax.hist(r['residuals'][~r['mw_on']], bins=80, alpha=0.6, label=f'{UNKNOWN_APPLIANCE} OFF', density=True)
        ax.hist(r['residuals'][r['mw_on']], bins=80, alpha=0.6, label=f'{UNKNOWN_APPLIANCE} ON', density=True)
        ax.set_title(f'{split.upper()}: Residual Distribution')
        ax.set_xlabel('Residual (W)'); ax.legend(); ax.grid(alpha=0.3)
    plt.suptitle('Residual Separation: Unknown OFF vs Unknown ON', fontweight='bold')
    plt.tight_layout()
    save_fig(os.path.join(OUTPUT_DIR, 'residual_distributions.png'))

    # --- Threshold calibration (validation) ---
    banner("THRESHOLD CALIBRATION")
    val_r = residual_results['val']
    labels = val_r['mw_on'].astype(int)
    scores = val_r['residuals']
    fpr, tpr, thresholds = roc_curve(labels, scores)
    roc_auc = roc_auc_score(labels, scores)
    j_scores = tpr - fpr
    best_j_idx = np.argmax(j_scores)
    DETECTION_THRESHOLD = thresholds[best_j_idx]
    off_residuals = val_r['residuals'][~val_r['mw_on']]
    threshold_95 = np.percentile(off_residuals, 95)
    threshold_99 = np.percentile(off_residuals, 99)

    print(f"  ROC AUC: {roc_auc:.3f}")
    print(f"  Youden's J optimal threshold: {DETECTION_THRESHOLD:.1f}W")
    print(f"    TPR at threshold: {tpr[best_j_idx]:.3f}")
    print(f"    FPR at threshold: {fpr[best_j_idx]:.3f}")
    print(f"    J = {j_scores[best_j_idx]:.3f}")
    print(f"  95th percentile (OFF): {threshold_95:.1f}W")
    print(f"  99th percentile (OFF): {threshold_99:.1f}W")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(fpr, tpr, 'b-', lw=2, label=f'ROC (AUC={roc_auc:.3f})')
    axes[0].plot(fpr[best_j_idx], tpr[best_j_idx], 'ro', ms=10, label=f'Youden ({DETECTION_THRESHOLD:.0f}W)')
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=.3)
    axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR'); axes[0].set_title('ROC Curve')
    axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].hist(off_residuals, bins=80, alpha=.6, label='Unknown OFF', density=True)
    axes[1].hist(val_r['residuals'][val_r['mw_on']], bins=80, alpha=.6, label='Unknown ON', density=True)
    axes[1].axvline(DETECTION_THRESHOLD, color='r', ls='--', lw=2, label=f'Threshold={DETECTION_THRESHOLD:.0f}W')
    axes[1].set_xlabel('Residual (W)'); axes[1].set_title('Threshold Placement'); axes[1].legend(); axes[1].grid(alpha=.3)
    plt.tight_layout()
    save_fig(os.path.join(OUTPUT_DIR, 'threshold_calibration.png'))

    # --- Detection results (test) ---
    banner(f"DETECTION RESULTS (TEST SET) — Threshold: {DETECTION_THRESHOLD:.1f}W")
    test_r = residual_results['test']
    detected = test_r['residuals'] > DETECTION_THRESHOLD
    tp = (detected & test_r['mw_on']).sum()
    fp = (detected & ~test_r['mw_on']).sum()
    fn = (~detected & test_r['mw_on']).sum()
    tn = (~detected & ~test_r['mw_on']).sum()
    recall = tp / (tp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    test_auc = roc_auc_score(test_r['mw_on'].astype(int), test_r['residuals'])

    print(f"  {UNKNOWN_APPLIANCE} Detection:")
    print(f"    TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    print(f"    Recall:    {recall:.3f}")
    print(f"    Precision: {precision:.3f}")
    print(f"    F1:        {f1:.3f}")
    print(f"    AUC:       {test_auc:.3f}")

    print("\n  Per-appliance false positive analysis:")
    for name in KNOWN_APPLIANCES:
        known_only = (eval_data['test']['y'][name] > ON_THRESHOLD) & ~test_r['mw_on']
        if known_only.sum() > 0:
            false_det = (detected & known_only).sum()
            print(f"    {name}: {false_det}/{known_only.sum()} falsely flagged "
                  f"({false_det / known_only.sum() * 100:.1f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    ax.scatter(test_r['mw_power'][~detected], test_r['residuals'][~detected], alpha=0.2, s=5, c='blue', label='Not detected')
    ax.scatter(test_r['mw_power'][detected], test_r['residuals'][detected], alpha=0.2, s=5, c='red', label='Detected')
    ax.axhline(DETECTION_THRESHOLD, color='k', ls='--', label=f'Threshold={DETECTION_THRESHOLD:.0f}W')
    ax.set_xlabel(f'{UNKNOWN_APPLIANCE} Power (W)'); ax.set_ylabel('Residual (W)')
    ax.set_title('Residual vs Actual Unknown Power'); ax.legend(); ax.grid(alpha=.3)
    ax = axes[1]
    n_vis = min(500, len(test_r['residuals']))
    ax.plot(test_r['residuals'][:n_vis], 'b-', alpha=.7, lw=.8, label='Residual')
    ax.plot(test_r['mw_power'][:n_vis], 'r-', alpha=.5, lw=.8, label=f'{UNKNOWN_APPLIANCE} actual')
    ax.axhline(DETECTION_THRESHOLD, color='k', ls='--', alpha=.5, label='Threshold')
    ax.set_xlabel('Window'); ax.set_ylabel('W'); ax.set_title('Residual vs Actual (trace)')
    ax.legend(); ax.grid(alpha=.3)
    plt.tight_layout()
    save_fig(os.path.join(OUTPUT_DIR, 'detection_results.png'))

    # --- Extract flagged segments for stage 4 ---
    banner("EXTRACTING DETECTED SEGMENTS FOR SIAMESE CLUSTERING")
    X_test = test_r['X']
    residuals = test_r['residuals']
    flagged_mask = residuals > DETECTION_THRESHOLD

    # Ground-truth labels are for evaluation only; the Siamese network never sees them.
    flagged_windows, flagged_residuals, flagged_labels = [], [], []
    for idx in np.where(flagged_mask)[0]:
        flagged_windows.append(X_test[idx])
        flagged_residuals.append(residuals[idx])
        if eval_data['test']['y'][UNKNOWN_APPLIANCE][idx] > ON_THRESHOLD:
            flagged_labels.append(UNKNOWN_APPLIANCE)
        else:
            max_power, max_name = 0, 'background'
            for name in KNOWN_APPLIANCES:
                p = eval_data['test']['y'][name][idx]
                if p > max_power:
                    max_power, max_name = p, name
            flagged_labels.append(max_name)

    flagged_windows = torch.stack(flagged_windows)
    flagged_residuals = np.array(flagged_residuals)
    flagged_labels = np.array(flagged_labels)

    print(f"  Total flagged: {len(flagged_windows)}")
    print("  Breakdown:")
    for label, count in sorted(Counter(flagged_labels).items(), key=lambda x: -x[1]):
        tag = 'UNKNOWN' if label == UNKNOWN_APPLIANCE else 'FP'
        print(f"    {label}: {count} ({100 * count / len(flagged_labels):.1f}%) [{tag}]")

    known_clean_windows = {}
    for name in KNOWN_APPLIANCES:
        clean_mask = ~flagged_mask & (eval_data['test']['y'][name] > ON_THRESHOLD)
        if clean_mask.sum() > 0:
            known_clean_windows[name] = X_test[clean_mask]
            print(f"  Clean {name}: {clean_mask.sum()} windows")

    segments_path = os.path.join(OUTPUT_DIR, 'detected_segments.pt')
    torch.save({'flagged_windows': flagged_windows,
                'flagged_residuals': flagged_residuals,
                'flagged_labels': flagged_labels,
                'known_clean_windows': known_clean_windows,
                'mains_scaler': MAINS_SCALER,
                'detection_threshold': float(DETECTION_THRESHOLD)}, segments_path)
    print(f"\n  Saved: {segments_path}")

    config = {
        'version': 'residual_detection_synthetic_agg',
        'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S'),
        'approach': 'synthetic_aggregate',
        'known_appliances': KNOWN_APPLIANCES,
        'unknown_appliance': UNKNOWN_APPLIANCE,
        'detection_threshold': float(DETECTION_THRESHOLD),
        'threshold_method': 'youden_j_optimal',
        'threshold_95th': float(threshold_95),
        'threshold_99th': float(threshold_99),
        'val_roc_auc': float(roc_auc),
        'test_roc_auc': float(test_auc),
        'test_results': {'recall': float(recall), 'precision': float(precision), 'f1': float(f1),
                         'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
                         'total_flagged': int(flagged_mask.sum()),
                         'total_windows': int(len(residuals))},
        'residual_stats': {'mw_off_mean': float(residuals[~test_r['mw_on']].mean()),
                           'mw_on_mean': float(residuals[test_r['mw_on']].mean())}
    }
    with open(os.path.join(OUTPUT_DIR, 'detection_config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    banner("RESIDUAL DETECTION COMPLETE")
    print(f"  Threshold: {DETECTION_THRESHOLD:.1f}W")
    print(f"  Test AUC: {test_auc:.3f}")
    print(f"  Recall: {recall:.3f}, Precision: {precision:.3f}, F1: {f1:.3f}")
    print(f"  Total flagged: {flagged_mask.sum()} / {len(residuals)}")


# =============================================================================
# Stage 4: Siamese clustering (nb4)
# =============================================================================

class ProfileEncoder(nn.Module):
    def __init__(self, input_dim, embedding_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, embedding_dim))

    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=1)


class SiameseNet(nn.Module):
    def __init__(self, input_dim, embedding_dim=32):
        super().__init__()
        self.encoder = ProfileEncoder(input_dim, embedding_dim)

    def forward(self, x1, x2):
        return self.encoder(x1), self.encoder(x2)


class ContrastiveLoss(nn.Module):
    def __init__(self, margin=2.0):
        super().__init__()
        self.margin = margin

    def forward(self, e1, e2, label):
        dist = F.pairwise_distance(e1, e2, p=2)
        loss = (1 - label) * 0.5 * dist.pow(2) + label * 0.5 * F.relu(self.margin - dist).pow(2)
        return loss.mean(), dist


class PairDataset(Dataset):
    def __init__(self, class_data, pairs_per_combo):
        self.pairs, self.labels = [], []
        names = list(class_data.keys())
        for name in names:  # same-class pairs (label 0)
            d = class_data[name]
            for _ in range(pairs_per_combo):
                i, j = np.random.choice(len(d), 2, replace=True)
                self.pairs.append((d[i], d[j]))
                self.labels.append(0)
        for i, n1 in enumerate(names):  # different-class pairs (label 1)
            for n2 in names[i + 1:]:
                for _ in range(pairs_per_combo):
                    a = class_data[n1][np.random.randint(len(class_data[n1]))]
                    b = class_data[n2][np.random.randint(len(class_data[n2]))]
                    self.pairs.append((a, b))
                    self.labels.append(1)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        a, b = self.pairs[idx]
        return torch.FloatTensor(a), torch.FloatTensor(b), torch.FloatTensor([self.labels[idx]])


def stage4_siamese_clustering(paths):
    from sklearn.cluster import KMeans, SpectralClustering
    from sklearn.manifold import TSNE

    OUTPUT_DIR = paths.siamese
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    SEGMENTS_PATH = os.path.join(paths.residual, 'detected_segments.pt')

    SIAMESE_PARAMS = {'embedding_dim': 32, 'margin': 2.0, 'lr': 0.001,
                      'epochs': 30, 'batch_size': 256, 'pairs_per_combo': 8000}
    print(f"Segments: {SEGMENTS_PATH}")

    # --- Load segments & models ---
    print("Loading detected segments...\n")
    segments = load(SEGMENTS_PATH)
    flagged_windows = segments['flagged_windows']
    flagged_labels = segments['flagged_labels']
    known_clean_windows = segments['known_clean_windows']
    MAINS_SCALER = segments['mains_scaler']
    print(f"  Flagged: {len(flagged_windows)} windows")
    print(f"  Labels: {dict(Counter(flagged_labels))}")
    print("  Clean known:")
    for name, w in known_clean_windows.items():
        print(f"    {name}: {len(w)} windows")

    print("\nLoading LNN-K models...")
    appliance_scalers = load(paths.eval_data)['appliance_scalers']
    lnn_models, lnn_scalers, _ = load_lnn_k_models(paths, appliance_scalers, verbose=False)
    for name in lnn_models:
        print(f"  {name}: loaded")

    @torch.no_grad()
    def compute_lnn_profiles(X_windows, batch_size=512):
        names = list(lnn_models.keys())
        N = len(X_windows)
        predictions = np.zeros((N, len(names)))
        agg_mid = np.zeros(N)
        mid_idx = X_windows.shape[1] // 2
        for b in range(0, N, batch_size):
            X_b = X_windows[b:b + batch_size].to(device)
            agg_mid[b:b + len(X_b)] = X_b[:, mid_idx, 0].cpu().numpy() * MAINS_SCALER['std'] + MAINS_SCALER['mean']
            for j, name in enumerate(names):
                sc = lnn_scalers[name]
                p = lnn_models[name](X_b).cpu().numpy().squeeze()
                p_w = np.clip(p * sc['std'] + sc['mean'], 0, None)
                if p_w.ndim == 0:
                    p_w = np.array([float(p_w)])
                predictions[b:b + len(X_b), j] = p_w
        residual = np.clip(agg_mid - predictions.sum(axis=1), 0, None)
        profiles = np.column_stack([predictions, residual, agg_mid])
        feat_names = [f"{n}_pred" for n in names] + ['residual', 'aggregate']
        return profiles, feat_names

    # --- Profiles ---
    banner("COMPUTING LNN PROFILES")
    known_profiles = {}
    for name in KNOWN_APPLIANCES:
        if name not in known_clean_windows or len(known_clean_windows[name]) == 0:
            print(f"  {name}: 0 clean segments (skip)")
            continue
        known_profiles[name], _ = compute_lnn_profiles(known_clean_windows[name])
        print(f"  {name}: {len(known_profiles[name])} profiles")
    detected_profiles, feat_names = compute_lnn_profiles(flagged_windows)
    detected_labels = flagged_labels
    print(f"\n  Detected: {len(detected_profiles)} profiles")
    print(f"  Features: {feat_names}")

    # --- Pairs ---
    profile_scaler = StandardScaler().fit(np.concatenate(list(known_profiles.values()), axis=0))
    known_norm = {name: profile_scaler.transform(p) for name, p in known_profiles.items()}
    pair_dataset = PairDataset(known_norm, SIAMESE_PARAMS['pairs_per_combo'])
    pair_loader = DataLoader(pair_dataset, batch_size=SIAMESE_PARAMS['batch_size'], shuffle=True)
    print(f"Pairs: {len(pair_dataset)} (same: {sum(1 for l in pair_dataset.labels if l == 0)}, "
          f"diff: {sum(1 for l in pair_dataset.labels if l == 1)})")

    # --- Train Siamese ---
    model = SiameseNet(len(feat_names), SIAMESE_PARAMS['embedding_dim']).to(device)
    criterion = ContrastiveLoss(SIAMESE_PARAMS['margin'])
    optimizer = optim.Adam(model.parameters(), lr=SIAMESE_PARAMS['lr'])
    history = {'train_loss': [], 'same_dist': [], 'diff_dist': []}

    for epoch in range(SIAMESE_PARAMS['epochs']):
        model.train()
        total_loss, same_d, diff_d, n_s, n_d = 0, 0, 0, 0, 0
        for a, b, label in tqdm(pair_loader, desc=f"Ep {epoch + 1}", leave=False):
            a, b, label = a.to(device), b.to(device), label.to(device)
            optimizer.zero_grad()
            e1, e2 = model(a, b)
            loss, dist = criterion(e1, e2, label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            mask_s = label.squeeze() == 0
            mask_d = label.squeeze() == 1
            if mask_s.sum() > 0:
                same_d += dist[mask_s].sum().item(); n_s += mask_s.sum().item()
            if mask_d.sum() > 0:
                diff_d += dist[mask_d].sum().item(); n_d += mask_d.sum().item()
        avg_loss = total_loss / len(pair_loader)
        avg_same = same_d / max(n_s, 1)
        avg_diff = diff_d / max(n_d, 1)
        history['train_loss'].append(avg_loss)
        history['same_dist'].append(avg_same)
        history['diff_dist'].append(avg_diff)
        print(f"Ep {epoch + 1}: loss={avg_loss:.4f} same_d={avg_same:.3f} diff_d={avg_diff:.3f} "
              f"ratio={avg_diff / max(avg_same, 1e-8):.1f}x")

    torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, 'siamese_best.pt'))
    print(f"\nFinal: same={history['same_dist'][-1]:.3f}, diff={history['diff_dist'][-1]:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    axes[0].plot(history['train_loss']); axes[0].set_title('Loss'); axes[0].grid(alpha=.3)
    axes[1].plot(history['same_dist'], label='Same'); axes[1].plot(history['diff_dist'], label='Diff')
    axes[1].set_title('Distances'); axes[1].legend(); axes[1].grid(alpha=.3)
    axes[2].plot([d / max(s, 1e-8) for s, d in zip(history['same_dist'], history['diff_dist'])])
    axes[2].set_title('Separation Ratio'); axes[2].grid(alpha=.3)
    plt.tight_layout()
    save_fig(os.path.join(OUTPUT_DIR, 'siamese_training.png'))

    # --- Embed & cluster ---
    model.eval()
    with torch.no_grad():
        embeddings = model.encoder(torch.FloatTensor(profile_scaler.transform(detected_profiles)).to(device)).cpu().numpy()
    print(f"Embeddings: {embeddings.shape}")

    banner("CLUSTERING DETECTED SEGMENTS")
    n_expected = len(set(detected_labels))
    print(f"Ground truth classes: {n_expected} ({dict(Counter(detected_labels))})\n")

    def score(labels):
        return {'labels': labels,
                'ari': adjusted_rand_score(detected_labels, labels),
                'nmi': normalized_mutual_info_score(detected_labels, labels),
                'sil': silhouette_score(embeddings, labels) if len(set(labels)) > 1 else 0}

    cluster_results = {}
    for k in [n_expected, n_expected + 1, n_expected - 1]:
        if k < 2:
            continue
        r = score(KMeans(n_clusters=k, random_state=42, n_init=10).fit(embeddings).labels_)
        cluster_results[f'KMeans(k={k})'] = r
        print(f"KMeans(k={k}): ARI={r['ari']:.3f} NMI={r['nmi']:.3f} Sil={r['sil']:.3f}")
    for k in [n_expected, n_expected + 1]:
        try:
            sp = SpectralClustering(n_clusters=k, random_state=42, affinity='nearest_neighbors').fit(embeddings)
            r = score(sp.labels_)
            cluster_results[f'Spectral(k={k})'] = r
            print(f"Spectral(k={k}): ARI={r['ari']:.3f} NMI={r['nmi']:.3f} Sil={r['sil']:.3f}")
        except Exception:
            pass

    best_method = max(cluster_results, key=lambda x: cluster_results[x]['ari'])
    best_labels = cluster_results[best_method]['labels']
    print(f"\nBest: {best_method} (ARI={cluster_results[best_method]['ari']:.3f})")

    banner(f"CLUSTER ANALYSIS — {best_method}")
    unknown_cluster_id = None
    unknown_cluster_purity = 0
    for c in sorted(set(best_labels)):
        mask = best_labels == c
        n = mask.sum()
        gt = Counter(detected_labels[mask])
        dominant = gt.most_common(1)[0]
        n_mw = gt.get(UNKNOWN_APPLIANCE, 0)
        purity = n_mw / n if n > 0 else 0
        print(f"  Cluster {c}: {n} segments")
        print(f"    Dominant: {dominant[0]} ({dominant[1]}, {dominant[1] / n * 100:.1f}%)")
        print(f"    {UNKNOWN_APPLIANCE}: {n_mw} ({purity * 100:.1f}%)")
        print(f"    Breakdown: {dict(gt)}")
        if n_mw > 0 and purity > unknown_cluster_purity:
            unknown_cluster_id = c
            unknown_cluster_purity = purity

    if unknown_cluster_id is not None:
        unk_mask = best_labels == unknown_cluster_id
        n_true = (detected_labels[unk_mask] == UNKNOWN_APPLIANCE).sum()
        prec = n_true / unk_mask.sum()
        rec = n_true / (detected_labels == UNKNOWN_APPLIANCE).sum()
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        print(f"\n  Unknown cluster: {unknown_cluster_id}")
        print(f"    Purity: {unknown_cluster_purity * 100:.1f}%")
        print(f"    Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}")

    # --- Visualisations ---
    n_vis = min(5000, len(embeddings))
    vis_idx = (np.random.choice(len(embeddings), n_vis, replace=False)
               if len(embeddings) > n_vis else np.arange(len(embeddings)))
    emb_2d = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(embeddings[vis_idx])
    colors = {'fridge freezer': 'blue', 'kettle': 'green', 'washer dryer': 'orange',
              'dish washer': 'purple', 'microwave': 'red', 'background': 'gray'}

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for label in sorted(set(detected_labels)):
        m = detected_labels[vis_idx] == label
        is_unk = label == UNKNOWN_APPLIANCE
        axes[0].scatter(emb_2d[m, 0], emb_2d[m, 1], c=colors.get(label, 'gray'), alpha=0.5, s=15,
                        marker='x' if is_unk else 'o', label=f"{label}{' (UNK)' if is_unk else ''}")
    axes[0].set_title('Ground Truth'); axes[0].legend(fontsize=7); axes[0].grid(alpha=.3)
    cmap = plt.cm.tab10(np.linspace(0, 1, len(set(best_labels))))
    for j, c in enumerate(sorted(set(best_labels))):
        m = best_labels[vis_idx] == c
        axes[1].scatter(emb_2d[m, 0], emb_2d[m, 1], c=[cmap[j]], alpha=0.5, s=15, label=f'Cluster {c}')
    axes[1].set_title(f'{best_method}'); axes[1].legend(fontsize=8); axes[1].grid(alpha=.3)
    plt.suptitle('Siamese Embeddings: Ground Truth vs Clusters', fontweight='bold')
    plt.tight_layout()
    save_fig(os.path.join(OUTPUT_DIR, 'clustering_tsne.png'))

    unique_c = sorted(set(best_labels))
    fig, axes_p = plt.subplots(1, len(unique_c), figsize=(5 * len(unique_c), 4))
    if len(unique_c) == 1:
        axes_p = [axes_p]
    for j, c in enumerate(unique_c):
        mask = best_labels == c
        dominant = Counter(detected_labels[mask]).most_common(1)[0]
        axes_p[j].bar(range(len(feat_names)), detected_profiles[mask].mean(axis=0),
                      yerr=detected_profiles[mask].std(axis=0), capsize=3, alpha=0.7,
                      color='red' if c == unknown_cluster_id else 'steelblue')
        axes_p[j].set_xticks(range(len(feat_names)))
        axes_p[j].set_xticklabels([n.replace('_pred', '') for n in feat_names], rotation=45, fontsize=8)
        axes_p[j].set_title(f"Cluster {c} (n={mask.sum()})\n{dominant[0]} ({dominant[1]})", fontsize=9, fontweight='bold')
        axes_p[j].set_ylabel('Watts'); axes_p[j].grid(alpha=.3)
    plt.suptitle(f'{best_method}: Cluster LNN Profiles', fontweight='bold')
    plt.tight_layout()
    save_fig(os.path.join(OUTPUT_DIR, 'cluster_profiles.png'))

    # --- Extract unknown cluster for LNN-U ---
    banner("EXTRACTING UNKNOWN CLUSTER FOR LNN-U")
    if unknown_cluster_id is None:
        print("ERROR: No unknown cluster identified.")
    else:
        unk_mask = best_labels == unknown_cluster_id
        unk_windows = flagged_windows[unk_mask]
        unk_labels = detected_labels[unk_mask]
        n_true_mw = (unk_labels == UNKNOWN_APPLIANCE).sum()
        n_contam = (unk_labels != UNKNOWN_APPLIANCE).sum()
        print(f"  Unknown cluster {unknown_cluster_id}: {len(unk_windows)} windows")
        print(f"    True {UNKNOWN_APPLIANCE}: {n_true_mw} ({100 * n_true_mw / len(unk_windows):.1f}%)")
        print(f"    Contamination: {n_contam} ({100 * n_contam / len(unk_windows):.1f}%)")
        print(f"    Breakdown: {dict(Counter(unk_labels))}")
        cluster_path = os.path.join(OUTPUT_DIR, 'unknown_cluster_data.pt')
        torch.save({'unknown_cluster_id': unknown_cluster_id,
                    'unknown_windows': unk_windows,
                    'unknown_labels': unk_labels,
                    'mains_scaler': MAINS_SCALER,
                    'all_labels': best_labels,
                    'all_profiles': detected_profiles,
                    'profile_scaler': {'mean': profile_scaler.mean_.tolist(),
                                       'scale': profile_scaler.scale_.tolist()},
                    'feat_names': feat_names}, cluster_path)
        print(f"\n  Saved: {cluster_path}")

    summary = {
        'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S'),
        'approach': 'synthetic_aggregate',
        'best_method': best_method,
        'best_ari': float(cluster_results[best_method]['ari']),
        'best_nmi': float(cluster_results[best_method]['nmi']),
        'best_sil': float(cluster_results[best_method]['sil']),
        'unknown_cluster_id': int(unknown_cluster_id) if unknown_cluster_id is not None else None,
        'unknown_cluster_purity': float(unknown_cluster_purity),
        'total_flagged': int(len(detected_labels)),
        'siamese_params': SIAMESE_PARAMS,
        'all_results': {k: {'ari': float(v['ari']), 'nmi': float(v['nmi']), 'sil': float(v['sil'])}
                        for k, v in cluster_results.items()}
    }
    with open(os.path.join(OUTPUT_DIR, 'clustering_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print()
    banner("SIAMESE CLUSTERING COMPLETE")
    print(f"  Best: {best_method}, ARI={cluster_results[best_method]['ari']:.3f}")
    print(f"  Unknown cluster: {unknown_cluster_id}, purity={unknown_cluster_purity * 100:.1f}%")


# =============================================================================
# Stage 5: LNN-U training (nb5)
# =============================================================================

class WeightedNILMDataset(Dataset):
    def __init__(self, X, y, weights):
        self.X, self.y, self.w = X, y, weights

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.w[idx]


def stage5_lnn_u(paths):
    OUTPUT_DIR = paths.lnn_u
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    TRAIN_PARAMS = {'batch_size': 128, 'epochs': 50, 'lr': 0.001,
                    'patience': 10,     # F1 fluctuates more than MSE
                    'grad_clip': 1.0, 'lr_decay': 0.5, 'lr_patience': 5,
                    'on_weight': 5.0}   # weight ON-state errors 5x more than OFF-state

    print(f"Known: {KNOWN_APPLIANCES}")
    print(f"Unknown: {UNKNOWN_APPLIANCE} → {UNKNOWN_LABEL}")
    print("Model selection: BEST F1 (not MSE)")
    print(f"ON weight: {TRAIN_PARAMS['on_weight']}x")

    # --- Load data ---
    print("Loading confirmed unknown appliance data...\n")
    mw_data = load(paths.seq2point(UNKNOWN_APPLIANCE))
    X_train, y_train = mw_data['train_data']
    X_val, y_val = mw_data['val_data']
    X_test, y_test = mw_data['test_data']
    mw_scaler = mw_data['appliance_scaler']
    MAINS_SCALER = mw_data['mains_scaler']

    y_train_w = y_train.numpy().squeeze() * mw_scaler['std'] + mw_scaler['mean']
    y_val_w = y_val.numpy().squeeze() * mw_scaler['std'] + mw_scaler['mean']
    y_test_w = y_test.numpy().squeeze() * mw_scaler['std'] + mw_scaler['mean']

    print(f"  {UNKNOWN_APPLIANCE} data:")
    print(f"    Train: {X_train.shape} ({(y_train_w > ON_THRESHOLD).mean() * 100:.1f}% ON)")
    print(f"    Val:   {X_val.shape} ({(y_val_w > ON_THRESHOLD).mean() * 100:.1f}% ON)")
    print(f"    Test:  {X_test.shape} ({(y_test_w > ON_THRESHOLD).mean() * 100:.1f}% ON)")
    print(f"    Scaler: mean={mw_scaler['mean']:.1f}W, std={mw_scaler['std']:.1f}W")
    print(f"    Aggregate type: {mw_data['metadata'].get('aggregate_type', 'unknown')}")
    train_on_mask = y_train_w > ON_THRESHOLD

    print("Loading LNN-K models...\n")
    appliance_scalers = load(paths.eval_data)['appliance_scalers']
    lnn_models, lnn_scalers, lnn_metrics = load_lnn_k_models(paths, appliance_scalers)

    # --- Train LNN-U ---
    banner(f"TRAINING LNN-U: {UNKNOWN_APPLIANCE.upper()} ({UNKNOWN_LABEL})\n"
           f"  Selection criterion: BEST F1 (not MSE)\n  ON weight: {TRAIN_PARAMS['on_weight']}x")

    sample_weights = torch.ones(len(y_train))
    sample_weights[torch.from_numpy(np.asarray(train_on_mask))] = TRAIN_PARAMS['on_weight']
    train_loader = DataLoader(WeightedNILMDataset(X_train, y_train, sample_weights),
                              batch_size=TRAIN_PARAMS['batch_size'], shuffle=True)
    val_loader = DataLoader(NILMDataset(X_val, y_val), batch_size=TRAIN_PARAMS['batch_size'], shuffle=False)

    lnn_u = LiquidNetworkModel(**MODEL_PARAMS).to(device)
    optimizer = optim.Adam(lnn_u.parameters(), lr=TRAIN_PARAMS['lr'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', factor=TRAIN_PARAMS['lr_decay'], patience=TRAIN_PARAMS['lr_patience'])

    history = {'train_loss': [], 'val_loss': [], 'val_mae': [], 'val_f1': [], 'val_prec': [], 'val_rec': []}
    best_f1, patience_counter, best_epoch, best_metrics = 0, 0, 0, {}
    lnn_u_path = os.path.join(OUTPUT_DIR, 'lnn_u_best.pt')

    for epoch in range(TRAIN_PARAMS['epochs']):
        lnn_u.train()
        t_loss = 0
        for X_b, y_b, w_b in tqdm(train_loader, desc=f"Ep {epoch + 1}", leave=False):
            X_b, y_b, w_b = X_b.to(device), y_b.to(device), w_b.to(device)
            optimizer.zero_grad()
            loss = (w_b.unsqueeze(1) * (lnn_u(X_b) - y_b) ** 2).mean()  # weighted MSE
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lnn_u.parameters(), TRAIN_PARAMS['grad_clip'])
            optimizer.step()
            t_loss += loss.item()
        t_loss /= len(train_loader)

        lnn_u.eval()
        v_loss = 0
        all_preds, all_targets = [], []
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                pred = lnn_u(X_b)
                v_loss += nn.MSELoss()(pred, y_b).item()
                p_w = np.clip(pred.cpu().numpy().squeeze() * mw_scaler['std'] + mw_scaler['mean'], 0, None)
                t_w = y_b.cpu().numpy().squeeze() * mw_scaler['std'] + mw_scaler['mean']
                all_preds.extend(p_w.tolist() if p_w.ndim > 0 else [float(p_w)])
                all_targets.extend(t_w.tolist() if t_w.ndim > 0 else [float(t_w)])
        v_loss /= len(val_loader)

        preds_arr, targets_arr = np.array(all_preds), np.array(all_targets)
        t_bin = (targets_arr > ON_THRESHOLD).astype(int)
        p_bin = (preds_arr > ON_THRESHOLD).astype(int)
        val_mae = mean_absolute_error(targets_arr, preds_arr)
        val_f1 = f1_score(t_bin, p_bin, zero_division=0)
        val_prec = precision_score(t_bin, p_bin, zero_division=0)
        val_rec = recall_score(t_bin, p_bin, zero_division=0)
        for k, v in zip(history, [t_loss, v_loss, val_mae, val_f1, val_prec, val_rec]):
            history[k].append(v)

        scheduler.step(v_loss)
        lr = optimizer.param_groups[0]['lr']
        print(f"  Ep {epoch + 1:2d}: T={t_loss:.4f} V={v_loss:.4f} MAE={val_mae:.1f}W "
              f"F1={val_f1:.3f} P={val_prec:.3f} R={val_rec:.3f} LR={lr:.6f}", end='')

        if val_f1 > best_f1:  # select by F1, not val_loss
            best_f1, best_epoch, patience_counter = val_f1, epoch + 1, 0
            best_metrics = compute_metrics(y_test_w, predict_watts(lnn_u, X_test, mw_scaler))
            torch.save({'epoch': epoch,
                        'model_state_dict': lnn_u.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_loss': v_loss, 'val_f1': val_f1,
                        'metrics': best_metrics,
                        'model_params': MODEL_PARAMS,
                        'metadata': {'appliance_name': UNKNOWN_APPLIANCE, 'label': UNKNOWN_LABEL,
                                     'model_type': 'LNN-U', 'aggregate_type': 'synthetic_full',
                                     'selection_criterion': 'best_f1',
                                     'on_weight': TRAIN_PARAMS['on_weight']}}, lnn_u_path)
            print(f" *BEST_F1* test: MAE={best_metrics['mae']:.1f}W F1={best_metrics['f1']:.3f}")
        else:
            patience_counter += 1
            print()
            if patience_counter >= TRAIN_PARAMS['patience']:
                print(f"  Early stopping at epoch {epoch + 1} "
                      f"(no F1 improvement for {TRAIN_PARAMS['patience']} epochs)")
                break

    print(f"\n  Best: epoch {best_epoch}, val_F1={best_f1:.3f}, "
          f"test_MAE={best_metrics['mae']:.1f}W, test_F1={best_metrics['f1']:.3f}")

    # --- Training curves ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    axes[0, 0].plot(history['train_loss'], label='Train'); axes[0, 0].plot(history['val_loss'], label='Val')
    axes[0, 0].axvline(best_epoch - 1, color='r', ls='--', alpha=.5, label=f'Best (ep {best_epoch})')
    axes[0, 0].set_title('Loss (MSE)'); axes[0, 0].legend(); axes[0, 0].grid(alpha=.3)
    axes[0, 1].plot(history['val_mae'], 'g'); axes[0, 1].axvline(best_epoch - 1, color='r', ls='--', alpha=.5)
    axes[0, 1].set_title('Val MAE (W)'); axes[0, 1].grid(alpha=.3)
    axes[0, 2].plot(history['val_f1'], 'orange', lw=2, label='F1'); axes[0, 2].axvline(best_epoch - 1, color='r', ls='--', alpha=.5)
    axes[0, 2].set_title('Val F1 (selection criterion)'); axes[0, 2].grid(alpha=.3)
    axes[1, 0].plot(history['val_prec'], 'b', label='Precision'); axes[1, 0].plot(history['val_rec'], 'r', label='Recall')
    axes[1, 0].axvline(best_epoch - 1, color='gray', ls='--', alpha=.5)
    axes[1, 0].set_title('Val Precision / Recall'); axes[1, 0].legend(); axes[1, 0].grid(alpha=.3)
    names_bar = list(lnn_metrics.keys()) + [f'{UNKNOWN_LABEL} (LNN-U)']
    bar_colors = ['steelblue'] * len(KNOWN_APPLIANCES) + ['red']
    tick_labels = [n.split()[0] if ' ' in n else n for n in names_bar]
    f1_bar = [lnn_metrics[n].get('f1', 0) for n in KNOWN_APPLIANCES] + [best_metrics['f1']]
    axes[1, 1].bar(range(len(names_bar)), f1_bar, color=bar_colors)
    axes[1, 1].set_xticks(range(len(names_bar))); axes[1, 1].set_xticklabels(tick_labels, rotation=45, fontsize=8)
    axes[1, 1].set_title('F1: All Models'); axes[1, 1].set_ylim(0, 1); axes[1, 1].grid(alpha=.3)
    mae_bar = [lnn_metrics[n].get('mae', 0) for n in KNOWN_APPLIANCES] + [best_metrics['mae']]
    axes[1, 2].bar(range(len(names_bar)), mae_bar, color=bar_colors)
    axes[1, 2].set_xticks(range(len(names_bar))); axes[1, 2].set_xticklabels(tick_labels, rotation=45, fontsize=8)
    axes[1, 2].set_title('MAE (W): All Models'); axes[1, 2].grid(alpha=.3)
    plt.suptitle(f'LNN-U Training: {UNKNOWN_APPLIANCE} — Best epoch {best_epoch} (selected by F1)', fontweight='bold')
    plt.tight_layout()
    save_fig(os.path.join(OUTPUT_DIR, 'lnn_u_training_curves.png'))

    # --- Evaluate best model ---
    banner(f"LNN-U EVALUATION — {UNKNOWN_APPLIANCE.upper()} ({UNKNOWN_LABEL})")
    cp = torch.load(lnn_u_path, map_location=device, weights_only=False)
    lnn_u = LiquidNetworkModel(**cp['model_params']).to(device)
    lnn_u.load_state_dict(cp['model_state_dict'])
    lnn_u.eval()
    print(f"  Loaded best model from epoch {cp['epoch'] + 1} (F1={cp['val_f1']:.3f})")

    lnn_u_pred = predict_watts(lnn_u, X_test, mw_scaler)
    metrics_u = compute_metrics(y_test_w, lnn_u_pred)
    print(f"\n  LNN-U ({UNKNOWN_APPLIANCE}) Test Results:")
    print(f"    MAE:          {metrics_u['mae']:.2f}W")
    print(f"    RMSE:         {metrics_u['rmse']:.2f}W")
    print(f"    F1:           {metrics_u['f1']:.3f}")
    print(f"    Precision:    {metrics_u['precision']:.3f}")
    print(f"    Recall:       {metrics_u['recall']:.3f}")
    print(f"    Energy Error: {metrics_u['energy_error'] * 100:.1f}%")
    baseline_mae = mean_absolute_error(y_test_w, np.zeros_like(y_test_w))
    print(f"\n  Baseline (predict 0W): MAE={baseline_mae:.1f}W, F1=0.000")
    print(f"  Improvement: MAE {baseline_mae:.1f}W → {metrics_u['mae']:.1f}W "
          f"({(1 - metrics_u['mae'] / baseline_mae) * 100:.1f}% reduction)")
    print(f"  Improvement: F1 0.000 → {metrics_u['f1']:.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    n_vis = min(500, len(y_test_w))
    axes[0, 0].plot(y_test_w[:n_vis], 'r-', alpha=.7, lw=.8, label='Actual')
    axes[0, 0].plot(lnn_u_pred[:n_vis], 'b-', alpha=.7, lw=.8, label='Predicted')
    axes[0, 0].set_title(f'{UNKNOWN_APPLIANCE}: Prediction vs Actual'); axes[0, 0].legend(); axes[0, 0].grid(alpha=.3)
    axes[0, 1].scatter(y_test_w, lnn_u_pred, alpha=.1, s=5)
    max_v = max(y_test_w.max(), lnn_u_pred.max()) * 1.05
    axes[0, 1].plot([0, max_v], [0, max_v], 'r--', alpha=.5)
    axes[0, 1].set_xlabel('Actual (W)'); axes[0, 1].set_ylabel('Predicted (W)')
    axes[0, 1].set_title(f'MAE={metrics_u["mae"]:.1f}W'); axes[0, 1].grid(alpha=.3)
    errors = lnn_u_pred - y_test_w
    axes[1, 0].hist(errors, bins=80, alpha=.7, color='steelblue'); axes[1, 0].axvline(0, color='r', ls='--')
    axes[1, 0].set_title(f'Error (mean={errors.mean():.1f}W, std={errors.std():.1f}W)'); axes[1, 0].grid(alpha=.3)
    on_mask = y_test_w > ON_THRESHOLD
    if on_mask.sum() > 0:
        axes[1, 1].scatter(y_test_w[on_mask], lnn_u_pred[on_mask], alpha=.3, s=10, c='red')
        axes[1, 1].plot([0, y_test_w[on_mask].max()], [0, y_test_w[on_mask].max()], 'k--', alpha=.5)
        on_mae = mean_absolute_error(y_test_w[on_mask], lnn_u_pred[on_mask])
        axes[1, 1].set_title(f'ON-state: MAE={on_mae:.1f}W (n={on_mask.sum()})')
    axes[1, 1].set_xlabel('Actual (W)'); axes[1, 1].set_ylabel('Predicted (W)'); axes[1, 1].grid(alpha=.3)
    plt.suptitle(f'LNN-U: {UNKNOWN_APPLIANCE} ({UNKNOWN_LABEL}) Evaluation', fontweight='bold')
    plt.tight_layout()
    save_fig(os.path.join(OUTPUT_DIR, 'lnn_u_evaluation.png'))

    # --- Full disaggregation comparison ---
    banner("FULL DISAGGREGATION COMPARISON")
    mid_idx = X_test.shape[1] // 2
    agg_watts = X_test[:, mid_idx, 0].numpy() * MAINS_SCALER['std'] + MAINS_SCALER['mean']
    lnn_k_preds = {name: predict_watts(lnn_models[name], X_test, lnn_scalers[name]) for name in KNOWN_APPLIANCES}
    lnn_k_total = np.sum(list(lnn_k_preds.values()), axis=0)
    lnn_ku_total = lnn_k_total + lnn_u_pred

    agg_pos = np.clip(agg_watts, 0, None)
    agg_sum = agg_pos.sum()
    explained_k_raw = lnn_k_total.sum() / agg_sum * 100
    explained_k_capped = np.minimum(lnn_k_total, agg_pos).sum() / agg_sum * 100
    overpred_k = np.clip(lnn_k_total - agg_pos, 0, None).sum()
    explained_ku_raw = lnn_ku_total.sum() / agg_sum * 100
    explained_ku_capped = np.minimum(lnn_ku_total, agg_pos).sum() / agg_sum * 100
    overpred_ku = np.clip(lnn_ku_total - agg_pos, 0, None).sum()
    residual_before = np.clip(agg_watts - lnn_k_total, 0, None)
    residual_after = np.clip(agg_watts - lnn_ku_total, 0, None)
    mw_on = y_test_w > ON_THRESHOLD

    for title, total, exp_c, exp_r, over, res in [
            ("BEFORE (LNN-K only, 4 models)", lnn_k_total, explained_k_capped, explained_k_raw, overpred_k, residual_before),
            ("AFTER (LNN-K + LNN-U, 5 models)", lnn_ku_total, explained_ku_capped, explained_ku_raw, overpred_ku, residual_after)]:
        print(f"\n  {title}:")
        print(f"    Sum predictions: {total.sum():.0f}W")
        print(f"    Aggregate:       {agg_sum:.0f}W")
        print(f"    Energy explained (capped): {exp_c:.1f}%")
        print(f"    Overprediction:  {over:.0f}W ({exp_r:.1f}% raw)")
        print(f"    Mean residual:   {res.mean():.1f}W")
        print(f"    Residual when {UNKNOWN_APPLIANCE} ON: {res[mw_on].mean():.1f}W")
        print(f"    Residual when {UNKNOWN_APPLIANCE} OFF: {res[~mw_on].mean():.1f}W")
    print("\n  IMPROVEMENT:")
    print(f"    Energy explained: {explained_k_capped:.1f}% → {explained_ku_capped:.1f}% "
          f"(+{explained_ku_capped - explained_k_capped:.1f}pp)")
    print(f"    Mean residual:   {residual_before.mean():.1f}W → {residual_after.mean():.1f}W "
          f"({(1 - residual_after.mean() / max(residual_before.mean(), 0.01)) * 100:.1f}% reduction)")
    print(f"    Residual when ON: {residual_before[mw_on].mean():.1f}W → {residual_after[mw_on].mean():.1f}W")

    # Stacked area plot
    n_vis = min(500, len(agg_watts))
    colors_k = ['#4e79a7', '#f28e2b', '#59a14f', '#e15759']
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    for ax, with_u in [(axes[0], False), (axes[1], True)]:
        bottom = np.zeros(n_vis)
        for j, name in enumerate(KNOWN_APPLIANCES):
            vals = lnn_k_preds[name][:n_vis]
            ax.fill_between(range(n_vis), bottom, bottom + vals, alpha=0.7, color=colors_k[j], label=name)
            bottom += vals
        if with_u:
            ax.fill_between(range(n_vis), bottom, bottom + lnn_u_pred[:n_vis], alpha=0.7, color='#b07aa1',
                            label=f'{UNKNOWN_LABEL} ({UNKNOWN_APPLIANCE})')
            bottom += lnn_u_pred[:n_vis]
            ax.fill_between(range(n_vis), bottom, bottom + residual_after[:n_vis], alpha=0.4, color='gray',
                            label='Remaining residual')
            ax.set_title(f'AFTER: LNN-K + LNN-U — {explained_ku_capped:.1f}% energy explained', fontweight='bold')
            ax.set_xlabel('Window Index')
        else:
            ax.fill_between(range(n_vis), bottom, bottom + residual_before[:n_vis], alpha=0.4, color='gray',
                            label='Residual (unknown)')
            ax.set_title(f'BEFORE: LNN-K Only — {explained_k_capped:.1f}% energy explained', fontweight='bold')
        ax.plot(agg_watts[:n_vis], 'k-', lw=0.8, alpha=0.7, label='Aggregate')
        ax.set_ylabel('Power (W)'); ax.legend(loc='upper right', fontsize=8); ax.grid(alpha=.3)
    plt.suptitle('Disaggregation: Before vs After Unknown Appliance Learning', fontweight='bold', fontsize=14)
    plt.tight_layout()
    save_fig(os.path.join(OUTPUT_DIR, 'disaggregation_comparison.png'))

    # --- Add unknown to known model set ---
    banner("ADDING UNKNOWN TO KNOWN MODEL SET")
    UPDATED_KNOWN = KNOWN_APPLIANCES + [UNKNOWN_APPLIANCE]
    lnn_models[UNKNOWN_APPLIANCE] = lnn_u
    lnn_scalers[UNKNOWN_APPLIANCE] = mw_scaler
    lnn_metrics[UNKNOWN_APPLIANCE] = best_metrics
    print(f"  BEFORE: {KNOWN_APPLIANCES}")
    print(f"  AFTER:  {UPDATED_KNOWN}")
    print(f"  Total models: {len(lnn_models)}")

    u_model_dir = os.path.join(paths.lnn_k, UNKNOWN_APPLIANCE)
    os.makedirs(u_model_dir, exist_ok=True)
    dst_path = os.path.join(u_model_dir, 'lnn_k_best.pt')
    shutil.copy2(lnn_u_path, dst_path)
    print(f"  Saved: {dst_path}")
    print("\n  Residual Before/After:")
    print(f"    BEFORE: mean={residual_before.mean():.1f}W, std={residual_before.std():.1f}W")
    print(f"    AFTER:  mean={residual_after.mean():.1f}W, std={residual_after.std():.1f}W")
    print(f"    Reduction: {(1 - residual_after.mean() / max(residual_before.mean(), 0.01)) * 100:.1f}%")

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    ax = axes[0, 0]
    ax.plot(residual_before[:n_vis], 'r-', alpha=.7, lw=.8, label='Before (4 models)')
    ax.plot(residual_after[:n_vis], 'g-', alpha=.7, lw=.8, label='After (5 models)')
    ax.plot(y_test_w[:n_vis], 'k--', alpha=.3, lw=.5, label=f'{UNKNOWN_APPLIANCE} actual')
    ax.set_title('Residual: Before vs After'); ax.set_ylabel('W'); ax.legend(); ax.grid(alpha=.3)
    ax = axes[0, 1]
    ax.hist(residual_before, bins=80, alpha=.5, label='Before', density=True, color='red')
    ax.hist(residual_after, bins=80, alpha=.5, label='After', density=True, color='green')
    ax.set_title('Residual Distribution'); ax.legend(); ax.grid(alpha=.3)
    ax = axes[1, 0]
    model_names = KNOWN_APPLIANCES + [UNKNOWN_LABEL]
    model_energy = [lnn_k_preds[n].sum() for n in KNOWN_APPLIANCES] + [lnn_u_pred.sum()]
    ax.bar(range(len(model_names)), model_energy, color=colors_k + ['#b07aa1'])
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels([n.split()[0] if ' ' in n else n for n in model_names], rotation=45, fontsize=9)
    ax.set_title('Total Energy per Model'); ax.set_ylabel('Cumulative W'); ax.grid(alpha=.3)
    ax = axes[1, 1]
    ax.axis('off')
    ax.set_title('Updated Model Registry', fontweight='bold', fontsize=12)
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    y_pos = 8.5
    for j, name in enumerate(KNOWN_APPLIANCES):
        m = lnn_metrics[name]
        ax.text(5, y_pos - j * 1.5, f'LNN-K: {name}  [MAE={m.get("mae", 0):.1f}W, F1={m.get("f1", 0):.3f}]',
                ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    ax.text(5, y_pos - len(KNOWN_APPLIANCES) * 1.5,
            f'LNN-U: {UNKNOWN_LABEL} ({UNKNOWN_APPLIANCE})  '
            f'[MAE={best_metrics["mae"]:.1f}W, F1={best_metrics["f1"]:.3f}]',
            ha='center', fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightyellow', edgecolor='red', lw=2, alpha=0.9))
    ax.text(5, 0.5, f'NEW agg = {" + ".join([n.split()[0] for n in UPDATED_KNOWN])}',
            ha='center', fontsize=10, style='italic', color='darkgreen')
    plt.tight_layout()
    save_fig(os.path.join(OUTPUT_DIR, 'aggregate_update.png'))

    # --- Summary ---
    banner("COMPLETE MODEL PERFORMANCE SUMMARY")
    print(f"{'Appliance':<20} {'Type':<8} {'MAE(W)':<9} {'RMSE(W)':<9} {'F1':<7} {'Prec':<7} {'Rec':<7} {'EnergyErr':<10}")
    print('-' * 85)
    for name in KNOWN_APPLIANCES:
        m = lnn_metrics[name]
        print(f"{name:<20} {'LNN-K':<8} {m.get('mae', 0):<9.1f} {m.get('rmse', 0):<9.1f} "
              f"{m.get('f1', 0):<7.3f} {m.get('precision', 0):<7.3f} {m.get('recall', 0):<7.3f} "
              f"{m.get('energy_error', 0) * 100:<9.1f}%")
    m = best_metrics
    print(f"{UNKNOWN_APPLIANCE + ' (' + UNKNOWN_LABEL + ')':<20} {'LNN-U':<8} {m['mae']:<9.1f} {m['rmse']:<9.1f} "
          f"{m['f1']:<7.3f} {m['precision']:<7.3f} {m['recall']:<7.3f} {m['energy_error'] * 100:<9.1f}%")

    print()
    banner("DISAGGREGATION SUMMARY")
    print(f"  Energy explained BEFORE (capped):  {explained_k_capped:.1f}%")
    print(f"  Energy explained AFTER (capped):   {explained_ku_capped:.1f}%")
    print(f"  Improvement:                       +{explained_ku_capped - explained_k_capped:.1f}pp")
    print(f"  Overprediction BEFORE:             {overpred_k:.0f}W ({explained_k_raw:.1f}% raw)")
    print(f"  Overprediction AFTER:              {overpred_ku:.0f}W ({explained_ku_raw:.1f}% raw)")
    print(f"  Mean residual BEFORE:              {residual_before.mean():.1f}W")
    print(f"  Mean residual AFTER:               {residual_after.mean():.1f}W")

    results = {
        'version': 'lnn_u_v2_f1_selection',
        'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S'),
        'approach': 'synthetic_aggregate_incremental_learning',
        'improvements': ['f1_model_selection', 'weighted_mse_loss', 'corrected_energy_metric'],
        'unknown_appliance': UNKNOWN_APPLIANCE,
        'unknown_label': UNKNOWN_LABEL,
        'model_params': MODEL_PARAMS,
        'train_params': TRAIN_PARAMS,
        'best_epoch': best_epoch,
        'lnn_u_metrics': {k: float(v) for k, v in best_metrics.items()},
        'lnn_k_metrics': {name: {k: float(v) for k, v in m.items()}
                          for name, m in lnn_metrics.items() if name != UNKNOWN_APPLIANCE},
        'disaggregation': {
            'energy_explained_before_capped': float(explained_k_capped),
            'energy_explained_after_capped': float(explained_ku_capped),
            'energy_explained_before_raw': float(explained_k_raw),
            'energy_explained_after_raw': float(explained_ku_raw),
            'overprediction_before_W': float(overpred_k),
            'overprediction_after_W': float(overpred_ku),
            'residual_before_mean': float(residual_before.mean()),
            'residual_after_mean': float(residual_after.mean())},
        'updated_known_appliances': UPDATED_KNOWN
    }
    with open(os.path.join(OUTPUT_DIR, 'lnn_u_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, 'lnn_u_training_history.json'), 'w') as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.items()}, f, indent=2)

    banner("LNN-U STAGE COMPLETE")
    print(f"\n  LNN-U ({UNKNOWN_LABEL}): MAE={best_metrics['mae']:.1f}W, F1={best_metrics['f1']:.3f}")
    print(f"  Selection: Best F1 at epoch {best_epoch}")
    print("\n  Updated Model Set:")
    for name in UPDATED_KNOWN:
        t = 'LNN-U' if name == UNKNOWN_APPLIANCE else 'LNN-K'
        print(f"    {t}: {name} (F1={lnn_metrics[name].get('f1', 0):.3f})")
    print(f"\n  Aggregate: {' + '.join([n.split()[0] for n in UPDATED_KNOWN])}")
    print(f"  Energy: {explained_k_capped:.1f}% → {explained_ku_capped:.1f}%")
    print(f"  Residual: {residual_before.mean():.1f}W → {residual_after.mean():.1f}W")


# =============================================================================
# Stage 6: benchmark (nb6)
# =============================================================================

class LSTMSeq2Point(nn.Module):  # h=64, ~17,217 params
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 64, 1, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class PositionalEncoding(nn.Module):
    def __init__(self, d, ml=200):
        super().__init__()
        pe = torch.zeros(ml, d)
        pos = torch.arange(0, ml).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        if d > 1:
            pe[:, 1::2] = torch.cos(pos * div[:d // 2])
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class TransformerSeq2Point(nn.Module):  # d=32, ~16,941 params
    def __init__(self):
        super().__init__()
        self.ip = nn.Linear(1, 32)
        self.pe = PositionalEncoding(32)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 4, 54, 0.1, batch_first=True), 2)
        self.fc = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        x = self.pe(self.ip(x))
        return self.fc(self.tf(x)[:, x.size(1) // 2, :])


def LNNSeq2Point():  # h=128, 16,897 params
    return LiquidNetworkModel(**MODEL_PARAMS)


def stage6_benchmark(paths):
    BENCHMARK_DIR = paths.benchmark
    os.makedirs(BENCHMARK_DIR, exist_ok=True)

    print(f"LSTM:        {sum(p.numel() for p in LSTMSeq2Point().parameters()):,} params")
    print(f"Transformer: {sum(p.numel() for p in TransformerSeq2Point().parameters()):,} params")
    print(f"LNN:         {sum(p.numel() for p in LNNSeq2Point().parameters()):,} params")

    def train_model(model, train_ld, val_ld):
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=5)
        best_val, best_ep, wait, best_state = float('inf'), 0, 0, None
        t0 = time.time()
        for epoch in range(50):
            model.train()
            for Xb, yb in train_ld:
                Xb, yb = Xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(Xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            model.eval()
            vl = 0
            with torch.no_grad():
                for Xb, yb in val_ld:
                    vl += criterion(model(Xb.to(device)), yb.to(device)).item()
            vl /= len(val_ld)
            scheduler.step(vl)
            if vl < best_val:
                best_val, best_ep, wait = vl, epoch + 1, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= 10:
                    break
        model.load_state_dict(best_state)
        model.eval()
        return best_ep, time.time() - t0

    # --- Step 1: train all architectures on known appliances only ---
    banner("STEP 1: TRAIN ON KNOWN APPLIANCES ONLY (no microwave)")
    MODELS = {'LSTM': LSTMSeq2Point, 'Transformer': TransformerSeq2Point, 'LNN': LNNSeq2Point}
    trained = {arch: {'models': {}, 'scalers': {}} for arch in MODELS}
    known_metrics = {arch: {} for arch in MODELS}

    for app_name in KNOWN_APPLIANCES:
        print(f"\n--- {app_name.upper()} ---")
        data = load(paths.seq2point(app_name))
        X_tr, y_tr = data['train_data']
        X_val, y_val = data['val_data']
        X_test, y_test = data['test_data']
        scaler = data['appliance_scaler']
        y_test_w = y_test.numpy().squeeze() * scaler['std'] + scaler['mean']
        train_ld = DataLoader(NILMDataset(X_tr, y_tr), batch_size=128, shuffle=True)
        val_ld = DataLoader(NILMDataset(X_val, y_val), batch_size=128, shuffle=False)
        for arch_name, ModelClass in MODELS.items():
            model = ModelClass().to(device)
            ep, t = train_model(model, train_ld, val_ld)
            m = compute_metrics(y_test_w, predict_watts(model, X_test, scaler))
            trained[arch_name]['models'][app_name] = model
            trained[arch_name]['scalers'][app_name] = scaler
            known_metrics[arch_name][app_name] = m
            print(f"  {arch_name:<15} ep={ep:2d}, F1={m['f1']:.3f}, MAE={m['mae']:.1f}W, t={t:.0f}s")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    MAINS_SCALER = load(paths.seq2point(KNOWN_APPLIANCES[0]))['mains_scaler']
    print()
    banner("Known appliance training complete. Microwave was NEVER seen.")

    # --- Step 2: deploy on data containing the unknown appliance ---
    banner("STEP 2: DEPLOY ON DATA WITH UNKNOWN APPLIANCE")
    eval_data = load(paths.eval_data)
    detection_results = {}
    for arch_name in MODELS:
        print(f"\n{'=' * 60}\nTESTING: {arch_name}\n{'=' * 60}")
        models = trained[arch_name]['models']
        scalers = trained[arch_name]['scalers']
        for split in ['val', 'test']:
            X = eval_data[split]['X']
            N = len(X)
            mid = X.shape[1] // 2
            agg_w = X[:, mid, 0].numpy() * MAINS_SCALER['std'] + MAINS_SCALER['mean']
            total_pred = np.zeros(N)
            for name in KNOWN_APPLIANCES:
                total_pred += predict_watts(models[name], X, scalers[name])
            residual = np.clip(agg_w - total_pred, 0, None)
            mw_on = eval_data[split]['y'][UNKNOWN_APPLIANCE] > ON_THRESHOLD
            labels = mw_on.astype(int)

            if split == 'val':  # calibrate threshold
                if labels.sum() > 0:
                    fpr, tpr, thresholds = roc_curve(labels, residual)
                    thresh = thresholds[np.argmax(tpr - fpr)]
                    auc = roc_auc_score(labels, residual)
                else:
                    thresh, auc = np.percentile(residual, 95), 0.0
                detection_results[arch_name] = {'threshold': float(thresh), 'val_auc': float(auc)}
                print(f"  Val: threshold={thresh:.1f}W, AUC={auc:.3f}")
            else:
                thresh = detection_results[arch_name]['threshold']
                detected = residual > thresh
                tp = int((detected & mw_on).sum())
                fp = int((detected & ~mw_on).sum())
                fn = int((~detected & mw_on).sum())
                tn = int((~detected & ~mw_on).sum())
                recall = tp / (tp + fn + 1e-8)
                precision = tp / (tp + fp + 1e-8)
                f1 = 2 * precision * recall / (precision + recall + 1e-8)
                auc = roc_auc_score(labels, residual) if labels.sum() > 0 else 0.0
                detection_results[arch_name].update({
                    'test_auc': float(auc), 'recall': float(recall), 'precision': float(precision),
                    'f1': float(f1), 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                    'total_flagged': int(detected.sum()), 'total_windows': int(N),
                    'mw_on_count': int(mw_on.sum()),
                    'residual_mw_on_mean': float(residual[mw_on].mean()) if mw_on.sum() > 0 else 0,
                    'residual_mw_off_mean': float(residual[~mw_on].mean())})
                print(f"  Test: AUC={auc:.3f}")
                print(f"    TP={tp}, FP={fp}, FN={fn}, TN={tn}")
                print(f"    Recall={recall:.3f}, Precision={precision:.3f}, F1={f1:.3f}")
                print(f"    Flagged: {detected.sum()}/{N}")
                print(f"    Residual when MW ON: {residual[mw_on].mean():.1f}W")
                print(f"    Residual when MW OFF: {residual[~mw_on].mean():.1f}W")

    # --- Step 3: LNN pipeline results from stage 3 ---
    # The clustering / LNN-U / energy numbers below are hard-coded, as in nb6.
    pipeline_extra = {'has_clustering': True, 'clustering_ari': 0.333, 'unknown_cluster_purity': 0.462,
                      'lnn_u_f1': 0.820, 'lnn_u_mae': 56.2, 'energy_before': 83.2, 'energy_after': 95.3}
    det_config_path = os.path.join(paths.residual, 'detection_config.json')
    if os.path.exists(det_config_path):
        with open(det_config_path) as f:
            lnn_det = json.load(f)
        tr = lnn_det.get('test_results', {})
        detection_results['LNN Pipeline (Ours)'] = {
            'test_auc': lnn_det.get('test_roc_auc', 0.605),
            'recall': tr.get('recall', 0.425), 'precision': tr.get('precision', 0.090),
            'f1': tr.get('f1', 0.148), 'tp': tr.get('tp', 17), 'fp': tr.get('fp', 172),
            'fn': tr.get('fn', 23), 'tn': tr.get('tn', 8395),
            'threshold': lnn_det.get('detection_threshold', 19.6),
            'total_flagged': tr.get('total_flagged', 189), **pipeline_extra}
        print("Loaded LNN pipeline results from stage 3.")
    else:
        detection_results['LNN Pipeline (Ours)'] = {
            'test_auc': 0.605, 'recall': 0.425, 'precision': 0.090, 'f1': 0.148,
            'tp': 17, 'fp': 172, 'fn': 23, 'tn': 8395, 'threshold': 19.6, 'total_flagged': 189,
            **pipeline_extra}
        print("Using hardcoded LNN pipeline results from NB3/NB5.")

    # --- Step 4: microwave power estimation without a microwave model ---
    banner("STEP 4: MICROWAVE DISAGGREGATION (no model exists for it)")
    mw_data = load(paths.seq2point(UNKNOWN_APPLIANCE))
    _, y_test_mw = mw_data['test_data']
    mw_scaler = mw_data['appliance_scaler']
    y_test_mw_w = y_test_mw.numpy().squeeze() * mw_scaler['std'] + mw_scaler['mean']

    disagg_results = {}
    for arch_name in ['LSTM', 'Transformer', 'LNN Pipeline (Ours)']:
        m = compute_metrics(y_test_mw_w, np.zeros_like(y_test_mw_w))
        disagg_results[arch_name] = {'mw_f1_before': m['f1'], 'mw_mae_before': m['mae'], 'mw_pred': 'None (0W)'}
        print(f"  {arch_name:<25} MW prediction=0W → F1={m['f1']:.3f}, MAE={m['mae']:.1f}W")
    disagg_results['LNN Pipeline (Ours)']['mw_f1_after'] = 0.820
    disagg_results['LNN Pipeline (Ours)']['mw_mae_after'] = 56.2
    for a in ['LSTM', 'Transformer']:
        disagg_results[a]['mw_f1_after'] = 0.000
        disagg_results[a]['mw_mae_after'] = disagg_results[a]['mw_mae_before']

    print("\n  After LNN Pipeline detection + clustering + LNN-U training:")
    print(f"  LNN Pipeline: MW F1 = 0.000 → 0.820, MAE = "
          f"{disagg_results['LNN Pipeline (Ours)']['mw_mae_before']:.1f}W → 56.2W")
    print("  LSTM:         MW F1 = 0.000 → 0.000 (cannot learn without full retrain)")
    print("  Transformer:  MW F1 = 0.000 → 0.000 (cannot learn without full retrain)")

    # --- Final tables ---
    print()
    banner("COMPLETE UNKNOWN APPLIANCE HANDLING COMPARISON", 100)
    archs = ['LSTM', 'Transformer', 'LNN Pipeline (Ours)']
    header = f"{'Metric':<35} {'LSTM':<15} {'Transformer':<15} {'LNN (Ours)':<15}"

    print("\nTABLE A: UNKNOWN APPLIANCE DETECTION (residual-based)")
    print('=' * 85); print(header); print('-' * 85)
    for metric, label in [('test_auc', 'Detection AUC'), ('recall', 'Detection Recall'),
                          ('precision', 'Detection Precision'), ('f1', 'Detection F1'),
                          ('tp', 'True Positives'), ('fp', 'False Positives'),
                          ('fn', 'Missed Unknowns'), ('total_flagged', 'Total Flagged')]:
        row = f"{label:<35}"
        for arch in archs:
            val = detection_results.get(arch, {}).get(metric, 'N/A')
            row += f" {val:<15.3f}" if isinstance(val, float) else f" {str(val):<15}"
        print(row)

    print("\nTABLE B: MICROWAVE POWER DISAGGREGATION")
    print('=' * 85); print(header); print('-' * 85)
    print(f"{'Has microwave model?':<35} {'NO':<15} {'NO':<15} {'YES (LNN-U)':<15}")
    print(f"{'MW F1 (before pipeline)':<35} {'0.000':<15} {'0.000':<15} {'0.000':<15}")
    print(f"{'MW F1 (after pipeline)':<35} {'0.000':<15} {'0.000':<15} {'0.820':<15}")
    print(f"{'MW MAE (before)':<35} {disagg_results['LSTM']['mw_mae_before']:<15.1f} "
          f"{disagg_results['Transformer']['mw_mae_before']:<15.1f} "
          f"{disagg_results['LNN Pipeline (Ours)']['mw_mae_before']:<15.1f}")
    print(f"{'MW MAE (after)':<35} {disagg_results['LSTM']['mw_mae_after']:<15.1f} "
          f"{disagg_results['Transformer']['mw_mae_after']:<15.1f} {'56.2':<15}")

    print("\nTABLE C: FULL PIPELINE CAPABILITY")
    print('=' * 85)
    print(f"{'Capability':<35} {'LSTM':<15} {'Transformer':<15} {'LNN (Ours)':<15}")
    print('-' * 85)
    print(f"{'Detect unknown appliance?':<35} {'NO':<15} {'NO':<15} {'YES':<15}")
    print(f"{'Cluster unknown segments?':<35} {'NO':<15} {'NO':<15} {'YES (ARI=.333)':<15}")
    print(f"{'Learn unknown incrementally?':<35} {'NO':<15} {'NO':<15} {'YES (F1=.820)':<15}")
    print(f"{'Preserve existing models?':<35} {'N/A':<15} {'N/A':<15} {'YES (4/4)':<15}")
    print(f"{'Requires full retrain?':<35} {'YES':<15} {'YES':<15} {'NO':<15}")
    print(f"{'Energy explained improvement':<35} {'N/A':<15} {'N/A':<15} {'+12.0pp':<15}")
    print(f"{'Residual reduction':<35} {'N/A':<15} {'N/A':<15} {'71.8%':<15}")
    print(f"{'Parameters per model':<35} {'~17,217':<15} {'~16,941':<15} {'16,897':<15}")

    # --- Plot ---
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    clrs = ['#2196F3', '#FF9800', '#E91E63']
    for ax, key, title, ylabel in [(axes[0], 'test_auc', 'Unknown Detection AUC', 'AUC'),
                                   (axes[2], 'recall', 'Unknown Detection Recall', 'Recall')]:
        vals = [detection_results.get(a, {}).get(key, 0) for a in archs]
        bars = ax.bar(range(3), vals, color=clrs, alpha=0.85)
        ax.set_xticks(range(3)); ax.set_xticklabels(archs, fontsize=8)
        ax.set_title(title, fontweight='bold'); ax.set_ylabel(ylabel)
        ax.grid(alpha=.3, axis='y'); ax.set_ylim(0, 1)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f'{v:.3f}',
                    ha='center', fontsize=10, fontweight='bold')
    ax = axes[1]
    x, w = np.arange(3), 0.35
    after = [0.000, 0.000, 0.820]
    ax.bar(x - w / 2, [0.0, 0.0, 0.0], w, label='Before (no MW model)', color='#BDBDBD', alpha=0.85)
    ax.bar(x + w / 2, after, w, label='After pipeline', color=clrs, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(archs, fontsize=8)
    ax.set_title('Microwave F1: Before vs After Pipeline', fontweight='bold')
    ax.set_ylabel('F1'); ax.legend(fontsize=9); ax.grid(alpha=.3, axis='y'); ax.set_ylim(0, 1)
    for i, v in enumerate(after):
        if v > 0:
            ax.text(i + w / 2, v + 0.02, f'{v:.3f}', ha='center', fontsize=10, fontweight='bold')
    plt.suptitle('Unknown Appliance Handling: LSTM vs Transformer vs LNN Pipeline', fontweight='bold', fontsize=14)
    plt.tight_layout()
    save_fig(os.path.join(BENCHMARK_DIR, 'unknown_detection_benchmark.png'))


# =============================================================================
# Entry point
# =============================================================================

STAGES = {
    1: ('Preprocessing', stage1_preprocessing),
    2: ('LNN-K training', stage2_lnn_k_training),
    3: ('Residual detection', stage3_residual_detection),
    4: ('Siamese clustering', stage4_siamese_clustering),
    5: ('LNN-U training', stage5_lnn_u),
    6: ('Benchmark', stage6_benchmark),
}


def default_base_dir():
    try:
        from google.colab import drive
    except ImportError:  # not on Colab
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'NILM-trainings-capstone-project')

    if not os.path.isdir('/content/drive/MyDrive'):
        try:
            drive.mount('/content/drive')
        except Exception as e:
            # drive.mount only works from the notebook kernel, not from `!python nilm_pipeline.py`.
            raise SystemExit(
                "Google Drive is not mounted. Run this in a notebook cell first, then rerun the script:\n"
                "    from google.colab import drive\n"
                "    drive.mount('/content/drive')\n"
                f"(mount error: {e})")
    return COLAB_BASE_DIR


def main():
    parser = argparse.ArgumentParser(description='NILM unknown-appliance pipeline (notebooks nb1-nb6).')
    parser.add_argument('--stages', type=int, nargs='+', default=list(STAGES), choices=list(STAGES),
                        help='Stages to run, in order (default: 1 2 3 4 5 6).')
    parser.add_argument('--base-dir', default=None,
                        help='Folder holding datasets/ and models/ (default: Colab Drive folder on Colab, '
                             'otherwise ./NILM-trainings-capstone-project next to this script).')
    args, _ = parser.parse_known_args()  # tolerate extra args injected by Jupyter/Colab

    # Windows consoles default to cp1252, which cannot print the arrows and dashes in the output.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')

    paths = Paths(args.base_dir or default_base_dir())
    print(f"Device:   {device}")
    print(f"Base dir: {paths.base}")

    for s in sorted(args.stages):
        name, fn = STAGES[s]
        print(f"\n\n{'#' * 80}\n# STAGE {s}: {name}\n{'#' * 80}\n")
        t0 = time.time()
        fn(paths)
        print(f"\n[Stage {s} finished in {(time.time() - t0) / 60:.1f} min]")


if __name__ == '__main__':
    main()
