# New_codes: leakage-free, label-free version of the pipeline

This folder is a rewrite of `Capstone Final Source Codes/nilm_pipeline.py`. The
old pipeline is unchanged. The new one fixes the evaluation problems found in
the first run. It also runs the full detect → cluster → learn pipeline for any
backbone, held-out appliance, seed and house.

**Step-by-step commands are in [HOW_TO_RUN.md](HOW_TO_RUN.md).**

## Files

| File | What it does | Change group |
|---|---|---|
| `config.py` | Run options (`RunConfig`, one command-line option per field), seeding, run folders, JSON writing | 1 |
| `prepare_data.py` | Reads the nilmtk `.h5` once: **all** chunks of every meter plus the mains meter, saved as `channels/<dataset>_h<house>.npz`. The only file that needs nilmtk. | 2 |
| `data.py` | Cuts the recording into time periods **A-train / A-val / B / C** before building windows. Windows never cross a period or a recording gap. Only A-train is oversampled. | 2 |
| `models.py` | LNN, LSTM, Transformer (all ~17K parameters) and an optional CfC; `build_model(name)` | 7, 9 |
| `train.py` | One training loop for every model. Keeps the epoch with the best **validation MAE in watts**. | 3 |
| `detect.py` | Residual detection. Threshold = 99th percentile of the A-val residual (unknown absent), so **no unknown labels** are used. Optional rolling background removal for real mains. | 4 |
| `cluster.py` | Clusters flagged windows with `raw`, `event` or `siamese` features. k is chosen by silhouette. The unknown cluster is chosen by a **label-free rule**. | 5 |
| `unknown.py` | Unknown-appliance model trained on the **discovered cluster** (residual as pseudo-target, self-training), or on true labels (`oracle`, the upper bound) | 6 |
| `run_experiment.py` | One full run, which writes `results.json` | all |
| `run_grid.py` | Runs every combination. Skips runs that are already done, so it can resume after a Colab disconnect. | 8 |
| `make_tables.py` | Builds every table (mean ± std over seeds, paired Wilcoxon tests) **only** from `results.json` files | 8 |
| `make_fake_data.py` | Small fake house, for testing the code without UK-DALE | – |

## The protocol in one picture

```
time ──────────────────────────────────────────────────────────────►
| A-train (50 %)        | A-val (10 %) | B: discovery (20 %) | C: test (20 %) |
  unknown appliance absent              unknown present
  known models trained   threshold set   detect, cluster,      everything is
  (oversampled)          (no labels)     train unknown model   scored here
```

- **Synthetic mode:**
  - Period A uses the known appliances' sum.
  - Periods B and C add the unknown appliance.
- **Real mode (`--mains real`):**
  - Period A uses the mains minus the unknown appliance's submeter.
  - Periods B and C use the real mains.
  - The mains still contain loads nobody metered.
- **Where labels are used:** the unknown appliance's labels never choose anything (threshold, k, cluster, checkpoint). They only appear in the reported scores. Known appliances are labelled in period A, which is what real deployments assume.

## Running

### Locally

```bash
cd New_codes
pip install torch numpy pandas scikit-learn matplotlib scipy tabulate
pip install git+https://github.com/nilmtk/nilmtk.git        # only for prepare_data.py

python prepare_data.py --houses 1 2 5          # reads ./NILM-workdir/datasets/raw/ukdale.h5
python run_experiment.py --house 1 --unknown microwave --backbone lnn --seed 0
python run_grid.py --houses 1 --backbones lnn lstm transformer --seeds 0 1 2
python make_tables.py
```

The default work folder is `New_codes/NILM-workdir`. To use another folder, add `--base-dir D:/nilm` to every command. Put `ukdale.h5` in `<base>/datasets/raw/`, or pass `--h5 path` to `prepare_data.py`.

### On Colab

```python
from google.colab import drive; drive.mount('/content/drive')
!git clone https://github.com/Ken89MathCompSci/NILM-Unknown-Devices.git
%cd NILM-Unknown-Devices/New_codes
!pip install -q git+https://github.com/nilmtk/nilmtk.git tabulate
!python prepare_data.py --houses 1 2 5
!python run_grid.py --houses 1 --backbones lnn lstm transformer --seeds 0 1 2
!python make_tables.py
```

On Colab the work folder defaults to the Drive folder the notebooks used:
`/content/drive/MyDrive/Colab Notebooks/NILM-trainings-capstone-project`. The `ukdale.h5` already there is found automatically. Runs and results are saved on Drive, so they survive a disconnect. If the session drops, run the same `run_grid.py` command again.

### Testing without data

```bash
python make_fake_data.py --base-dir ./fake
python run_experiment.py --base-dir ./fake --dataset fake --epochs 2 --siamese-epochs 1
```

## Useful options (`python run_experiment.py --help` lists all)

| Option | Default | Meaning |
|---|---|---|
| `--unknown` | microwave | Held-out appliance; the other appliances are known |
| `--backbone` | lnn | `lnn`, `lstm`, `transformer`, `cfc` (needs `pip install ncps`) |
| `--seed` | 0 | Seeds Python, NumPy and PyTorch |
| `--mains` | synthetic | `synthetic` or `real` |
| `--features` | raw | `raw`, `event`, `siamese`: the clustering ablation |
| `--select-rule` | combined | `residual_share`, `novelty`, `combined` |
| `--unknown-mode` | cluster | `cluster` (discovered) or `oracle` (true labels) |
| `--periods` | 0.5 0.1 0.2 0.2 | A-train, A-val, B, C fractions |
| `--threshold-quantile` | 0.99 | False-alarm rate of detection = 1 − this |
| `--on-threshold` | 0 | 0: per-appliance ON thresholds (fridge 50 W, kettle 2000 W, washer 20 W, dishwasher 10 W, microwave 200 W); > 0: one threshold for all |
| `--epochs` / `--patience` | 100 / 15 | Training length (old pipeline: 50 / 10) |
| `--compile` | false | `torch.compile` the model (PyTorch 2, GPU) |
| `--resume` | true | Reuse finished known models and skip finished runs |

`run_grid.py` takes lists (`--houses --mains --unknowns --backbones --seeds --features --unknown-modes`) and passes any other option on to every run.

## Outputs

```
<base>/runs/<dataset>_h<house>/<mains>/unknown=<u>/<backbone>/seed<s>/
    known/<appliance>.pt                  known models, shared by all variants below
    <features>_<mode>/results.json        every number for the paper
    <features>_<mode>/overview.png        residual histogram and period-C traces
    <features>_<mode>/unknown_model.pt
<base>/runs/all_runs.csv, tables.md       from make_tables.py
```

`results.json` contains:
- the full configuration, the git commit and the period dates;
- known-model scores on A-val and C;
- detection on B and C (AUC, precision, recall, F1, false alarms per known appliance);
- clustering (k, ARI, NMI, every cluster's size, score, purity and composition, the selected cluster, and whether the rule picked the purest one);
- the unknown model: pseudo-label quality per self-training round, and scores on C, raw and gated by the detector;
- energy explained and predicted/aggregate, before and after adding the unknown model;
- timings.

## Compared with the old pipeline

| Old | New |
|---|---|
| Oversampled and shuffled, then split 70/15/15, so test windows repeat training windows | Split by time first; only A-train is oversampled |
| LNN-K training windows came from the evaluation period | Known models never see periods B or C |
| Detection threshold chosen with the microwave's labels (Youden's J) | Threshold from A-val residuals, without labels |
| Clustering method and k chosen by ARI against labels | k chosen by silhouette; ARI only reported |
| Unknown cluster chosen by microwave purity | Label-free rule; purity only reported |
| LNN-U trained on the true microwave data | Trained on the discovered cluster; the oracle is a separate, labelled upper bound |
| Checkpoint chosen by scaled MSE (stage 2) or noisy F1 (stage 5) | Validation MAE in watts everywhere |
| LSTM and Transformer for detection only; stage 6 tables typed in | Any backbone runs the whole pipeline; tables built only from `results.json` |
| Microwave and house 1 hard-coded; no seed | `--unknown`, `--house`, `--dataset`, `--mains`, `--seed` |
| First nilmtk chunk only | All chunks, plus mains; gaps in the recording respected |
| One 10 W ON threshold (house 5's microwave standby of 50 W counted as ON 90 % of the time) | Per-appliance ON thresholds |
| Learned unknown model reported alone | Also reports a no-training baseline (the residual where the detector fires) |

## Not yet tested

The whole pipeline has been run end to end on the fake data (all backbones except CfC, all feature types, both unknown-model modes, synthetic and real mains, `run_grid.py` and `make_tables.py`). These parts have **not** been run yet:

- `prepare_data.py` on the real `ukdale.h5` (nilmtk isn't installed on the machine this was written on). Check its printout: the days covered, the gaps, and that every appliance and the mains were found.
- `--backbone cfc` (needs the `ncps` package).
- `--compile`.
- Any GPU run.

Scores on the fake data mean nothing.
