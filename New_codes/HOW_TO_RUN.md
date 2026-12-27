# How to run the new pipeline

Step-by-step commands for `New_codes`. For what each file does and why the
protocol changed, see [README.md](README.md).

All local commands are for **PowerShell** and are run from the `New_codes` folder:

```powershell
cd C:\Users\MathK\OneDrive\Desktop\NILM-Unknown-Devices\New_codes
```

In PowerShell start each command with `py`. On Colab, use `!python` in a cell
instead. The `!` only works in notebook cells.

---

## 0. Install

```powershell
py -m pip install torch numpy pandas scikit-learn matplotlib scipy tabulate
py -m pip install git+https://github.com/nilmtk/nilmtk.git     # only for step 1
```

---

## 1. Preprocess UK-DALE (once)

This reads `ukdale.h5` with nilmtk and saves each house as a small `.npz` file
in `NILM-workdir\channels\`. Every later step reads only these files.

```powershell
# houses 1 and 2, with the mains meter (needed for --mains real)
py prepare_data.py --h5 "NILM-workdir\datasets\ukdale.h5" --houses 1 2

# house 5 without the kettle (its meter stops in Sept 2014 and would halve the data)
py prepare_data.py --h5 "NILM-workdir\datasets\ukdale.h5" --houses 5 --appliances fridge washer dishwasher microwave

# houses 1 and 2 without the mains: keeps the days the mains meter misses
py prepare_data.py --h5 "NILM-workdir\datasets\ukdale.h5" --houses 1 2 --mains false
```

After step 1 these files should exist:

| File | Used for | Appliances | Days |
|---|---|---|---|
| `ukdale_h1_submeters.npz` | house 1, synthetic aggregate | all 5 | 751 |
| `ukdale_h1.npz` | house 1, real mains | all 5 | 658 |
| `ukdale_h2_submeters.npz` | house 2, synthetic aggregate | all 5 | 142 |
| `ukdale_h2.npz` | house 2, real mains | all 5 | 142 |
| `ukdale_h5.npz` | house 5, both | fridge, washer, dishwasher, microwave | 137 |

Synthetic runs pick the `_submeters` file automatically when it exists, and
real-mains runs use the other one. Check the printout: each appliance and the
mains should be listed, and the "aligned" line gives the days and gaps kept.

---

## 2. Quick test: one short run

LSTM, 20 epochs. This takes minutes on a CPU, not hours.

```powershell
py run_experiment.py --house 1 --unknown microwave --backbone lstm --seed 0 --epochs 20
```

It prints, in order:

1. the period dates;
2. the known-model scores on the test period C;
3. the detection threshold and results;
4. the clusters, and which one was picked;
5. the unknown-appliance model's score.

At the end it prints where `results.json` was saved.

---

## 3. One full run

```powershell
py run_experiment.py --house 1 --unknown microwave --backbone lnn --seed 0
```

The default is up to 100 epochs per model. With the LNN on a CPU this can take
several hours, so use Colab's GPU (section 6) for LNN runs.

Common options (`py run_experiment.py --help` lists them all):

| Option | Values | Default |
|---|---|---|
| `--house` | 1, 2, 5 | 1 |
| `--unknown` | fridge, kettle, washer, dishwasher, microwave | microwave |
| `--backbone` | lnn, lstm, transformer, cfc (needs `pip install ncps`) | lnn |
| `--seed` | any integer | 0 |
| `--mains` | synthetic, real | synthetic |
| `--features` | raw, event, siamese (clustering ablation) | raw |
| `--unknown-mode` | cluster (discovered), oracle (true labels, upper bound) | cluster |
| `--epochs`, `--patience` | integers | 100, 15 |
| `--on-threshold` | watts; 0 = per appliance (fridge 50, kettle 2000, washer 20, dishwasher 10, microwave 200) | 0 |

---

## 4. The full grid

Every house, every appliance held out in turn, three models, three seeds,
cluster and oracle modes:

```powershell
py run_grid.py --houses 1 2 5 --backbones lnn lstm transformer --seeds 0 1 2 --dry-run
py run_grid.py --houses 1 2 5 --backbones lnn lstm transformer --seeds 0 1 2
```

**`--dry-run`** only lists the runs and then stops. Nothing is trained and no
files are written. Check two things before you start:

- The last summary line should say **`252 runs to run`**. Houses 1 and 2 each have 5 held-out appliances × 3 models × 3 seeds × 2 modes = 90 runs; house 5 has 4 × 3 × 3 × 2 = 72.
- It should report **`skipped house 5, synthetic, unknown=kettle`**, because house 5 has no kettle.

Then run the same command **without** `--dry-run` to start training.

- **Resuming:** finished runs are skipped. If the grid stops (a crash, or a Colab
  disconnect), run the same command again. A dry run then shows how many runs are left.
- **Extra options** are passed to every run, for example `--epochs 50`.
- **Real mains:** add `--mains synthetic real` to also run on the real mains. This doubles the grid.
- **Clustering ablation:** add `--features raw event siamese`. This triples the cluster runs.

---

## 5. Build the tables

Run this at any time. It uses whichever runs have finished.

```powershell
py make_tables.py
```

It writes `NILM-workdir\runs\tables.md` and `NILM-workdir\runs\all_runs.csv`,
and prints the tables.

---

## 6. Running on Colab (GPU)

The full grid is too slow on a CPU, mainly because of the LNN.

The 5 preprocessed `.npz` files are in the repo (`New_codes/NILM-workdir/channels/`).
The code reads them from the clone when they are not on Drive, so nothing needs
uploading or copying, and **no `--base-dir` is needed**. Results are written to Drive:
`MyDrive/Colab Notebooks/NILM-trainings-capstone-project/runs/`.

1. Choose **Runtime → Change runtime type → GPU**.
2. Run in cells:

```python
from google.colab import drive
drive.mount('/content/drive')
```
```python
!git clone https://github.com/Ken89MathCompSci/NILM-Unknown-Devices.git
%cd NILM-Unknown-Devices/New_codes
!pip install -q tabulate
```
```python
!python run_grid.py --houses 1 2 5 --backbones lnn lstm transformer --seeds 0 1 2 --dry-run
```
```python
!python run_grid.py --houses 1 2 5 --backbones lnn lstm transformer --seeds 0 1 2
```
```python
!python make_tables.py
```

Use the **same commands without `--base-dir`** for `run_grid.py` and `make_tables.py`.
Both then use the Drive folder, so the runs survive a disconnect and the tables
find them. With `--base-dir` on only one of the two, `make_tables.py` reports
`no results.json`. After a disconnect, mount Drive, clone again, and run the
`run_grid.py` cell again: finished runs on Drive are skipped.

Colab shows only the last 5,000 lines of a cell's output. That doesn't matter:
every number is in the runs' `results.json` files and in `make_tables.py`'s tables.

If Drive will not mount (`credential propagation was unsuccessful`), run the
mount cell again and tick **every** permission box on Google's consent page.
Use the same Google account Colab is signed in with, and allow pop-ups and
cookies for `colab.research.google.com` and `accounts.google.com`.

---

## 7. What you get

Everything goes in the work folder: `NILM-workdir\` locally, or the Drive folder on Colab.

### Per run

```
runs\ukdale_h1\synthetic\unknown=microwave\lnn\seed0\
    known\fridge.pt  kettle.pt  washer.pt  dishwasher.pt   known-appliance models
    raw_cluster\
        results.json        every number from the run
        overview.png        3 plots
        unknown_model.pt    model for the held-out appliance
    raw_oracle\
        (same three files, for the oracle upper bound)
```

The folder path gives the house, the aggregate type, the held-out appliance,
the model and the seed. The known models are trained once per seed and shared
by the `cluster` and `oracle` variants.

**`results.json`** contains:

- **Run details:** the full settings, the git commit, the channels file used, and the dates of periods A, B and C.
- **Known models:** MAE, F1, precision and recall on A-val and on the test period C, plus the best epoch and training time.
- **Detection:** the threshold, plus AUC, precision, recall, F1 and true/false positive counts on B and C, and how often each known appliance triggers a false alarm.
- **Clustering:** k, ARI and NMI, plus each cluster's size, score, purity and make-up, the cluster the rule picked, and whether it was the purest one.
- **Unknown model:**
  - pseudo-label quality for each self-training round;
  - MAE, F1 and energy error on C, both raw and gated by the detector;
  - the zero-prediction baseline.
- **Energy:** the share of the aggregate explained, and predicted ÷ aggregate, before and after adding the unknown model.
- **Run times.**

**`overview.png`** has three plots:

- the residual histogram with the threshold;
- the residual against the true held-out appliance over period C;
- the unknown model against the truth over period C.

### After `make_tables.py`

```
runs\tables.md       paper tables: mean ± std over seeds (n = number of runs)
runs\all_runs.csv    one row per run, every key metric
```

`tables.md` has one section per house and aggregate type, with 8 tables:

1. Detection ROC AUC: held-out appliance × model
2. Detection F1: held-out appliance × model
3. Clustering: ARI, and the selected cluster's purity and recall; how often the rule picked the purest cluster
4. Unknown model, cluster vs oracle: MAE, F1, energy error, the residual baseline and the zero baseline
5. Unknown-model F1 by held-out appliance
6. Energy explained and predicted ÷ aggregate, before → after
7. Known-model MAE and F1
8. Paired Wilcoxon tests: LNN vs LSTM, and LNN vs Transformer
9. Does the learned unknown model beat the residual baseline (the residual itself where the detector fires)?

---

## Troubleshooting

| Message | Cause | Fix |
|---|---|---|
| `can't open file ...\prepare_data.py` | Not in the `New_codes` folder | `cd New_codes` first |
| `!python` is not recognized | `!` only works in Colab/Jupyter cells | Use `py` in PowerShell |
| `nilmtk file not found` | Wrong `--h5` path | The file is `NILM-workdir\datasets\ukdale.h5` |
| `... not found (run prepare_data.py)` in the grid | No channels file for that house | Run step 1 for that house |
| `UnclosedFileWarning` | nilmtk cleaning up | Harmless |
| `Already done: ...results.json` | That run has finished | Delete its folder to rerun it, or add `--resume false` |
| `no results.json under ...` from `make_tables.py` | It looked in a different folder from `run_grid.py` | Give both the same `--base-dir`, or neither |
