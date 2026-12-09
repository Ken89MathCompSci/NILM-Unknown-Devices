# Unknown Appliance Discovery in NILM with Liquid Neural Networks

Capstone source code for detecting, isolating and learning an **unknown appliance** in Non-Intrusive Load Monitoring (NILM), without retraining the models for appliances that are already known.

The pipeline starts with per-appliance Liquid Neural Network models for the known devices (**LNN-K**). It runs them on an aggregate signal that also contains an appliance they have never seen, and it uses the **residual** (aggregate − Σ predictions) to flag windows where that appliance may be on. It then groups the flagged windows with a **Siamese network and clustering**, trains a new **LNN-U** model for the unknown appliance and adds that model to the known set.

```
UK-DALE (house 1)
      │
      ▼
[NB1] Synthetic aggregates ── agg_known = fridge + kettle + washer + dishwasher
      │                       agg_full  = agg_known + microwave (the "unknown")
      ▼
[NB2] LNN-K: one LNN per known appliance, trained on agg_known
      │
      ▼
[NB3] Residual detection on agg_full:  r = agg − Σ LNN-K(agg)
      │   threshold calibrated by Youden's J on validation → flagged windows
      ▼
[NB4] Siamese network on LNN prediction profiles → spectral clustering
      │   → identify the "unknown" cluster
      ▼
[NB5] LNN-U: train a model for the unknown (U1), add it to the model registry
      │   → re-disaggregate, measure the residual reduction
      ▼
[NB6] Benchmark: LSTM vs Transformer vs LNN (≈17K params each) on the same task
```

## Repository layout

All code is in `Capstone Final Source Codes/`:

| Notebook | Purpose | Main outputs |
|---|---|---|
| `nb1_data_preprocessing.ipynb` | Loads 5 UK-DALE house-1 channels via NILMTK, resamples them to 60 s and builds the synthetic aggregates. Creates balanced seq2point windows and a shared evaluation set. | `house1_<appliance>_seq2point.pt`, `house1_evaluation_data.pt`, `preprocessing_summary.json` |
| `nb2_lnn_k_training.ipynb` | Trains one LNN per known appliance (fridge freezer, kettle, washer dryer, dish washer) on `agg_known`. | `lnn_k/<appliance>/lnn_k_best.pt`, training curves |
| `nb3_residual_detection.ipynb` | Runs the LNN-K models on `agg_full`, computes residuals, calibrates the detection threshold (ROC / Youden's J) and extracts flagged segments. | `detected_segments.pt`, `detection_config.json` |
| `nb4_siamese_network_training.ipynb` | Builds 6-dim profiles (4 LNN-K predictions + residual + aggregate), trains a contrastive Siamese encoder on clean known segments, then clusters the flagged segments (K-Means / Spectral). | `siamese_best.pt`, `unknown_cluster_data.pt`, `clustering_summary.json` |
| `nb5_lnn_u.ipynb` | Trains LNN-U for the unknown appliance (ON-weighted MSE, model selected by F1), compares disaggregation before and after, and registers U1 alongside the LNN-K models. | `lnn_u_best.pt`, `lnn_u_results.json` |
| `nb6_unknown_benchmark.ipynb` | Trains LSTM, Transformer and LNN baselines of matched size on known appliances only and compares how well residual-based detection finds the unknown. | `models/benchmarks/` |

## Model

The LNN is a continuous-time recurrent cell with a learnable time constant per neuron, integrated with one Euler step per time step:

```
h_{t+1} = h_t + dt · ( −h_t / τ  +  tanh(W_in · x_t + W_rec · h_t) )
ŷ       = W_out · h_T
```

- Hidden size 128, `dt = 0.1`, **16,897 parameters**
- Seq2point setup: a 100-sample window (100 min at 60 s) of the aggregate predicts the appliance's power at the window midpoint
- Adam (lr 1e-3), ReduceLROnPlateau, gradient clipping at 1.0, up to 50 epochs with early stopping

## Setup

The notebooks were written for **Google Colab** and read and write data on Google Drive at:

```
/content/drive/MyDrive/Colab Notebooks/NILM-trainings-capstone-project/
├── datasets/raw/ukdale.h5
├── datasets/preprocessed_ukdale/
└── models/{lnn_k, residual_detection, siamese_clustering, lnn_u, benchmarks}/
```

Dependencies: `nilmtk` (installed from GitHub), `torch`, `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `tqdm`. A GPU is strongly recommended, because the Python-loop LNN takes about 17–30 min per appliance on a Colab GPU.

**Data:** the UK-DALE HDF5 file (`ukdale.h5`), house 1, from 2012-12-14 to 2017-04-26 (2,295,072 aligned samples at 60 s).

Run the notebooks in order (NB1 → NB6). Each one reads the previous notebook's saved outputs.

## Results (as recorded in the notebook outputs)

**LNN-K: known appliances, test set**

| Appliance | MAE (W) | F1 |
|---|---|---|
| Fridge freezer | 4.9 | 0.969 |
| Kettle | 48.3 | 0.854 |
| Washer dryer | 55.7 | 0.941 |
| Dish washer | 39.5 | 0.935 |

*(These figures come from the checkpoints loaded in NB3 and NB5. The NB2 training log shows a different run: 4.1 / 20.0 / 34.5 / 22.3 W.)*

**Unknown detection (NB3), test set:** threshold 19.6 W, AUC 0.605, recall 0.425, precision 0.090, F1 0.148. 189 of 8,607 windows were flagged, and 17 of those were the microwave.

**Clustering (NB4):** the best method was Spectral clustering with k = 5 (ARI 0.333). The selected unknown cluster has 26 windows, 12 of them microwave (46% purity). Microwave recall within the flagged set is 0.71.

**LNN-U (NB5), microwave:** MAE 56.2 W (vs 119.6 W for an always-zero baseline), F1 0.820, precision 0.715, recall 0.961.

| Disaggregation | LNN-K only | LNN-K + LNN-U |
|---|---|---|
| Energy explained (capped at aggregate) | 83.2 % | 95.3 % |
| Mean residual | 42.4 W | 11.9 W (−71.8 %) |
| Residual when microwave ON | 255.7 W | 55.9 W |
| Raw Σ predictions / aggregate | 112.3 % | 159.1 % |

**Benchmark (NB6): residual-based detection with each architecture, test set**

| | LSTM | Transformer | LNN |
|---|---|---|---|
| Params / model | 17,217 | 16,941 | 16,897 |
| Detection AUC | 0.703 | 0.481 | **0.727** |
| Detection recall | 0.425 | 0.400 | **0.500** |
| Detection F1 | 0.198 | 0.102 | **0.209** |
| Training time / appliance | ~1–2 min | ~2–5 min | ~17–30 min |

On known-appliance accuracy, the Transformer is the strongest of the three (for example, kettle F1 0.964 vs 0.725 for the LNN).

## Known limitations and open issues

These came up while summarising the code. They are worth resolving before the results are reported:

1. **Train/test leakage in the seq2point data (NB1).** ON windows are oversampled *with replacement* and shuffled before the 70/15/15 split, so the same window can appear in both train and test. Overlapping windows (stride 20, length 100) also cross the split. This likely inflates the LNN-K and LNN-U test metrics. Fix: split chronologically first, then oversample the training split only.
2. **LNN-U is not trained on the discovered cluster.** NB4 saves `unknown_cluster_data.pt` (26 windows), but NB5 trains on the full ground-truth microwave seq2point dataset from NB1. The end-to-end "discover → learn" claim therefore isn't yet demonstrated. The 0.820 F1 is an upper bound on what training from the cluster would achieve.
3. **The Siamese network did not learn a separation.** Distances for same-class and different-class pairs stay at about 1.20 for all 30 epochs (ratio 1.0×). The clustering result most likely comes from the standardised raw profiles rather than from the learned embedding.
4. **The evaluation set is not held out in time from LNN-K training.** The evaluation windows come from the same period that the randomly sampled training windows cover.
5. **Overprediction.** Σ predictions reach 159 % of the aggregate after adding LNN-U, so the "energy explained" figures depend on capping at the aggregate.
6. **NB6 capability table.** Table C hard-codes "Detect unknown? NO" for LSTM and Transformer, but the same notebook measures residual-based detection for both (LSTM AUC 0.703, which beats the NB3 pipeline's 0.605). The NB3 pipeline (0.605) and the NB6 LNN rerun (0.727) also differ, because they use different trained weights.
7. **Housekeeping:** NB2 saves models to `datasets/models/lnn_k`, while NB3–NB6 load from `models/lnn_k`. NB2's config cell references `COLAB` without defining it. NB6's title says "Notebook 7". The `LiquidTimeLayer` class is copied into every notebook instead of being imported from one module.

## Possible next steps

- Close the loop: train LNN-U only on the windows from the unknown cluster (optionally with pseudo-labels from the residual) and report that result.
- Fix the data split (point 1) and rerun NB2–NB6.
- Use a full LTC / CfC cell (input-dependent τ, for example via the `ncps` package) and a vectorised or ODE-solver implementation to cut training time.
- Test on several houses and several unknown appliances to show the pipeline generalises.
