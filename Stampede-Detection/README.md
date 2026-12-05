# Stampede Detection Using Spatial and Temporal Analysis of Crowd Motion Parameters

A from-scratch hybrid spatio-temporal deep learning repository for early and localized detection of dangerous crowd transitions (normal $\rightarrow$ moderate pre-stampede buildup $\rightarrow$ extreme stampede/panic surge) from CCTV surveillance video.

---

## 1. Project Overview

1. **From-Scratch Training:** Every neural module (`ScratchDensityRegressor`, `RegionCNNStem`, `FactorizedSpaceTimeViT`, `TemporalAggregator`, `HybridStampedeModel`, `ScratchCNNLSTM`) is randomly initialized and trained from scratch without external pretrained checkpoints ([tests/test_no_pretrained.py](tests/test_no_pretrained.py)).
2. **Per-Region Spatio-Temporal Dynamics vs. Global Baseline:** Partitioning each frame into a $G \times G$ grid ($G=7$) and extracting $12$ physical crowd dynamics parameters ($s, \bar{\theta}, a_t, \rho, \text{div}, H, \Delta a, \Delta\rho, \Delta H, \Delta P, R_{\text{app}}, V_{\text{rel}}$) enables earlier and localized warning compared to whole-scene global averages under identical hyperparameters, seeds, and splits.
3. **Literature Foundation:** Architectural design choices (convolutional token stems, divided space-time attention, stochastic depth, label smoothing) are based on 2020–2024 crowd analysis and vision transformer literature ([report/literature_review.md](report/literature_review.md)).
4. **Public Benchmark Datasets:** All data in `data/raw/` comes from standard public crowd analysis benchmarks.

---

## 2. Dataset Provenance & Folder Organization

All datasets are organized under `data/raw/{normal,moderate,extreme}/` into `videos/` and `images/` with uniform lowercase `snake_case` filenames (see [report/data_cards.md](report/data_cards.md) for full data cards):

| Dataset Source | Type | Original Source URL | Curated Files in `data/raw/` |
| :--- | :--- | :--- | :--- |
| **UMN Unusual Crowd Activity (3 Scenes)** | Video (`.avi`) | `https://mha.cs.umn.edu/Movies/Crowd-Activity-All.avi` | **32 clips** (`11` normal, `11` moderate, `10` extreme) |
| **UMN Courtyard / Mall Activity** | Video (`.avi`) | `https://mha.cs.umn.edu/Movies/AbnormalCrowdActivity-Mall.avi` | **17 clips** (`6` normal, `5` moderate, `6` extreme) |
| **Violent Flows (5-Fold Crowd Database)** | Video (`.avi`) | `https://www.openu.ac.il/home/hassner/data/violentflows/` | **238 clips** (`63` normal, `57` moderate, `118` extreme) |
| **CUHK Mall Crowd Counting** | Photos (`.jpg`) | `http://personal.ie.cuhk.edu.hk/~ccloy/files/datasets/mall_dataset.zip` | **2,000 photos** ($62,315$ annotated heads) |
| **ShanghaiTech Part A & Part B** | Photos (`.jpg`) | `https://github.com/desenzhou/ShanghaiTechDataset` | **1,198 photos** ($482$ Part A + $716$ Part B; $330,165$ heads) |
| **UCF-QNRF High-Density Counting** | Photos (`.jpg`) | `https://www.crcv.ucf.edu/data/ucf-qnrf/` | **1,535 photos** ($1,251,642$ annotated heads, up to $12,865$/frame) |

### Summary by Crowd Severity Class (`data/raw/manifest.json` in `data.zip`):

| Severity Folder | Meaning | Video Clips (`videos/`) | Crowd Photos (`images/`) |
| :--- | :--- | :---: | :---: |
| **`normal/`** (Class 0) | Calm crowd walking, low density ($< 50$ heads/frame) | **80** | **2,156** |
| **`moderate/`** (Class 1) | Pre-stampede transition buildup, moderate congestion ($50\text{--}299$ heads/frame) | **73** | **1,262** |
| **`extreme/`** (Class 2) | Active stampede / panic dispersal / crowd surge, extreme density ($\ge 300$ heads/frame) | **134** | **1,315** |
| **Total** | | **287 videos** | **4,733 photos** |

---

## 3. Repository Structure

```text
StampedeDetection/
├── README.md                             # Project overview, dataset provenance, and usage
├── requirements.txt                      # Python dependencies
├── configs/
│   ├── ablations.yaml                    # 16 architectural, feature, grid, depth & clip-length ablations
│   └── default.yaml                      # Default model & training hyperparameters
├── data/
│   ├── processed/
│   │   ├── normal/                       # images_counting.npz & videos_features.npz (80 videos)
│   │   ├── moderate/                     # images_counting.npz & videos_features.npz (73 videos)
│   │   └── extreme/                      # images_counting.npz & videos_features.npz (134 videos)
│   └── raw/
│       ├── normal/                       # Class 0: images/ (2,156) & videos/ (80)
│       ├── moderate/                     # Class 1: images/ (1,262) & videos/ (73)
│       ├── extreme/                      # Class 2: images/ (1,315) & videos/ (134)
│       └── manifest.json                 # Inspected dataset manifest
├── report/
│   ├── data_cards.md                     # Detailed dataset data cards
│   ├── literature_review.md              # 2020+ peer-reviewed literature table with DOIs/arXiv IDs
│   └── methodology.md                    # Formal mathematical & architectural methodology
├── results/
│   ├── checkpoints/                      # Trained from-scratch model weights (.pt)
│   ├── figures/                          # Confusion matrices, curves, heatmaps & demo visuals
│   ├── tables/                           # CSV & Markdown benchmark comparison tables
│   ├── density_metrics.json              # Crowd density regressor evaluation (MAE=3.62, RMSE=4.38)
│   ├── experiment_summary.json           # Consolidated multi-seed benchmark summary
│   ├── main_experiments.json             # Full UMN-3Scenes, LOSO, Courtyard-Mall & Wilcoxon results
│   ├── smoke_run.json                    # Verified end-to-end smoke test output
│   └── weak_4class_results.json          # Secondary weak self-derived 4-class evaluation
├── src/
│   ├── datasets.py                       # Split leak guard, feature normalizer & clip dataset loaders
│   ├── density.py                        # From-scratch crowd density regressor
│   ├── evaluate.py                       # Binary/multi-class metrics, lead time & Wilcoxon test
│   ├── features.py                       # 12 per-region spatio-temporal crowd dynamics formulas
│   ├── flow.py                           # Farneback optical flow & direction encoding
│   ├── infer.py                          # Video/image inference & self-contained synthetic demo
│   ├── regions.py                        # GxG grid & position-velocity clustering
│   ├── train.py                          # Staged training, cross-validation & ablation runner
│   ├── visualize.py                      # Confusion matrices, curves, histograms & heatmap overlays
│   └── models/
│       ├── cnn_lstm.py                   # Plain CNN-LSTM reference baseline
│       ├── cnn_stem.py                   # 4-block Conv+GroupNorm+GELU region stem
│       ├── hybrid.py                     # From-scratch Hybrid CNN-ViT-Temporal + Feature Branch model
│       ├── temporal.py                   # Per-region LSTM / temporal attention aggregator
│       └── vit.py                        # Factorized Space-Time Vision Transformer
└── tests/
    ├── test.py                           # End-to-end checkpoint evaluation (falls back to synthetic demo if data/raw is absent)
    ├── test_architecture.py              # Pytest suite for models, physics features, splits & checkpoints
    └── test_no_pretrained.py             # Pytest verification of zero pretrained weights
```

---

## 4. Quickstart & Commands

```powershell
# 1. Run unit & architecture verification tests (no external dataset required)
python -m pytest -v

# 2. Run self-contained demo inference with trained checkpoints (or real evaluation if data.zip is extracted)
python -m src.infer --demo
python tests/test.py

# 3. Run staged training, evaluation, ablations, and figure generation (requires data.zip from data/README.md)
python -u -m src.train --stage smoke
python -u -m src.train --stage main
python -u -m src.train --stage ablations
python -u -m src.train --stage figures
```

