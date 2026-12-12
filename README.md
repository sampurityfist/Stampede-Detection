# Stampede Detection Using Spatial and Temporal Crowd Motion

A from-scratch deep learning system that detects dangerous crowd transitions in CCTV video and localizes high-risk zones on a $7 \times 7$ spatial grid.

The main video model is trained on true binary ground truth (**Normal** vs. **Abnormal**, `num_classes: 2`) and maps the predicted risk probability $P(\text{Abnormal}) \in [0, 1]$ into **3 live warning levels**:
- **Normal (`< 0.35`, Green):** calm walking and steady crowd flow
- **Moderate (`0.35–0.65`, Yellow):** early warning (rising speed, compression, or congestion)
- **Extreme (`>= 0.65`, Red):** active stampede, panic surge, or crowd violence

All neural modules are trained strictly from random initialization with **no pretrained weights**.

---

## How It Works

1. **Motion & Density Extraction:** Computes dense Farneback optical flow ($v_{\text{mag}}, \sin\theta, \cos\theta$) and predicts a per-frame crowd density map ($D_t$) using a from-scratch dilated CNN (`ScratchDensityRegressor`, `75,009` params).
2. **Regional Physics Features:** Splits each frame into a $7 \times 7$ grid ($49$ cells) and computes $12$ crowd dynamics features per cell (`speed`, `direction`, `acceleration`, `density`, `divergence`, `entropy`, `delta_a`, `delta_rho`, `delta_H`, `delta_P`, `R_app`, `V_rel`).
3. **Hybrid Space-Time Model (`HybridStampedeModel`, `324,771` params):**
   - **CNN Stem** encodes the 4-channel flow + density frames into $49$ spatial tokens.
   - **Factorized Space-Time ViT** attends across spatial cells and across time ($4$ layers, $4$ heads).
   - **Feature Fusion + Per-Region LSTM** combines the visual tokens with the $12$ physics features to output both clip-level risk probabilities (mapped to 3 warning tiers) and a $7 \times 7$ spatial risk heatmap.

![Hybrid Spatio-Temporal Stampede Detection Architecture](report/architecture.png)

See [report/methodology.md](report/methodology.md) for equations and architecture details, [report/literaturereview.md](report/literaturereview.md) for the 12 post-2020 research papers (2020–2026), and [report/bhola_benchmark.md](report/bhola_benchmark.md) for the Bhola et al. (2026) benchmark comparison.

---

## Datasets & Splits

All datasets are organized cleanly into three domain folders under `data/raw/` and `data/processed/` (see [report/datacards.md](report/datacards.md) for full provenance):

### 1. `Videos/` (`287` videos, Main Model)
- **UMN Unusual Crowd Activity (`3 Scenes`):** `28` videos (`umn_3scenes`)
- **UMN Courtyard / Mall:** `13` videos (`courtyard_mall`)
- **Violent Flows (5-Fold):** `246` videos (`violent_flows`)
- **Layout:** `data/raw/Videos/{train,test}/{courtyard_mall,umn_3scenes,violent_flows}/{normal,abnormal}/` (`232` train videos → `228` train + `74` val clips; `55` test videos → `70` held-out test clips)

### 2. `CrowdDensity/` (`4,733` photos, `ScratchDensityRegressor` Only)
- **CUHK Mall:** `2,000` photos (`800` train / `1,200` test)
- **ShanghaiTech (Part A & B):** `1,198` photos (`700` train / `498` test)
- **UCF-QNRF:** `1,535` photos (`1,201` train / `334` test)
- **Layout:** `data/raw/CrowdDensity/{train,test}/{cuhk_mall,shanghaitech,ucf_qnrf}/`

### 3. `Bhola/` (Bhola et al., 2026 Benchmark)
- **UCSD Pedestrian Anomaly (`Ped1` + `Ped2`):** Official `.m` frame-level ground truth
- **Agoraset:** `14` synthetic crowd videos across Scenes 1–7 (`975` train / `116` val clips combined with UCSD)
- **UMN (`3 Scenes`):** `50` balanced unseen clips (`25` normal + `25` abnormal) used strictly for **0%-seen zero-shot testing**

---

## Current Results

### Main Model (`checkpoints/severity_3class_hybrid.pt`, `324,771` params)
Evaluated on `70` held-out test clips with `py training_and_testing/metrics.py`:

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Train Accuracy** | `84.21%` | 228 video clips |
| **Validation Accuracy** | `77.03%` | 74 video clips |
| **Test Accuracy** | `68.57%` | 70 held-out video clips |
| **Test Macro-F1** | `0.6762` | Normal `0.6207`, Abnormal `0.7317` |
| **Test ROC-AUC** | `0.7672` | Abnormal Precision `83.33%` |
| **Density Regressor (Test)** | MAE `41.25` / RMSE `144.49` | `checkpoints/density_regressor_all.pt` (`75,009` params) |

### Bhola et al. (2026) Benchmark (`checkpoints/bhola_4class_ucsd_agoraset_overlap.pt`, `324,836` params)
Evaluated live with `py training_and_testing/benchmark_bhola.py`:

| Model | Zero-Shot UMN Clips | Accuracy | Precision | Recall | F1-Score | **ROC-AUC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bhola et al. (2026)** *(CNN-LSTM, ~103M)* | 10 | 70.00% | 66.67% | 80.00% | 72.73% | 0.5600 |
| **HybridStampedeModel** *(324K, 25N + 25A)* | 50 | **72.00%** | **73.91%** | 68.00% | 70.83% | **0.7360** |

In-Domain 4-Class (`UCSD + Agoraset`, zero-leakage): `Val Acc = 80.17%`, `Macro-F1 = 0.8350`, `Dense AUC = 1.0000`, `Risky AUC = 0.9643`.

---

## Repository Layout

```text
StampedeDetection/
├── README.md                             # Project overview and usage
├── requirements.txt                      # Python dependencies
├── checkpoints/                          # Trained model weights (.pt)
│   ├── bhola_4class_ucsd_agoraset_overlap.pt
│   ├── density_regressor_all.pt
│   └── severity_3class_hybrid.pt
├── configs/
│   └── default.yaml                      # Default model and training settings
├── data/
│   ├── README.md                         # Dataset setup instructions
│   ├── preprocess.py                     # Raw-to-processed image & video cache builder (.npz)
│   ├── raw/{Bhola,CrowdDensity,Videos}/
│   └── processed/{Bhola,CrowdDensity,Videos}/
├── report/
│   ├── architecture.png                  # Model architecture diagram
│   ├── bhola_benchmark.md                # Bhola et al. (2026) benchmark report
│   ├── datacards.md                      # Dataset details and provenance
│   ├── literaturereview.md               # 12 post-2020 research papers (2020–2026)
│   └── methodology.md                    # Pipeline, features, and architecture
├── results/
│   ├── figures/                          # Live CCTV overlay videos (.avi) and contact sheets (.png)
│   ├── graphs/                           # Accuracy and loss charts
│   ├── metrics/                          # JSON metrics and classification report
│   └── visualizations/                   # Confusion matrix + 3-level warning, density, and risk heatmaps
├── src/
│   ├── datasets.py                       # Split guard, normalizer, clip loaders
│   ├── density.py                        # From-scratch crowd density CNN
│   ├── features.py                       # 12 per-region crowd dynamics features
│   ├── flow.py                           # Farneback optical flow encoding
│   ├── infer.py                          # Inference, thermal heatmap overlays, and checkpoint loading
│   ├── regions.py                        # 7x7 spatial grid partitioning and neighbors
│   └── models/
│       ├── cnn_stem.py                   # 4-block convolutional token stem
│       ├── vit.py                        # Factorized Space-Time ViT
│       ├── temporal.py                   # Per-region LSTM / attention aggregator
│       └── hybrid.py                     # HybridStampedeModel
└── training_and_testing/
    ├── benchmark_bhola.py                # Fast Bhola et al. (2026) benchmark comparison
    ├── check.py                          # Random test-photo check
    ├── metrics.py                        # Evaluation, metrics, and plots
    ├── test.py                           # Architecture & perturbation stress test
    └── train.py                          # Training pipeline (--stage severity)
```

---

## Quickstart

```powershell
# 1. Evaluate the main model and regenerate metrics, graphs, and visualizations
py training_and_testing/metrics.py

# 2. Run the Bhola et al. (2026) benchmark comparison
py training_and_testing/benchmark_bhola.py

# 3. Run live CCTV inference with 7x7 thermal overlay & 3 warning levels
py -m src.infer --video "data/raw/Bhola/umn/abnormal/test_umn_3scenes_s2_c6_extreme_001.avi"

# 4. Run the 60-photo architecture and gradient stress test
py training_and_testing/test.py

# 5. Check random test photos
py training_and_testing/check.py --num 6

# 6. Retrain from scratch
py training_and_testing/train.py --stage severity
```
