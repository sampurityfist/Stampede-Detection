# Stampede Detection Using Spatial and Temporal Crowd Motion

A from-scratch deep learning system that detects dangerous crowd transitions in CCTV video and localizes high-risk zones on a $7 \times 7$ spatial grid.

Every model classifies a 16-frame video clip into three severity levels:
- **Normal (`0`)** — calm walking, low density ($< 50$ heads/frame)
- **Moderate (`1`)** — pre-stampede congestion and buildup ($50\text{--}299$ heads/frame)
- **Extreme (`2`)** — active stampede, panic surge, or crush ($\ge 300$ heads/frame)

All neural modules are trained from random initialization with **no pretrained weights**.

---

## How It Works

1. **Motion & Density Extraction:** Computes dense Farneback optical flow ($v_{\text{mag}}, \sin\theta, \cos\theta$) and predicts a per-frame crowd density map ($D_t$) using a from-scratch CNN (`ScratchDensityRegressor`).
2. **Regional Physics Features:** Splits each frame into a $7 \times 7$ grid ($49$ cells) and computes $12$ crowd dynamics features per cell (speed, direction, acceleration, density, divergence, direction entropy, their temporal changes, approach rate, and relative neighbor velocity).
3. **Hybrid Space-Time Model (`HybridStampedeModel`):**
   - **CNN Stem** encodes the 4-channel flow + density frames into $49$ spatial tokens.
   - **Factorized Space-Time ViT** attends across spatial cells (dynamic attention-based clustering) and across time.
   - **Feature Fusion + Per-Region LSTM** combines the visual tokens with the $12$ physics features to output both a clip-level 3-class prediction and a $7 \times 7$ risk heatmap.

![Hybrid Spatio-Temporal Stampede Detection Architecture](report/architecture.png)

See [report/methodology.md](report/methodology.md) for equations and architecture details, and [report/literaturereview.md](report/literaturereview.md) for the 2020–2024 research basis.

---

## Datasets & Splits

All public benchmark datasets are organized into disjoint `train/` and `test/` splits under `data/raw/{train,test}/{normal,moderate,extreme}/` (see [report/datacards.md](report/datacards.md) for full details).

### By Benchmark Source

| Source | Type | Count | Original URL |
| :--- | :--- | ---: | :--- |
| **UMN Unusual Crowd Activity (3 Scenes)** | Video (`.avi`) | 28 clips | https://mha.cs.umn.edu/Movies/Crowd-Activity-All.avi |
| **UMN Courtyard / Mall** | Video (`.avi`) | 13 clips | https://mha.cs.umn.edu/Movies/AbnormalCrowdActivity-Mall.avi |
| **Violent Flows (5-Fold)** | Video (`.avi`) | 246 clips | https://www.openu.ac.il/home/hassner/data/violentflows/ |
| **CUHK Mall** | Photos (`.jpg`) | 2,000 photos | http://personal.ie.cuhk.edu.hk/~ccloy/files/datasets/mall_dataset.zip |
| **ShanghaiTech (Part A & B)** | Photos (`.jpg`) | 1,198 photos | https://github.com/desenzhou/ShanghaiTechDataset |
| **UCF-QNRF** | Photos (`.jpg`) | 1,535 photos | https://www.crcv.ucf.edu/data/ucf-qnrf/ |

### By Severity Class & Split (`data/raw/manifest.json`)

| Severity Class | Train Videos | Test Videos | Train Photos | Test Photos |
| :--- | :---: | :---: | :---: | :---: |
| **`normal`** (Class 0) | 65 | 15 | 898 | 1,258 |
| **`moderate`** (Class 1) | 58 | 15 | 820 | 442 |
| **`extreme`** (Class 2) | 109 | 25 | 983 | 332 |
| **Total** | **232** | **55** | **2,701** | **2,032** |

---

## Current Results (3-Class Hybrid)

Evaluated on the held-out test split with `training_and_testing/metrics.py` using `checkpoints/severity_3class_hybrid.pt` (`324,836` params) and `checkpoints/density_regressor_all.pt` (`75,009` params):

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Train Accuracy** | `76.32%` | 228 video clips |
| **Validation Accuracy** | `63.51%` | 74 video clips |
| **Test Accuracy** | `61.43%` | 70 held-out video clips |
| **Test Macro-F1** | `0.5577` | Normal `0.6667`, Moderate `0.3200`, Extreme `0.6866` |
| **Extreme Class Recall** | `82.14%` | 23 / 28 extreme test clips detected |
| **Density Regressor (Test)** | MAE `41.25` / RMSE `144.49` | Evaluated on held-out test photos |

---

## Repository Layout

```text
StampedeDetection/
├── README.md                             # Project overview and usage
├── requirements.txt                      # Python dependencies
├── checkpoints/                          # Trained model weights (.pt)
│   ├── density_regressor_all.pt
│   └── severity_3class_hybrid.pt
├── configs/
│   ├── default.yaml                      # Default model and training settings
│   └── ablations.yaml                    # Ablation experiment configs
├── data/
│   ├── README.md                         # Dataset download instructions
│   ├── raw/{train,test}/{normal,moderate,extreme}/
│   └── processed/{train,test}/{normal,moderate,extreme}/
├── report/
│   ├── architecture.png                  # Colorful Vaswani-style model architecture diagram
│   ├── datacards.md                      # Dataset details and provenance
│   ├── literaturereview.md               # 2020+ references and background
│   └── methodology.md                    # Pipeline, features, and architecture
├── src/
│   ├── datasets.py                       # Split guard, normalizer, clip loaders
│   ├── density.py                        # From-scratch crowd density CNN
│   ├── evaluate.py                       # Metrics and statistical tests
│   ├── features.py                       # 12 per-region crowd dynamics features
│   ├── flow.py                           # Farneback optical flow encoding
│   ├── infer.py                          # Inference and checkpoint loading
│   ├── regions.py                        # Grid partitioning and K-means ablation
│   ├── visualize.py                      # Plotting and heatmap utilities
│   └── models/
│       ├── cnn_stem.py                   # 4-block convolutional token stem
│       ├── vit.py                        # Factorized Space-Time ViT
│       ├── temporal.py                   # Per-region LSTM / attention aggregator
│       └── hybrid.py                     # 3-Class HybridStampedeModel
└── training_and_testing/
    ├── train.py                          # Training pipeline (--stage severity)
    ├── test.py                           # Architecture & perturbation stress test
    ├── metrics.py                        # Evaluation, metrics, and plots
    ├── check.py                          # Random test-photo Original vs. Predicted check
    └── results/
        ├── graphs/                       # Accuracy and loss charts
        ├── metrics/                      # JSON metrics and classification report
        └── visualizations/               # Confusion matrix, density, and risk heatmaps
```

---

## Quickstart

```powershell
# 1. Run the 60-photo architecture and gradient stress test
python -B training_and_testing/test.py

# 2. Evaluate the trained model and regenerate metrics, graphs, and heatmaps
python -B training_and_testing/metrics.py

# 3. Check random test photos (Original vs. Predicted class)
python -B training_and_testing/check.py --num 6

# 4. Retrain both models from scratch on data/processed/train/
python -B -u training_and_testing/train.py --stage severity
```
