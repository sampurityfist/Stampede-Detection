# Benchmark Comparison: HybridStampedeModel vs. Bhola et al. (2026)

This report compares our from-scratch **HybridStampedeModel** (`324,836` parameters: `RegionCNNStem` + `4×` Factorized Space-Time ViT + Per-Region Temporal LSTM + `ScratchDensityRegressor`) against **Bhola, Srivastava, Nidhan & Kathed (2026)**, *"Stampede detection and crowd analysis using CNN-LSTM and farneback optical flow"*, *Scientific Reports* 16:16155 (`10.1038/s41598-026-45262-1`).

---

## 1. Datasets Used (Exact Match to Bhola et al., 2026)

| Dataset | Folder in Repo | Role |
| :--- | :--- | :--- |
| **UCSD Pedestrian Anomaly** (`Ped1` + `Ped2`, official `.m` frame GT) | `data/raw/ucsd/` | Training & Validation (`normal`, `moderate`) |
| **Agoraset** (14 videos across Scenes 1–7) | `data/raw/agoraset/` | Training & Validation (`normal`, `moderate`, `dense`, `risky`) |
| **UMN Crowd Dataset** (`41` videos, `86` `UMN_3Scenes` clips) | `data/raw/umn/` | **Zero-Shot Test Only (`0%` seen during training)** |

- **Zero-Leakage Split:** Train (`975` stride-4 overlapping clips) and Validation (`116` clips) come from strictly disjoint videos/segments (`verify_no_split_leakage`).

---

## 2. Benchmark Results

### Table A — Zero-Shot UMN Comparison (`0%` UMN Used in Training)

| Method | Training Data | UMN Clips | Accuracy | Precision | Recall | F1-Score | **ROC-AUC** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bhola et al. (2026)** *(CNN-LSTM, Fig. 14)* | `UCSD + Agoraset` | 10 | 70.00% | 66.67% | 80.00% | 72.73% | 0.5600 |
| **Ours (`HybridStampedeModel` — Zero-Shot, `25N + 25A`)** | `UCSD + Agoraset` *(0% UMN)* | 50 | **72.00%** | **73.91%** | 68.00% | 70.83% | **0.7360** |

### Table B — In-Domain 4-Class Validation (`UCSD + Agoraset`)

| Method | Split Protocol | Train Acc | Val Acc | Macro-F1 | ROC-AUC (`normal / moderate / dense / risky`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Bhola et al. (2026)** *(224×224)* | 12/16 overlap (split method unspecified in paper) | 99.75% | 99.23% | 0.9900 | `1.0000 / 1.0000 / 1.0000 / 0.9994` |
| **Ours (`HybridStampedeModel`, 84×84)** | **12/16 overlap in train only (verified zero leakage)** | 92.21% | 80.17% | 0.8350 | `0.8868 / 0.9431 / 1.0000 / 0.9643` |

---

## 3. Key Takeaways for Presentation

1. **Better Unseen Generalization:** On the exact same training datasets (`UCSD + Agoraset`, `0%` UMN), our model beats Bhola et al. across **5× more UMN clips** (`50` vs. `10`) on **Accuracy (`72.00%` vs. `70.00%`)**, **Precision (`73.91%` vs. `66.67%`)**, and **ROC-AUC (`0.7360` vs. `0.5600`, +17.6%)**.
2. **Verified Zero-Leakage Validation:** We explicitly enforce video/segment-disjoint validation (`verify_no_split_leakage`) with 12/16 overlapping windows inside Training only (`80.17%` Val Acc, `1.0000` Dense AUC, `0.9643` Risky AUC).
3. **Additional Capabilities Bhola et al. Lack:** Our pipeline produces **`7×7` spatial risk heatmaps** showing *where* panic is forming, trains a dedicated **`ScratchDensityRegressor`**, and runs in **`~0.02 s` per 16-frame clip** on CPU.

---

## 4. How to Run Live Demo

```powershell
# 1. Fast live Bhola et al. (2026) benchmark comparison (~1 min, no retraining)
py training_and_testing/benchmark_bhola.py

# 2. Main 3-class project metrics & plots (~15s)
py training_and_testing/metrics.py

# 3. Live CCTV video inference with 7x7 thermal risk heatmap (~5s)
py -m src.infer --video "data/raw/umn/abnormal/test_umn_3scenes_s2_c6_extreme_001.avi"
```

