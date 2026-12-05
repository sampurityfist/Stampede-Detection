# Methodology

This document explains how the system converts raw CCTV video into a 3-class crowd severity prediction and a localized $7 \times 7$ risk heatmap.

All neural networks in this project are **trained from scratch** (random initialization, zero pretrained weights).

---

## 1. Problem Setup

Whole-frame motion averages miss early crowd crushes that start in one corner of a corridor or plaza. To catch localized buildup early, we process short video clips on a spatial grid:

- **Input:** A clip of $T = 16$ frames sampled at stride $s = 2$, resized to $84 \times 84$.
- **Spatial Grid:** Each frame is divided into $G \times G$ cells ($G = 7$, giving $49$ spatial regions).
- **Outputs:**
  1. A **3-class severity label**: `normal` ($0$), `moderate` ($1$), or `extreme` ($2$).
  2. A **spatial risk map** $\hat{M} \in [0, 1]^{7 \times 7}$ showing where risk is concentrated.

> **Leakage Prevention:** On benchmark videos that include a status banner at the top of the frame (such as UMN), the top $42$ rows are cropped before optical flow, density estimation, or model input.

![Hybrid Spatio-Temporal Stampede Detection Architecture](architecture.png)

---

## 2. Optical Flow & Crowd Density Estimation

### 2.1 Dense Optical Flow (`src/flow.py`)

We compute dense optical flow $(v_x, v_y)$ between consecutive grayscale frames using Farneback polynomial expansion (`cv2.calcOpticalFlowFarneback`, pyramid scale $0.5$, $3$ levels, window $15$, $3$ iterations, poly_n $5$, $\sigma = 1.2$).

To avoid angle wrap-around discontinuities at $\pm\pi$, we encode flow into three continuous channels ($\varepsilon = 10^{-6}$):

$$
v_{\text{mag}} = \sqrt{v_x^2 + v_y^2}, \qquad \sin\theta = \frac{v_y}{\max(v_{\text{mag}}, \varepsilon)}, \qquad \cos\theta = \frac{v_x}{\max(v_{\text{mag}}, \varepsilon)}
$$

During horizontal flip augmentation, $v_x$ and $\cos\theta$ are negated to keep motion direction physically consistent. A weight-free block-matching estimator is also included in `src/flow.py` for diagnostic comparison.

### 2.2 From-Scratch Crowd Density Regressor (`src/density.py`)

Counting datasets provide head $(x, y)$ point annotations without video event labels. Each head point is placed on a $28 \times 28$ grid ($H/4 \times W/4$ for $112 \times 112$ input) and smoothed with a 2D Gaussian kernel ($\sigma = 1.2$), normalized so the map sums to the exact head count $N$:

$$
\sum_{u,v} D_t(u, v) = N
$$

`ScratchDensityRegressor` (`75,009` parameters) is a 4-stage dilated CNN with GroupNorm, GELU, dilation $2$ in deeper layers, and a Softplus ($\beta = 5.0$) head to ensure non-negative density without dead ReLUs. It is trained from scratch using pixel MSE + $L_1$ count loss on class-balanced `data/processed/train/` photos (CUHK Mall, ShanghaiTech A/B, and UCF-QNRF via `WeightedRandomSampler`).

- **Checkpoint:** `checkpoints/density_regressor_all.pt`
- **Held-out Test Error:** `MAE = 41.25`, `RMSE = 144.49`
- **Role in Video Pipeline:** Frozen during video training and inference to produce the 4th visual channel $D_t(x, y)$.

---

## 3. The 12 Per-Region Crowd Dynamics Features (`src/features.py`)

For every frame $t$ and grid cell $R_{r,c}$ ($49$ cells per frame), we compute $12$ physical crowd dynamics features. An optional ablation in `src/regions.py` replaces the fixed grid with K-means clustering on $[y/H, x/W, \alpha v_y, \alpha v_x]$.

### Summary Table

| Group | Feature | Symbol | What It Captures |
| :--- | :--- | :---: | :--- |
| **Instantaneous** | Mean speed | $s$ | Average flow magnitude in the cell |
| | Dominant direction | $\bar{\theta}$ | Angle of mean velocity vector $(\bar{v}_x, \bar{v}_y)$ |
| | Acceleration | $a_t$ | Frame-to-frame change in cell speed |
| | Regional density | $\rho$ | Average predicted crowd density in the cell |
| | Flow divergence | $\text{div}$ | Local expansion ($>0$) vs. compression ($<0$) |
| | Direction entropy | $H$ | Motion disorder ($0$ = uniform, $3.0$ bits = chaotic) |
| **Temporal Shifts** | Acceleration change | $\Delta a$ | Sudden speed surges or jerks |
| | Density change | $\Delta \rho$ | Rapid crowd buildup |
| | Entropy change | $\Delta H$ | Sudden onset of directional chaos |
| | Pressure proxy change | $\Delta P$ | Rapid jump in density × velocity variance |
| **Neighbor Interaction** | Approach rate | $R_{\text{app}}$ | Rate at which 4-connected neighbors converge |
| | Relative velocity | $V_{\text{rel}}$ | Shear / speed mismatch against 4-connected neighbors |

### Core Equations

- **Speed, Direction, Acceleration:**
  $$s_{r,c}^{(t)} = \frac{1}{|R_{r,c}|} \sum_{(x,y) \in R_{r,c}} \sqrt{v_x^2 + v_y^2}, \qquad \bar{\theta}_{r,c}^{(t)} = \text{atan2}(\bar{v}_y, \bar{v}_x), \qquad a_{r,c}^{(t)} = s_{r,c}^{(t)} - s_{r,c}^{(t-1)}$$

- **Density, Divergence, and 8-Bin Direction Entropy** (active pixels $v_{\text{mag}} \ge 10^{-3}$):
  $$\rho_{r,c}^{(t)} = \frac{1}{|R_{r,c}|} \sum_{(x,y) \in R_{r,c}} D_t(x,y), \qquad \text{div}_{r,c}^{(t)} = \frac{1}{|R_{r,c}|} \sum_{(x,y) \in R_{r,c}} \left(\frac{\partial v_x}{\partial x} + \frac{\partial v_y}{\partial y}\right), \qquad H_{r,c}^{(t)} = -\sum_{b=1}^{8} p_b \log_2(p_b + \varepsilon)$$

- **Crowd-Pressure Proxy & Temporal Differences:**
  $$P_{r,c}^{(t)} = \rho_{r,c}^{(t)} \cdot \left(\text{Var}(v_x) + \text{Var}(v_y)\right)$$
  $$\Delta a = a^{(t)} - a^{(t-1)}, \quad \Delta \rho = \rho^{(t)} - \rho^{(t-1)}, \quad \Delta H = H^{(t)} - H^{(t-1)}, \quad \Delta P = P^{(t)} - P^{(t-1)}$$
  *(Note: $P$ is a kinematic proxy inspired by granular gas theory, not physical contact stress in $\text{N/m}^2$.)*

- **Neighbor Interaction** (over 4-connected neighbors $b \in \mathcal{N}(a)$ with displaced centroids $\mathbf{C}_a^{(t)} = \mathbf{C}_{a,0} + \mathbf{V}_a^{(t)}$ and distance $D_{ab}^{(t)} = \|\mathbf{C}_a^{(t)} - \mathbf{C}_b^{(t)}\|_2$):
  $$V_{\text{rel}}(a, t) = \frac{1}{|\mathcal{N}(a)|} \sum_{b \in \mathcal{N}(a)} \|\mathbf{V}_a^{(t)} - \mathbf{V}_b^{(t)}\|_2, \qquad R_{\text{app}}(a, t) = \frac{1}{|\mathcal{N}(a)|} \sum_{b \in \mathcal{N}(a)} \left(D_{ab}^{(t-1)} - D_{ab}^{(t)}\right)$$

---

## 4. Hybrid Model Architecture (`src/models/hybrid.py`)

`HybridStampedeModel` (`324,836` parameters) combines five lightweight stages built to converge from scratch on small datasets:

1. **Convolutional Token Stem (`cnn_stem.py`):** Four $3 \times 3$ Conv + GroupNorm + GELU blocks downsample the 4-channel frame $[v_{\text{mag}}, \sin\theta, \cos\theta, D_t]$ and pool it to $7 \times 7$ tokens of dimension $d = 64$.
2. **Factorized Space-Time ViT (`vit.py`):** A 4-layer, 4-head transformer with learned spatial and temporal embeddings and DropPath ($0.1$). Each block runs **spatial attention** across the $49$ regions first, then **temporal attention** across the $16$ frames, reducing complexity from $\mathcal{O}((T G^2)^2)$ to $\mathcal{O}(T G^4 + G^2 T^2)$.
   - **Dynamic Attention Clustering:** The spatial self-attention matrix $\mathbf{A}_{\text{spatial}} = \text{Softmax}(\mathbf{Q}\mathbf{K}^T / \sqrt{d})$ acts as a differentiable soft clustering map that groups cells with correlated density surges or chaotic motion.
3. **Physics Feature Branch & Fusion (`hybrid.py`):** A 2-layer LayerNorm + GELU MLP projects the z-score-normalized $12$ regional features into $\mathbb{R}^{64}$ and fuses them with the matching ViT token at $(t, r, c)$.
4. **Temporal Aggregator (`temporal.py`):** A per-region LSTM summarizes each cell's $16$-frame sequence into one vector $\mathbf{z}_{r,c} \in \mathbb{R}^{64}$.
5. **Dual Prediction Heads:**
   - **Spatial Risk Head:** Predicts a risk probability $\hat{M}_{r,c} = \sigma(\text{MLP}(\mathbf{z}_{r,c}))$ for each of the $49$ cells.
   - **Clip Classification Head:** Concatenates spatial mean and spatial max of $\mathbf{z}_{r,c}$ to predict the 3-class logits.

### Controlled Global Baseline
To measure the value of per-region dynamics, the Global Baseline uses the exact same model, seed, optimizer, and splits, but replaces regional features with frame-wide averages and zeroes out the $6$ temporal-derivative and neighbor-interaction channels (`to_global_baseline_features` in `src/datasets.py`).

---

## 5. Trained 3-Class Evaluation & Output Files

Trained via `python -B -u training_and_testing/train.py --stage severity` and evaluated via `python -B training_and_testing/metrics.py`:

- **Checkpoints:** `checkpoints/severity_3class_hybrid.pt` (`324,836` params) and `checkpoints/density_regressor_all.pt` (`75,009` params).
- **Video Clip Split:** `228` train / `74` val (from `232` train videos) and `70` test clips (from `55` test videos).
- **Metrics:** Train Acc `76.32%`, Val Acc `63.51%`, Test Acc `61.43%`, Test Macro-F1 `0.5577` (`normal` F1 `0.6667`, `moderate` F1 `0.3200`, `extreme` F1 `0.6866` with `82.14%` extreme recall).
- **Generated Outputs (`training_and_testing/results/`):**
  - `metrics/`: `training_metrics.json`, `testing_metrics.json`, `classification_report.txt`
  - `graphs/`: `training_vs_validation_accuracy.png`, `training_vs_validation_loss.png`
  - `visualizations/`: `confusion_matrix.png`, `crowd_density_map.png`, `spatial_risk_heatmap.png`, `class_prediction_comparison.png`

---

## 6. Future Research Directions

1. **Multi-Camera Ground-Plane Homography:** Projecting density and velocity onto a shared ground plane removes camera perspective distortion when computing $R_{\text{app}}$ and $\Delta P$.
2. **Self-Supervised Masked Motion Pre-Training:** Reconstructing masked $(\Delta\rho, R_{\text{app}})$ tubes on normal-only clips could provide an auxiliary anomaly signal without extra labels.
3. **Helmholtz-Hodge Flow Decomposition:** Splitting inter-region flow into compressive (curl-free) and rotational (divergence-free) components separates dangerous crushing sinks from harmless circular milling.
