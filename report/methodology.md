# Methodology: Spatial and Temporal Analysis of Crowd Motion Parameters for Stampede Detection

## 1. Problem Formulation

Closed-circuit television systems monitor dense public gatherings in real time. Conventional automated monitors aggregate optical flow across the entire camera frame into a single scalar score. Whole-frame aggregation dilutes localized compression waves and directional conflicts that originate in one corner of a corridor or plaza before propagating across the crowd.

This work formulates early crowd risk detection on video clips of $T$ frames sampled at temporal stride $s$. Each frame $I_t \in \mathbb{R}^{H \times W \times 3}$ is partitioned into a spatial grid of $G \times G$ regions (default $G = 7$, giving $49$ spatial regions per frame). The primary objective is binary classification of each clip into normal flow ($y = 0$) or developing abnormal panic and dispersal ($y = 1$), paired with a spatial risk score map $\hat{M} \in [0, 1]^{G \times G}$ and an early-warning lead time measured in frames and seconds prior to the ground-truth transition onset.

Any top-of-frame text region where benchmark videos render status overlays is cropped out prior to optical flow computation, density estimation, and neural network ingestion (`crop_top_banner_px = 42` on $240$-pixel vertical frames). The model therefore observes only the crowd scene.

## 2. Non-Pretrained Dense Optical Flow and Crowd Density Estimation

All modules in this repository obey a strict random-initialization constraint. No pretrained image, video, or optical-flow weights are loaded at any stage.

### 2.1 Dense Optical Flow Representation

Consecutive grayscale frames $(I_{t-1}, I_t)$ are processed with the polynomial-expansion dense optical flow algorithm of Farneback (`cv2.calcOpticalFlowFarneback`, pyramid scale $0.5$, $3$ pyramid levels, window size $15$, $3$ iterations, polynomial neighborhood $5$, $\sigma = 1.2$). This yields a displacement field $\mathbf{v}_t(x, y) = (v_x(x, y), v_y(x, y))$ in pixels per frame step. To avoid angular discontinuities at $\pm \pi$, the pixel-level flow tensor fed to the convolutional stem is encoded into three continuous channels:

$$
v_{\text{mag}}(x, y) = \sqrt{v_x(x, y)^2 + v_y(x, y)^2}
$$

$$
\sin\theta(x, y) = \frac{v_y(x, y)}{\max(v_{\text{mag}}(x, y), \varepsilon)}, \quad \cos\theta(x, y) = \frac{v_x(x, y)}{\max(v_{\text{mag}}(x, y), \varepsilon)}
$$

where $\varepsilon = 10^{-6}$. When horizontal flip augmentation is applied during training, the horizontal component is negated ($v_x \leftarrow -v_x$, $\cos\theta \leftarrow -\cos\theta$) so physical directional consistency is preserved. An all-pairs local block-matching optical flow estimator (inspired by the correlation lookup formulation of Teed and Deng, ECCV 2020, `arXiv:2003.12039`, without neural weights) is implemented in `src/flow.py` for diagnostic comparison.

### 2.2 From-Scratch Crowd Density Regressor

Counting-only datasets provide head point annotations $\{(x_i, y_i)\}_{i=1}^{N}$ without event risk labels. Following modern density estimation conventions (Wang et al., IEEE TPAMI 2021, `10.1109/TPAMI.2020.3013269`; Song et al., ICCV 2021, `10.1109/ICCV48922.2021.00335`), each annotated head coordinate is rasterized onto a $28 \times 28$ spatial lattice ($H/4 \times W/4$ for $112 \times 112$ input frames) and convolved with an isotropic 2D Gaussian kernel ($\sigma = 1.2$). Boundary normalization ensures that the spatial sum over the target density map $D_t$ equals the exact pedestrian count $N$:

$$
\sum_{u=1}^{H_d} \sum_{v=1}^{W_d} D_t(u, v) = N
$$

We train `ScratchDensityRegressor` (`src/density.py`), a four-stage dilated convolutional network with GroupNorm, GELU activations, dilation rates of $2$ in its deeper layers, and a Softplus ($\beta = 5.0$) output head (preventing dead-ReLU collapse while enforcing non-negative density), from Kaiming-normal random initialization on the CUHK Mall counting dataset. The loss combines pixel-level mean squared error with an $L_1$ global count consistency term. Once trained on counting data, the regressor is frozen and applied to surveillance video frames to produce the fourth visual input channel $D_t(x, y)$. Because camera tilt, focal length, and illumination differ between indoor shopping malls and outdoor lawns or plazas, this cross-domain transfer introduces a systematic density-estimation domain gap that is documented in our limitations analysis.

## 3. Per-Region Spatio-Temporal Crowd Dynamics Parameters

For each frame $t \in \{1, \dots, T\}$ and each spatial region $R_{r,c}$ ($r, c \in \{1, \dots, G\}$), `src/features.py` extracts $12$ physical and kinematic scalars. An ablation in `src/regions.py` replaces the fixed $G \times G$ grid with deterministic K-means clustering over joint normalized coordinates and velocities $[y/H, x/W, \alpha v_y, \alpha v_x]$.

### 3.1 Instantaneous Regional Features

1. Mean speed ($s_{r,c}^{(t)}$): the spatial average of flow magnitude across all pixels in region $R_{r,c}$.

$$
s_{r,c}^{(t)} = \frac{1}{|R_{r,c}|} \sum_{(x,y) \in R_{r,c}} \sqrt{v_x(x,y)^2 + v_y(x,y)^2}
$$

2. Dominant direction ($\bar{\theta}_{r,c}^{(t)}$): the circular orientation of the region's mean velocity vector $\mathbf{V}_{r,c}^{(t)} = (\bar{v}_x, \bar{v}_y)$ in $[-\pi, \pi]$.

$$
\bar{\theta}_{r,c}^{(t)} = \text{atan2}(\bar{v}_y, \bar{v}_x)
$$

3. Acceleration ($a_{r,c}^{(t)}$): the first backward temporal difference of regional mean speed.

$$
a_{r,c}^{(t)} = s_{r,c}^{(t)} - s_{r,c}^{(t-1)}
$$

4. Regional density ($\rho_{r,c}^{(t)}$): the integrated pedestrian count within region $R_{r,c}$ divided by the region pixel area $A = |R_{r,c}|$.

$$
\rho_{r,c}^{(t)} = \frac{1}{|R_{r,c}|} \sum_{(x,y) \in R_{r,c}} D_t(x, y)
$$

5. Flow divergence ($\text{div}_{r,c}^{(t)}$): the spatial average of the 2D velocity divergence field computed via central finite differences, capturing local crowd expansion ($>0$) or compression ($<0$).

$$
\text{div}_{r,c}^{(t)} = \frac{1}{|R_{r,c}|} \sum_{(x,y) \in R_{r,c}} \left( \frac{\partial v_x}{\partial x} + \frac{\partial v_y}{\partial y} \right)
$$

6. Motion direction entropy ($H_{r,c}^{(t)}$): Shannon entropy in bits over an $8$-bin orientation histogram $\{p_b\}_{b=1}^{8}$ on $[-\pi, \pi]$ for active pixels ($v_{\text{mag}} \ge 10^{-3}$). Unidirectional flow yields $H = 0$ bits, whereas isotropic dispersal reaches $H = \log_2(8) = 3.0$ bits.

$$
H_{r,c}^{(t)} = -\sum_{b=1}^{8} p_b \log_2(p_b + \varepsilon)
$$

### 3.2 Temporal Derivative Features

Stampede precursors manifest as sudden second-order shifts rather than static speed or density levels alone. We define the kinetic-theory-inspired crowd-pressure proxy $P_{r,c}^{(t)}$ as the product of regional density and local velocity variance:

$$
P_{r,c}^{(t)} = \rho_{r,c}^{(t)} \cdot \left( \text{Var}_{(x,y) \in R_{r,c}}(v_x) + \text{Var}_{(x,y) \in R_{r,c}}(v_y) \right)
$$

This quantity is a kinematic proxy inspired by granular kinetic gas theory (analogous to particle density times granular temperature) and is not a measurement of physical contact stress in $\text{N/m}^2$. Four first-order temporal differences capture rapid regime shifts between consecutive frames:

$$
\Delta a_{r,c}^{(t)} = a_{r,c}^{(t)} - a_{r,c}^{(t-1)}, \quad \Delta \rho_{r,c}^{(t)} = \rho_{r,c}^{(t)} - \rho_{r,c}^{(t-1)}
$$

$$
\Delta H_{r,c}^{(t)} = H_{r,c}^{(t)} - H_{r,c}^{(t-1)}, \quad \Delta P_{r,c}^{(t)} = P_{r,c}^{(t)} - P_{r,c}^{(t-1)}
$$

### 3.3 Inter-Region Interaction Features

Crushing and counter-flow hazards arise when adjacent crowd regions converge or shear against each other. For each region $a = (r, c)$ and its 4-connected neighbor set $\mathcal{N}(a)$, let $\mathbf{V}_a^{(t)}$ be the regional velocity vector and $\mathbf{C}_a^{(t)} = \mathbf{C}_{a,0} + \mathbf{V}_a^{(t)}$ be the flow-displaced centroid at frame $t$. The pairwise centroid separation is $D_{ab}^{(t)} = \|\mathbf{C}_a^{(t)} - \mathbf{C}_b^{(t)}\|_2$. We compute two interaction scalars averaged over $b \in \mathcal{N}(a)$:

$$
V_{\text{rel}}(a, t) = \frac{1}{|\mathcal{N}(a)|} \sum_{b \in \mathcal{N}(a)} \|\mathbf{V}_a^{(t)} - \mathbf{V}_b^{(t)}\|_2
$$

$$
R_{\text{app}}(a, t) = \frac{1}{|\mathcal{N}(a)|} \sum_{b \in \mathcal{N}(a)} \left( -\frac{d D_{ab}}{dt} \right) = \frac{1}{|\mathcal{N}(a)|} \sum_{b \in \mathcal{N}(a)} \left( D_{ab}^{(t-1)} - D_{ab}^{(t)} \right)
$$

Positive $R_{\text{app}}$ indicates net spatial convergence between neighboring crowd cells.

## 4. From-Scratch Hybrid Architecture and ViT Attention-Based Dynamic Clustering

Rather than relying on static or non-differentiable clustering algorithms (such as classical K-means), which enforce rigid cluster boundaries and do not update with neural loss gradients, our architecture formulates regional grouping directly through the Vision Transformer's multi-head self-attention mechanism:

$$
\mathbf{A}_{\text{spatial}} = \text{Softmax}\left(\frac{\mathbf{Q} \mathbf{K}^T}{\sqrt{d}}\right) \in \mathbb{R}^{(B \cdot T) \times N \times N}
$$

where $N = G \times G$ denotes the $49$ spatial tokens per frame. The attention matrix $\mathbf{A}_{\text{spatial}}$ acts as an end-to-end differentiable, soft dynamic clustering affinity matrix. Regions exhibiting correlated crowd compression, elevated density, or turbulent flow vectors naturally form dynamic clusters with high mutual attention weights, adapting continuously as crowd dynamics evolve across time $T$.

Our `HybridStampedeModel` (`src/models/hybrid.py`) addresses small-data from-scratch convergence through five regularized stages:

1. Convolutional Tokenization Stem (`src/models/cnn_stem.py`): Four $3 \times 3$ convolutional blocks with GroupNorm and GELU activations downsample the 4-channel input $[v_{\text{mag}}, \sin\theta, \cos\theta, D_t]$ and apply adaptive spatial pooling to emit a $G \times G$ grid of region tokens of dimension $d = 64$ per frame (matching `configs/default.yaml` and saved checkpoints). Hassani et al. (2021, `arXiv:2104.05704`) demonstrate that replacing linear patch projection with a multi-layer convolutional stem enables compact transformers to converge from scratch on small datasets.
2. Factorized Spatial-Temporal Vision Transformer (`src/models/vit.py`): A 4-layer, 4-head transformer encoder with learned spatial positional embeddings $\mathbf{E}_{\text{spatial}} \in \mathbb{R}^{1 \times 1 \times G^2 \times d}$ and temporal positional embeddings $\mathbf{E}_{\text{temp}} \in \mathbb{R}^{1 \times T \times 1 \times d}$. Following the Divided Space-Time Attention formulation of Bertasius et al. (ICML 2021, `arXiv:2102.05095`) and locality principles from Liu et al. (CVPR 2022, `10.1109/CVPR52688.2022.00320`), each block applies self-attention first across the $G^2$ spatial tokens within each frame, and second across the $T$ temporal frames within each region. This reduces per-block attention complexity from $\mathcal{O}((T G^2)^2)$ to $\mathcal{O}(T G^4 + G^2 T^2)$. Stochastic depth (`DropPath`, rate $0.1$) and LayerNorm regularize the residual branches (Lee et al., 2021, `arXiv:2112.13492`).
3. Physics Feature Branch and Multi-Modal Fusion (`src/models/hybrid.py`): A two-layer GELU MLP with LayerNorm projects the z-score-normalized $12$-dimensional regional feature vector into $\mathbb{R}^d$. The feature embedding is fused with the ViT token at the same $(t, r, c)$ coordinate via channel concatenation and linear projection (or multi-head cross-attention in our fusion ablation), motivated by hybrid motion-appearance anomaly frameworks (Georgescu et al., CVPR 2021, `10.1109/CVPR46437.2021.01255`; Liu et al., ICCV 2021, `10.1109/ICCV48922.2021.01333`; Madan et al., IEEE TPAMI 2024, `10.1109/TPAMI.2023.3322604`).
4. Temporal Sequence Aggregator (`src/models/temporal.py`): A per-region LSTM (or temporal attention pooling module) aggregates the $T$ frame tokens into a sequence-summarized regional embedding $\mathbf{z}_{r,c} \in \mathbb{R}^d$.
5. Dual Prediction Heads: A regional MLP head maps each $\mathbf{z}_{r,c}$ to a spatial risk probability $\hat{M}_{r,c} = \sigma(\text{MLP}_{\text{reg}}(\mathbf{z}_{r,c}))$, while a clip-level head concatenates the spatial mean and spatial maximum of $\mathbf{z}_{r,c}$ across all $G^2$ cells to predict the clip class logits.

### 4.1 Controlled Baseline Definition

To isolate the contribution of per-region spatio-temporal crowd dynamics, the Global Baseline uses the exact same `HybridStampedeModel` architecture, parameter count, random seeds, optimizer, and scene splits, but replaces the feature tensor with `to_global_baseline_features` (regional instantaneous features replaced by their whole-frame spatial average broadcasted across all $G \times G$ cells, and all six temporal derivative and neighbor interaction channels $\Delta a, \Delta \rho, \Delta H, \Delta P, R_{\text{app}}, V_{\text{rel}}$ zeroed) and spatially averages the 4-channel visual map per frame (`CrowdClipDataset` in `src/datasets.py`).

## 5. Separate Proposals for Additional Novelty Angles

In accordance with project instructions, the following additional novelty angles are proposed separately from the established baseline comparison:

1. Multi-Camera Homography-Projected Pressure Consensus: When overlapping camera views are calibrated (as in multi-view plaza setups), projecting each view's $G \times G$ density and velocity field onto a shared ground-plane homography lattice before computing $R_{\text{app}}$ and $\Delta P$ eliminates perspective foreshortening bias.
2. Self-Supervised Pre-Onset Masked Motion Prediction: Inspired by VideoMAE tube masking (Tong et al., NeurIPS 2022, `arXiv:2203.12602`) and masked convolutional transformer blocks (Madan et al., IEEE TPAMI 2024, `10.1109/TPAMI.2023.3322604`), training the from-scratch ViT on normal-only clips to reconstruct masked regional $(\Delta \rho, R_{\text{app}})$ tubes provides an auxiliary reconstruction-error signal that spikes when collective motion departs from equilibrium flow.
3. Helmholtz-Hodge Potential Flow Decomposition on the Regional Graph: Decomposing the discrete inter-region velocity graph into curl-free (compressive sink/source) and divergence-free (rotational vortex) components isolates compressive crushing sinks from benign circular pedestrian milling around obstacles.

