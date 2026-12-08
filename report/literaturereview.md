# Literature Review

Every architecture, feature, and training choice in this repository is grounded in peer-reviewed work published in **2020 or later**. Pre-2020 papers are listed separately as historical background for classical algorithms and benchmark datasets.

---

## 1. Post-2020 Primary Literature (Design Basis)

| # | Authors & Year | Paper & Venue | Identifier | How We Use It |
| :- | :--- | :--- | :--- | :--- |
| 1 | Hassani et al. (2021) | *Escaping the Big Data Paradigm with Compact Transformers* (CVPRW / arXiv) | `arXiv:2104.05704` | Motivates the 4-block CNN stem (`src/models/cnn_stem.py`) so our ViT converges from scratch on small datasets. |
| 2 | Lee et al. (2021) | *Vision Transformer for Small-Size Datasets* (arXiv) | `arXiv:2112.13492` | Guides compact token size ($d=64$), DropPath, label smoothing, and weight decay without pretraining. |
| 3 | Bertasius et al. (2021) | *Is Space-Time Attention All You Need for Video Understanding? (TimeSformer)* (ICML) | `arXiv:2102.05095` | Basis for divided spatial-then-temporal attention across $G \times G$ cells and $T$ frames (`src/models/vit.py`). |
| 4 | Tong et al. (2022) | *VideoMAE: Masked Autoencoders are Data-Efficient Learners* (NeurIPS) | `arXiv:2203.12602` | Supports short video clip sampling ($T=16$, stride $2$) and explains small-data video transformer limits. |
| 5 | Liu et al. (2022) | *Video Swin Transformer* (CVPR) | `10.1109/CVPR52688.2022.00320` | Supports locality-preserving $G \times G$ grid tokenization tracked over time. |
| 6 | Teed & Deng (2020) | *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow* (ECCV) | `arXiv:2003.12039` | Modern optical-flow reference compared against our weight-free Farneback flow pipeline (`src/flow.py`). |
| 7 | Wang et al. (2021) | *NWPU-Crowd: A Large-Scale Benchmark for Crowd Counting* (IEEE TPAMI) | `10.1109/TPAMI.2020.3013269` | Sets our density evaluation protocol (MAE, RMSE, Gaussian point maps) and domain-shift analysis (`src/density.py`). |
| 8 | Song et al. (2021) | *Rethinking Counting and Localization in Crowds (P2PNet)* (ICCV) | `10.1109/ICCV48922.2021.00335` | Motivates converting head point annotations into local per-cell density ($\rho = N/A$). |
| 9 | Liang et al. (2022) | *TransCrowd: Weakly-Supervised Crowd Counting with Transformers* (Sci. China Inf. Sci.) | `10.1007/s11432-021-3445-y` | Connects spatial crowd region tokens with transformer-based sequence aggregation. |
| 10 | Georgescu et al. (2021) | *Anomaly Detection in Video via Self-Supervised and Multi-Task Learning* (CVPR) | `10.1109/CVPR46437.2021.01255` | Motivates combining motion speed, direction, and spatial localization cues for anomaly detection. |
| 11 | Liu et al. (2021) | *A Hybrid Video Anomaly Detection Framework (HF2-VAD)* (ICCV) | `10.1109/ICCV48922.2021.01333` | Shows the benefit of pairing explicit optical flow with spatial appearance/density cues. |
| 12 | Madan et al. (2024) | *Self-Supervised Masked Convolutional Transformer Block for Anomaly Detection* (IEEE TPAMI) | `10.1109/TPAMI.2023.3322604` | Validates hybrid CNN-Transformer blocks for localized surveillance anomaly detection. |

---

## 2. Post-2020 Related Stampede Work (Comparison & Context)

These post-2020 stampede studies were not used to design our code, but provide direct comparison and crowd-panic context:

| # | Authors & Year | Paper & Venue | Identifier | How It Relates to Our Work |
| :- | :--- | :--- | :--- | :--- |
| 13 | Bhola, Srivastava, Nidhan & Kathed (2026) | *Stampede detection and crowd analysis using CNN-LSTM and farneback optical flow* (*Scientific Reports*, 16:16155) | `10.1038/s41598-026-45262-1` | Closest video stampede benchmark: combines RGB-averaged Farneback flow, 16-frame clips, and 4 global scalars (acceleration, divergence, SSIM change, magnitude entropy) in a 4-class CNN-LSTM (UCSD + Agoraset, zero-shot UMN). Our pipeline extends this with a `4×` Space-Time ViT, explicit `ScratchDensityRegressor` density maps, 12 per-region `7×7` physics features, and `7×7` spatial risk heatmaps. |
| 14 | Zeng, Wang, Wang & Zhang (2025) | *Simulation method for disaster mechanism caused by panic emotion of evacuation crowds* (*Egyptian Informatics Journal*, 32:100811) | `10.1016/j.eij.2025.100811` | Multi-agent evacuation simulation extending Helbing's Social Force Model with panic contagion, squeezing, and stumbling; provides physical context for high-density compression and crowd pressure ($\Delta P$), whereas our system detects these conditions directly from CCTV video. |

---

## 3. Pre-2020 Historical Background

These works are cited only for classical crowd physics, optical flow, and benchmark dataset origins:

| Authors & Year | Work & Venue | Historical Role |
| :--- | :--- | :--- |
| Helbing, Farkas & Vicsek (2000) | *Simulating dynamical features of escape panic* (*Nature*, 407) | Origin of panic dispersal and crowd pressure concepts. |
| Farneback (2003) | *Two-Frame Motion Estimation Based on Polynomial Expansion* (SCIA) | Dense optical flow algorithm used in OpenCV (`cv2.calcOpticalFlowFarneback`). |
| Mehran, Oyama & Shah (2009) | *Abnormal Crowd Behavior Detection using Social Force Model* (CVPR) | Classical UMN dataset evaluation baseline. |
| Ferryman & Shahrokni (2009) | *PETS2009: Dataset and Challenge* (PETS-Winter) | Origin of the PETS 2009 crowd benchmark. |
| Sharif & Djeraba (2012) | *An entropy approach for abnormal activities detection* (*Pattern Recognition*) | Classical basis for directional motion entropy. |
| Chen et al. (2012) | *Feature Mining for Localised Crowd Counting* (BMVC) | Origin of the CUHK Mall counting dataset. |
| Hassner et al. (2012) | *Violent Flows: Real-Time Detection of Violent Crowd Behavior* (CVPRW) | Origin of the Violent Flows dataset. |
| Zhang et al. (2016) | *Single-Image Crowd Counting via Multi-Column CNN* (CVPR) | Origin of the ShanghaiTech dataset. |
| Idrees et al. (2018) | *Composition Loss for Counting and Localization in Dense Crowds* (ECCV) | Origin of the UCF-QNRF dataset. |
