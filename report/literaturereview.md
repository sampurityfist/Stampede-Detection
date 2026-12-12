# Literature Review (2020 Onwards)

All **12 research papers** in this review were published in **2020 or later (2020–2026)** and support our compact spatio-temporal architecture, optical flow and crowd density estimation, video anomaly detection, crowd physics features, and benchmark evaluation.

| # | Authors & Year | Paper & Venue | Identifier | Relevance to This Project |
| :- | :--- | :--- | :--- | :--- |
| 1 | Hassani et al. (2021) | *Escaping the Big Data Paradigm with Compact Transformers* (CVPRW / arXiv) | `arXiv:2104.05704` | Motivates the 4-block CNN stem (`src/models/cnn_stem.py`) so our ViT converges from scratch on small datasets. |
| 2 | Lee et al. (2021) | *Vision Transformer for Small-Size Datasets* (arXiv) | `arXiv:2112.13492` | Guides compact token size ($d=64$), DropPath, label smoothing, and weight decay without pretraining. |
| 3 | Bertasius et al. (2021) | *Is Space-Time Attention All You Need for Video Understanding? (TimeSformer)* (ICML) | `arXiv:2102.05095` | Basis for divided spatial-then-temporal attention across $G \times G$ cells and $T$ frames (`src/models/vit.py`). |
| 4 | Teed & Deng (2020) | *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow* (ECCV) | `arXiv:2003.12039` | Modern deep optical-flow reference justifying our lightweight CPU Farneback flow choice (`src/flow.py`). |
| 5 | Wang et al. (2021) | *NWPU-Crowd: A Large-Scale Benchmark for Crowd Counting* (IEEE TPAMI) | `10.1109/TPAMI.2020.3013269` | Sets our density evaluation protocol (MAE, RMSE, Gaussian point maps) in `src/density.py`. |
| 6 | Song et al. (2021) | *Rethinking Counting and Localization in Crowds (P2PNet)* (ICCV) | `10.1109/ICCV48922.2021.00335` | Motivates mapping head point annotations to local per-cell crowd density ($\rho = N/A$). |
| 7 | Liang et al. (2022) | *TransCrowd: Weakly-Supervised Crowd Counting with Transformers* (Sci. China Inf. Sci.) | `10.1007/s11432-021-3445-y` | Connects spatial crowd region tokens with transformer-based sequence aggregation. |
| 8 | Georgescu et al. (2021) | *Anomaly Detection in Video via Self-Supervised and Multi-Task Learning* (CVPR) | `10.1109/CVPR46437.2021.01255` | Motivates combining motion speed, direction, and spatial localization cues for anomaly detection. |
| 9 | Liu et al. (2021) | *A Hybrid Video Anomaly Detection Framework (HF2-VAD)* (ICCV) | `10.1109/ICCV48922.2021.01333` | Shows the benefit of pairing explicit optical flow with spatial appearance and density cues. |
| 10 | Madan et al. (2024) | *Self-Supervised Masked Convolutional Transformer Block for Anomaly Detection* (IEEE TPAMI) | `10.1109/TPAMI.2023.3322604` | Validates hybrid CNN-Transformer blocks for localized surveillance anomaly detection. |
| 11 | Zeng, Wang, Wang & Zhang (2025) | *Simulation method for disaster mechanism caused by panic emotion of evacuation crowds* (*Egyptian Informatics Journal*, 32:100811) | `10.1016/j.eij.2025.100811` | Inspires our crowd physics features (compression, squeezing, and crowd pressure $\Delta P$) in `src/features.py`. |
| 12 | Bhola, Srivastava, Nidhan & Kathed (2026) | *Stampede detection and crowd analysis using CNN-LSTM and farneback optical flow* (*Scientific Reports*, 16:16155) | `10.1038/s41598-026-45262-1` | Main video stampede benchmark (`training_and_testing/benchmark_bhola.py`): 16-frame clips and Farneback optical flow on UCSD, Agoraset, and zero-shot UMN. |

> **Note on Datasets & Tools:** Public datasets (`UMN`, `Violent Flows`, `CUHK Mall`, `ShanghaiTech`, `UCF-QNRF`, `UCSD`, `Agoraset`) and OpenCV Farneback optical flow (`cv2.calcOpticalFlowFarneback`) are used as standard benchmarks and library tools; their pre-2020 papers are omitted per the 2020-onwards requirement.
