# Literature Review (2020+ Design Basis and Pre-2020 Background)

## 1. Post-2020 Primary Literature (Design Basis)

Every architectural, feature-extraction, and small-data training decision in this repository is grounded in peer-reviewed works published on or after 1 January 2020.

| # | Authors | Title | Venue | Year | DOI / arXiv ID | Role in Project Design |
| :- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Ali Hassani, Steven Walton, Nikhil Shah, Abulikemu Abuduweili, Jia-Chen Li, Humphrey Shi | Escaping the Big Data Paradigm with Compact Transformers | CVPR Workshops / arXiv | 2021 | `arXiv:2104.05704` (`10.48550/arXiv.2104.05704`) | Justifies the 3-block CNN stem (`src/models/cnn_stem.py`) before the from-scratch ViT to inject local spatial inductive bias on small datasets without pretraining. |
| 2 | Seung Hoon Lee, Seunghyun Lee, Byung Cheol Song | Vision Transformer for Small-Size Datasets | arXiv | 2021 | `arXiv:2112.13492` (`10.48550/arXiv.2112.13492`) | Motivates compact token dimensions, stochastic depth (DropPath), label smoothing, and weight decay when training Vision Transformers from random initialization on small datasets. |
| 3 | Gedas Bertasius, Heng Wang, Lorenzo Torresani | Is Space-Time Attention All You Need for Video Understanding? (TimeSformer) | ICML (PMLR Vol. 139) | 2021 | `arXiv:2102.05095` (`10.48550/arXiv.2102.05095`) | Basis for divided (factorized) spatial-then-temporal self-attention across the $G \times G$ region tokens and $T$ frames in `src/models/vit.py`. |
| 4 | Zhan Tong, Yibing Song, Jue Wang, Limin Wang | VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training | NeurIPS | 2022 | `arXiv:2203.12602` (`10.48550/arXiv.2203.12602`) | Establishes spatiotemporal redundancy properties in short video tubes ($T=16$, stride 2) and small-dataset video transformer scaling limits (no pretrained weights are loaded in our project). |
| 5 | Ze Liu, Jia Ning, Yue Cao, Yixuan Wei, Zheng Zhang, Stephen Lin, Han Hu | Video Swin Transformer | IEEE/CVF CVPR | 2022 | `10.1109/CVPR52688.2022.00320` (`arXiv:2106.13230`) | Supports locality-preserving region grid tokenization ($G \times G$ spatial cells tracked over time) for video dynamics. |
| 6 | Zachary Teed, Jia Deng | RAFT: Recurrent All-Pairs Field Transforms for Optical Flow | ECCV | 2020 | `10.1007/978-3-030-58536-5_24` (`arXiv:2003.12039`) | Reference modern optical-flow architecture noted for comparison against our non-pretrained Farneback dense optical flow pipeline (`src/flow.py`). |
| 7 | Qi Wang, Junyu Gao, Wei Lin, Xuelong Li | NWPU-Crowd: A Large-Scale Benchmark for Crowd Counting and Localization | IEEE TPAMI (Vol. 43, No. 6) | 2021 | `10.1109/TPAMI.2020.3013269` (`arXiv:2001.03360`) | Defines modern crowd density estimation protocols (MAE, MSE/RMSE, Gaussian-smoothed point annotations) and documents scale and perspective domain shifts (`src/density.py`). |
| 8 | Qingyu Song, Changan Wang, Zhengkai Jiang, Yabiao Wang, Ying Tai, Chengjie Wang, Jilin Li, Feiyue Huang, Yang Wu | Rethinking Counting and Localization in Crowds: A Purely Point-Based Framework (P2PNet) | IEEE/CVF ICCV | 2021 | `10.1109/ICCV48922.2021.00335` (`arXiv:2107.12746`) | Analyzes head point annotations versus density maps and motivates local spatial density aggregation per grid cell ($\rho = N/A$). |
| 9 | Dingkang Liang, Xiwu Chen, Wei Xu, Yu Zhou, Xiang Bai | TransCrowd: Weakly-Supervised Crowd Counting with Transformers | Science China Information Sciences (Vol. 65, No. 6) | 2022 | `10.1007/s11432-021-3445-y` (`arXiv:2104.09116`) | Connects spatial region tokens from crowd scenes with sequence-level transformer aggregation. |
| 10 | Mariana-Iuliana Georgescu, Antonio Barbalau, Radu Tudor Ionescu, Fahad Shahbaz Khan, Marius Popescu, Mubarak Shah | Anomaly Detection in Video via Self-Supervised and Multi-Task Learning | IEEE/CVF CVPR | 2021 | `10.1109/CVPR46437.2021.01255` (`arXiv:2011.07491`) | Motivates multi-task / multi-cue supervision (motion speed, direction, and spatial localization cues) for video anomaly detection. |
| 11 | Zhian Liu, Yong-Wei Nie, Chengjiang Long, Qing Zhang, Gui-Qing Li | A Hybrid Video Anomaly Detection Framework via Memory-Augmented Flow Reconstruction and Flow-Guided Frame Prediction (HF2-VAD) | IEEE/CVF ICCV | 2021 | `10.1109/ICCV48922.2021.01333` (`arXiv:2108.06852`) | Demonstrates the necessity of explicit optical flow features paired with spatial appearance/density cues to detect abrupt abnormal crowd transitions. |
| 12 | Neelu Madan, Nicolae-Catalin Ristea, Radu Tudor Ionescu, Kamal Nasrollahi, Fahad Shahbaz Khan, Thomas Baltzer Moeslund, Mubarak Shah | Self-Supervised Masked Convolutional Transformer Block for Anomaly Detection | IEEE TPAMI (Vol. 46, No. 1) | 2024 | `10.1109/TPAMI.2023.3322604` (`arXiv:2209.12148`) | Validates hybrid convolutional-transformer blocks for capturing localized anomalous motion patterns in surveillance video. |

## 2. Pre-2020 Foundational Works (Background Context Only)

In accordance with project constraints, pre-2020 works are cited strictly as historical background for classical crowd dynamics and benchmark dataset origins:

- Dirk Helbing, Illes Farkas, Tamas Vicsek (2000), "Simulating dynamical features of escape panic", *Nature*, 407, 487-490. Historical origin of panic dispersion and crowd pressure concepts.
- Gunnar Farneback (2003), "Two-Frame Motion Estimation Based on Polynomial Expansion", *SCIA 2003*. Classical dense optical flow algorithm used in OpenCV (`cv2.calcOpticalFlowFarneback`).
- Ramin Mehran, Alexis Oyama, Mubarak Shah (2009), "Abnormal Crowd Behavior Detection using Social Force Model", *CVPR 2009*. Historical background on UMN dataset evaluation.
- James Ferryman, Ali Shahrokni (2009), "PETS2009: Dataset and Challenge", *PETS-Winter 2009*. Origin of the PETS 2009 benchmark videos.
- Md. Haidar Sharif, Chabane Djeraba (2012), "An entropy approach for abnormal activities detection in video streams", *Pattern Recognition*, 45(7), 2543-2561. Historical background for directional motion entropy.
- Ke Chen, Chen Change Loy, Shaogang Gong, Tony Xiang (2012), "Feature Mining for Localised Crowd Counting", *BMVC 2012*. Origin of the CUHK Mall crowd-counting dataset.
- Tal Hassner, Yossi Itcher, Orit Kliper-Gross (2012), "Violent Flows: Real-Time Detection of Violent Crowd Behavior", *CVPR Workshops 2012*. Origin of the Violent Flows dataset.
- Yingying Zhang, Desen Zhou, Siqin Chen, Shenghua Gao, Yi Ma (2016), "Single-Image Crowd Counting via Multi-Column Convolutional Neural Network", *CVPR 2016*. Origin of the ShanghaiTech dataset.
- Haroon Idrees et al. (2018), "Composition Loss for Counting, Density Map Estimation and Localization in Dense Crowds", *ECCV 2018*. Origin of the UCF-QNRF dataset.

