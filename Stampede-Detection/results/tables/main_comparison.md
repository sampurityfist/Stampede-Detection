# Primary Comparison Table (3 Seeds, Real Data, Per Dataset)

| Dataset | Model Variant | Accuracy (Mean ± Std) | Precision (Mean ± Std) | Recall (Mean ± Std) | F1 Score (Mean ± Std) | False-Alarm Rate | Lead Time (Frames) | Lead Time (Seconds) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UMN-3Scenes (Sub-clip Split) | Baseline (Hybrid Global Features) | 0.6588 ± 0.0112 | 0.2305 ± 0.0201 | 0.5972 ± 0.0785 | 0.3324 ± 0.0327 | 0.3310 ± 0.0131 | 449.33 ± 78.27 (med 449.33) | 14.978 ± 2.609s |
| UMN-3Scenes (Sub-clip Split) | Main (Hybrid Per-Region Spatio-Temporal) | 0.9286 ± 0.0295 | 0.7721 ± 0.0583 | 0.6944 ± 0.1934 | 0.7229 ± 0.1295 | 0.0324 ± 0.0066 | 33.33 ± 19.14 (med 33.33) | 1.111 ± 0.638s |
| UMN-3Scenes (Sub-clip Split) | Reference (Plain CNN-LSTM Global) | 0.7163 ± 0.0612 | 0.2791 ± 0.0447 | 0.5694 ± 0.0520 | 0.3694 ± 0.0294 | 0.2593 ± 0.0796 | 384.0 ± 19.87 (med 384.0) | 12.8 ± 0.662s |
| UMN-Courtyard-Mall (Segment Split) | Baseline (Hybrid Global Features) | 0.9062 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | N/A | N/A |
| UMN-Courtyard-Mall (Segment Split) | Main (Hybrid Per-Region Spatio-Temporal) | 0.8750 ± 0.0442 | 0.0952 ± 0.1347 | 0.2222 ± 0.3143 | 0.1333 ± 0.1886 | 0.0575 ± 0.0813 | 232.0 ± 0.0 (med 232.0) | 7.733 ± 0.0s |
