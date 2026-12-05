# Cross-Dataset Generalization Results (3 Seeds)

| Dataset | Model Variant | Accuracy (Mean ± Std) | Precision (Mean ± Std) | Recall (Mean ± Std) | F1 Score (Mean ± Std) | False-Alarm Rate | Lead Time (Frames) | Lead Time (Seconds) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train UMN-3Scenes -> Test UMN-Courtyard-Mall | Baseline (Global) | 0.8347 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | N/A | N/A |
| Train UMN-3Scenes -> Test UMN-Courtyard-Mall | Main (Per-Region) | 0.8347 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | N/A | N/A |
| Train UMN-Courtyard-Mall -> Test UMN-3Scenes | Baseline (Global) | 0.8447 ± 0.0102 | 0.1676 ± 0.1409 | 0.0578 ± 0.0559 | 0.0854 ± 0.0800 | 0.0257 ± 0.0183 | 183.34 ± 64.66 (med 116.0) | 6.111 ± 2.155s |
| Train UMN-Courtyard-Mall -> Test UMN-3Scenes | Main (Per-Region) | 0.8547 ± 0.0082 | 0.2083 ± 0.2946 | 0.0222 ± 0.0314 | 0.0402 ± 0.0568 | 0.0081 ± 0.0073 | 317.33 ± 290.66 (med 320.0) | 10.578 ± 9.689s |
