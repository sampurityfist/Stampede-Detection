# UMN-3Scenes Leave-One-Scene-Out (3-Fold Scene Cross-Validation, 3 Seeds)

| Dataset | Model Variant | Accuracy (Mean ± Std) | Precision (Mean ± Std) | Recall (Mean ± Std) | F1 Score (Mean ± Std) | False-Alarm Rate | Lead Time (Frames) | Lead Time (Seconds) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fold_1_Test_Scene1_Lawn | Baseline (Global Features) | 0.3271 ± 0.0260 | 0.1073 ± 0.0036 | 1.0000 ± 0.0000 | 0.1937 ± 0.0060 | 0.7320 ± 0.0283 | 592.0 ± 0.0 (med 592.0) | 19.733 ± 0.0s |
| Fold_1_Test_Scene1_Lawn | Main (Per-Region Spatio-Temporal) | 0.9255 ± 0.0634 | 0.6105 ± 0.2183 | 0.9744 ± 0.0363 | 0.7262 ± 0.1758 | 0.0788 ± 0.0699 | 178.67 ± 124.21 (med 178.67) | 5.956 ± 4.14s |
| Fold_2_Test_Scene2_Indoor | Baseline (Global Features) | 0.8000 ± 0.0030 | 1.0000 ± 0.0000 | 0.0505 ± 0.0143 | 0.0958 ± 0.0256 | 0.0000 ± 0.0000 | -30.67 ± 1.89 (med -30.67) | -1.022 ± 0.063s |
| Fold_2_Test_Scene2_Indoor | Main (Per-Region Spatio-Temporal) | 0.8475 ± 0.0203 | 0.9214 ± 0.0684 | 0.3165 ± 0.1396 | 0.4480 ± 0.1383 | 0.0108 ± 0.0117 | 49.55 ± 79.12 (med -2.67) | 1.652 ± 2.638s |
| Fold_3_Test_Scene3_Plaza | Baseline (Global Features) | 0.6718 ± 0.1781 | 0.2223 ± 0.1130 | 0.9815 ± 0.0262 | 0.3473 ± 0.1418 | 0.3513 ± 0.1931 | 505.78 ± 118.11 (med 533.33) | 16.859 ± 3.937s |
| Fold_3_Test_Scene3_Plaza | Main (Per-Region Spatio-Temporal) | 0.9099 ± 0.0319 | 0.4516 ± 0.0794 | 0.8518 ± 0.1717 | 0.5746 ± 0.0675 | 0.0857 ± 0.0429 | 150.22 ± 159.71 (med 181.33) | 5.007 ± 5.323s |
