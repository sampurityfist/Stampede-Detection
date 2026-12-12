# Dataset Setup

Raw datasets and preprocessed `.npz` caches are organized into three domain folders under `data/raw/` and `data/processed/`:

1. **`Bhola/`**
   - `data/raw/Bhola/{agoraset,ucsd,umn}/`
   - `data/processed/Bhola/bhola_ucsd_agoraset_4class_overlap_train.npz`
2. **`CrowdDensity/`** *(used for `ScratchDensityRegressor`)*
   - `data/raw/CrowdDensity/{train,test}/{cuhk_mall,shanghaitech,ucf_qnrf}/`
   - `data/processed/CrowdDensity/{train,test}/{cuhk_mall,shanghaitech}.npz`
3. **`Videos/`** *(used for main `HybridStampedeModel`)*
   - `data/raw/Videos/{train,test}/{courtyard_mall,umn_3scenes,violent_flows}/{normal,abnormal}/`
   - `data/processed/Videos/{train,test}/{courtyard_mall,umn_3scenes,violent_flows}/{normal,abnormal}/videos_features.npz`

- **Google Drive Backup Link:** https://drive.google.com/file/d/1-ojM4C6dtHvIKrlqungoP3CAev8YgvjO/view?usp=sharing

## Verification Commands

```powershell
# 60-photo architecture stress test
py training_and_testing/test.py

# Main evaluation, metrics, and visualizations
py training_and_testing/metrics.py

# Bhola et al. (2026) benchmark
py training_and_testing/benchmark_bhola.py
```
