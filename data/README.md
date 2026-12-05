# Dataset Download (Google Drive)

Raw videos/images (~4.7 GB) and preprocessed `.npz` feature caches (~944 MB) exceed GitHub's 100 MB file limit and are hosted externally on Google Drive.

- **Google Drive Link:** https://drive.google.com/file/d/1-HWEngs0AZsXmtQV8ByWwi5Qlzvbibm0/view?usp=sharing

## Setup Instructions
1. Download the `data.zip` archive from the Google Drive link above.
2. Extract it into this `data/` directory so the folders match:
   - `data/raw/{train,test}/{normal,moderate,extreme}/{videos,images}/`
   - `data/processed/{train,test}/{normal,moderate,extreme}/{images_counting.npz,videos_features.npz}`
3. Run `python -B tests/test.py` for the 60-photo untrained stress test or `python -B tests/show_metrics.py` for full metrics and figures.

