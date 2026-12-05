# Dataset Data Cards

All dataset statistics below describe the original public benchmark datasets and their curated organization under `data/raw/{normal,moderate,extreme}/{videos,images}/` (`data/raw/manifest.json` inside `data.zip`).

---

## 1. UMN Unusual Crowd Activity Dataset (`data/raw/umn/crowd_activity_all.avi`)

| Field | Inspected Value |
| :--- | :--- |
| Source URL | `https://mha.cs.umn.edu/Movies/Crowd-Activity-All.avi` |
| Local File & SHA-256 | `data/raw/umn/crowd_activity_all.avi` (`24,821,310` bytes; SHA-256: `9ca315dc099a98ada2fb5b34138f354768ff3fed440f7c18bf81c7759668def7`) |
| License | Academic research use (Monitoring Human Activity Project, University of Minnesota Vision Lab) |
| Number of Videos / Scenes / Frames | $1$ concatenated benchmark AVI containing $11$ event sub-clips grouped across $3$ distinct physical scenes, totalling $7,739$ decoded frames |
| Scene Breakdown | Scene 1 (Outdoor Lawn, $2$ sub-clips, frames $0\text{--}1452$, $1,453$ frames); Scene 2 (Indoor Foyer/Mall, $6$ sub-clips, frames $1453\text{--}5595$, $4,143$ frames); Scene 3 (Outdoor Plaza, $3$ sub-clips, frames $5596\text{--}7738$, $2,143$ frames) |
| Resolution & FPS | $320 \times 240$ pixels (cropped to $320 \times 198$ by removing top $42$ rows before model ingestion, then resized to $84 \times 84$), $30.0$ FPS |
| Label Type | Frame-level binary labels ($0 =$ normal walking, $1 =$ abnormal panic dispersal). Exact abnormal onset and end frames per sub-clip recovered from the embedded UMN benchmark label banner: Scene 1 `[(525, 614), (1330, 1439)]`; Scene 2 `[(1806, 1985), (2605, 2684), (3219, 3428), (3938, 4017), (4807, 4928), (5422, 5595)]`; Scene 3 `[(6195, 6234), (6883, 6912), (7700, 7719)]`. Total abnormal frames: $1,148$ ($14.83\%$); total normal frames: $6,591$ ($85.17\%$) |
| Splits Used | (1) Disjoint sub-clip split: $7$ sub-clips train (`umn_s1_c1, umn_s2_c1, umn_s2_c2, umn_s2_c3, umn_s2_c5, umn_s3_c1, umn_s3_c2`), $2$ sub-clips validation (`umn_s2_c4, umn_s3_c3`), $2$ sub-clips test (`umn_s1_c2, umn_s2_c6`); (2) Leave-One-Scene-Out (3-fold cross-validation across Scene 1, Scene 2, and Scene 3); (3) Cross-dataset split (train on `UMN-3Scenes`, test on `UMN-Courtyard-Mall` and vice versa) |
| Known Limitations | Small total duration ($258.0$ seconds); staged escape panic rather than an organic mass-crush disaster; no human-annotated spatial bounding boxes or region-level ground truth; top $42$-pixel strip contains an in-frame text banner during abnormal intervals that is cropped prior to optical flow and density extraction to prevent label leakage |

---

## 2. UMN Courtyard / Mall Abnormal Crowd Activity (`data/raw/umn/abnormal_crowd_activity_mall.avi`)

| Field | Inspected Value |
| :--- | :--- |
| Source URL | `https://mha.cs.umn.edu/Movies/AbnormalCrowdActivity-Mall.avi` |
| Local File & SHA-256 | `data/raw/umn/abnormal_crowd_activity_mall.avi` (`43,553,630` bytes; SHA-256: `f39c1df08e8576d7645250896c93d06733159de1ae36cdd1f10782674f8f8e36`) |
| License | Academic research use (University of Minnesota Vision Lab) |
| Number of Frames | $13,285$ decoded frames ($442.8$ seconds at $30.0$ FPS), from which $6$ non-overlapping contiguous event segments (`mall_seg_1` through `mall_seg_6`) containing clear normal-to-abnormal transitions are extracted |
| Resolution & FPS | Composite $960 \times 240$ frame at $30.0$ FPS consisting of three $320 \times 240$ panels: Left panel ($x \in [0, 320)$) is the clean raw overhead courtyard/mall camera view; Middle panel ($x \in [320, 640)$) displays an $8 \times 8$ regional alarm grid; Right panel ($x \in [640, 960)$) displays the UMN frame alarm trace |
| Label Type | Frame-level binary event labels ($0 =$ normal, $1 =$ abnormal crowd burst/alarm) extracted strictly from the alarm panels while the model only ever ingests the clean Left video panel ($x \in [0, 320)$) |
| Splits Used | (1) Disjoint segment split: `mall_seg_1..4` train, `mall_seg_5` validation, `mall_seg_6` test; (2) Cross-dataset transfer benchmark with `UMN-3Scenes` |
| Known Limitations | Single fixed overhead camera perspective; moderate pedestrian density ($10\text{--}25$ visible individuals) compared to high-density stadium or pilgrimage crushes |

---

## 3. Violent Flows Crowd Violence / Non-Violence Database (`data/raw/violent_flows/`)

| Field | Inspected Value |
| :--- | :--- |
| Source URL | `http://www.cslab.openu.ac.il/download/violentflow/` (`https://www.openu.ac.il/home/hassner/data/violentflows/`) |
| Local Folder | `data/raw/violent_flows/` (Folds `fold_1/` through `fold_5/`, each containing `violence/` and `non_violence/`, plus `violence.csv` and `non_violence.csv`) |
| License | Academic research use (The Open University of Israel, Computer Vision Lab; Hassner et al., CVPRW 2012) |
| Number of Videos & Frames | $246$ real-world crowd AVI videos ($123$ violence, $123$ non_violence) totalling $22,156$ decoded frames (min $26$, max $163$, mean $90.07$ frames per clip) |
| Fold Breakdown | `fold_1`: $25$ violence + $25$ non_violence ($50$ clips); `fold_2`: $25$ violence + $25$ non_violence ($50$ clips); `fold_3`: $25$ violence + $25$ non_violence ($50$ clips); `fold_4`: $24$ violence + $24$ non_violence ($48$ clips); `fold_5`: $24$ violence + $24$ non_violence ($48$ clips) |
| Resolution & FPS | $320 \times 240$ pixels across all $246$ videos; frame rates $25.0$, $29.97$, and $48.75$ FPS |
| Label Type | Clip-level binary labels ($0 =$ non_violence crowd cheering/marching, $1 =$ violence crowd brawl/stampede/riot). Because each violent clip begins already in a violent state, Violent Flows evaluates clip-level classification accuracy/F1/FAR rather than pre-onset warning lead time |
| Split Used | Official benchmark split: `fold_1`..`fold_3` train, `fold_4` validation, `fold_5` hold-out test |
| Known Limitations | Unconstrained handheld and stadium YouTube footage with camera shake and compression artifacts; clip-level annotations without a normal-to-abnormal transition onset frame |

---

## 4. CUHK Mall Crowd Counting Dataset (`data/raw/cuhk_mall/`)

| Field | Inspected Value |
| :--- | :--- |
| Source URL | `http://personal.ie.cuhk.edu.hk/~ccloy/files/datasets/mall_dataset.zip` |
| Local Folder | `data/raw/cuhk_mall/` (`frames/seq_000001.jpg` to `seq_002000.jpg`, `mall_gt.mat`, `perspective_roi.mat`) |
| License | Academic research only, non-commercial (CUHK SenseLab; Chen et al., BMVC 2012) |
| Number of Frames & Annotations | $2,000$ sequential JPEG frames with `mall_gt.mat` containing $62,315$ manually annotated head $(x, y)$ point coordinates (minimum $13$, maximum $53$, mean $31.16$ pedestrians per frame) |
| Resolution & FPS | $640 \times 480$ pixels (RGB JPEG frames captured from an indoor shopping mall CCTV camera at $\sim 2$ FPS) |
| Label Type | Counting-only 2D head point coordinates (`frame[i].loc`) and per-frame total head counts (`count`). Used **exclusively** to train and evaluate the from-scratch crowd density regressor (`src/density.py`), never for abnormal risk labels |
| Split Used | Official benchmark split: frames $1\text{--}700$ training, frames $701\text{--}800$ validation, frames $801\text{--}2000$ ($1,200$ frames) hold-out test |
| Known Limitations | Counting-only dataset with no abnormal or stampede events; fixed indoor mall camera perspective |

---

## 5. ShanghaiTech Crowd Counting Dataset (`data/raw/shanghaitech/`)

| Field | Inspected Value |
| :--- | :--- |
| Source URL | `https://github.com/desenzhou/ShanghaiTechDataset` (Zhang et al., CVPR 2016) |
| Local Folder | `data/raw/shanghaitech/part_a/` (`train/`, `test/`) and `data/raw/shanghaitech/part_b/` (`train/`, `test/`) |
| License | Academic research use (ShanghaiTech University) |
| Part A Inspected Statistics | $482$ images ($300$ train, $182$ test) across diverse high-density internet crowd scenes with $241,677$ annotated head coordinates (`image_info[0,0]['location']`; min $33$, max $3,139$, mean $501.40$ heads/image; variable resolutions e.g. $1024 \times 768$, $1024 \times 704$) |
| Part B Inspected Statistics | $716$ images ($400$ train, $316$ test) captured from Shanghai street surveillance cameras at $1024 \times 768$ resolution with $88,488$ annotated head coordinates (min $9$, max $578$, mean $123.59$ heads/image) |
| Combined Total | $1,198$ images and $330,165$ manually annotated head points |
| Label Type | Counting-only 2D head coordinates (`GT_IMG_*.mat`). Used **exclusively** to train and evaluate the from-scratch crowd density estimator (`src/density.py`), never for risk classification |
| Split Used | Official Part A ($300$ train / $182$ test) and Official Part B ($400$ train / $316$ test) |
| Known Limitations | Static images without temporal video sequences; Part A has extreme scale and perspective variation across internet photos |

---

## 6. UCF-QNRF High-Density Crowd Counting Dataset (`data/raw/ucf_qnrf/`)

| Field | Inspected Value |
| :--- | :--- |
| Source URL | `https://www.crcv.ucf.edu/data/ucf-qnrf/` (Idrees et al., ECCV 2018) |
| Local Folder | `data/raw/ucf_qnrf/train/` ($1,201$ images + `_ann.mat`) and `data/raw/ucf_qnrf/test/` ($334$ images + `_ann.mat`) |
| License | Academic research use (University of Central Florida Center for Research in Computer Vision) |
| Number of Images & Annotations | $1,535$ high-resolution crowd images ($1,201$ train, $334$ test) containing $1,251,642$ manually annotated head coordinates (`annPoints`; min $49$, max $12,865$, mean $815.40$ heads/image; resolutions up to $4256 \times 2832$, covering Hajj/Mecca, stadiums, festivals, and stations) |
| Label Type | Counting-only 2D head point coordinates (`img_*_ann.mat`). Used **exclusively** for from-scratch crowd density estimation evaluation (`src/density.py`), never for risk classification |
| Split Used | Official train/test split ($1,201$ train / $334$ test; evaluated via deterministic subsampled or full split in `src/density.py`) |
| Known Limitations | Static images only (no temporal optical flow); downsampling multi-megapixel images ($4256 \times 2832$) to the compact from-scratch CNN input resolution ($112 \times 112$) merges sub-pixel heads in ultra-dense scenes ($>5,000$ people) |
