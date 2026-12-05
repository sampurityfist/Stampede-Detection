# Dataset Data Cards

All datasets used in this project come from public crowd-analysis benchmarks and are organized into disjoint `train/` and `test/` splits under `data/raw/{train,test}/{normal,moderate,extreme}/{videos,images}/`. Precomputed `.npz` caches live under `data/processed/{train,test}/{normal,moderate,extreme}/`.

---

## Curated Split Summary (`data/raw/manifest.json`)

| Severity Class | Train Videos | Test Videos | Total Videos | Train Photos | Test Photos | Total Photos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`normal`** (Class 0) | 65 | 15 | 80 | 898 | 1,258 | 2,156 |
| **`moderate`** (Class 1) | 58 | 15 | 73 | 820 | 442 | 1,262 |
| **`extreme`** (Class 2) | 109 | 25 | 134 | 983 | 332 | 1,315 |
| **Total** | **232** | **55** | **287** | **2,701** | **2,032** | **4,733** |

**Source breakdown:** `umn_3scenes` (`28` videos), `umn_courtyard_mall` (`13` videos), `violent_flows` (`246` videos), `cuhk_mall` (`2,000` photos), `shanghaitech_part_a` (`482` photos), `shanghaitech_part_b` (`716` photos), `ucf_qnrf` (`1,535` photos).

---

## Video Datasets (Used for 3-Class Spatio-Temporal Training & Evaluation)

### 1. UMN Unusual Crowd Activity (3 Scenes)

| Field | Details |
| :--- | :--- |
| **Source** | https://mha.cs.umn.edu/Movies/Crowd-Activity-All.avi (University of Minnesota Vision Lab, academic use) |
| **Curated Path** | `28` clips in `data/raw/{train,test}/{normal,moderate,extreme}/videos/umn_3scenes_*.avi` |
| **Original File** | `Crowd-Activity-All.avi` (`24,821,310` bytes; SHA-256: `9ca315dc099a98ada2fb5b34138f354768ff3fed440f7c18bf81c7759668def7`) |
| **Content** | `7,739` frames across $11$ event sub-clips in $3$ scenes: Outdoor Lawn ($1,453$ frames), Indoor Mall ($4,143$ frames), Outdoor Plaza ($2,143$ frames) |
| **Resolution / FPS** | $320 \times 240$ at $30.0$ FPS (top $42$ px status banner cropped before model ingestion) |
| **Labels** | Frame-level normal ($6,591$ frames, $85.17\%$) vs. panic dispersal ($1,148$ frames, $14.83\%$) |
| **Limitations** | Short total duration ($258$ s); staged escape panic; no spatial bounding-box annotations |

### 2. UMN Courtyard / Mall Abnormal Crowd Activity

| Field | Details |
| :--- | :--- |
| **Source** | https://mha.cs.umn.edu/Movies/AbnormalCrowdActivity-Mall.avi (University of Minnesota Vision Lab, academic use) |
| **Curated Path** | `13` clips in `data/raw/{train,test}/{normal,moderate,extreme}/videos/umn_courtyard_mall_*.avi` |
| **Original File** | `AbnormalCrowdActivity-Mall.avi` (`43,553,630` bytes; SHA-256: `f39c1df08e8576d7645250896c93d06733159de1ae36cdd1f10782674f8f8e36`) |
| **Content** | `13,285` frames ($442.8$ s) split into $6$ contiguous normal-to-abnormal segments |
| **Resolution / FPS** | Composite $960 \times 240$ at $30.0$ FPS — only the clean left camera panel ($320 \times 240$) is fed to models |
| **Labels** | Frame-level normal vs. abnormal crowd burst derived from the benchmark alarm panels |
| **Limitations** | Single fixed overhead camera; moderate crowd size ($10\text{--}25$ people) |

### 3. Violent Flows Crowd Database

| Field | Details |
| :--- | :--- |
| **Source** | https://www.openu.ac.il/home/hassner/data/violentflows/ (Hassner et al., CVPRW 2012, academic use) |
| **Curated Path** | `246` clips in `data/raw/{train,test}/{normal,moderate,extreme}/videos/violent_flows_*.avi` |
| **Content** | `246` real-world crowd videos (`123` violence, `123` non-violence; `22,156` frames total, mean `90.1` frames/clip) across $5$ official folds |
| **Resolution / FPS** | $320 \times 240$ at $25.0$, $29.97$, or $48.75$ FPS |
| **Labels** | Clip-level crowd violence/surge vs. calm crowd motion |
| **Limitations** | Handheld camera shake and YouTube compression; clips lack a pre-event calm-to-panic transition frame |

---

## Image Counting Datasets (Used Exclusively for `ScratchDensityRegressor`)

### 4. CUHK Mall Crowd Counting

| Field | Details |
| :--- | :--- |
| **Source** | http://personal.ie.cuhk.edu.hk/~ccloy/files/datasets/mall_dataset.zip (Chen et al., BMVC 2012, non-commercial academic use) |
| **Curated Path** | `2,000` photos in `data/raw/{train,test}/{normal,moderate}/images/cuhk_mall_*.jpg` |
| **Annotations** | `62,315` head $(x, y)$ points (min `13`, max `53`, mean `31.16` heads/frame) |
| **Resolution / FPS** | $640 \times 480$ RGB indoor mall CCTV ($\sim 2$ FPS) |
| **Limitations** | Counting-only (no stampede events); single indoor camera angle |

### 5. ShanghaiTech (Part A & Part B)

| Field | Details |
| :--- | :--- |
| **Source** | https://github.com/desenzhou/ShanghaiTechDataset (Zhang et al., CVPR 2016, academic use) |
| **Curated Path** | `1,198` photos in `data/raw/{train,test}/{normal,moderate,extreme}/images/shanghaitech_*.jpg` |
| **Annotations** | `330,165` head points total — **Part A:** `482` photos (`300` train / `182` test; `241,677` heads, mean `501.4`, max `3,139`); **Part B:** `716` photos (`400` train / `316` test; `88,488` heads, mean `123.6`, max `578`) |
| **Resolution** | Variable in Part A (e.g., $1024 \times 768$); $1024 \times 768$ street CCTV in Part B |
| **Limitations** | Static images (no motion/flow); wide scale variation across Part A internet photos |

### 6. UCF-QNRF High-Density Crowd Counting

| Field | Details |
| :--- | :--- |
| **Source** | https://www.crcv.ucf.edu/data/ucf-qnrf/ (Idrees et al., ECCV 2018, academic use) |
| **Curated Path** | `1,535` photos (`1,201` train / `334` test) in `data/raw/{train,test}/{normal,moderate,extreme}/images/ucf_qnrf_*.jpg` |
| **Annotations** | `1,251,642` head points (min `49`, max `12,865`, mean `815.4` heads/image) across stadiums, festivals, stations, and pilgrimages |
| **Resolution** | High-resolution images up to $4256 \times 2832$ |
| **Limitations** | Static images only; downsampling multi-megapixel images to $112 \times 112$ merges sub-pixel heads in ultra-dense scenes ($>5,000$ people) |
