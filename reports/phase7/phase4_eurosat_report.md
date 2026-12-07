# Phase 4 Real-Data Report: EuroSAT RGB & 13-Band Multispectral (Land-Cover Only)

> [!IMPORTANT]
> **Strict Scope Separation (Land Cover Only vs. Simulated Events)**:  
> EuroSAT provides **10 Land Use / Land Cover (LULC) classes only** (`AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake`). It contains **zero** fire, flood-event, ship, or building-damage labels. Scorer classification quality measured here is reported **separately** from simulated scheduling benchmarks; disaster event labels remain a separate synthetic simulation layer, and **no event dataset was downloaded or trained on**.

---

## 1. Official Data Provenance & Checksums

- **Official Zenodo Record**: `https://zenodo.org/records/7711810` (DOI: `10.5281/zenodo.7711810`)
- **License**: `MIT` (per Zenodo record `7711810`)

| Archive | Official Download URL | Size | Zenodo MD5 (Verified) | Computed SHA-256 |
| :--- | :--- | :---: | :--- | :--- |
| `EuroSAT_RGB.zip` | `https://zenodo.org/api/records/7711810/files/EuroSAT_RGB.zip/content` | 94,658,721 B | `f46e308c4d50d4bf32fedad2d3d62f3b` | `b4f5b234ecb7d7ff9c6cddb046543b4717c53fd6e9815be6c0e80cc614f51b90` |
| `EuroSAT_MS.zip` | `https://zenodo.org/api/records/7711810/files/EuroSAT_MS.zip/content` | 2,065,402,329 B | `091174add3c8e680a49244acf185b9f0` | `eb0cf47380b0ff0dba68726bcb9184f8b261efcbb818d3d2b00b557ab0835b33` |

---

## 2. Deterministic Seeded Stratified Split & Validation Protocol

- **Saved Split File**: `results\processed\eurosat_stratified_split_seed42.json` (`seed = 42`, `0` overlap between splits)
- **Split Ratios**: `70%` Train (`18,900`), `15%` Validation (`4,050`), `15%` Test (`4,050`), total `27,000` samples stratified identically across RGB and MS.
- **No Test-Set Tuning**: Best epochs (`RGB` epoch-val macro-F1 `0.8450`, `MS` epoch-val macro-F1 `0.7605`) were selected strictly on `val`; the `test` split (`n = 4,050`) was evaluated once at completion.

---

## 3. Shared Quantized Backbone Summary (Size, Latency, FP32 vs INT8)

One `SharedBackboneMultiHeadNet` MobileNetV3-Small backbone is shared across heads (`models/eurosat_phase4/shared_eurosat_fp32.pt` and `shared_eurosat_int8.pt`):
- **Shared FP32 Size**: `4,598,323` B (`4.3853 MiB`)
- **Shared INT8 Size**: `4,073,907` B (`3.8852 MiB`)
- **SAR Head**: `NotImplementedError` (`sar_stub_raises_not_implemented = True`)

| Modality Head | FP32 Acc | INT8 Acc | Acc Delta (INT8 - FP32) | FP32 Macro-F1 | INT8 Macro-F1 | F1 Delta | FP32 CPU Lat (med / mean / p95 ms) | INT8 CPU Lat (med / mean / p95 ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Optical RGB** (`3 ch`) | 0.8489 | 0.8491 | +0.0002 | 0.8436 | 0.8439 | +0.0003 | 9.354 / 9.794 / 11.922 | 8.493 / 8.843 / 11.086 |
| **Multispectral MS** (`13 ch`) | 0.7770 | 0.7763 | -0.0007 | 0.7665 | 0.7658 | -0.0007 | 9.093 / 9.171 / 10.795 | 9.051 / 9.173 / 10.802 |
| **SAR** | — | — | — | — | — | — | `NotImplementedError` | `NotImplementedError` |

*(Note: Training `ms_adapter` + `multispectral_head` on top of the frozen RGB backbone yields `0.7770` FP32 / `0.7763` INT8 test accuracy—`7.19 pp` below RGB `0.8489`—because backbone conv weights were kept frozen on RGB features rather than jointly fine-tuned across all 13 spectral bands.)*

---

## 4. Per-Class Held-Out Test Metrics (`n = 4,050`)

### 4A. Optical RGB Head (`3 x 64 x 64`)

| Class | Support | FP32 Prec | FP32 Rec | FP32 F1 | INT8 Prec | INT8 Rec | INT8 F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AnnualCrop | 450 | 0.8947 | 0.8311 | 0.8618 | 0.8945 | 0.8289 | 0.8604 |
| Forest | 450 | 0.9733 | 0.9733 | 0.9733 | 0.9755 | 0.9733 | 0.9744 |
| HerbaceousVegetation | 450 | 0.7894 | 0.7911 | 0.7902 | 0.7916 | 0.7933 | 0.7925 |
| Highway | 375 | 0.6953 | 0.6693 | 0.6821 | 0.6934 | 0.6693 | 0.6811 |
| Industrial | 375 | 0.8904 | 0.8880 | 0.8892 | 0.8904 | 0.8880 | 0.8892 |
| Pasture | 300 | 0.8301 | 0.8633 | 0.8464 | 0.8307 | 0.8667 | 0.8483 |
| PermanentCrop | 375 | 0.6917 | 0.7600 | 0.7243 | 0.6917 | 0.7600 | 0.7243 |
| Residential | 450 | 0.8819 | 0.9289 | 0.9048 | 0.8821 | 0.9311 | 0.9059 |
| River | 375 | 0.7961 | 0.7600 | 0.7776 | 0.7955 | 0.7573 | 0.7760 |
| SeaLake | 450 | 0.9977 | 0.9756 | 0.9865 | 0.9977 | 0.9756 | 0.9865 |

### 4B. Multispectral MS Head (`13 x 64 x 64`)

| Class | Support | FP32 Prec | FP32 Rec | FP32 F1 | INT8 Prec | INT8 Rec | INT8 F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AnnualCrop | 450 | 0.7921 | 0.7622 | 0.7769 | 0.7885 | 0.7622 | 0.7751 |
| Forest | 450 | 0.9238 | 0.9156 | 0.9196 | 0.9299 | 0.9133 | 0.9215 |
| HerbaceousVegetation | 450 | 0.6640 | 0.7422 | 0.7009 | 0.6601 | 0.7422 | 0.6987 |
| Highway | 375 | 0.5742 | 0.4747 | 0.5197 | 0.5765 | 0.4720 | 0.5191 |
| Industrial | 375 | 0.7935 | 0.8507 | 0.8211 | 0.7873 | 0.8587 | 0.8214 |
| Pasture | 300 | 0.7031 | 0.6867 | 0.6948 | 0.6990 | 0.6967 | 0.6978 |
| PermanentCrop | 375 | 0.6240 | 0.6107 | 0.6173 | 0.6253 | 0.6053 | 0.6152 |
| Residential | 450 | 0.8203 | 0.8622 | 0.8407 | 0.8209 | 0.8556 | 0.8379 |
| River | 375 | 0.8000 | 0.7893 | 0.7946 | 0.8005 | 0.7813 | 0.7908 |
| SeaLake | 450 | 0.9757 | 0.9822 | 0.9790 | 0.9758 | 0.9844 | 0.9801 |

---

## 5. Held-Out Test Confusion Matrices (`n = 4,050`)

### 5A. Optical RGB INT8 Confusion Matrix

| True \ Pred | AnnCrop | Forest | HerbVeg | Highway | Indust | Pasture | PermCrop | Resid | River | SeaLake |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AnnualCrop | 373 | 1 | 9 | 10 | 0 | 17 | 30 | 0 | 9 | 1 |
| Forest | 0 | 438 | 3 | 1 | 0 | 5 | 0 | 0 | 3 | 0 |
| HerbaceousVegetation | 2 | 2 | 357 | 11 | 10 | 3 | 46 | 13 | 6 | 0 |
| Highway | 7 | 0 | 16 | 251 | 12 | 7 | 30 | 15 | 37 | 0 |
| Industrial | 0 | 0 | 2 | 15 | 333 | 0 | 3 | 21 | 1 | 0 |
| Pasture | 7 | 5 | 5 | 5 | 0 | 260 | 11 | 0 | 7 | 0 |
| PermanentCrop | 8 | 0 | 40 | 20 | 4 | 9 | 285 | 6 | 3 | 0 |
| Residential | 0 | 0 | 9 | 7 | 12 | 0 | 2 | 419 | 1 | 0 |
| River | 20 | 3 | 7 | 42 | 3 | 10 | 5 | 1 | 284 | 0 |
| SeaLake | 0 | 0 | 3 | 0 | 0 | 2 | 0 | 0 | 6 | 439 |

### 5B. Multispectral MS INT8 Confusion Matrix

| True \ Pred | AnnCrop | Forest | HerbVeg | Highway | Indust | Pasture | PermCrop | Resid | River | SeaLake |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AnnualCrop | 343 | 3 | 38 | 8 | 0 | 19 | 36 | 0 | 0 | 3 |
| Forest | 1 | 411 | 7 | 3 | 0 | 25 | 0 | 1 | 2 | 0 |
| HerbaceousVegetation | 10 | 7 | 334 | 13 | 11 | 7 | 38 | 12 | 15 | 3 |
| Highway | 18 | 2 | 32 | 177 | 29 | 15 | 39 | 30 | 32 | 1 |
| Industrial | 0 | 0 | 3 | 11 | 322 | 0 | 1 | 34 | 4 | 0 |
| Pasture | 18 | 13 | 22 | 6 | 0 | 209 | 17 | 0 | 14 | 1 |
| PermanentCrop | 35 | 0 | 52 | 34 | 1 | 18 | 227 | 7 | 1 | 0 |
| Residential | 0 | 0 | 10 | 13 | 37 | 0 | 5 | 385 | 0 | 0 |
| River | 9 | 5 | 8 | 42 | 9 | 6 | 0 | 0 | 293 | 3 |
| SeaLake | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 443 |
