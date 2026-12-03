# Phase 4 Dataset Card: EuroSAT Earth Observation Dataset & Synthetic Benchmark Stream

**Project**: HALO / RA-HALO  
**Date**: October 2026  
**Artifact**: `reports/phase4/dataset_card.md`  

---

## 1. Real Satellite Imagery Dataset: EuroSAT Sentinel-2

### 1.1 Dataset Identification & Provenance
- **Dataset Name**: EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification
- **Official Repository**: German Research Center for Artificial Intelligence (DFKI), Multimedia Analysis and Data Mining (MADM) group
- **Primary Citation**: P. Helber, B. Bischke, A. Dengel, D. Borth. *"EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification"*, IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (JSTARS), Vol. 12, No. 7, pp. 2217-2226, July 2019. DOI: `10.1109/JSTARS.2019.2918242`.
- **Sensor & Platform**: European Space Agency (ESA) Copernicus Sentinel-2 multispectral MSI instrument.
- **License**: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0) / Open Data Commons Open Database License (ODbL). Free for academic and commercial research with attribution.
- **Image Specifications**:
  - Total Samples: 27,000 georeferenced image patches across 34 European countries.
  - Patch Resolution: 64 $\times$ 64 pixels.
  - Spatial Ground Sample Distance (GSD): 10 meters per pixel.
  - Color Space: 3-channel RGB (8-bit per channel) and 13-channel multispectral (16-bit).

### 1.2 Classes and Semantic Mapping to HALO Urgency Decay Rates

| Class Index | EuroSAT Class Name | Sample Count | HALO Land Cover Group | Freshness Decay Rate $\lambda_k$ ($\text{hr}^{-1}$) | Nominal Base Importance $m$ |
| :---: | :--- | :---: | :--- | :---: | :---: |
| 0 | `AnnualCrop` | 3,000 | Crop / Land Use | 0.005 | 0.50 |
| 1 | `Forest` | 3,000 | Forest / Land Use | 0.005 | 0.55 |
| 2 | `HerbaceousVegetation` | 3,000 | Vegetation / Land Use | 0.005 | 0.40 |
| 3 | `Highway` | 2,500 | Transportation Infrastructure | 0.500 | 0.70 |
| 4 | `Industrial` | 2,500 | Industrial Facilities / Smoke | 1.000 | 0.85 |
| 5 | `Pasture` | 2,000 | Agriculture / Land Use | 0.005 | 0.45 |
| 6 | `PermanentCrop` | 2,500 | Agriculture / Land Use | 0.005 | 0.50 |
| 7 | `Residential` | 3,000 | Urban / Human Settlement | 0.500 | 0.75 |
| 8 | `River` | 2,500 | Hydrology / Flood Monitoring | 0.050 | 0.65 |
| 9 | `SeaLake` | 3,000 | Water Body / Coastal Zone | 0.050 | 0.60 |

### 1.3 Data Partitioning and Leakage Prevention
- **Split Ratio**: 80% Training ($21,600$ images), 20% Held-out Evaluation ($5,400$ images).
- **Partitioning Method**: Deterministic seeded permutation (`RandomState(42)`) stratified across the 10 classes.
- **Preprocessing Pipeline**:
  - Bilinear resize / verification to $64 \times 64$.
  - Channel normalization using standard ImageNet / Sentinel-2 statistics:
    $$\mu = [0.485, 0.456, 0.406], \quad \sigma = [0.229, 0.224, 0.225]$$
  - Model parameters and quantization scales strictly fitted on the training split only.

### 1.4 Dataset Availability Status
- **Local Verification**: The importer script [`src/dataset_eurosat.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/dataset_eurosat.py) queries local disk path `data/eurosat/`. If the dataset archive is not detected locally, the system logs that real image classification is awaiting local dataset download and executes offline mock verification.
- **Download Commands**:
  ```bash
  mkdir -p data/eurosat
  curl -L -o data/eurosat/EuroSAT.zip https://zenodo.org/records/7711416/files/EuroSAT_RGB.zip
  tar -xf data/eurosat/EuroSAT.zip -C data/eurosat/
  ```

---

## 2. Synthetic Simulation Stream

### 2.1 Purpose & Role in Evaluation
Synthetic image streams are utilized for controlled, end-to-end discrete-event mission simulation where ground-truth temporal labels, alert timestamps, and tile revisiting dynamics must be deterministically manipulated across identical seeded runs.

### 2.2 Stream Properties
- **Image Dimensions**: $64 \times 64 \times 3$ RGB (matching MobileNetV3 input shape).
- **Size Distribution**: Uniform random range $[700 \text{ KB}, 1400 \text{ KB}]$ representing raw compressed multispectral frames.
- **Capture Interval**: Nominal 45 seconds (1,920 captures over a 24-hour mission).
- **Tile Coverage**: 16 distinct geographic tiles (`TILE-01` through `TILE-16`).
- **Injected Disaster Events**:
  - `EVT-FIRE-01`: Wildfire event on `TILE-04` ($t = 4.5\text{h}$ to $8.0\text{h}$, $\lambda = 1.0\text{ hr}^{-1}$).
  - `EVT-FLOOD-01`: Flood inundation on `TILE-11` ($t = 10.0\text{h}$ to $24.0\text{h}$, $\lambda = 0.05\text{ hr}^{-1}$).
  - `EVT-SHIP-01`: Maritime vessel detection on `TILE-08` ($t = 15.0\text{h}$ to $19.0\text{h}$, $\lambda = 0.50\text{ hr}^{-1}$).
- **Junk Imagery**: Deterministically injected cloudy ($30\%$), blurry ($10\%$), and blank ($5\%$) acquisitions to rigorously test Stage 2 quality screening.
