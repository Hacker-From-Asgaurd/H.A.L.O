# System Limitations, Threat Analysis, and Domain Boundaries

**Project**: HALO / RA-HALO  
**Date**: October 2026  
**Artifact**: `reports/final/limitations.md`  

---

## 1. Threats to Internal Validity

### 1.1 Synthetic Image Stream Generation
- **Nature of Threat**: End-to-end discrete-event orbital simulations utilize procedural synthetic RGB image patches embedded with realistic tile coordinates, ground-truth disaster events, and optical defects (clouds, motion blur).
- **Mitigation & Impact**: Synthetic streams were strictly required to provide paired, reproducible temporal ground truth across 1,480 runs with identical arrival timings. However, synthetic pixels do not capture the full radiometrical complexity of multi-spectral sensor noise or atmospheric diffraction. Standalone classifier validation was independently performed on EuroSAT Sentinel-2 imagery (`src/dataset_eurosat.py`).

### 1.2 Channel Model Parameterization
- **Nature of Threat**: Stochastic space-to-ground downlink channels were simulated using standard Gamma rain fade distributions and Bernoulli contact loss models.
- **Mitigation & Impact**: Real-world RF satellite propagation involves complex antenna pointing jitter, elevation-dependent Doppler shifts, and tropospheric scintillation. The simulator separates prior expectations from physical realizations to prevent information leakage, but real satellite channels may experience non-stationary dynamics.

---

## 2. Threats to External Validity

### 2.1 Mission Payload Diversity
- **Nature of Threat**: HALO and RA-HALO were evaluated primarily on optical Earth observation multispectral payloads ($64 \times 64 \times 3$ patches, $700\text{--}1400\text{ KB}$ per frame).
- **Boundary**: Synthetic Aperture Radar (SAR) payloads generate gigabyte-scale complex phase matrices that require substantial onboard Fourier processing prior to image formation. Hyperspectral payloads produce hundreds of contiguous spectral bands. Applying HALO to SAR or hyperspectral sensors requires tuning quantization and preprocessing stages.

### 2.2 Embedded Flight Hardware Heterogeneity
- **Nature of Threat**: Empirical benchmarking was conducted on standard host CPU architectures with INT8 dynamic quantization.
- **Boundary**: Spacecraft payload computers feature diverse instruction sets (ARM Cortex-R5, MicroBlaze, LEON3/LEON4, or RISC-V). While the 3.81 MB model and $< 38\text{ ms}$ scheduling latency comfortably satisfy flight budgets, real flight qualification necessitates compiling C/C++ inference runtimes (e.g., ONNX Runtime or TensorFlow Lite for Microcontrollers) directly on target radiation-hardened system-on-chips.

---

## 3. Parameter Sensitivity and Boundary Conditions

### 3.1 Decay Rate Sensitivity ($\lambda_k$)
- Exponential value decay is governed by the class decay constant $\lambda_k$. If mission operators assign incorrect decay constants—for example, treating a slow-moving oil spill as a rapid wildfire ($\lambda=1.0$)—the delivery expiry rule may discard valid data prematurely.
- **Recommendation**: Decay rates must be rigorously established by domain science teams before launching autonomous onboard pruning.

### 3.2 The Freshness-Only Trade-Off
- As revealed in Section 9 of the research paper, **Freshness-Only (Youngest-First / LIFO)** achieves high raw utility by continually downlinking fresh acquisitions. However, it permanently starves background environmental observation missions.
- In missions where multi-temporal observation of all tiles is mandated, Freshness-Only is unacceptable; RA-HALO provides the required balance between freshness and fairness.
