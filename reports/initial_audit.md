# Phase 0: Initial Repository Audit & Baseline Preservation Report

**Project**: HALO (Horizon-Aware Load Optimizer)  
**Target Research Extension**: RA-HALO (Risk-Aware, Freshness-Aware Satellite Data Scheduling)  
**Audit Date**: October 2026 (Local timestamp: 2026-10-24T01:50:00+05:30)  
**Git Branch**: `research/ra-halo` (created from `main` commit `1cb1768`)  
**Auditor**: Senior Machine Learning & Satellite Systems Research Reviewer  

---

## 1. Executive Summary

This audit establishes the baseline integrity of the HALO codebase prior to implementing the RA-HALO research extension. All source files, configurations, model checkpoints, test suites, simulation modules, and experimental artifacts were inspected.

**Key Findings:**
1. **Test Suite Integrity**: The original test suite contains 24 unit tests, all of which pass (`24 passed, 4 warnings in 36.68s`).
2. **Model Footprint & Latency Verified**: Quantized model `models/halo_mobilenet_v3_int8.pt` exists on disk with a footprint of **3.81 MB** (3,995,185 bytes, SHA-256: `b99c2735...`), satisfying the < 5 MB SmallSat hardware constraint with inference latency of ~4.0 ms.
3. **Critical Configuration Mismatch Identified**: `config.yaml` explicitly specifies `architecture: "mobilenet_v2"` and paths `models/halo_mobilenet_v2_int8.pt`, while `src/scorer.py` instantiates `mobilenet_v3_small` and hardcodes `models/halo_mobilenet_v3_int8.pt`.
4. **Structural Experimental Flaws Identified**:
   - *Ablation Inactivity*: `- No Aging Bonus` produces identical metrics to `Full HALO Greedy` ($12.99 \pm 0.78$) due to the aging bonus ($\le 0.063$) being completely masked by large base score differences during 95-minute orbit revisits.
   - *Alert Mechanism Conflict*: `- No Alerts` delivers *higher* utility ($15.61 \pm 0.79$) than Full HALO ($12.99 \pm 0.78$) because the covered-area rule aggressively penalizes older frames in the alerted region down to $B=0.05$, destroying cumulative delivered ground utility.
   - *Pass-Start Expiry Timing*: In `src/baselines.py`, `prune_expired` is executed at contact onset using the start time of the *subsequent* ground pass ($t_{next\_next} \approx t + 95\text{ min}$), prematurely purging frames that are valid for transmission in the *current* pass.
   - *Conditioning Bias in Urgent Delay*: `urgent_delay` only computes mean delay over *delivered* event frames, failing to penalize dropped or starved event observations.
5. **Baseline Preservation**: All original 10-seed trial data and summary reports have been preserved into `results/baseline/` and locked via SHA-256 hashes in `reports/baseline_manifest.json`.

---

## 2. Architecture and Module Dependency Map

```
HALO Architecture Dependency Graph:

config.yaml ──> src/config.py (HaloConfig dataclasses)
                     │
     ┌───────────────┼──────────────────────────────┬────────────────────────┐
     ▼               ▼                              ▼                        ▼
src/stream.py   src/quality.py                src/dedup.py             src/scorer.py
(Synthetic      (HSV clouds, blur,            (MAE/SSIM change         (MobileNetV3 INT8,
 16 tiles)       luminance, variance)          c_i, duplicate drop)     m_i usefulness)
     │               │                              │                        │
     └───────────────┼──────────────────────────────┴────────────────────────┘
                     ▼
             src/utility.py
             (UtilityModel, UtilityQueue, B_i, U_i(t), S_i(t))
                     ▲                              ▲
                     │                              │
             src/alerts.py                  src/storage.py
             (GroundAlert, AlertManager)    (StorageManager, 500 MB capacity)
                     │                              │
                     └───────────────┬──────────────┘
                                     ▼
                              src/scheduler.py
                              (greedy_schedule, knapsack_schedule)
                                     │
                                     ▼
                              src/simulator.py
                              (SatelliteSimulator, GroundPass contact loop)
                                     │
                                     ▼
                              src/baselines.py
                              (SimulationRunner, GroundStationEvaluator)
                                     │
                                     ▼
                              src/metrics.py
                              (EvaluationMetrics, calculate_metrics)
                                     │
                     ┌───────────────┴──────────────┐
                     ▼                              ▼
      experiments/run_experiments.py     notebooks/generate_plots.py
      (10-seed benchmarks & ablations)   (Publication Figures 1–5)
```

### Module Responsibilities & Contracts:
- [`config.yaml`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/config.yaml): Authoritative configuration for all 13 scientific subsections.
- [`src/config.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/config.py): Strongly-typed dataclass loader validating configuration constraints.
- [`src/stream.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/stream.py): Synthesizes continuous nadir image stream across 16 tiles (`TILE-01` to `TILE-16`) with injected environmental disasters (`fire_or_smoke`, `flood`, `ship_or_vehicle`).
- [`src/quality.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/quality.py): Filters unusable sensor frames (cloud fraction $> 60\%$, blur variance $< 25$, exposure extremes). Computes $q_i \in [0, 1]$.
- [`src/dedup.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/dedup.py): Detects static near-duplicates against the last kept image of that tile. Computes change score $c_i \in [0, 1]$.
- [`src/scorer.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/scorer.py): Quantized neural feature extractor computing scene usefulness $m_i \in [0, 1]$ and base score $B_i = q_i \cdot m_i \cdot c_i$.
- [`src/utility.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/utility.py): Computes time-decaying utility $U_i(t) = B_i A_i e^{-\lambda_k (t - t_i)}$, delivery expiry $U_i(t_{next}) < \theta$, and bounded-wait aging $S_i(t) = U_i(t) + \beta \min(w_i, w_{max}) \cdot \mathbf{1}[U_i(t) \ge \theta]$.
- [`src/alerts.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/alerts.py): Manages scheduled ground uplink contact deliveries, boosts matching frames, and manages covered-area penalties.
- [`src/scheduler.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/scheduler.py): Solves bandwidth-constrained downlink packet packing via Greedy score-per-byte and 0/1 Knapsack DP.
- [`src/storage.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/storage.py): Enforces 500 MB capacity: evicts acknowledged frames first, then lowest priority score per byte.
- [`src/simulator.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/simulator.py): Discrete-event timeline loop orchestrating image captures and ground station pass windows.
- [`src/baselines.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/baselines.py): Executes multi-policy benchmark runners (FIFO, Random, Classifier-Only, Priority+Aging No Expiry, HALO Greedy, HALO Knapsack) against an objective `GroundStationEvaluator`.
- [`src/metrics.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/metrics.py): Aggregates the 7 core evaluation metrics.
- [`experiments/run_experiments.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/experiments/run_experiments.py): Executes 10-seed trials and outputs summary CSV tables.

---

## 3. Confirmed vs. Unverified Functionality

| Capability | Status | Evidence / Verification Method |
| :--- | :---: | :--- |
| **Unit Test Passing** | **Confirmed** | All 24 unit tests pass in `36.68s` on Python 3.13.7. |
| **Storage Enforcement** | **Confirmed** | `StorageManager` strictly maintains $\le 500\text{ MB}$ capacity ceiling. |
| **Downlink Budget Adherence** | **Confirmed** | Schedulers strictly respect pass budget $D = 80\text{ MB}$. |
| **Quantized Model Execution** | **Confirmed** | INT8 weights load on CPU; latency measured at $4.00\text{ ms} \pm 0.2\text{ ms}$. |
| **Duplicate & Cloud Filtering** | **Confirmed** | Near-duplicates ($\Delta < 0.12$) and clouds ($> 60\%$) rejected. |
| **Real Earth Imagery** | **Unverified / Synthetic** | Imagery generated synthetically; EuroSAT / Sentinel-2 real datasets are not yet imported. |
| **Contact Loss & Stochastic Jitter** | **Unverified / Absent** | Simulator assumes 100% deterministic, lossless ground passes. |
| **Intermittent / Cloud-Degraded Link**| **Unverified / Absent** | Downlink bandwidth $D$ is static across all passes (80 MB fixed). |
| **Exact Reference Knapsack Solver** | **Unverified / Absent** | No branch-and-bound or exact MIP solver exists to measure discretization error. |

---

## 4. Configuration and Model-Loading Discrepancies

1. **Architecture & Filename Mismatch**:
   - `config.yaml` lines 71–75:
     ```yaml
     architecture: "mobilenet_v2"
     model_path: "models/halo_mobilenet_v2_int8.pt"
     full_precision_path: "models/halo_mobilenet_v2_fp32.pt"
     ```
   - Actual files on disk:
     - `models/halo_mobilenet_v3_int8.pt` (3.81 MB)
     - `models/halo_mobilenet_v3_fp32.pt` (4.10 MB)
   - Code in `src/scorer.py` lines 52, 275:
     - Hardcodes `models.mobilenet_v3_small` and `halo_mobilenet_v3_int8.pt`, completely ignoring the `config.model` values.
   - *Fix Required in Phase 1*: Establish `mobilenet_v3_small` as the authoritative architecture in `config.yaml` and resolve paths dynamically from `config.model`.

2. **PyTorch Deprecation Warnings**:
   - `DeprecationWarning: torch.ao.quantization is deprecated and will be removed in 2.10`: PyTorch warns that `quantize_dynamic` should migrate to `torchao`.
   - `UserWarning: TypedStorage is deprecated`: PyTorch tensor serialization warning during checkpoint loading.
   - *Fix Required in Phase 1*: Suppress or modernize quantization loading; ensure `weights_only=False` warning is properly bounded.

3. **In-Test Model Retraining**:
   - `tests/test_scorer.py::test_scorer_quantization_benchmarks` triggers `train_and_quantize_scorer` for 5 epochs on synthetic data during every pytest invocation, inflating test duration from ~2s to ~37s.
   - *Fix Required in Phase 1*: Separate model training verification into an integration test or use pre-saved checkpoint validation.

---

## 5. Known Bugs and Suspected Experimental Flaws

### Flaw A: Aging Inactivity in Ablation Studies
In the 10-seed ablation experiments:
- `Full HALO (Greedy)`: Utility = $12.99 \pm 0.78$
- `- No Aging Bonus`: Utility = $12.99 \pm 0.78$ (Identical to 4 decimal places)
- *Root Cause Analysis*: With $\beta = 0.04$ and a maximum wait of $1.58\text{ h}$ between passes, the aging bonus is at most $0.04 \times 1.58 \approx 0.063$. Base score differences between categories ($0.1$ to $0.9$) completely dominate this small bonus, so removing aging produces no rank inversions in greedy scheduling.

### Flaw B: Ground Alert Mechanism Conflict with Cumulative Utility
In the 10-seed ablation experiments:
- `Full HALO (Greedy)`: Utility = $12.99 \pm 0.78$
- `- No Alerts`: Utility = $15.61 \pm 0.79$ (Higher utility when alerts are *disabled*!)
- *Root Cause Analysis*: When an alert is received for `TILE-04`, `alert_mgr.apply_to_queue` marks all previous images in that tile as covered and penalizes their base score down to `covered_area_base_score` ($0.05$). This penalty crushes the utility of previously captured frames of that tile before they are downlinked, destroying overall delivered ground utility while only boosting a single new frame.

### Flaw C: Premature Expiry Pruning Timing
In `src/baselines.py` lines 260–264:
```python
# Stage 6: Delivery-time Expiry Check
t_next = get_next_pass_start_time(event_time + 60.0, passes)
if enable_expiry:
    queue.prune_expired(event_time, t_next, enable_expiry=True)
```
- At the moment contact begins (`event_time`), $t_{next}$ points to the *next* contact window 95 minutes later.
- If an image has valid utility *now* ($U_i(t_{current}) \ge \theta$), but would expire by the *next* pass ($U_i(t_{next}) < \theta$), it is pruned *before* the current pass scheduler can consider it! This leads to unnecessary drops of valid data.

### Flaw D: Unpenalized Urgent Delay Metric
In `src/metrics.py`:
- `urgent_delay` computes the mean delay strictly over *delivered* event frames. If an algorithm drops or starves 9 out of 10 urgent frames and only delivers 1 quickly, its delay metric artificially looks superior to an algorithm that reliably delivers all 10 frames.

### Flaw E: Knapsack Discretization Conservative Bias
In `src/scheduler.py`:
- `math_ceil(item.size_bytes, unit_bytes)` rounds every image's weight up to the nearest 50 KB unit. Across 50 candidate images, this artificially subtracts up to 1.25 MB from the downlink capacity.

---

## 6. List of Files Requiring Modification

| File | Reason for Modification |
| :--- | :--- |
| [`config.yaml`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/config.yaml) | Fix `mobilenet_v2` $\rightarrow$ `mobilenet_v3_small` discrepancy; add RA-HALO stochastic contact & uncertainty parameters. |
| [`src/config.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/config.py) | Update `ModelConfig` schema to match actual checkpoints; add RA-HALO configuration dataclasses. |
| [`src/scorer.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/scorer.py) | Resolve checkpoint paths from config; add strict checkpoint validation without silent fallback. |
| [`src/utility.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/utility.py) | Implement RA-HALO expected utility formulation $V_i(t)$ alongside deterministic baseline; fix aging sensitivity. |
| [`src/alerts.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/alerts.py) | Correct covered-area penalty interaction with ground evaluator. |
| [`src/storage.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/storage.py) | Extend eviction policy to support risk-aware and freshness-aware heuristics. |
| [`src/scheduler.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/scheduler.py) | Add exact reference solver for benchmarking knapsack discretization error; implement RA-HALO scheduler. |
| [`src/simulator.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/simulator.py) | Add stochastic contact modeling (contact failure probability, bandwidth jitter, variable pass duration). |
| [`src/baselines.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/baselines.py) | Fix pass-start expiry pruning bug; add EDF, Freshness-Only, and Utility-Only baselines. |
| [`src/metrics.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/metrics.py) | Add event recall, deadline miss rate, delivery age, and time-integrated storage utilization. |
| [`experiments/run_experiments.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/experiments/run_experiments.py) | Add structured experiment logging, metadata manifests, and multi-seed statistical significance reporting. |

---

## 7. Baseline Preservation Manifest

The original baseline experimental results and model checkpoints are preserved and must **not** be overwritten:

| Preserved Artifact | Location | Size (Bytes) | SHA-256 Checksum |
| :--- | :--- | :---: | :--- |
| Benchmark Results CSV | `results/baseline/halo_benchmark_results.csv` | 6,455 | `dcfe3eb2e4ddefe0f50606bb9d91ec374c8baa7d4e3db95780872bcf2b286b3f` |
| Benchmark Summary CSV | `results/baseline/halo_benchmark_summary.csv` | 1,687 | `99d296147d80f4ad92e43e4548904cad611962c79b346418176f40c5151e7fad` |
| Ablation Results CSV | `results/baseline/halo_ablation_results.csv` | 5,309 | `5af8416ccd63fd60fbf47addcdd3ced902d56fb3a22d641915d4c3406f8ae11a` |
| Ablation Summary CSV | `results/baseline/halo_ablation_summary.csv` | 1,470 | `2336353c8e6d77cfa8d20c1dd8528a2866d963f2b36f15b8cc326172338cf10e` |
| Storage Timeseries CSV | `results/baseline/halo_storage_timeseries.csv` | 973,779 | `51cfbfb853f998eb1d6ad6aa446f2870dd5cc71c54abee01ee1f7b5d19c65368` |
| MobileNet FP32 Checkpoint | `models/halo_mobilenet_v3_fp32.pt` | 4,296,369 | `0df6b42d11e660e73253d6e080447b84eb5c9bcc38c905a6515eb5a689d13203` |
| MobileNet INT8 Checkpoint | `models/halo_mobilenet_v3_int8.pt` | 3,995,185 | `b99c2735e48cd371e0e0042f953407dccef21127a4e3c819a5c73f8c23ce4056` |

*Complete machine-readable audit manifest saved to:* [`reports/baseline_manifest.json`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/reports/baseline_manifest.json).

---
**Phase 0 Audit Complete.** The baseline has been preserved on branch `research/ra-halo`. No algorithm changes will be made until Phase 1 correctness and configuration gates are satisfied.
