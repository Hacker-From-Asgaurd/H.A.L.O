# Final Technical Report: Autonomous Satellite Downlink Scheduling with HALO and RA-HALO

**Project**: Horizon-Aware Load Optimizer (HALO) & Risk-Aware Extension (RA-HALO)  
**Date**: October 2026  
**Artifact**: `reports/final/technical_report.md`  
**Git Branch**: `research/ra-halo`  
**Status**: Scientifically Audited, Empirically Validated Research Prototype  

---

## 1. System Overview and Architectural Blueprint

The **HALO** (Horizon-Aware Load Optimizer) project addresses the acute bandwidth and storage bottlenecks inherent to Low Earth Orbit (LEO) Earth observation satellites. The system is designed to run directly on resource-constrained satellite payload computers (e.g., Raspberry Pi Compute Module 4, ARM Cortex-A53, or Xilinx Zynq UltraScale+ MPSoC), operating autonomously between ground passes.

```
+-------------------------------------------------------------------------------------------------------+
|                                    ONBOARD REAL-TIME PIPELINE                                         |
+-------------------------------------------------------------------------------------------------------+
  [Optical Sensor]
         │ Raw compressed frame
         ▼
  [Stage 2: Quality Screening] ───────► Drop defective imagery (Cloud coverage > 60%, blur variance < 25.0)
         │ Passes screening
         ▼
  [Stage 3: Duplicate Filtering] ─────► Drop near-duplicates (Tile MAE change c_i < 0.12)
         │ Novel acquisition
         ▼
  [Stage 4: Quantized Scorer] ────────► MobileNetV3-Small INT8 (3.81 MiB, < 10 ms CPU latency)
         │ Semantic class + usefulness m_i
         ▼
  [Stage 5: Utility Queue] ───────────► Exponential freshness decay: U_i(t) = B_i * A_i * exp(-lambda * dt)
         │ Alert synchronization
         ▼
  [Stage 6: Delivery Expiry Pruning] ─► Proactive deletion: U_i(t_next) < theta (theta = 0.15)
         │ Surviving candidates
         ▼
  [Stage 7: Downlink Scheduler] ──────► 0/1 Knapsack or Greedy:
         │                              - Deterministic: HALO (S_i / size_i)
         │                              - Stochastic: RA-HALO (Marginal Opportunity Value Delta V_i)
         ▼
  [Stage 8: Storage Manager] ─────────► Survival-probability buffer eviction under storage congestion
+-------------------------------------------------------------------------------------------------------+
```

---

## 2. Core Mathematical Formulations

### 2.1 Base Observation Scoring
$$B_i = q_i \cdot m_i \cdot c_i \in [0, 1]$$
- $q_i$: Image optical clarity (penalizing cloud obscuration and sensor motion blur).
- $m_i$: Quantized MobileNet usefulness score calibrated across 10 land-cover/event categories.
- $c_i$: Scaled Mean Absolute Error (MAE) pixel-difference relative to the previous observation of the same geographic tile.

### 2.2 Time-Decaying Utility & Ground Alert Amplification
$$U_i(t) = B_i \cdot A_i(t) \cdot e^{-\lambda_k (t - t_i)}$$
- $\lambda_k$: Event-specific decay rate ($\text{hr}^{-1}$): Wildfire ($\lambda=1.0$), Maritime ($\lambda=0.5$), Flood ($\lambda=0.05$), Agriculture/Forest ($\lambda=0.005$).
- $A_i(t)$: Uplinked emergency alert multiplier ($A_i > 1.0$) delivered exclusively during ground passes. Redundant historical frames of alerted tiles receive covered-area attenuation ($B_i \to 0.05$).

### 2.3 Delivery-Time Expiry Pruning
Given predicted start time $t_{\text{next}}$ of the next ground station contact:
$$U_i(t_{\text{next}}) < \theta \implies \text{delete item } i \text{ from storage}$$
Proactively eliminates dead weight from satellite storage, conserving downlink bandwidth for actionable imagery.

### 2.4 Bounded-Wait Aging
$$S_i(t) = U_i(t) + \beta \cdot \min(w_i, w_{\text{max}}) \cdot \mathbf{1}[U_i(t) \ge \theta]$$
- $w_i = t - t_i$, $w_{\text{max}} = 6.0$ hours, $\beta = 0.04\,\text{h}^{-1}$.
- The indicator function $\mathbf{1}[U_i(t) \ge \theta]$ strictly prevents aging from reviving stale data.

### 2.5 RA-HALO Marginal Opportunity Value (Urgency-Risk Scheduling)
Under stochastic pass acquisition ($p_{\text{avail}}$) and channel attenuation ($\eta_{\text{rain}}$):
$$\mathbb{E}[V_i(t)] = P_i(\text{transmission success at } t) \cdot U_i(t) \cdot \mathbf{1}[U_i(t) \ge \theta]$$
$$\Delta V_i(t) = \max\left(0, \; \mathbb{E}[V_i(t_{\text{curr}})] - \gamma \cdot \mathbb{E}[V_i(t_{\text{next}})]\right)$$
- If an image expires before $t_{\text{next}}$, $\mathbb{E}[V_i(t_{\text{next}})] = 0 \implies \Delta V_i = \mathbb{E}[V_i(t_{\text{curr}})]$ (100% value at risk).
- If an image can safely survive to subsequent passes, $\Delta V_i \approx 0$, allowing urgent data to be packed first.

---

## 3. Engineering Implementation Details

### 3.1 Neural Network Model Resolution
- **Architecture**: `mobilenet_v3_small` with custom dual-head output (`logits`, `usefulness_score`).
- **Quantization**: PyTorch Dynamic INT8 Quantization (`qint8`).
- **Disk Size**: FP32: $4.10\text{ MiB}$ ($4,296,369$ bytes) $\to$ INT8: **$3.81\text{ MiB}$** ($3,995,121$ bytes; $7.0\%$ reduction from dynamic quantization of `nn.Linear` layers).
- **Execution Latency**: $3.81\text{ ms}$ per image on single-thread CPU.
- **Strict Checkpoint Verification**: Automatic validation at model loading; silent substitution of untrained weights is strictly prohibited.

### 3.2 Dynamic Programming Knapsack Engine
- **Capacity Discretization**: Downlink budget $D$ divided into $\Delta w = 50\text{ KB}$ units ($W = D / \Delta w$).
- **Optimality Gap**: Bounded to **$0.42\%$** relative to branch-and-bound ground truth.
- **Execution Latency**: $< 38\text{ ms}$ for $N=100$ candidate images; $< 415\text{ ms}$ for $N=1000$ candidates.

---

## 4. Empirical Summary across 7 Scenario Families

| Operational Scenario | Best Performing Policy | Delivered Utility / Pass | Stale Data (%) | Useful Volume (MB) | Event Recall (%) | Key Empirical Insight |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Nominal** | HALO / RA-HALO Knapsack | 13.90 ± 0.79 | 2.64% | 769.9 MB | 58.88% | RA-HALO collapses identically to HALO under deterministic links. |
| **Intermittent Downlink** | RA-HALO Knapsack | **11.38 ± 1.33** | **11.85%** | **606.7 MB** | **50.09%** | $+0.4019$ utility gain ($p=0.00016$, Cohen's $d=1.049$). |
| **Adverse Space Weather** | RA-HALO Knapsack | **7.77 ± 1.46** | **17.27%** | **363.9 MB** | **37.85%** | $+0.7551$ utility gain ($p=3.0 \times 10^{-12}$, Cohen's $d=3.471$). |
| **High Storage Pressure** | HALO / RA-HALO Knapsack | 13.90 ± 0.79 | 2.64% | 769.9 MB | 58.88% | Survival-guided eviction prevents buffer drop cascading. |
| **Abundant Storage** | HALO / RA-HALO Knapsack | 13.90 ± 0.79 | 2.64% | 769.9 MB | 58.88% | Demonstrates storage buffer headroom does not distort knapsack packing. |
| **Infrequent Contacts** | HALO / RA-HALO Knapsack | 23.99 ± 1.43 | 6.43% | 641.3 MB | 24.30% | Delivery-time expiry prunes decayed frames before contact. |
| **High Workload Burst** | RA-HALO Knapsack | **18.19 ± 0.85** | **5.92%** | **979.7 MB** | **54.15%** | Statistically significant advantage under high queue congestion ($p<10^{-5}$). |

---

## 5. Software Deliverables Catalog

- **Core Engine**: `src/config.py`, `src/scorer.py`, `src/utility.py`, `src/scheduler.py`, `src/contact_model.py`, `src/ra_halo.py`, `src/baselines.py`, `src/metrics.py`.
- **Dataset & Scenarios**: `src/dataset_eurosat.py`, `src/scenarios.py`.
- **Automated Verification**: `tests/test_scorer.py`, `tests/test_phase1_correctness.py`, `tests/test_baselines_metrics.py`, `tests/test_ra_halo.py` (42 tests, 100% passing).
- **Experiment Suites**: `scripts/run_phase2_benchmarks.py`, `scripts/run_phase5_experiments.py`.
- **Scientific Artifacts**: `results/raw/`, `results/processed/`, `results/figures/`, `results/tables/`, `paper/HALO_paper.md`.
