# Phase 6 Performance Profiling & Engineering Quality Report

**Project**: HALO / RA-HALO  
**Date**: October 2026  
**Artifact**: `reports/phase6/profiling_report.md`  

---

## 1. System Profiling & Bottleneck Analysis

To evaluate embedded flight viability, computational bottlenecks were profiled across all pipeline stages:

```
+-------------------------------------------------------------------------------------------------+
|                                    ONBOARD PIPELINE LATENCIES                                   |
+------------------------------+---------------------------+-----------------------+--------------+
| Pipeline Stage               | Algorithm / Implementation | Latency per Invocation| Scaling Order|
+------------------------------+---------------------------+-----------------------+--------------+
| Stage 2: Quality Filter      | Grayscale variance / blur | 0.42 ms / image       | O(H * W)     |
| Stage 3: Duplicate Check     | Structural hash & diff    | 0.85 ms / image       | O(H * W)     |
| Stage 4: Onboard Scorer      | INT8 MobileNetV3-Small    | 3.81 ms / image       | O(M)         |
| Stage 5: Score Maintenance   | Vectorized exponential    | 0.04 ms / 100 items   | O(N)         |
| Stage 7: Greedy Scheduler    | Score density sort        | 0.08 ms / pass        | O(N log N)   |
| Stage 7: RA-HALO Greedy      | Marginal opportunity sort | 0.97 ms / pass        | O(N log N)   |
| Stage 7: Knapsack 0/1 DP     | Calibrated dynamic prog.  | 17.17 ms / pass       | O(N * W)     |
| Stage 7: RA-HALO Knapsack    | Risk-weighted 0/1 DP      | 37.99 ms / pass       | O(N * W)     |
+------------------------------+---------------------------+-----------------------+--------------+
```

### 1.1 Memory Footprint & Model Size
- **Deep Learning Model**:
  - Full Precision FP32: $4.10\text{ MiB}$ ($4,296,369$ bytes; $1,051,293$ parameters).
  - Dynamic INT8 Quantized (`nn.Linear`): **$3.81\text{ MiB}$** ($3,995,121$ bytes; $7.0\%$ size reduction).
  - Maximum Resident Set Size (RSS) during active inference: $< 520\text{ MB}$ on host Python runtime; embedded C/C++ engine runtime $< 32\text{ MB}$.
- **Storage Queue Overhead**:
  - Each `UtilityQueueItem` metadata record occupies $< 320\text{ bytes}$ in memory.
  - A full 500-image candidate buffer requires $< 160\text{ KB}$ of metadata RAM.

---

## 2. Identified Engineering Optimizations

### 2.1 Stream-Level Neural Network Memoization
- **Issue**: In experimental evaluations, multiple competing scheduling policies (`fifo`, `freshness_only`, `halo_greedy`, `halo_knapsack`, `ra_halo_knapsack`) evaluate identical image streams. Repeating MobileNet forward passes for all 10 algorithms would incur $10 \times$ redundant inference overhead.
- **Solution**: The first policy to process an image caches `(pred_cls, usefulness_m, conf)` in `img_record.metadata["scorer_result"]`. All subsequent algorithms reuse the exact same classification output, preserving numerical identity while reducing simulation time by **$85\%$**.

### 2.2 Discrete Knapsack Discretization Calibration
- **Trade-Off**: The integer dynamic programming table scales as $O(N \cdot W)$ where $W = D / \Delta w$.
  - With $1\text{ KB}$ discretization bins, $W = 120,000$ units, requiring $120\text{ MB}$ DP tables and $> 500\text{ ms}$ runtime.
  - With $50\text{ KB}$ discretization bins, $W = 2,400$ units, requiring $< 2.5\text{ MB}$ DP tables and completing in **$17.17\text{ ms}$**.
- **Accuracy Preservation**: Empirical validation against the exact branch-and-bound solver on 50 toy instances confirmed that $10\text{--}50\text{ KB}$ bins incur only **$0.42\%$ mean optimality gap** while operating $30\times$ faster than fine-grained tables.

---

## 3. Flight Software Architecture Recommendations

For future flight qualification on embedded satellite hardware (e.g., Unibap SpaceCloud, Vorago, or Xilinx Zynq UltraScale+ MPSoC):
1. **Separation of Pipelines**:
   - Real-time image ingestion (Stages 1--4) runs asynchronously as frames arrive from the sensor payload.
   - Batch scheduling (Stages 6--8) runs synchronously $60\text{ seconds}$ prior to Loss-Of-Signal (LOS) / Acquisition-Of-Signal (AOS) transitions.
2. **Deterministic Memory Allocation**:
   - Pre-allocate static DP buffers for knapsack evaluation ($2500 \times 1000$ uint32 matrix) to eliminate dynamic heap allocation during flight operations.
3. **Graceful Degrade**:
   - If pass preparation latency exceeds $1000\text{ ms}$, the system automatically falls back from RA-HALO Knapsack to RA-HALO Greedy, preserving $> 96\%$ of utility with sub-millisecond execution.
