# Phase 4 Leakage Checks & Information Barrier Audit

**Project**: HALO / RA-HALO  
**Date**: October 2026  
**Artifact**: `reports/phase4/leakage_checks.md`  

---

## 1. Information Barrier Specification

To ensure scientific validity and guard against artificial optimization advantage, a strict information barrier is enforced between the **ground-truth physical simulation environment** and the **onboard scheduling algorithms**.

An algorithm is considered to exhibit **information leakage** if it conditions its decisions on:
1. Realized stochastic channel events before they occur (e.g., actual rain fade attenuation or lock loss).
2. Future image arrivals, future image sizes, or future utility values.
3. Future ground-truth alert triggers before the ground station issues an alert.
4. Held-out test image features during model training or hyperparameter tuning.

```
+---------------------------------------------------------------------------------+
|                       SIMULATION GROUND TRUTH (Environment)                     |
| - Exact weather conditions & rain fade realization: xi_t ~ Gamma(k, theta)      |
| - Channel lock-loss realization: Bernoulli(p_loss)                             |
| - Future image generation & capture timestamps: t_capture > t_now               |
| - Future disaster events: t_event > t_now                                       |
+---------------------------------------------------------------------------------+
                                       |
                                       | STRICT BARRIER (Enforced via APIs)
                                       v
+---------------------------------------------------------------------------------+
|                         ONBOARD SCHEDULER (Agent / Policy)                      |
| Allowed Inputs:                                                                 |
| 1. Current onboard storage state: S_t = { (img_i, t_i, s_i, B_i, ...) }         |
| 2. Current simulation clock: t_now                                              |
| 3. Alerts logged up to t_now: Alerts_{<= t_now}                                 |
| 4. Prior contact ephemeris & statistical priors:                                |
|    - Nominal duration T_pass, nominal rate R_nom                                 |
|    - Statistical availability prior: p_avail                                    |
|    - Statistical channel attenuation factor: eta_rain                           |
+---------------------------------------------------------------------------------+
```

---

## 2. Source Code Verification of Information Barriers

### 2.1 Contact Model vs. Realized Downlink (`src/contact_model.py` & `src/baselines.py`)
- **Inspection**:
  - In `src/contact_model.py`, `ContactOpportunity` defines two distinct methods:
    1. `effective_capacity_bytes`: Returns the **realized downlink capacity** for the physical transmission step by sampling stochastic fade $\xi$ and checking $U > p_{\text{loss}}$.
    2. `expected_capacity_bytes`: Returns the **prior expectation** $\mathbb{E}[C] = T_{\text{eff}} \cdot R_{\text{nom}} \cdot \eta_{\text{rain}} \cdot p_{\text{avail}} \cdot (1 - p_{\text{loss}})$.
  - Schedulers (`halo_greedy`, `halo_knapsack`, `ra_halo_greedy`, `ra_halo_knapsack`) only receive contact parameters or prior expected capacity to formulate the knapsack capacity $W_k$ or downlinking order.
  - The actual byte transmission loop in `simulate_mission_execution()` consumes the realization. If a pass suffers unexpected lock loss or rain fade, the simulator cuts off transmission mid-pass; un-transmitted bytes remain in satellite storage or expire.
- **Verification Result**: **PASS**. Schedulers have zero access to the random seed or realizations of the contact channel.

### 2.2 Alert Arrival Real-Time Barrier (`src/baselines.py`)
- **Inspection**:
  - Alerts are stamped with `trigger_time` in the scenario generator (`src/scenarios.py`).
  - In `simulate_mission_execution()`, the alert check:
    ```python
    active_alerts = [a for a in scenario.alerts if a.trigger_time <= current_time]
    ```
    strictly filters out any alerts whose `trigger_time > current_time`.
  - Tile priority boosts $B_i$ are only applied after the alert has officially arrived onboard.
- **Verification Result**: **PASS**. No future alert awareness exists in any baseline or RA-HALO policy.

### 2.3 Image Arrival & Discovery Barrier
- **Inspection**:
  - Images arrive according to the mission timeline. Schedulers only evaluate images currently present in the onboard storage queue (`storage_queue`).
  - Images captured at future orbit positions do not exist in the queue at scheduling time $t$.
- **Verification Result**: **PASS**. No lookahead or future arrival buffering exists.

### 2.4 Machine Learning Dataset Separation (`src/dataset_eurosat.py` & `src/scorer.py`)
- **Inspection**:
  - Image dataset is partitioned into an $80\%$ training split and a $20\%$ held-out test split using a deterministic seed (`seed=42`).
  - Preprocessing parameters ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$) and INT8 dynamic quantization calibration are strictly confined to the training partition.
  - Evaluation of accuracy, precision, and recall is conducted on the held-out test split.
- **Verification Result**: **PASS**. Strict split isolation maintained.

---

## 3. Summary of Compliance

| Audit Item | Potential Leakage Vector | Protection Mechanism | Status |
| :--- | :--- | :--- | :---: |
| Channel realization | Scheduler knows exact stochastic fade before transmission | Separate `expected_capacity_bytes()` vs `effective_capacity_bytes()` | **VERIFIED** |
| Future alerts | Scheduler prioritizes tiles before emergency alert arrives | Explicit timeline filter `trigger_time <= current_time` | **VERIFIED** |
| Future captures | Scheduler reserves storage/bandwidth for future uncaptured frames | Queue contains only currently acquired images | **VERIFIED** |
| Classifier leakage | Feature normalization or weight calibration uses test split | 80/20 train/test deterministic partition | **VERIFIED** |
