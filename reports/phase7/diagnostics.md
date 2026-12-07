# Phase 7 Part B Diagnostics Report (Report Only — No Silent Fixes)

This document records exact code-level and simulation diagnostics across the HALO / RA-HALO pipeline without silently altering scheduling behavior.

---

## B.1 Do Seeds Change the Image Stream in Deterministic Scenarios?

**YES.** In [src/stream.py](file:///C:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/stream.py#L99-L255), `ImageStreamGenerator` initializes `np.random.RandomState(self.seed)` per seed, randomizing tile class assignments, synthetic patch noise/textures, cloud/blank probabilities, and frame byte sizes (`seed 42` vs `seed 43` on `nominal`: `1,713 / 1,920` label differences and `1,920 / 1,920` byte-size differences).

Consequently, per-seed delivered utility varies substantially across seeds `42..61` (`N = 20`) in all deterministic scenarios (`results/raw/phase5_raw_trials.csv`):

| Deterministic Scenario | `fifo` Utility Mean | `fifo` Per-Seed SD | `halo_knapsack` Utility Mean | `halo_knapsack` Per-Seed SD |
| :--- | :---: | :---: | :---: | :---: |
| `nominal` | 11.812335 | **0.669751** | 12.113140 | **1.782745** |
| `storage_pressure_high` | 15.370425 | **0.821150** | 12.113140 | **1.782745** |
| `storage_pressure_low` | 11.814775 | **0.670651** | 12.113140 | **1.782745** |
| `infrequent_contacts` | 22.308610 | **1.180870** | 20.681735 | **3.249827** |
| `high_workload_burst` | 8.020395 | **0.458053** | 16.037480 | **2.003588** |

**Why paired difference SD = `0.0000` for `ra_halo_knapsack - halo_knapsack` in `nominal`**: Each seed generates an identical paired stream for both policies, and with deterministic link probabilities (`p_avail = p_tx = 1.0`, `eta = 1.0`), both schedulers select the exact same items on every seed. Additionally, `storage_pressure_high` (`100 MB`) and `storage_pressure_low` (`2000 MB`) exceed the maximum queue peak (`70.91 MB`) in `nominal`, producing identical `halo_knapsack` (`12.113140`, SD `1.782745`) and smart-baseline trajectories.

---

## B.2 Per-Stage Drop Counters & Why `event_recall = 49.58%` Was Identical in `nominal`

Added explicit covered-area vs uncovered expiry prune tracking to [src/metrics.py](file:///C:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/metrics.py#L61-L97) and [src/baselines.py](file:///C:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/baselines.py#L196-L476):
- `drops_quality` (Stage 2 cloud/blur/exposure/blank)
- `drops_dedup` (Stage 3 MAE duplicate check)
- `pruned_covered_area` (Stage 6a/6b prunes where `item.is_covered == True`)
- `pruned_expiry_uncovered` (Stage 6a/6b prunes where `item.is_covered == False`)
- `pruned_expiry` (`pruned_covered_area + pruned_expiry_uncovered`)
- `evicted_storage` (Stage 8 capacity evictions)

### 20-Seed Mean Per-Stage Counts in `nominal` (Current Post-Phase-3 Code, Seeds `42..61`, `1,920` Generated Frames)

#### Variant (a): `covered_area_base_score = 0.05`

| Method | `drops_quality` | `drops_dedup` | `pruned_covered_area` | `pruned_expiry_uncovered` | `pruned_expiry_total` | `evicted_storage` | `delivered` | `event_recall` (%) | `utility_per_pass` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fifo` | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 184.65 | 1272.3 | 27.34 | 11.22 |
| `random` | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 184.30 | 1274.8 | 39.11 | 17.10 |
| `classifier_only` | 220.05 | 856.7 | 0.0 | 0.0 | 0.0 | 0.00 | 829.6 | 95.51 | 14.58 |
| `freshness_only` | 220.05 | 856.7 | 0.0 | 244.5 | 244.5 | 0.00 | 585.1 | 93.50 | 12.83 |
| `utility_only` | 220.05 | 856.7 | 0.0 | 0.0 | 0.0 | 0.00 | 829.6 | 95.56 | 14.73 |
| `edf` | 220.05 | 856.7 | **39.0** | 244.5 | 283.5 | 0.00 | **546.1** | **57.06** | 9.42 |
| `halo_greedy` | 220.05 | 856.7 | **39.0** | 244.5 | 283.5 | 0.00 | **546.1** | **57.06** | 9.56 |
| `halo_knapsack` | 220.05 | 856.7 | **39.0** | 244.5 | 283.5 | 0.00 | **546.1** | **57.06** | 10.23 |
| `ra_halo_greedy` | 220.05 | 856.7 | **39.0** | 244.5 | 283.5 | 0.00 | **546.1** | **57.06** | 9.46 |
| `ra_halo_knapsack` | 220.05 | 856.7 | **39.0** | 244.5 | 283.5 | 0.00 | **546.1** | **57.06** | 10.23 |

*(Note on Phase 2 `49.58%` vs current `57.06%`: Phase 2 `a584362` ran before Phase 3 replaced `sum_k(p_k * w_k)` with `ScenarioRegistry` multi-label `m_i = max_k(p_k * w_k)` and alias rules in [src/scenarios_registry.py](file:///C:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/scenarios_registry.py#L120-L183), shifting utility/recall slightly from `12.113 / 49.58%` to `10.23 / 57.06%`.)*

### Explanation of Identical `event_recall` Across `edf`, `halo_*`, and `ra_halo_*`
1. All five methods run with `enable_alerts = True`, `enable_expiry = True`, and identical upstream filters (`drops_quality = 220.05`, `drops_dedup = 856.7`).
2. When `ALT-001` (`TILE-04` fire, `A=3.0`) and `ALT-002` (`TILE-11` flood, `A=2.2`) are active, [src/alerts.py](file:///C:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/alerts.py#L151-L157) clamps all earlier frames on alerted tiles to `covered_area_base_score = 0.05`. Stage 6a immediately prunes **39.0** covered event frames per seed before scheduling runs (`0.05 * 2.2 = 0.11 < 0.15`, and `0.05 * 3.0 * e^{-dt} < 0.15` for `dt > 0`).
3. After pruning, remaining queue demand per pass sits well below the `80.0 MB/pass` downlink budget (on seed 42, max per-pass downlinked volume is `32.36 MB <= 80.0 MB`), and `evicted_storage = 0`. Therefore, **all five methods transmit the exact same set of `546.1` surviving images** (`seed 42`: `set equal = True`, `366` images each) and achieve identical `event_recall`.
4. **Order-Dependent Evaluator Artifact (`halo_greedy` `6.9268` vs `halo_knapsack` `7.1712` on seed 42)**: Even with the exact same `366`-image transmitted set (`set equal = True`, `max_pass_mb = 32.36 MB <= 80.0 MB`), `utility_per_pass` differs because [GroundStationEvaluator.evaluate_delivery](file:///C:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/baselines.py#L73-L90) mutates `self.last_received_pixels[tile]` sequentially in `selected_items` list order (`baselines.py:447`): `greedy_schedule` orders by descending `score_per_byte`, whereas `knapsack_schedule` backtracks from `n -> 1` (newest-first).

---

## B.3 What `freshness_only` Implements & Why It Equals `ra_halo_knapsack` in `nominal` Under `covered_area = 0.20`

In [src/baselines.py](file:///C:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/baselines.py#L183-L383), `freshness_only` sets:
- `enable_quality = True`, `enable_dedup = True`, `enable_expiry = True`, `enable_decay = True`
- **`enable_alerts = False`** (disables alert boosts AND skips covered-area clamping to `covered_area_base_score`)
- **`enable_aging = False`**
- Scheduler policy: sorts `queue.items` descending by capture timestamp (`key=lambda it: it.image.timestamp, reverse=True`, i.e., **LIFO / newest-first** greedy fit into `budget_d`).

#### Variant (b): `covered_area_base_score = 0.20` (20-Seed Mean in `nominal`)

| Method | `pruned_covered_area` | `pruned_expiry_uncovered` | `delivered` | `event_recall` (%) | `utility_per_pass` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `freshness_only` | 0.0 | 244.5 | 585.1 | 93.50 | **12.83** |
| `halo_knapsack` | 0.0 | 244.5 | 585.1 | 93.50 | **12.83** |
| `ra_halo_knapsack` | 0.0 | 244.5 | 585.1 | 93.50 | **12.83** |
| `halo_greedy` | 0.0 | 244.5 | 585.1 | 93.50 | 12.16 |
| `ra_halo_greedy` | 0.0 | 244.5 | 585.1 | 93.50 | 12.06 |
| `edf` | 0.0 | 244.5 | 585.1 | 93.50 | 12.04 |

**Exact Reason `freshness_only == ra_halo_knapsack` on `nominal` at `0.20`**:
1. At `covered_area_base_score = 0.20`, covered frames have initial utility `0.20 * 3.0 = 0.60 >= 0.15` (`ALT-001`) and `0.20 * 2.2 = 0.44 >= 0.15` (`ALT-002`), reducing `pruned_covered_area` from `39.0` to **`0.0`**. Both methods drop the exact same `220.05` quality, `856.7` dedup, and `244.5` uncovered expiry items.
2. All `585.1` surviving items easily fit within `80.0 MB/pass` (seed 42: `max per-pass downlinked MB = 33.64 MB`, `peak storage = 65.15 MB`), so every item in the queue at pass time is downlinked by both methods (`seed 42`: `405` images, `Set equality = True`, `symmetric diff = 0`).
3. Because `UtilityQueue` appends captures chronologically and `knapsack_schedule` ([src/scheduler.py](file:///C:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/scheduler.py#L94-L98)) backtracks from `i = n` down to `1`, **`ra_halo_knapsack` emits `selected_items` in the exact same reverse-chronological (newest-first) order as `freshness_only`** (`order equal = True` on seed 42). Hence `GroundStationEvaluator` produces identical utility (`9.76980150000704` vs `9.76980150000704` on seed 42; 20-seed mean `12.83` vs `12.83`).

---

## B.4 Storage Capacity Eviction Threshold & `storage_eviction_stress` Log

Across `results/raw/phase5_raw_trials.csv` (`500 MB` capacity, 20 seeds `42..61`), `ra_halo_knapsack` peak queue storage was:
- `nominal` / `storage_pressure_high` / `storage_pressure_low`: `59.71 – 70.91 MB` (`evicted_storage = 0` at both `500 MB` and `100 MB`)
- `intermittent_downlink`: `77.49 – 241.91 MB` (`evicted_storage = 0` at `500 MB`)
- `adverse_space_weather`: `107.79 – 379.45 MB` (`evicted_storage = 0` at `500 MB`)
- `high_workload_burst`: `97.26 – 105.37 MB` (`evicted_storage = 0` at `500 MB`)

### Capacity Sweep on Seed `42` (Current Post-Phase-3 Code)
First RA-HALO eviction thresholds observed (`cap=80.0 -> 0` for `nominal`/`intermittent`, first non-zero below `peak_storage`):

| Scenario | Capacity Where First Eviction Observed | `evicted_storage` (`ra_kp` / `ra_gr` / `no_risk_ev`) | At `30.0 MB` (`ra_kp` / `ra_gr` / `no_risk_ev`) |
| :--- | :---: | :---: | :---: |
| `nominal` (`peak = 65.15 MB`) | `65.0 MB` (`80.0 MB -> 0`) | `1 / 1 / 1` | `378 / 378 / 367` |
| `intermittent_downlink` (`peak = 76.92 MB`) | `65.0 MB` (`80.0 MB -> 0`) | `19 / 19 / 19` | `426 / 426 / 414` |
| `adverse_space_weather` | `<= 100.0 MB` (already `40` at `100 MB`) | `40 / 39 / 41` | `536 / 536 / 526` |
| `high_workload_burst` | `<= 100.0 MB` (already `4` at `100 MB`) | `4 / 4 / 4` | `718 / 718 / 711` |

### New Eviction-Forcing Scenario: `storage_eviction_stress` (`30.0 MB` + Intermittent Link)

Added `"storage_eviction_stress"` to [src/scenarios.py](file:///C:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/scenarios.py#L90-L102). Logged 5-seed mean (`seeds 42..46`, [eviction_stress_log.csv](file:///C:/Users/kanha/OneDrive/Documents/Desktop/HALO/results/processed/eviction_stress_log.csv)):

| Method | `evicted_storage` | `pruned_covered_area` | `pruned_expiry_uncovered` | `images_delivered` | `event_recall` | `utility_per_pass` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fifo` | 1528.8 | 0.0 | 0.0 | 372.2 | 0.1402 | 4.7152 |
| `random` | 1528.6 | 0.0 | 0.0 | 372.4 | 0.1420 | 4.7426 |
| `freshness_only` | 462.6 | 0.0 | 34.8 | 343.4 | 0.8037 | 8.3876 |
| `halo_greedy` | 457.6 | 38.6 | 23.0 | 321.6 | 0.4430 | 5.9389 |
| `halo_knapsack` | 458.0 | 38.4 | 23.0 | 321.4 | 0.4411 | 6.0825 |
| `ra_halo_greedy` | **462.2** | 40.4 | 20.6 | 317.6 | 0.4374 | 5.8404 |
| `ra_halo_knapsack` | **462.4** | 40.4 | 20.6 | 317.4 | 0.4355 | 6.0400 |
| `ra_halo_no_risk_eviction` | **457.8** | 38.6 | 23.0 | 321.4 | 0.4430 | 5.8989 |

*(Negative finding in this 5-seed diagnostic log: when `storage_eviction_stress` forces ~460 evictions at `30 MB`, `ra_halo_greedy` (`5.8404`) and `ra_halo_knapsack` (`6.0400`) score slightly lower on mean utility and event recall than `ra_halo_no_risk_eviction` (`5.8989`) and `halo_knapsack` (`6.0825`).)*
