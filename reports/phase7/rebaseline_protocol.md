# Phase 2 Re-Baseline Protocol & Pre-Declaration

**Note on Provenance**: This document formalizes the experimental pre-declaration for the Phase 2 re-baseline (executed on `N = 20` paired seeds at commit `a584362` using the legacy `decay_rates` pipeline prior to Phase 3's `ScenarioRegistry` refactor), with results recorded in [rebaseline.md](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/reports/phase7/rebaseline.md).

---

## 1. Pre-Declared Experimental Parameters

- **Variants (`utility_model.covered_area_base_score`)**:
  - Variant `(a)`: `0.05` (current `config.yaml` clamp, kept unchanged in `config.yaml`)
  - Variant `(b)`: `0.20` (non-expiring clamp at capture time)
- **Reporting Policy**: Both variants `{0.05, 0.20}` are executed and reported side-by-side with **no post-hoc selection**.
- **Seeds**: `N = 20` paired pseudorandom seeds (`42..61`).
- **Pre-Declared Metrics**:
  1. `utility_per_pass`
  2. `stale_fraction`
  3. `event_recall`
  4. `deadline_miss_rate`
  5. `bytes_wasted_mb`
- **Expiry Boundary Rule (`expiry_inclusive=False`)**: Prune iff $U_i(t_{\text{next}}) < \theta - 10^{-12}$ ($\theta = 0.15$). Verified by:
  - `tests/test_utility.py::test_expiry_threshold_boundary_lt_vs_le`
  - `tests/test_alerts.py::test_covered_area_ablation_and_alt001_edge_case`

---

## 2. Covered-Area Design-Intent Criterion

**Design-Intent Criterion**: Covered historical frames in an alerted region should be *deprioritized*, not immediately *deleted* at capture time:
$$\text{base\_covered} \cdot A \ge \theta \quad \text{at capture time (age } = 0\text{), where } \theta = 0.15$$

Evaluation for the two scenario alerts configured in `config.yaml`:

| Variant (`base_covered`) | `ALT-001` (`A = 3.0`, fire) | `ALT-002` (`A = 2.2`, flood) | Unboosted (`A = 1.0`) | Satisfies Design-Intent Criterion? |
| :--- | :--- | :--- | :--- | :--- |
| **(a) `0.05`** | `0.05 * 3.0 = 0.15` (sits exactly on $\theta$ at age `0`; falls $< \theta$ for any `age > 0` under $\lambda = 1.0$) | `0.05 * 2.2 = 0.11 < 0.15` (**fails** even at capture -> always pruned) | `0.05 < 0.15` (**fails**) | **NO** (fails `ALT-002` at capture and `ALT-001` for any positive age) |
| **(b) `0.20`** | `0.20 * 3.0 = 0.60 >= 0.15` (**satisfies**) | `0.20 * 2.2 = 0.44 >= 0.15` (**satisfies**) | `0.20 >= 0.15` (**satisfies**) | **YES** (deprioritized relative to un-covered frames without immediate capture-time pruning) |
