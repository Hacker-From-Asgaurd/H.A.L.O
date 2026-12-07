"""Execute Pre-Registered Protocol v2 on fresh disjoint seeds (2001..2020)."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.baselines import SimulationRunner
from src.scenarios import build_scenario_config
from src.stream import generate_image_stream

PROTOCOL_V2_SEEDS = list(range(2001, 2021))
PROTOCOL_V2_SCENARIOS = ["adverse_space_weather", "intermittent_downlink"]
PROTOCOL_V2_METHODS = ["freshness_only", "halo_knapsack", "ra_halo_knapsack"]

VARIANTS = [
    {"variant_id": "primary_cov020", "covered_area_base_score": 0.20, "covered_area_score_only": False},
    {"variant_id": "secondary_cov005", "covered_area_base_score": 0.05, "covered_area_score_only": False},
    {"variant_id": "optional_score_only_cov005", "covered_area_base_score": 0.05, "covered_area_score_only": True},
]


def _holm_bonferroni(pvals: List[float]) -> List[float]:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for r, idx in enumerate(order):
        val = min(1.0, (m - r) * p[idx])
        val = max(prev, val)
        adj[idx] = val
        prev = val
    return [float(x) for x in adj]


def _run_seed_bundle(task: Tuple[str, int]) -> List[Dict[str, Any]]:
    """Run all 3 variants x 3 methods for a single (scenario_id, seed), reusing scored stream."""
    torch.set_num_threads(1)
    scen_id, seed = task

    base_cfg = build_scenario_config(scen_id)
    stream = generate_image_stream(base_cfg, seed=seed)

    # Pre-populate scorer_probs once on stream using default runner
    rows: List[Dict[str, Any]] = []
    for var in VARIANTS:
        cfg = build_scenario_config(scen_id)
        cfg.utility_model.covered_area_base_score = var["covered_area_base_score"]
        runner = SimulationRunner(cfg)
        for method in PROTOCOL_V2_METHODS:
            met, _, _ = runner.run(
                method=method,
                seed=seed,
                stream=stream,
                scheduler_only_identical_pipeline=True,
                covered_area_score_only=var["covered_area_score_only"],
            )
            d = met.to_dict()
            d["scenario_id"] = scen_id
            d["variant_id"] = var["variant_id"]
            d["covered_area_base_score"] = var["covered_area_base_score"]
            d["covered_area_score_only"] = var["covered_area_score_only"]
            rows.append(d)
    return rows


def main() -> None:
    os.makedirs("results/processed", exist_ok=True)
    tasks = [(sc, sd) for sc in PROTOCOL_V2_SCENARIOS for sd in PROTOCOL_V2_SEEDS]
    max_workers = min(8, max(1, os.cpu_count() or 4))
    print(f"Protocol v2: running {len(tasks)} (scenario, seed) bundles ({len(tasks) * 9} simulations) with {max_workers} workers...")

    all_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_seed_bundle, t) for t in tasks]
        for fut in as_completed(futures):
            all_rows.extend(fut.result())

    df = pd.DataFrame(all_rows).sort_values(["variant_id", "scenario_id", "seed", "method"]).reset_index(drop=True)
    raw_path = Path("results/processed/protocol_v2_raw.csv")
    df.to_csv(raw_path, index=False)

    # Summary table per variant x scenario x method
    summary = (
        df.groupby(["variant_id", "scenario_id", "method"], sort=False)
        .agg(
            n=("seed", "count"),
            utility_mean=("utility_per_pass", "mean"),
            utility_sd=("utility_per_pass", "std"),
            stale_pct_mean=("stale_fraction", lambda s: float(np.mean(s) * 100.0)),
            bytes_wasted_mb_mean=("bytes_wasted_mb", "mean"),
            event_recall_pct_mean=("event_recall", lambda s: float(np.mean(s) * 100.0)),
            deadline_miss_pct_mean=("deadline_miss_rate", lambda s: float(np.mean(s) * 100.0)),
            drops_quality_mean=("drops_quality", "mean"),
            drops_dedup_mean=("drops_dedup", "mean"),
            pruned_covered_area_mean=("pruned_covered_area", "mean"),
            pruned_expiry_uncovered_mean=("pruned_expiry_uncovered", "mean"),
            evicted_storage_mean=("evicted_storage", "mean"),
        )
        .reset_index()
    )
    summary.to_csv("results/processed/protocol_v2_summary.csv", index=False)

    # Paired hypothesis tests per variant (4-test family per variant)
    pairs = [
        ("adverse_space_weather", "ra_halo_knapsack", "halo_knapsack"),
        ("adverse_space_weather", "ra_halo_knapsack", "freshness_only"),
        ("intermittent_downlink", "ra_halo_knapsack", "halo_knapsack"),
        ("intermittent_downlink", "ra_halo_knapsack", "freshness_only"),
    ]
    test_rows: List[Dict[str, Any]] = []
    for var in VARIANTS:
        vid = var["variant_id"]
        sub_v = df[df["variant_id"] == vid]
        pvals_for_holm: List[float] = []
        temp_rows: List[Dict[str, Any]] = []
        for sc, ma, mb in pairs:
            sa = sub_v[(sub_v.scenario_id == sc) & (sub_v.method == ma)].sort_values("seed")["utility_per_pass"].values
            sb = sub_v[(sub_v.scenario_id == sc) & (sub_v.method == mb)].sort_values("seed")["utility_per_pass"].values
            diff = sa - sb
            n = len(diff)
            mean_d = float(np.mean(diff))
            sd_d = float(np.std(diff, ddof=1))
            se_d = sd_d / np.sqrt(n)
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            ci_low = mean_d - t_crit * se_d
            ci_high = mean_d + t_crit * se_d
            if sd_d > 1e-12:
                cohen_d = mean_d / sd_d
                t_stat, p_raw = stats.ttest_rel(sa, sb)
                t_stat, p_raw = float(t_stat), float(p_raw)
                _, p_wil = stats.wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
                p_wil = float(p_wil)
            else:
                cohen_d = 0.0
                t_stat = 0.0
                p_raw = 1.0
                p_wil = 1.0
            pvals_for_holm.append(p_raw)
            temp_rows.append({
                "variant_id": vid,
                "scenario_id": sc,
                "comparison": f"{ma} vs {mb}",
                "n": n,
                "mean_diff": mean_d,
                "diff_sd": sd_d,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "cohen_d": cohen_d,
                "t_stat": t_stat,
                "p_raw": p_raw,
                "p_wilcoxon": p_wil,
            })
        p_holm = _holm_bonferroni(pvals_for_holm)
        for r, ph in zip(temp_rows, p_holm):
            r["p_holm"] = ph
            test_rows.append(r)

    tests_df = pd.DataFrame(test_rows)
    tests_df.to_csv("results/processed/protocol_v2_tests.csv", index=False)
    print("\nProtocol v2 Paired Hypothesis Tests:")
    print(tests_df.to_string(index=False))


if __name__ == "__main__":
    main()
