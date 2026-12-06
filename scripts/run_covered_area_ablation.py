"""Run covered_area_base_score ablation (0.05 vs 0.20) across N=20 paired seeds."""

from __future__ import annotations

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


def _run_worker(task: Tuple[str, int, float, List[str]]) -> List[Dict[str, Any]]:
    torch.set_num_threads(1)
    scen_id, seed, cov_score, methods = task
    cfg = build_scenario_config(scen_id)
    cfg.utility_model.covered_area_base_score = cov_score
    runner = SimulationRunner(cfg)
    stream = generate_image_stream(cfg, seed=seed)
    rows: List[Dict[str, Any]] = []
    for method in methods:
        met, _, _ = runner.run(method=method, seed=seed, stream=stream)
        row = met.to_dict()
        row["scenario_id"] = scen_id
        row["covered_area_base_score"] = cov_score
        rows.append(row)
    return rows


def main() -> None:
    scenarios = [
        "nominal",
        "intermittent_downlink",
        "adverse_space_weather",
        "high_workload_burst",
    ]
    methods = ["halo_greedy", "halo_knapsack", "ra_halo_greedy", "ra_halo_knapsack"]
    seeds = list(range(42, 62))
    tasks = [(sc, s, 0.20, methods) for sc in scenarios for s in seeds]

    all_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_run_worker, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futures), 1):
            all_rows.extend(fut.result())
            if idx % 16 == 0 or idx == len(tasks):
                print(f"Completed {idx}/{len(tasks)} tasks", flush=True)

    df_020 = pd.DataFrame(all_rows)
    out_raw = project_root / "results/processed/covered_area_ablation_020.csv"
    out_raw.parent.mkdir(parents=True, exist_ok=True)
    df_020.to_csv(out_raw, index=False)

    df_005 = pd.read_csv(project_root / "results/raw/phase5_raw_trials.csv")
    df_005 = df_005[df_005["scenario_id"].isin(scenarios) & df_005["method"].isin(methods)].copy()
    df_005["covered_area_base_score"] = 0.05

    combined = pd.concat([df_005, df_020], ignore_index=True)
    summary = (
        combined.groupby(["covered_area_base_score", "scenario_id", "method"])[
            ["utility_per_pass", "stale_fraction", "bytes_wasted_mb", "event_recall", "deadline_miss_rate"]
        ]
        .mean()
        .reset_index()
    )
    summary["stale_pct"] = (summary["stale_fraction"] * 100.0).round(2)
    summary["event_recall_pct"] = (summary["event_recall"] * 100.0).round(2)
    summary["miss_pct"] = (summary["deadline_miss_rate"] * 100.0).round(2)
    summary["utility_per_pass"] = summary["utility_per_pass"].round(4)
    summary["bytes_wasted_mb"] = summary["bytes_wasted_mb"].round(2)
    out_sum = project_root / "results/processed/covered_area_ablation_summary.csv"
    summary.to_csv(out_sum, index=False)

    # Paired test ra_halo_knapsack vs halo_knapsack under 0.20
    pair_rows = []
    for sc in scenarios:
        s_ra = df_020[(df_020["scenario_id"] == sc) & (df_020["method"] == "ra_halo_knapsack")].sort_values("seed")
        s_ha = df_020[(df_020["scenario_id"] == sc) & (df_020["method"] == "halo_knapsack")].sort_values("seed")
        diffs = s_ra["utility_per_pass"].to_numpy() - s_ha["utility_per_pass"].to_numpy()
        mean_d = float(np.mean(diffs))
        std_d = float(np.std(diffs, ddof=1))
        d_val = mean_d / std_d if std_d > 1e-9 else 0.0
        t_res = stats.ttest_rel(s_ra["utility_per_pass"].to_numpy(), s_ha["utility_per_pass"].to_numpy())
        pair_rows.append({
            "scenario_id": sc,
            "mean_diff": round(mean_d, 4),
            "cohen_d": round(d_val, 3),
            "t_stat": round(float(t_res.statistic), 3) if not np.isnan(t_res.statistic) else 0.0,
            "p_value_t": float(t_res.pvalue) if not np.isnan(t_res.pvalue) else 1.0,
        })
    df_pair = pd.DataFrame(pair_rows)
    df_pair.to_csv(project_root / "results/processed/covered_area_ablation_020_paired.csv", index=False)
    print(summary[["covered_area_base_score", "scenario_id", "method", "utility_per_pass", "stale_pct", "bytes_wasted_mb", "event_recall_pct"]].to_string(index=False))
    print("\nPaired tests (0.20):")
    print(df_pair.to_string(index=False))


if __name__ == "__main__":
    main()
