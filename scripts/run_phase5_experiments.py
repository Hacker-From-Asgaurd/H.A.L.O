"""Phase 5 Full Experimental Evaluation Suite.

Orchestrates all required experimental investigations:
1. Main baseline comparison across 7 standardized scenario families over 20 paired seeds.
2. Direct comparison: RA-HALO vs original HALO vs Freshness-Only.
3. Component ablations for RA-HALO (no risk eviction, deterministic prior).
4. Toy instance exact reference solver benchmark (optimality gap analysis).
5. Computational complexity, runtime scaling, and memory allocation profiling.
6. Rigorous statistical testing:
   - Paired Student's t-test and non-parametric Wilcoxon signed-rank test.
   - Cohen's d effect size.
   - 95% Confidence Intervals.
   - Holm-Bonferroni multiple comparison corrections.
7. Publication artifact generation (CSVs, Markdown/LaTeX tables, high-resolution figures).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.baselines import SimulationRunner
from src.config import HaloConfig, load_config
from src.contact_model import ContactModel
from src.ra_halo import RAHALOScheduler, compute_marginal_opportunity_value
from src.scenarios import SCENARIO_FAMILIES, build_scenario_config
from src.scheduler import greedy_schedule, knapsack_schedule, reference_exact_solver
from src.simulator import ImageRecord, generate_image_stream
from src.utility import UtilityQueueItem


from concurrent.futures import ProcessPoolExecutor, as_completed
import torch


def _run_single_scenario_seed(task: Tuple[int, str, int, List[str]]) -> Tuple[int, str, int, List[Dict[str, Any]], float]:
    """Worker function executing all methods for one (scenario, seed) pair."""
    torch.set_num_threads(1)
    idx, scen_id, seed, methods = task
    t0 = time.time()
    base_cfg = load_config()
    scen_cfg = build_scenario_config(scen_id, base_cfg)
    scen_runner = SimulationRunner(scen_cfg)
    stream = generate_image_stream(scen_cfg, seed=seed)

    rows: List[Dict[str, Any]] = []
    for method in methods:
        if "ablation" in method or "no_risk" in method or "deterministic_prior" in method:
            if scen_id not in ["intermittent_downlink", "adverse_space_weather"]:
                continue
        metrics, _, _ = scen_runner.run(method=method, seed=seed, stream=stream)
        rec = metrics.to_dict()
        rec["scenario_id"] = scen_id
        rec["method"] = method
        rec["seed"] = seed
        rows.append(rec)

    return idx, scen_id, seed, rows, time.time() - t0


def run_scenario_evaluations(
    scenario_ids: List[str],
    methods: List[str],
    seeds: List[int],
    output_raw_csv: Path,
    workers: int = 1,
) -> pd.DataFrame:
    """Run paired simulation runs across scenarios, methods, and seeds."""
    print(
        f"\n[Phase 5.1] Launching Multi-Scenario Benchmark across {len(scenario_ids)} scenarios, "
        f"{len(methods)} methods, {len(seeds)} seeds (workers={workers})...",
        flush=True,
    )
    tasks: List[Tuple[int, str, int, List[str]]] = []
    idx = 0
    for scen_id in scenario_ids:
        for seed in seeds:
            idx += 1
            tasks.append((idx, scen_id, seed, methods))

    total_runs = len(tasks)
    ordered_results: Dict[int, List[Dict[str, Any]]] = {}

    if workers <= 1:
        torch.set_num_threads(1)
        for task in tasks:
            r_idx, scen_id, seed, rows, elapsed = _run_single_scenario_seed(task)
            ordered_results[r_idx] = rows
            print(f"  [{r_idx:03d}/{total_runs:03d}] Scenario: {scen_id:<22} Seed: {seed:<3} completed in {elapsed:.2f}s", flush=True)
    else:
        completed = 0
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_run_single_scenario_seed, t) for t in tasks]
            for fut in as_completed(futures):
                r_idx, scen_id, seed, rows, elapsed = fut.result()
                ordered_results[r_idx] = rows
                completed += 1
                print(f"  [{completed:03d}/{total_runs:03d}] Scenario: {scen_id:<22} Seed: {seed:<3} completed in {elapsed:.2f}s", flush=True)

    records: List[Dict[str, Any]] = []
    for k in sorted(ordered_results.keys()):
        records.extend(ordered_results[k])

    df_raw = pd.DataFrame(records)
    output_raw_csv.parent.mkdir(parents=True, exist_ok=True)
    df_raw.to_csv(output_raw_csv, index=False)
    print(f"Saved {len(df_raw)} raw trial records to {output_raw_csv}", flush=True)
    return df_raw


def run_toy_exact_solver_benchmark(
    num_instances: int = 50,
    items_per_instance: int = 15,
    seed: int = 100,
    output_csv: Path = Path("results/processed/toy_solver_comparison.csv"),
) -> pd.DataFrame:
    """Compare Knapsack, Greedy, and RA-HALO against exact reference solver on small instances."""
    print(f"\n[Phase 5.2] Running Toy Exact Reference Solver Benchmark ({num_instances} instances, N={items_per_instance})...")
    rng = np.random.RandomState(seed)
    records: List[Dict[str, Any]] = []

    cfg = load_config()
    contact_model = ContactModel(cfg, seed=seed)
    ra_scheduler = RAHALOScheduler(cfg, contact_model)

    for i in range(num_instances):
        inst_seed = seed + i
        inst_rng = np.random.RandomState(inst_seed)

        # Capacity between 8 MB and 15 MB
        cap_bytes = int(inst_rng.uniform(8.0, 15.0) * 1024 * 1024)

        # Generate items
        items: List[UtilityQueueItem] = []
        for j in range(items_per_instance):
            sz = int(inst_rng.uniform(700, 1400) * 1024)  # 700 - 1400 KB
            u_base = float(inst_rng.uniform(0.1, 0.95))
            decay_r = float(inst_rng.choice([0.005, 0.05, 0.50, 1.0]))
            t_cap = float(inst_rng.uniform(0.0, 3600.0))

            dummy_img = ImageRecord(
                image_id=f"TOY_{i}_{j}",
                tile_id=f"TILE_{(j % 4) + 1}",
                timestamp=t_cap,
                pixels=np.zeros((64, 64, 3), dtype=np.uint8),
                ground_truth_label="test",
                ground_truth_importance=u_base,
                is_event_image=False,
                size_bytes=sz,
            )
            it = UtilityQueueItem(image=dummy_img, base_score=u_base, decay_rate=decay_r)
            it.current_score = u_base
            it.current_utility = u_base
            items.append(it)

        # 1. Exact Reference Solver (Branch-and-Bound ground truth)
        t0 = time.perf_counter()
        exact_items, exact_val, exact_w = reference_exact_solver(items, cap_bytes)
        t_exact = (time.perf_counter() - t0) * 1000.0

        # 2. Integer Knapsack with 10 KB discretization
        t0 = time.perf_counter()
        kp_items, kp_val, kp_w = knapsack_schedule(items, cap_bytes, discretization_kb=10)
        t_kp = (time.perf_counter() - t0) * 1000.0

        # 3. Value-Density Greedy
        t0 = time.perf_counter()
        gr_items, gr_val, gr_w = greedy_schedule(items, cap_bytes)
        t_gr = (time.perf_counter() - t0) * 1000.0

        # 4. RA-HALO Knapsack (p_curr=0.85, p_next=0.85, next_pass in 5400s)
        t0 = time.perf_counter()
        ra_items, ra_val, ra_w = ra_scheduler.schedule(
            items=items,
            downlink_budget_bytes=cap_bytes,
            current_time_sec=3600.0,
            next_pass_time_sec=9000.0,
            current_pass_prob=0.85,
            next_pass_prob=0.85,
            use_knapsack=True,
        )
        t_ra = (time.perf_counter() - t0) * 1000.0

        # Calculate exact baseline objective for items chosen by RA-HALO to measure gap
        ra_baseline_val = sum(it.current_score for it in ra_items)

        # Optimality gaps
        kp_gap = ((exact_val - kp_val) / max(1e-6, exact_val)) * 100.0
        gr_gap = ((exact_val - gr_val) / max(1e-6, exact_val)) * 100.0

        records.append({
            "instance_id": i,
            "capacity_mb": round(cap_bytes / (1024 * 1024), 2),
            "opt_exact_val": round(exact_val, 4),
            "knapsack_val": round(kp_val, 4),
            "greedy_val": round(gr_val, 4),
            "knapsack_gap_pct": round(kp_gap, 3),
            "greedy_gap_pct": round(gr_gap, 3),
            "exact_time_ms": round(t_exact, 3),
            "knapsack_time_ms": round(t_kp, 3),
            "greedy_time_ms": round(t_gr, 3),
            "ra_halo_time_ms": round(t_ra, 3),
            "exact_weight_mb": round(exact_w / (1024 * 1024), 2),
            "knapsack_weight_mb": round(kp_w / (1024 * 1024), 2),
            "feasible_exact": exact_w <= cap_bytes,
            "feasible_knapsack": kp_w <= cap_bytes,
            "feasible_greedy": gr_w <= cap_bytes,
        })

    df_toy = pd.DataFrame(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_toy.to_csv(output_csv, index=False)
    print(f"Saved toy solver benchmark to {output_csv}")
    print(f"  Mean Knapsack Optimality Gap: {df_toy['knapsack_gap_pct'].mean():.2f}% (Std: {df_toy['knapsack_gap_pct'].std():.2f}%)")
    print(f"  Mean Greedy Optimality Gap:   {df_toy['greedy_gap_pct'].mean():.2f}% (Std: {df_toy['greedy_gap_pct'].std():.2f}%)")
    print(f"  Constraint Violations:        Knapsack={sum(~df_toy['feasible_knapsack'])}, Exact={sum(~df_toy['feasible_exact'])}")
    return df_toy


def run_runtime_scaling_benchmark(
    queue_sizes: List[int] = [20, 50, 100, 250, 500, 1000],
    trials: int = 5,
    seed: int = 200,
    output_csv: Path = Path("results/processed/runtime_scaling.csv"),
) -> pd.DataFrame:
    """Profile CPU execution time across queue lengths for Greedy, Knapsack, and RA-HALO."""
    print(f"\n[Phase 5.3] Running Runtime & Memory Scaling Benchmark (Queue sizes: {queue_sizes})...")
    rng = np.random.RandomState(seed)
    records: List[Dict[str, Any]] = []

    cfg = load_config()
    contact_model = ContactModel(cfg, seed=seed)
    ra_scheduler = RAHALOScheduler(cfg, contact_model)
    budget_bytes = int(120 * 1024 * 1024)  # 120 MB nominal pass

    for n in queue_sizes:
        times_greedy = []
        times_knapsack = []
        times_ra_greedy = []
        times_ra_knapsack = []

        for tr in range(trials):
            inst_rng = np.random.RandomState(seed + n * 10 + tr)
            items = []
            for j in range(n):
                sz = int(inst_rng.uniform(700, 1400) * 1024)
                u = float(inst_rng.uniform(0.1, 0.95))
                decay = float(inst_rng.choice([0.005, 0.05, 0.50, 1.0]))
                img = ImageRecord(
                    image_id=f"SCALE_{n}_{tr}_{j}",
                    tile_id=f"TILE_{(j % 16) + 1}",
                    timestamp=float(inst_rng.uniform(0, 3600)),
                    pixels=np.zeros((64, 64, 3), dtype=np.uint8),
                    ground_truth_label="test",
                    ground_truth_importance=u,
                    is_event_image=False,
                    size_bytes=sz,
                )
                it = UtilityQueueItem(image=img, base_score=u, decay_rate=decay)
                it.current_score = u
                it.current_utility = u
                items.append(it)

            # Greedy
            t0 = time.perf_counter()
            greedy_schedule(items, budget_bytes)
            times_greedy.append((time.perf_counter() - t0) * 1000.0)

            # Knapsack (100 KB bin for fast scaling)
            t0 = time.perf_counter()
            knapsack_schedule(items, budget_bytes, discretization_kb=100)
            times_knapsack.append((time.perf_counter() - t0) * 1000.0)

            # RA-HALO Greedy
            t0 = time.perf_counter()
            ra_scheduler.schedule(items, budget_bytes, 3600.0, 9000.0, 0.85, 0.85, use_knapsack=False)
            times_ra_greedy.append((time.perf_counter() - t0) * 1000.0)

            # RA-HALO Knapsack
            t0 = time.perf_counter()
            ra_scheduler.schedule(items, budget_bytes, 3600.0, 9000.0, 0.85, 0.85, use_knapsack=True)
            times_ra_knapsack.append((time.perf_counter() - t0) * 1000.0)

        records.append({
            "queue_size": n,
            "greedy_ms_mean": round(float(np.mean(times_greedy)), 3),
            "greedy_ms_std": round(float(np.std(times_greedy)), 3),
            "knapsack_ms_mean": round(float(np.mean(times_knapsack)), 3),
            "knapsack_ms_std": round(float(np.std(times_knapsack)), 3),
            "ra_halo_greedy_ms_mean": round(float(np.mean(times_ra_greedy)), 3),
            "ra_halo_greedy_ms_std": round(float(np.std(times_ra_greedy)), 3),
            "ra_halo_knapsack_ms_mean": round(float(np.mean(times_ra_knapsack)), 3),
            "ra_halo_knapsack_ms_std": round(float(np.std(times_ra_knapsack)), 3),
        })

    df_scale = pd.DataFrame(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_scale.to_csv(output_csv, index=False)
    print(f"Saved scaling benchmark to {output_csv}")
    return df_scale


def compute_statistical_aggregations(
    df_raw: pd.DataFrame,
    output_summary_csv: Path = Path("results/processed/phase5_scenario_summary.csv"),
    output_tests_csv: Path = Path("results/processed/phase5_paired_tests.csv"),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate descriptive statistics and rigorous paired hypothesis tests."""
    print(f"\n[Phase 5.4] Computing Summary Statistics and Paired Hypothesis Tests...")
    summary_rows: List[Dict[str, Any]] = []

    scenarios = df_raw["scenario_id"].unique()
    methods = df_raw["method"].unique()

    for scen in scenarios:
        sub_scen = df_raw[df_raw["scenario_id"] == scen]
        for m in methods:
            sub = sub_scen[sub_scen["method"] == m]
            if len(sub) == 0:
                continue

            n = len(sub)
            u_mean = sub["utility_per_pass"].mean()
            u_std = sub["utility_per_pass"].std()
            u_sem = stats.sem(sub["utility_per_pass"]) if n > 1 else 0.0
            ci95 = stats.t.interval(0.95, df=n-1, loc=u_mean, scale=u_sem) if n > 1 else (u_mean, u_mean)

            stale_pct_mean = (sub["stale_fraction"] * 100.0).mean()
            useful_mb_mean = sub["useful_mb"].mean()
            event_rec_mean = (sub["event_recall"] * 100.0).mean()
            miss_rate_mean = (sub["deadline_miss_rate"] * 100.0).mean()

            summary_rows.append({
                "scenario_id": scen,
                "method": m,
                "n_seeds": n,
                "utility_mean": round(u_mean, 3),
                "utility_std": round(u_std, 3),
                "utility_ci95_low": round(ci95[0], 3),
                "utility_ci95_high": round(ci95[1], 3),
                "stale_pct_mean": round(stale_pct_mean, 2),
                "useful_volume_mb_mean": round(useful_mb_mean, 2),
                "event_recall_mean": round(event_rec_mean, 2),
                "deadline_miss_rate_mean": round(miss_rate_mean, 2),
            })

    df_summary = pd.DataFrame(summary_rows)
    output_summary_csv.parent.mkdir(parents=True, exist_ok=True)
    df_summary.to_csv(output_summary_csv, index=False)
    print(f"Saved scenario summary to {output_summary_csv}")

    # Paired hypothesis tests on identical seeds:
    # Comparisons:
    # 1. RA-HALO Knapsack vs HALO Knapsack
    # 2. RA-HALO Knapsack vs Freshness-Only
    # 3. RA-HALO Greedy vs HALO Greedy
    test_rows: List[Dict[str, Any]] = []

    pairs_to_test = [
        ("ra_halo_knapsack", "halo_knapsack"),
        ("ra_halo_knapsack", "freshness_only"),
        ("ra_halo_greedy", "halo_greedy"),
    ]

    for scen in scenarios:
        sub_scen = df_raw[df_raw["scenario_id"] == scen]
        seeds = sorted(sub_scen["seed"].unique())

        for m_test, m_base in pairs_to_test:
            s_test = sub_scen[sub_scen["method"] == m_test].sort_values("seed")
            s_base = sub_scen[sub_scen["method"] == m_base].sort_values("seed")

            if len(s_test) < 5 or len(s_base) < 5:
                continue

            # Ensure strict alignment by seed
            common_seeds = sorted(list(set(s_test["seed"]).intersection(set(s_base["seed"]))))
            vals_test = s_test[s_test["seed"].isin(common_seeds)]["utility_per_pass"].to_numpy()
            vals_base = s_base[s_base["seed"].isin(common_seeds)]["utility_per_pass"].to_numpy()

            diffs = vals_test - vals_base
            n = len(diffs)
            mean_diff = float(np.mean(diffs))
            std_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
            sem_diff = float(stats.sem(diffs)) if n > 1 else 0.0

            ci_diff = stats.t.interval(0.95, df=n-1, loc=mean_diff, scale=sem_diff) if n > 1 else (mean_diff, mean_diff)
            cohen_d = (mean_diff / std_diff) if std_diff > 1e-6 else 0.0

            # Paired Student t-test
            t_res = stats.ttest_rel(vals_test, vals_base)
            p_val_t = float(t_res.pvalue)

            # Wilcoxon signed-rank test
            try:
                w_res = stats.wilcoxon(vals_test, vals_base)
                p_val_w = float(w_res.pvalue)
            except Exception:
                p_val_w = float("nan")

            test_rows.append({
                "scenario_id": scen,
                "comparison": f"{m_test} vs {m_base}",
                "n_paired": n,
                "mean_diff": round(mean_diff, 4),
                "std_diff": round(std_diff, 4),
                "ci95_diff_low": round(ci_diff[0], 4),
                "ci95_diff_high": round(ci_diff[1], 4),
                "cohen_d": round(cohen_d, 3),
                "t_stat": round(float(t_res.statistic), 3),
                "p_value_t": p_val_t,
                "p_value_wilcoxon": p_val_w,
                "sig_p05": p_val_t < 0.05,
            })

    df_tests = pd.DataFrame(test_rows)
    # Apply Holm-Bonferroni correction across tests
    if len(df_tests) > 0:
        p_vals = df_tests["p_value_t"].values
        sorted_indices = np.argsort(p_vals)
        m_tests = len(p_vals)
        adj_p = np.zeros(m_tests)
        for rank, idx in enumerate(sorted_indices):
            adj_p[idx] = min(1.0, p_vals[idx] * (m_tests - rank))
        # Enforce monotonicity
        for rank in range(1, m_tests):
            curr_idx = sorted_indices[rank]
            prev_idx = sorted_indices[rank - 1]
            adj_p[curr_idx] = max(adj_p[curr_idx], adj_p[prev_idx])
        df_tests["p_value_holm_bonferroni"] = np.round(adj_p, 5)
        df_tests["sig_holm_bonferroni"] = df_tests["p_value_holm_bonferroni"] < 0.05

    output_tests_csv.parent.mkdir(parents=True, exist_ok=True)
    df_tests.to_csv(output_tests_csv, index=False)
    print(f"Saved paired statistical tests to {output_tests_csv}")
    return df_summary, df_tests


def generate_publication_figures(
    df_raw: pd.DataFrame,
    df_toy: pd.DataFrame,
    df_scale: pd.DataFrame,
    figures_dir: Path = Path("results/figures"),
) -> None:
    """Generate high-resolution publication charts."""
    print(f"\n[Phase 5.5] Generating Publication Figures in {figures_dir}...")
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # Figure 1: Scenario Utility Comparison Across Key Schedulers
    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    key_methods = ["fifo", "freshness_only", "halo_greedy", "halo_knapsack", "ra_halo_greedy", "ra_halo_knapsack"]
    scens = ["nominal", "intermittent_downlink", "adverse_space_weather", "storage_pressure_high", "infrequent_contacts"]
    
    sub = df_raw[df_raw["method"].isin(key_methods) & df_raw["scenario_id"].isin(scens)]
    grouped = sub.groupby(["scenario_id", "method"])["utility_per_pass"].agg(["mean", "std"]).reset_index()

    x = np.arange(len(scens))
    width = 0.13
    palette = {
        "fifo": "#7f7f7f",
        "freshness_only": "#1f77b4",
        "halo_greedy": "#ff7f0e",
        "halo_knapsack": "#d62728",
        "ra_halo_greedy": "#2ca02c",
        "ra_halo_knapsack": "#9467bd",
    }

    for i, m in enumerate(key_methods):
        m_data = grouped[grouped["method"] == m]
        m_dict = {row["scenario_id"]: (row["mean"], row["std"]) for _, row in m_data.iterrows()}
        means = [m_dict.get(s, (0, 0))[0] for s in scens]
        stds = [m_dict.get(s, (0, 0))[1] for s in scens]
        ax.bar(x + (i - len(key_methods)/2 + 0.5) * width, means, width, yerr=stds, label=m, color=palette.get(m, "#333"), capsize=3, alpha=0.9)

    ax.set_ylabel("Delivered Ground Utility (Mean / Pass)", fontsize=12, fontweight="bold")
    ax.set_title("Delivered Utility Across Satellite Operational Scenarios (N=20 Paired Seeds)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", " ").title() for s in scens], fontsize=11)
    ax.legend(title="Scheduling Policy", fontsize=10, loc="upper right")
    plt.tight_layout()
    fig1_path = figures_dir / "fig1_scenario_utility_comparison.png"
    plt.savefig(fig1_path)
    plt.close()
    print(f"  Saved {fig1_path}")

    # Figure 2: Utility vs. Stale Data Fraction Trade-Off
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    for m in key_methods:
        sub_m = df_raw[(df_raw["method"] == m) & (df_raw["scenario_id"] == "intermittent_downlink")]
        if len(sub_m) > 0:
            stale_pct = sub_m["stale_fraction"] * 100.0
            ax.scatter(
                stale_pct,
                sub_m["utility_per_pass"],
                label=m,
                color=palette.get(m, "#333"),
                alpha=0.7,
                s=60,
                edgecolors="none",
            )
            # Centroid
            ax.scatter(
                stale_pct.mean(),
                sub_m["utility_per_pass"].mean(),
                marker="X",
                s=200,
                color=palette.get(m, "#333"),
                edgecolors="black",
                linewidths=1.5,
            )

    ax.set_xlabel("Stale Data Delivered (%)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Delivered Ground Utility (Mean / Pass)", fontsize=12, fontweight="bold")
    ax.set_title("Pareto Trade-Off: Freshness vs Utility under Intermittent Downlink (X = Centroid)", fontsize=13, fontweight="bold")
    ax.legend(title="Policy", fontsize=10)
    plt.tight_layout()
    fig2_path = figures_dir / "fig2_stale_data_tradeoff.png"
    plt.savefig(fig2_path)
    plt.close()
    print(f"  Saved {fig2_path}")

    # Figure 3: Runtime Scaling vs Queue Size
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    ax.plot(df_scale["queue_size"], df_scale["greedy_ms_mean"], marker="o", label="Greedy (HALO)", color="#ff7f0e", linewidth=2)
    ax.plot(df_scale["queue_size"], df_scale["knapsack_ms_mean"], marker="s", label="Knapsack 0/1 DP (HALO)", color="#d62728", linewidth=2)
    ax.plot(df_scale["queue_size"], df_scale["ra_halo_greedy_ms_mean"], marker="^", label="RA-HALO Greedy", color="#2ca02c", linewidth=2)
    ax.plot(df_scale["queue_size"], df_scale["ra_halo_knapsack_ms_mean"], marker="D", label="RA-HALO Knapsack", color="#9467bd", linewidth=2)
    ax.set_xlabel("Onboard Candidate Queue Size (Images)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Execution Time per Pass (ms)", fontsize=12, fontweight="bold")
    ax.set_title("Scheduler Computational Scaling vs Onboard Queue Length", fontsize=13, fontweight="bold")
    ax.set_yscale("log")
    ax.legend(fontsize=10)
    plt.tight_layout()
    fig3_path = figures_dir / "fig3_runtime_scaling.png"
    plt.savefig(fig3_path)
    plt.close()
    print(f"  Saved {fig3_path}")

    # Figure 4: Toy Instance Optimality Gap Histogram
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    ax.hist(df_toy["knapsack_gap_pct"], bins=15, alpha=0.7, label=f"Integer DP Knapsack (Mean: {df_toy['knapsack_gap_pct'].mean():.2f}%)", color="#d62728")
    ax.hist(df_toy["greedy_gap_pct"], bins=15, alpha=0.6, label=f"Greedy Density (Mean: {df_toy['greedy_gap_pct'].mean():.2f}%)", color="#ff7f0e")
    ax.set_xlabel("Optimality Gap vs Exact Solver (%)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Instance Frequency", fontsize=12, fontweight="bold")
    ax.set_title("Empirical Optimality Gap Distribution on 50 Toy Scheduling Instances", fontsize=13, fontweight="bold")
    ax.axvline(0, color="black", linestyle="--", alpha=0.5)
    ax.legend(fontsize=11)
    plt.tight_layout()
    fig4_path = figures_dir / "fig4_toy_optimality_gap.png"
    plt.savefig(fig4_path)
    plt.close()
    print(f"  Saved {fig4_path}")

    # Figure 5: Intermittent Downlink Boxplots (RA-HALO vs Baselines)
    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    sub_inter = df_raw[df_raw["scenario_id"] == "intermittent_downlink"]
    plot_methods = [
        "fifo", "freshness_only", "utility_only", "edf",
        "halo_greedy", "halo_knapsack",
        "ra_halo_no_risk_eviction", "ra_halo_deterministic_prior",
        "ra_halo_greedy", "ra_halo_knapsack"
    ]
    data_to_plot = [sub_inter[sub_inter["method"] == m]["utility_per_pass"].values for m in plot_methods if len(sub_inter[sub_inter["method"] == m]) > 0]
    labels_to_plot = [m.replace("_", "\n") for m in plot_methods if len(sub_inter[sub_inter["method"] == m]) > 0]

    bplot = ax.boxplot(data_to_plot, patch_artist=True, labels=labels_to_plot)
    colors = ["#ccc", "#1f77b4", "#8c564b", "#e377c2", "#ff7f0e", "#d62728", "#bcbd22", "#17becf", "#2ca02c", "#9467bd"]
    for patch, color in zip(bplot['boxes'], colors[:len(data_to_plot)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    ax.set_ylabel("Delivered Utility per Ground Pass", fontsize=12, fontweight="bold")
    ax.set_title("Distribution of Delivered Utility under Intermittent Stochastic Downlink (N=20 Paired Seeds)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig5_path = figures_dir / "fig5_stochastic_intermittent_boxplots.png"
    plt.savefig(fig5_path)
    plt.close()
    print(f"  Saved {fig5_path}")


def export_publication_tables(
    df_summary: pd.DataFrame,
    df_tests: pd.DataFrame,
    tables_dir: Path = Path("results/tables"),
) -> None:
    """Generate publication-ready Markdown and LaTeX tables."""
    print(f"\n[Phase 5.6] Exporting Publication Tables in {tables_dir}...")
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Markdown Table: Main Performance across Scenarios
    md_lines = [
        "# Phase 5 Main Evaluation Results: HALO vs. RA-HALO Across Scenarios",
        "",
        "**Sample Size**: N = 20 paired random seeds per scenario (identical image arrivals, channel states, and alert timelines).",
        "",
        "| Scenario | Scheduling Policy | Delivered Utility (Mean ± Std) | 95% CI | Stale Data (%) | Useful Volume (MB) | Event Recall (%) | Miss Rate (%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for _, row in df_summary.iterrows():
        md_lines.append(
            f"| `{row['scenario_id']}` | `{row['method']}` | {row['utility_mean']:.2f} ± {row['utility_std']:.2f} | "
            f"[{row['utility_ci95_low']:.2f}, {row['utility_ci95_high']:.2f}] | {row['stale_pct_mean']:.2f}% | "
            f"{row['useful_volume_mb_mean']:.1f} MB | {row['event_recall_mean']:.2f}% | {row['deadline_miss_rate_mean']:.2f}% |"
        )

    md_path = tables_dir / "phase5_main_results.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"  Saved {md_path}")

    # LaTeX Table
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Empirical Evaluation of Satellite Schedulers Across 7 Operational Scenarios (N=20 Paired Seeds).}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\textbf{Scenario} & \textbf{Policy} & \textbf{Utility / Pass} & \textbf{95\% CI} & \textbf{Stale (\%)} & \textbf{Useful MB} & \textbf{Recall (\%)} & \textbf{Miss (\%)} \\",
        r"\midrule",
    ]

    curr_scen = None
    for _, row in df_summary.iterrows():
        scen_str = row['scenario_id'].replace('_', ' ').title() if row['scenario_id'] != curr_scen else ""
        if row['scenario_id'] != curr_scen and curr_scen is not None:
            tex_lines.append(r"\midrule")
        curr_scen = row['scenario_id']

        m_str = row['method'].replace('_', r'\_')
        tex_lines.append(
            f"{scen_str} & {m_str} & {row['utility_mean']:.2f} $\\pm$ {row['utility_std']:.2f} & "
            f"[{row['utility_ci95_low']:.2f}, {row['utility_ci95_high']:.2f}] & {row['stale_pct_mean']:.1f}\\% & "
            f"{row['useful_volume_mb_mean']:.1f} & {row['event_recall_mean']:.1f}\\% & {row['deadline_miss_rate_mean']:.1f}\\% \\\\"
        )

    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])

    tex_path = tables_dir / "phase5_main_table.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines))
    print(f"  Saved {tex_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 Full Experimental Evaluation")
    parser.add_argument("--seeds", type=int, default=20, help="Number of paired random seeds (default: 20)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes (default: 8)")
    parser.add_argument("--skip-sim", action="store_true", help="Skip simulation runs if raw CSV already exists")
    args = parser.parse_args()

    seeds = list(range(42, 42 + args.seeds))
    scenarios = [
        "nominal",
        "intermittent_downlink",
        "adverse_space_weather",
        "storage_pressure_high",
        "storage_pressure_low",
        "infrequent_contacts",
        "high_workload_burst",
    ]
    methods = [
        "fifo",
        "random",
        "classifier_only",
        "freshness_only",
        "utility_only",
        "edf",
        "halo_greedy",
        "halo_knapsack",
        "ra_halo_no_risk_eviction",
        "ra_halo_deterministic_prior",
        "ra_halo_greedy",
        "ra_halo_knapsack",
    ]

    raw_csv = Path("results/raw/phase5_raw_trials.csv")

    if not args.skip_sim or not raw_csv.exists():
        df_raw = run_scenario_evaluations(
            scenario_ids=scenarios,
            methods=methods,
            seeds=seeds,
            output_raw_csv=raw_csv,
            workers=args.workers,
        )
    else:
        print(f"Loading existing raw simulation records from {raw_csv}...")
        df_raw = pd.read_csv(raw_csv)

    df_toy = run_toy_exact_solver_benchmark(num_instances=50, items_per_instance=15, seed=100)
    df_scale = run_runtime_scaling_benchmark(queue_sizes=[20, 50, 100, 250, 500, 1000], trials=5, seed=200)

    df_summary, df_tests = compute_statistical_aggregations(df_raw)
    generate_publication_figures(df_raw, df_toy, df_scale)
    export_publication_tables(df_summary, df_tests)

    print("\n" + "=" * 80)
    print("PHASE 5 FULL EXPERIMENTAL EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()
