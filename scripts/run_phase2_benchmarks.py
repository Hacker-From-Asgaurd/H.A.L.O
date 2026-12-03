"""Phase 2 Controlled Experimental Baseline and Ablation Audit Runner.

Executes all 9 scheduling algorithms and 7 ablation variants across 10 identical seeded streams.
Logs complete experiment metadata using ExperimentManager.
Generates:
- reports/phase2/baseline_results.csv
- reports/phase2/baseline_summary.csv
- reports/phase2/ablation_results.csv
- reports/phase2/ablation_summary.csv
- results/raw/phase2_benchmark_manifest.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

# Workspace root
workspace_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(workspace_root))

import pandas as pd

from src.baselines import SimulationRunner
from src.config import HaloConfig, load_config
from src.experiment_manager import ExperimentManager
from src.stream import generate_image_stream

PHASE2_BASELINES = [
    ("fifo", "FIFO (Arrival Order)"),
    ("random", "Random Selection"),
    ("classifier_only", "Classifier-Only Priority"),
    ("freshness_only", "Freshness-Only (LIFO/Youngest)"),
    ("utility_only", "Utility-Only (Static/No Decay)"),
    ("edf", "Earliest Deadline First (EDF)"),
    ("priority_aging_no_expiry", "Priority + Aging (No Expiry)"),
    ("halo_greedy", "HALO Full (Greedy S/Byte)"),
    ("halo_knapsack", "HALO Full (0/1 Knapsack)"),
]

PHASE2_ABLATIONS = [
    ("halo_greedy", "Full Method (HALO)"),
    ("ablation_no_alerts", "- No Alerts"),
    ("ablation_no_aging", "- No Aging Bonus"),
    ("ablation_no_expiry", "- No Delivery Expiry"),
    ("ablation_no_dedup", "- No Duplicate Filter"),
    ("ablation_no_quality", "- No Quality Filter"),
    ("ablation_no_decay", "- No Freshness Decay"),
]

METRIC_COLUMNS = [
    "utility_per_pass",
    "total_utility",
    "urgent_delay_hours",
    "max_wait_hours",
    "mean_age_hours",
    "stale_fraction",
    "useful_mb",
    "bytes_wasted_mb",
    "total_delivered_mb",
    "utility_per_mb",
    "deadline_miss_rate",
    "event_recall",
    "mean_storage_mb",
    "peak_storage_mb",
    "storage_util_pct",
    "drops_quality",
    "drops_dedup",
    "evicted_storage",
    "pruned_expiry",
    "sched_cpu_ms",
]


def run_phase2_suite(num_seeds: int = 10, output_dir: Path = Path("reports/phase2")) -> None:
    """Run full Phase 2 baseline and ablation evaluation suite."""
    config = load_config()
    exp_mgr = ExperimentManager(base_dir=workspace_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    seeds = config.experiments.seed_list[:num_seeds]
    print(f"\n{'='*80}")
    print(f"STARTING PHASE 2 EXPERIMENTAL BASELINE AUDIT ({len(seeds)} Seeds)")
    print(f"Seeds: {seeds}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*80}\n")

    record, t0 = exp_mgr.start_experiment(
        name="phase2_controlled_baseline",
        config=config,
        scheduler_name="phase2_baselines_and_ablations",
        scheduler_params={
            "baselines": [m[0] for m in PHASE2_BASELINES],
            "ablations": [m[0] for m in PHASE2_ABLATIONS],
            "num_seeds": len(seeds),
        },
        seeds=seeds,
    )

    runner = SimulationRunner(config)

    # 1. Run Baselines
    baseline_rows: List[Dict] = []
    for seed in seeds:
        print(f"--> Generating synthetic image stream for Seed {seed}...")
        stream = generate_image_stream(config, seed=seed)

        for method_key, method_label in PHASE2_BASELINES:
            metrics, _, _ = runner.run(method=method_key, seed=seed, stream=stream)
            row = metrics.to_dict()
            row["method_label"] = method_label
            baseline_rows.append(row)

    baseline_df = pd.DataFrame(baseline_rows)
    baseline_csv = output_dir / "baseline_results.csv"
    baseline_df.to_csv(baseline_csv, index=False)
    print(f"[SUCCESS] Saved raw baseline results: {baseline_csv} ({len(baseline_df)} runs)")

    # Baseline Summary
    baseline_summary_rows = []
    for method_key, method_label in PHASE2_BASELINES:
        sub = baseline_df[baseline_df["method"] == method_key]
        entry = {"method": method_key, "method_label": method_label, "num_runs": len(sub)}
        for col in METRIC_COLUMNS:
            mean_v = float(sub[col].mean())
            std_v = float(sub[col].std())
            entry[f"{col}_mean"] = round(mean_v, 4)
            entry[f"{col}_std"] = round(std_v, 4)
            entry[f"{col}_formatted"] = f"{mean_v:.2f} ± {std_v:.2f}"
        baseline_summary_rows.append(entry)

    baseline_summary_df = pd.DataFrame(baseline_summary_rows)
    baseline_summary_csv = output_dir / "baseline_summary.csv"
    baseline_summary_df.to_csv(baseline_summary_csv, index=False)
    print(f"[SUCCESS] Saved baseline summary: {baseline_summary_csv}")

    # 2. Run Ablations
    ablation_rows: List[Dict] = []
    for seed in seeds:
        stream = generate_image_stream(config, seed=seed)
        for method_key, method_label in PHASE2_ABLATIONS:
            metrics, _, _ = runner.run(method=method_key, seed=seed, stream=stream)
            row = metrics.to_dict()
            row["ablation_label"] = method_label
            ablation_rows.append(row)

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_csv = output_dir / "ablation_results.csv"
    ablation_df.to_csv(ablation_csv, index=False)
    print(f"[SUCCESS] Saved raw ablation results: {ablation_csv} ({len(ablation_df)} runs)")

    # Ablation Summary
    ablation_summary_rows = []
    for method_key, method_label in PHASE2_ABLATIONS:
        sub = ablation_df[ablation_df["method"] == method_key]
        entry = {"method": method_key, "ablation_label": method_label, "num_runs": len(sub)}
        for col in METRIC_COLUMNS:
            mean_v = float(sub[col].mean())
            std_v = float(sub[col].std())
            entry[f"{col}_mean"] = round(mean_v, 4)
            entry[f"{col}_std"] = round(std_v, 4)
            entry[f"{col}_formatted"] = f"{mean_v:.2f} ± {std_v:.2f}"
        ablation_summary_rows.append(entry)

    ablation_summary_df = pd.DataFrame(ablation_summary_rows)
    ablation_summary_csv = output_dir / "ablation_summary.csv"
    ablation_summary_df.to_csv(ablation_summary_csv, index=False)
    print(f"[SUCCESS] Saved ablation summary: {ablation_summary_csv}")

    # 3. Complete Experiment Record
    artifacts = [baseline_csv, baseline_summary_csv, ablation_csv, ablation_summary_csv]
    record = exp_mgr.complete_experiment(
        record=record,
        start_t0=t0,
        artifact_paths=artifacts,
    )
    manifest_path = exp_mgr.save_experiment_record(record)
    print(f"[SUCCESS] Saved experiment manifest: {manifest_path}")

    # Print summary table
    print(f"\n{'='*110}")
    print(f"PHASE 2 BASELINE BENCHMARK SUMMARY ({len(seeds)} SEEDS)")
    print(f"{'='*110}")
    fmt_hdr = f"{'Method':<32} | {'Util/Pass':<15} | {'Useful MB':<14} | {'Urgent Delay':<15} | {'Event Recall':<14} | {'Stale Share':<12}"
    print(fmt_hdr)
    print(f"{'-'*110}")
    for _, row in baseline_summary_df.iterrows():
        print(f"{row['method_label']:<32} | {row['utility_per_pass_formatted']:<15} | {row['useful_mb_formatted']:<14} | {row['urgent_delay_hours_formatted']:<15} | {row['event_recall_formatted']:<14} | {row['stale_fraction_formatted']:<12}")
    print(f"{'='*110}\n")

    print(f"\n{'='*110}")
    print(f"PHASE 2 ABLATION SUMMARY ({len(seeds)} SEEDS)")
    print(f"{'='*110}")
    print(fmt_hdr)
    print(f"{'-'*110}")
    for _, row in ablation_summary_df.iterrows():
        print(f"{row['ablation_label']:<32} | {row['utility_per_pass_formatted']:<15} | {row['useful_mb_formatted']:<14} | {row['urgent_delay_hours_formatted']:<15} | {row['event_recall_formatted']:<14} | {row['stale_fraction_formatted']:<12}")
    print(f"{'='*110}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 Benchmark and Ablation Runner")
    parser.add_argument("--num-seeds", type=int, default=10, help="Number of seeds to run")
    parser.add_argument("--output-dir", type=str, default="reports/phase2", help="Output directory")
    args = parser.parse_args()

    run_phase2_suite(num_seeds=args.num_seeds, output_dir=Path(args.output_dir))
