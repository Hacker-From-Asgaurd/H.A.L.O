"""Downlink transmission scheduling algorithms for HALO.

Implements Section 4 scheduler:
max sum_i S_i * x_i  subject to  sum_i size_i * x_i <= D
Provides:
1. Greedy selection by score per byte (S_i / size_i).
2. Exact 0/1 Knapsack selection via dynamic programming with calibrated weight units.
"""

from __future__ import annotations

from typing import List, Tuple

from src.utility import UtilityQueueItem


def greedy_schedule(
    candidates: List[UtilityQueueItem],
    downlink_budget_bytes: int,
) -> Tuple[List[UtilityQueueItem], int, float]:
    """Greedily select images with highest priority score per byte within downlink budget.

    Args:
        candidates: Available waiting images in utility queue.
        downlink_budget_bytes: Downlink capacity D in bytes for the pass.

    Returns:
        Tuple of (selected_items, total_bytes_used, total_score_achieved).
    """
    # Sort descending by score per byte (S_i / size_i)
    sorted_items = sorted(
        candidates,
        key=lambda item: (item.score_per_byte, item.current_score),
        reverse=True,
    )

    selected: List[UtilityQueueItem] = []
    accumulated_bytes = 0
    accumulated_score = 0.0

    for item in sorted_items:
        if item.size_bytes <= 0:
            continue
        if accumulated_bytes + item.size_bytes <= downlink_budget_bytes:
            selected.append(item)
            accumulated_bytes += item.size_bytes
            accumulated_score += item.current_score

    return selected, accumulated_bytes, accumulated_score


def knapsack_schedule(
    candidates: List[UtilityQueueItem],
    downlink_budget_bytes: int,
    discretization_kb: int = 50,
) -> Tuple[List[UtilityQueueItem], int, float]:
    """Solve the 0/1 Knapsack problem to maximize total priority score within downlink budget.

    Args:
        candidates: Available waiting images in utility queue.
        downlink_budget_bytes: Downlink capacity D in bytes for the pass.
        discretization_kb: Size unit in KB for DP discretization to maintain fast solver runtime.

    Returns:
        Tuple of (selected_items, total_bytes_used, total_score_achieved).
    """
    if not candidates or downlink_budget_bytes <= 0:
        return [], 0, 0.0

    # Unit size in bytes
    unit_bytes = max(1024, discretization_kb * 1024)
    capacity_units = int(downlink_budget_bytes // unit_bytes)

    # Discretize weights (rounding up to ensure no budget violation)
    weights = [max(1, int(math_ceil(item.size_bytes, unit_bytes))) for item in candidates]
    # Values scaled to integer for precision DP
    values = [int(item.current_score * 10000.0) for item in candidates]

    n = len(candidates)
    # DP table: dp[i][w] = max value using subset of first i items with weight <= w
    dp = [[0] * (capacity_units + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        wt = weights[i - 1]
        val = values[i - 1]
        for w in range(capacity_units + 1):
            if wt <= w:
                dp[i][w] = max(dp[i - 1][w], dp[i - 1][w - wt] + val)
            else:
                dp[i][w] = dp[i - 1][w]

    # Backtrack to find chosen items
    w = capacity_units
    chosen_indices = []
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            chosen_indices.append(i - 1)
            w -= weights[i - 1]

    # Verify actual exact byte sum does not exceed budget; if slight discretization round-up edge case, prune
    selected: List[UtilityQueueItem] = []
    total_bytes = 0
    total_score = 0.0

    for idx in chosen_indices:
        item = candidates[idx]
        if total_bytes + item.size_bytes <= downlink_budget_bytes:
            selected.append(item)
            total_bytes += item.size_bytes
            total_score += item.current_score

    return selected, total_bytes, total_score


def exact_reference_knapsack(
    candidates: List[UtilityQueueItem],
    downlink_budget_bytes: int,
) -> Tuple[List[UtilityQueueItem], int, float]:
    """Exact branch-and-bound 0/1 knapsack reference solver for toy/verification instances.

    Guarantees the mathematically optimal selection without any weight discretization error.

    Args:
        candidates: List of available UtilityQueueItem candidates.
        downlink_budget_bytes: Exact byte budget D.

    Returns:
        Tuple of (selected_items, total_bytes_used, total_score_achieved).
    """
    if not candidates or downlink_budget_bytes <= 0:
        return [], 0, 0.0

    valid_candidates = [it for it in candidates if 0 < it.size_bytes <= downlink_budget_bytes]
    if not valid_candidates:
        return [], 0, 0.0

    # Sort descending by score per byte for effective branch-and-bound pruning
    items = sorted(
        valid_candidates,
        key=lambda it: (it.current_score / it.size_bytes if it.size_bytes > 0 else 0, it.current_score),
        reverse=True,
    )
    n = len(items)

    best_score = [0.0]
    best_selection = [[]]

    def upper_bound(idx: int, rem_capacity: int, curr_score: float) -> float:
        bound = curr_score
        w = rem_capacity
        for i in range(idx, n):
            if items[i].size_bytes <= w:
                w -= items[i].size_bytes
                bound += items[i].current_score
            else:
                bound += items[i].current_score * (w / float(items[i].size_bytes))
                break
        return bound

    def search(idx: int, rem_capacity: int, curr_score: float, curr_selection: List[int]) -> None:
        if curr_score > best_score[0]:
            best_score[0] = curr_score
            best_selection[0] = list(curr_selection)

        if idx >= n or rem_capacity <= 0:
            return

        if upper_bound(idx, rem_capacity, curr_score) <= best_score[0] + 1e-9:
            return

        # Branch 1: Include item if it fits
        item_wt = items[idx].size_bytes
        if item_wt <= rem_capacity:
            curr_selection.append(idx)
            search(idx + 1, rem_capacity - item_wt, curr_score + items[idx].current_score, curr_selection)
            curr_selection.pop()

        # Branch 2: Exclude item
        search(idx + 1, rem_capacity, curr_score, curr_selection)

    search(0, downlink_budget_bytes, 0.0, [])

    chosen_items = [items[i] for i in best_selection[0]]
    total_bytes = sum(it.size_bytes for it in chosen_items)
    return chosen_items, total_bytes, round(best_score[0], 6)


def math_ceil(numerator: int, denominator: int) -> int:
    """Helper for integer ceiling division."""
    return (numerator + denominator - 1) // denominator


reference_exact_solver = exact_reference_knapsack


