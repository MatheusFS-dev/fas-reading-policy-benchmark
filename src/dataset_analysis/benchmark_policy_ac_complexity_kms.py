"""Benchmark empirical selection-time complexity for Policies A and C.

This script measures the wall-clock time needed to choose observation ports for
the two strongest policies in the KMS analysis:
- Policy A, the evenly spaced deterministic baseline.
- Policy C, the greedy data-driven policy.

The benchmark intentionally excludes MATLAB-file loading time and outage
evaluation time. Those costs are shared experiment infrastructure or downstream
metrics, while the goal here is to quantify the extra selection cost paid by
Policy C relative to Policy A.
"""

import csv
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


CURRENT_FILE = Path(__file__).resolve()
REPO_ROOT = next(parent for parent in CURRENT_FILE.parents if (parent / "src").is_dir())
PROJECT_SRC_DIR = REPO_ROOT / "src"
if str(PROJECT_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC_DIR))

from dataset_analysis.policy_mc_kms_common import (
    DEFAULT_DATASET_ROOT_PATH,
    KMS_REGIME_LABELS,
    build_policy_a_indices,
    build_policy_b_order,
    build_policy_c_order,
    build_rep_rng,
    ensure_directory,
    load_kms_regime,
    split_design_eval_indices,
    threshold_to_binary,
    write_csv_rows_atomic,
)


# -----------------------------------------------------------------------------
# Benchmark configuration
# -----------------------------------------------------------------------------
COMMON_DATASET_PATH = DEFAULT_DATASET_ROOT_PATH
OUTPUT_DIR = REPO_ROOT / "results" / "dataset_analysis" / "full_kappa_mu_dataset" / "policy_ac_complexity"
DATA_SEED = 0
THRESHOLD = 0.8
SNR_LINEAR = 1.0
TOTAL_PORTS = 100
TARGET_PORTS = (3, 4, 5, 6, 7)
NUM_BENCHMARK_REPS = 20
MC_EVAL_FRACTION = 0.20
POLICY_A_INNER_LOOPS = 1000

DETAIL_FIELDNAMES = (
    "policy",
    "dataset",
    "regime_index",
    "rep",
    "elapsed_ms",
    "design_size",
    "max_budget",
)
SUMMARY_FIELDNAMES = (
    "policy",
    "n",
    "mean_ms",
    "median_ms",
    "std_ms",
    "min_ms",
    "p25_ms",
    "p75_ms",
    "p90_ms",
    "p95_ms",
    "max_ms",
    "total_ms",
)


def percentile(sorted_values: list[float], percent: float) -> float:
    """Compute a linear-interpolated percentile from sorted scalar values.

    Args:
        sorted_values (list[float]): Values sorted in ascending order. The list
            must contain at least one element. Values are expected to be elapsed
            times in milliseconds, but the interpolation is unit-independent.
        percent (float): Percentile in the closed interval ``[0, 100]``.
            ``0`` returns the minimum, ``50`` returns the median under linear
            interpolation, and ``100`` returns the maximum. Intermediate values
            interpolate between neighboring ranks.

    Returns:
        float: Interpolated percentile value using the same units as
        ``sorted_values``.

    Raises:
        ValueError: If ``sorted_values`` is empty or ``percent`` is outside
        ``[0, 100]``.

    Examples:
        >>> percentile([1.0, 3.0], 50.0)
        2.0
    """
    if len(sorted_values) == 0:
        raise ValueError("sorted_values must contain at least one value.")
    if percent < 0.0 or percent > 100.0:
        raise ValueError("percent must be in the closed interval [0, 100].")

    rank = (percent / 100.0) * (len(sorted_values) - 1)
    lower_index = int(math.floor(rank))
    upper_index = int(math.ceil(rank))
    if lower_index == upper_index:
        return float(sorted_values[lower_index])

    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]
    weight = rank - lower_index
    return float(lower_value + (upper_value - lower_value) * weight)


def summarize_elapsed_times(policy_name: str, elapsed_ms: list[float]) -> dict[str, Any]:
    """Summarize elapsed-time samples for one policy.

    Args:
        policy_name (str): Policy identifier used in printed and CSV outputs.
            The benchmark uses ``"policy_a"`` for evenly spaced selection and
            ``"policy_c"`` for greedy data-driven selection.
        elapsed_ms (list[float]): Per-repetition elapsed times in milliseconds.
            The list must be non-empty. Larger values mean slower selection.

    Returns:
        dict[str, Any]: Summary row containing count, mean, median, standard
        deviation, selected percentiles, maximum, minimum, and total time.

    Raises:
        ValueError: If ``elapsed_ms`` is empty.
    """
    if len(elapsed_ms) == 0:
        raise ValueError("elapsed_ms must contain at least one benchmark sample.")

    sorted_values = sorted(float(value) for value in elapsed_ms)
    std_ms = statistics.stdev(sorted_values) if len(sorted_values) > 1 else 0.0
    return {
        "policy": policy_name,
        "n": len(sorted_values),
        "mean_ms": statistics.fmean(sorted_values),
        "median_ms": statistics.median(sorted_values),
        "std_ms": std_ms,
        "min_ms": sorted_values[0],
        "p25_ms": percentile(sorted_values, 25.0),
        "p75_ms": percentile(sorted_values, 75.0),
        "p90_ms": percentile(sorted_values, 90.0),
        "p95_ms": percentile(sorted_values, 95.0),
        "max_ms": sorted_values[-1],
        "total_ms": math.fsum(sorted_values),
    }


def time_policy_a_selection() -> float:
    """Measure the average time to build all Policy A selections once.

    Args:
        None: The function uses module-level ``TOTAL_PORTS``,
        ``TARGET_PORTS``, and ``POLICY_A_INNER_LOOPS``.

    Returns:
        float: Average elapsed time in milliseconds for one full Policy A
        selection pass across all configured budgets.

    Raises:
        ValueError: If any target budget is invalid for ``TOTAL_PORTS``.
    """
    start_ns = time.perf_counter_ns()
    for _ in range(POLICY_A_INNER_LOOPS):
        # Policy A has no data-dependent learning step, so all configured
        # budgets can be generated directly from the antenna aperture size.
        for n_ports in TARGET_PORTS:
            build_policy_a_indices(total_ports=TOTAL_PORTS, n_ports=n_ports)
    elapsed_ns = time.perf_counter_ns() - start_ns
    return float(elapsed_ns / POLICY_A_INNER_LOOPS / 1_000_000.0)


def time_policy_c_selection(regime_data: np.ndarray, design_indices: np.ndarray) -> float:
    """Measure the time to build one Policy C greedy order.

    Args:
        regime_data (np.ndarray): Loaded KMS regime matrix with shape
            ``(n_samples, TOTAL_PORTS)``. The matrix is reused across
            repetitions so the benchmark excludes file loading time.
        design_indices (np.ndarray): Row indices used as the design split for
            this repetition. Larger design splits increase Policy C cost
            because each greedy step scans more rows.

    Returns:
        float: Elapsed time in milliseconds for thresholding the design split,
        computing Policy B tie-break scores, and building the greedy Policy C
        order up to ``max(TARGET_PORTS)``.

    Raises:
        ValueError: If the regime width does not match ``TOTAL_PORTS`` or if
        shared policy helpers reject inconsistent inputs.
    """
    if regime_data.shape[1] != TOTAL_PORTS:
        raise ValueError(f"Expected {TOTAL_PORTS} ports, got {regime_data.shape[1]}.")

    start_ns = time.perf_counter_ns()

    # Policy C must learn from the design split. The thresholded matrix is the
    # task-relevant representation used by both the greedy objective and the
    # Policy B tie-break scores.
    design_values = regime_data[design_indices]
    design_binary = threshold_to_binary(design_values, threshold=THRESHOLD, snr_linear=SNR_LINEAR)
    design_means = np.mean(design_values, axis=0, dtype=np.float64)
    _, policy_b_scores = build_policy_b_order(design_binary=design_binary, design_means=design_means)
    build_policy_c_order(
        design_binary=design_binary,
        design_means=design_means,
        policy_b_scores=policy_b_scores,
        max_budget=max(TARGET_PORTS),
    )

    elapsed_ns = time.perf_counter_ns() - start_ns
    return float(elapsed_ns / 1_000_000.0)


def format_summary_row(row: dict[str, Any]) -> str:
    """Format one summary row for terminal output.

    Args:
        row (dict[str, Any]): Summary dictionary returned by
            ``summarize_elapsed_times``. Numeric elapsed-time values are
            expected to be in milliseconds.

    Returns:
        str: Human-readable one-line summary with count, mean, median,
        standard deviation, p95, min, and max.

    Raises:
        KeyError: If a required summary key is missing.
    """
    return (
        f"{row['policy']}: n={row['n']}, mean={row['mean_ms']:.6f} ms, "
        f"median={row['median_ms']:.6f} ms, std={row['std_ms']:.6f} ms, "
        f"p95={row['p95_ms']:.6f} ms, min={row['min_ms']:.6f} ms, "
        f"max={row['max_ms']:.6f} ms"
    )


def write_summary_text(output_path: Path, summary_rows: list[dict[str, Any]]) -> Path:
    """Write a compact text summary for the benchmark.

    Args:
        output_path (Path): Destination text file. Parent directories must be
            writable by the current process.
        summary_rows (list[dict[str, Any]]): Policy-level summary rows. The
            list must contain one ``policy_a`` row and one ``policy_c`` row so
            the C/A ratio can be reported.

    Returns:
        Path: Written text file path.

    Raises:
        KeyError: If either required policy row is missing.
        OSError: If the summary file cannot be written.
    """
    summary_by_policy = {str(row["policy"]): row for row in summary_rows}
    policy_a = summary_by_policy["policy_a"]
    policy_c = summary_by_policy["policy_c"]
    mean_ratio = float(policy_c["mean_ms"]) / float(policy_a["mean_ms"])
    median_ratio = float(policy_c["median_ms"]) / float(policy_a["median_ms"])

    lines = [
        "Policy A vs Policy C selection-time benchmark",
        "",
        f"Regimes: {len(KMS_REGIME_LABELS)}",
        f"Benchmark repetitions per regime: {NUM_BENCHMARK_REPS}",
        f"Target budgets: {TARGET_PORTS}",
        f"Policy A inner loops per measurement: {POLICY_A_INNER_LOOPS}",
        "",
        format_summary_row(policy_a),
        format_summary_row(policy_c),
        "",
        f"Mean C/A time ratio: {mean_ratio:.2f}x",
        f"Median C/A time ratio: {median_ratio:.2f}x",
        "",
    ]

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_policy_ac_complexity_benchmark() -> dict[str, Path]:
    """Run the Policy A/C selection-time benchmark and save outputs.

    Args:
        None: Benchmark parameters are controlled by module-level constants.

    Returns:
        dict[str, Path]: Paths to the detailed CSV, summary CSV, and text
        summary files.

    Raises:
        FileNotFoundError: If any configured KMS regime file is missing.
        ValueError: If loaded data shape or benchmark configuration is invalid.
        OSError: If output files cannot be written.
    """
    if NUM_BENCHMARK_REPS < 1:
        raise ValueError("NUM_BENCHMARK_REPS must be at least 1.")
    if len(TARGET_PORTS) == 0:
        raise ValueError("TARGET_PORTS must contain at least one budget.")

    output_dir = ensure_directory(OUTPUT_DIR)
    detail_rows: list[dict[str, Any]] = []
    policy_a_elapsed_ms: list[float] = []
    policy_c_elapsed_ms: list[float] = []

    for regime_index, regime_label in enumerate(KMS_REGIME_LABELS):
        print(f"[benchmark_policy_ac_complexity_kms] Loading {regime_label}", flush=True)
        regime_data = load_kms_regime(regime_label=regime_label, common_path=COMMON_DATASET_PATH)

        for rep_index in range(NUM_BENCHMARK_REPS):
            rng = build_rep_rng(base_seed=DATA_SEED, regime_index=regime_index, rep_index=rep_index)
            design_indices, _ = split_design_eval_indices(
                n_samples=regime_data.shape[0],
                eval_fraction=MC_EVAL_FRACTION,
                rng=rng,
            )

            policy_a_ms = time_policy_a_selection()
            policy_c_ms = time_policy_c_selection(regime_data=regime_data, design_indices=design_indices)
            policy_a_elapsed_ms.append(policy_a_ms)
            policy_c_elapsed_ms.append(policy_c_ms)

            detail_rows.append(
                {
                    "policy": "policy_a",
                    "dataset": regime_label,
                    "regime_index": regime_index,
                    "rep": rep_index,
                    "elapsed_ms": f"{policy_a_ms:.9f}",
                    "design_size": int(design_indices.shape[0]),
                    "max_budget": max(TARGET_PORTS),
                }
            )
            detail_rows.append(
                {
                    "policy": "policy_c",
                    "dataset": regime_label,
                    "regime_index": regime_index,
                    "rep": rep_index,
                    "elapsed_ms": f"{policy_c_ms:.9f}",
                    "design_size": int(design_indices.shape[0]),
                    "max_budget": max(TARGET_PORTS),
                }
            )

        del regime_data

    summary_rows = [
        summarize_elapsed_times(policy_name="policy_a", elapsed_ms=policy_a_elapsed_ms),
        summarize_elapsed_times(policy_name="policy_c", elapsed_ms=policy_c_elapsed_ms),
    ]

    detail_path = write_csv_rows_atomic(output_dir / "policy_ac_complexity_details.csv", DETAIL_FIELDNAMES, detail_rows)
    summary_path = write_csv_rows_atomic(output_dir / "policy_ac_complexity_summary.csv", SUMMARY_FIELDNAMES, summary_rows)
    text_path = write_summary_text(output_dir / "summary.txt", summary_rows)

    print("")
    for row in summary_rows:
        print(format_summary_row(row))
    print(
        "Mean C/A time ratio: "
        f"{float(summary_rows[1]['mean_ms']) / float(summary_rows[0]['mean_ms']):.2f}x"
    )
    print(f"Saved details: {detail_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved text summary: {text_path}")

    return {
        "details": detail_path,
        "summary": summary_path,
        "text_summary": text_path,
    }


if __name__ == "__main__":
    run_policy_ac_complexity_benchmark()
