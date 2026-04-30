"""Analyze policy-ranking sensitivity to the outage threshold on KMS data.

The script reruns the port-selection logic for multiple outage thresholds
``eta_th`` and measures how often the best policy changes. Policies B and C are
threshold-dependent, so their selection orders must be rebuilt for every
threshold instead of reusing the existing ``eta_th = 0.8`` Monte Carlo outputs.
"""

import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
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
    evaluate_selected_ports,
    format_indices_one_based,
    load_kms_regime,
    split_design_eval_indices,
    threshold_to_binary,
    write_csv_rows_atomic,
)


# -----------------------------------------------------------------------------
# Sensitivity configuration
# -----------------------------------------------------------------------------
COMMON_DATASET_PATH = DEFAULT_DATASET_ROOT_PATH
OUTPUT_DIR = (
    REPO_ROOT
    / "results"
    / "dataset_analysis"
    / "full_kappa_mu_dataset"
    / "threshold_sensitivity_policy_ranking"
)
DATA_SEED = 0
SNR_LINEAR = 1.0
TOTAL_PORTS = 100
TARGET_PORTS = (3, 4, 5, 6, 7)
THRESHOLDS = (0.6, 0.7, 0.8, 0.9, 1.0)
REFERENCE_THRESHOLD = 0.8
NUM_MC_REPS = 5
MC_EVAL_FRACTION = 0.20
FIGURE_FORMATS = ("png", "pdf")
POLICY_ORDER = ("policy_a", "policy_b", "policy_c")
POLICY_LABELS = {
    "policy_a": "Policy A",
    "policy_b": "Policy B",
    "policy_c": "Policy C",
}
POLICY_COLORS = {
    "policy_a": "tab:blue",
    "policy_b": "tab:orange",
    "policy_c": "tab:green",
}

DETAIL_FIELDNAMES = (
    "threshold",
    "policy",
    "dataset",
    "regime_index",
    "rep",
    "n_ports",
    "design_size",
    "eval_size",
    "selection_order_1based",
    "observed_op",
    "n_eval",
    "n_outage",
)
SUMMARY_FIELDNAMES = (
    "threshold",
    "policy",
    "dataset",
    "regime_index",
    "n_ports",
    "n",
    "mean_observed_op",
    "std_observed_op",
    "median_observed_op",
    "min_observed_op",
    "max_observed_op",
)
BEST_POLICY_FIELDNAMES = (
    "threshold",
    "dataset",
    "regime_index",
    "n_ports",
    "best_policy",
    "best_mean_observed_op",
    "second_policy",
    "second_mean_observed_op",
    "margin_to_second",
)
WINNER_COUNT_FIELDNAMES = (
    "threshold",
    "policy",
    "winner_count",
    "winner_share",
)
STABILITY_FIELDNAMES = (
    "threshold",
    "reference_threshold",
    "total_cells",
    "stable_cells",
    "changed_cells",
    "changed_fraction",
)


def threshold_key(threshold: float) -> str:
    """Format one threshold value for stable CSV keys and plot labels.

    Args:
        threshold (float): Outage threshold in linear units. The value is
            expected to be one of ``THRESHOLDS``. Values that differ below six
            decimal places are intentionally represented by the same string
            because the configured threshold grid is coarse.

    Returns:
        str: Compact decimal string used consistently across CSV outputs.

    Raises:
        ValueError: If ``threshold`` is not finite.
    """
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite.")
    return f"{threshold:.6g}"


def save_figure(fig: plt.Figure, output_base: Path) -> dict[str, Path]:
    """Save one Matplotlib figure in all configured output formats.

    Args:
        fig (plt.Figure): Figure object to save.
        output_base (Path): Output path without file suffix. The parent
            directory must be writable.

    Returns:
        dict[str, Path]: Saved paths keyed by file extension.

    Raises:
        OSError: If any figure file cannot be written.
    """
    ensure_directory(output_base.parent)
    outputs: dict[str, Path] = {}
    for suffix in FIGURE_FORMATS:
        output_path = output_base.with_suffix(f".{suffix}")
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        outputs[suffix] = output_path
    return outputs


def evaluate_threshold_split(
    threshold: float,
    regime_label: str,
    regime_index: int,
    rep_index: int,
    design_values: np.ndarray,
    eval_values: np.ndarray,
    design_means: np.ndarray,
) -> list[dict[str, Any]]:
    """Evaluate Policies A, B, and C for one threshold and split.

    Args:
        threshold (float): Outage threshold ``eta_th`` used to binarize the
            design and evaluation matrices. Larger values make success harder,
            usually increasing observed outage and potentially changing B/C
            rankings because their scores are threshold-dependent.
        regime_label (str): KMS regime label being processed.
        regime_index (int): Zero-based regime index in ``KMS_REGIME_LABELS``.
        rep_index (int): Zero-based Monte Carlo repetition index.
        design_values (np.ndarray): Design split with shape
            ``(n_design_samples, TOTAL_PORTS)`` used to learn Policies B and C.
        eval_values (np.ndarray): Evaluation split with shape
            ``(n_eval_samples, TOTAL_PORTS)`` used to score all policies.
        design_means (np.ndarray): Per-port means on ``design_values``. These
            means are independent of ``threshold`` and are reused across the
            threshold grid for the same repetition.

    Returns:
        list[dict[str, Any]]: Detailed result rows for every configured policy
        and budget.

    Raises:
        ValueError: If input shapes are inconsistent or helper functions reject
        an invalid threshold, budget, or policy input.
    """
    if design_values.shape[1] != TOTAL_PORTS or eval_values.shape[1] != TOTAL_PORTS:
        raise ValueError(f"Expected {TOTAL_PORTS} ports in both design and evaluation splits.")

    design_binary = threshold_to_binary(design_values, threshold=threshold, snr_linear=SNR_LINEAR)
    eval_binary = threshold_to_binary(eval_values, threshold=threshold, snr_linear=SNR_LINEAR)
    policy_b_order, policy_b_scores = build_policy_b_order(
        design_binary=design_binary,
        design_means=design_means,
    )
    policy_c_order = build_policy_c_order(
        design_binary=design_binary,
        design_means=design_means,
        policy_b_scores=policy_b_scores,
        max_budget=max(TARGET_PORTS),
    )

    rows: list[dict[str, Any]] = []
    for n_ports in TARGET_PORTS:
        policy_a_indices = build_policy_a_indices(total_ports=TOTAL_PORTS, n_ports=n_ports)
        policy_indices = {
            "policy_a": policy_a_indices,
            "policy_b": policy_b_order[:n_ports],
            "policy_c": policy_c_order[:n_ports],
        }

        for policy_name in POLICY_ORDER:
            selected_indices = policy_indices[policy_name]
            observed_op, n_eval, n_outage = evaluate_selected_ports(
                binary_eval=eval_binary,
                selected_indices=selected_indices,
            )
            rows.append(
                {
                    "threshold": threshold_key(threshold),
                    "policy": policy_name,
                    "dataset": regime_label,
                    "regime_index": int(regime_index),
                    "rep": int(rep_index),
                    "n_ports": int(n_ports),
                    "design_size": int(design_values.shape[0]),
                    "eval_size": int(eval_values.shape[0]),
                    "selection_order_1based": format_indices_one_based(selected_indices),
                    "observed_op": f"{observed_op:.10f}",
                    "n_eval": int(n_eval),
                    "n_outage": int(n_outage),
                }
            )

    return rows


def summarize_detail_rows(
    detail_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate detailed Monte Carlo rows into ranking and stability tables.

    Args:
        detail_rows (list[dict[str, Any]]): Per-repetition rows emitted by
            ``evaluate_threshold_split``. Rows must include all policies for
            every threshold, regime, and budget.

    Returns:
        tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        ``(summary_rows, best_policy_rows, winner_count_rows, stability_rows)``.

    Raises:
        ValueError: If no detail rows are provided, if any ranking cell is
        missing a policy, or if ``REFERENCE_THRESHOLD`` is absent from the
        configured results.
    """
    if len(detail_rows) == 0:
        raise ValueError("detail_rows must contain at least one row.")

    values_by_key: dict[tuple[str, str, str, int, int], list[float]] = defaultdict(list)
    regime_index_by_key: dict[tuple[str, str, int], int] = {}

    for row in detail_rows:
        threshold = str(row["threshold"])
        policy = str(row["policy"])
        dataset = str(row["dataset"])
        regime_index = int(row["regime_index"])
        n_ports = int(row["n_ports"])
        values_by_key[(threshold, policy, dataset, regime_index, n_ports)].append(float(row["observed_op"]))
        regime_index_by_key[(threshold, dataset, n_ports)] = regime_index

    summary_rows: list[dict[str, Any]] = []
    mean_by_ranking_key: dict[tuple[str, str, int, str], float] = {}
    for key in sorted(values_by_key):
        threshold, policy, dataset, regime_index, n_ports = key
        values = np.array(values_by_key[key], dtype=np.float64)
        std_value = float(np.std(values, ddof=1)) if values.shape[0] > 1 else 0.0
        mean_value = float(np.mean(values))
        summary_rows.append(
            {
                "threshold": threshold,
                "policy": policy,
                "dataset": dataset,
                "regime_index": int(regime_index),
                "n_ports": int(n_ports),
                "n": int(values.shape[0]),
                "mean_observed_op": f"{mean_value:.10f}",
                "std_observed_op": f"{std_value:.10f}",
                "median_observed_op": f"{float(np.median(values)):.10f}",
                "min_observed_op": f"{float(np.min(values)):.10f}",
                "max_observed_op": f"{float(np.max(values)):.10f}",
            }
        )
        mean_by_ranking_key[(threshold, dataset, int(n_ports), policy)] = mean_value

    ranking_cells = sorted(regime_index_by_key)
    best_policy_rows: list[dict[str, Any]] = []
    winners_by_threshold: dict[str, list[str]] = defaultdict(list)
    winner_by_cell: dict[tuple[str, str, int], str] = {}

    for threshold, dataset, n_ports in ranking_cells:
        policy_means = []
        for policy_name in POLICY_ORDER:
            ranking_key = (threshold, dataset, n_ports, policy_name)
            if ranking_key not in mean_by_ranking_key:
                raise ValueError(f"Missing policy result for ranking cell: {ranking_key}")
            policy_means.append((policy_name, mean_by_ranking_key[ranking_key]))

        # Exact ties are unlikely with averaged Monte Carlo values. The policy
        # order keeps the classification deterministic if one does occur.
        ranked = sorted(policy_means, key=lambda item: (item[1], POLICY_ORDER.index(item[0])))
        best_policy, best_mean = ranked[0]
        second_policy, second_mean = ranked[1]
        winners_by_threshold[threshold].append(best_policy)
        winner_by_cell[(threshold, dataset, n_ports)] = best_policy
        best_policy_rows.append(
            {
                "threshold": threshold,
                "dataset": dataset,
                "regime_index": int(regime_index_by_key[(threshold, dataset, n_ports)]),
                "n_ports": int(n_ports),
                "best_policy": best_policy,
                "best_mean_observed_op": f"{best_mean:.10f}",
                "second_policy": second_policy,
                "second_mean_observed_op": f"{second_mean:.10f}",
                "margin_to_second": f"{float(second_mean - best_mean):.10f}",
            }
        )

    winner_count_rows = build_winner_count_rows(winners_by_threshold=winners_by_threshold)
    stability_rows = build_stability_rows(winner_by_cell=winner_by_cell)
    return summary_rows, best_policy_rows, winner_count_rows, stability_rows


def build_winner_count_rows(winners_by_threshold: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Count how many ranking cells each policy wins at each threshold.

    Args:
        winners_by_threshold (dict[str, list[str]]): Mapping from threshold key
            to best-policy labels across all regime/budget cells.

    Returns:
        list[dict[str, Any]]: Winner counts and shares for each threshold and
        policy.

    Raises:
        ValueError: If any threshold has no winner entries.
    """
    rows: list[dict[str, Any]] = []
    for threshold in sorted(winners_by_threshold, key=float):
        winners = winners_by_threshold[threshold]
        if len(winners) == 0:
            raise ValueError(f"Threshold {threshold} has no winner entries.")
        for policy_name in POLICY_ORDER:
            count = int(sum(1 for winner in winners if winner == policy_name))
            rows.append(
                {
                    "threshold": threshold,
                    "policy": policy_name,
                    "winner_count": count,
                    "winner_share": f"{float(count / len(winners)):.10f}",
                }
            )
    return rows


def build_stability_rows(winner_by_cell: dict[tuple[str, str, int], str]) -> list[dict[str, Any]]:
    """Measure classification changes relative to ``REFERENCE_THRESHOLD``.

    Args:
        winner_by_cell (dict[tuple[str, str, int], str]): Best policy keyed by
            ``(threshold, dataset, n_ports)``.

    Returns:
        list[dict[str, Any]]: Threshold-level stability rows with changed-cell
        counts and fractions relative to ``REFERENCE_THRESHOLD``.

    Raises:
        ValueError: If the reference threshold is absent or any non-reference
        threshold has a different set of dataset/budget cells.
    """
    reference = threshold_key(REFERENCE_THRESHOLD)
    thresholds = sorted({key[0] for key in winner_by_cell}, key=float)
    if reference not in thresholds:
        raise ValueError(f"REFERENCE_THRESHOLD={REFERENCE_THRESHOLD} is absent from the results.")

    reference_cells = {
        (dataset, n_ports): winner
        for threshold, dataset, n_ports in winner_by_cell
        if threshold == reference
        for winner in [winner_by_cell[(threshold, dataset, n_ports)]]
    }

    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        threshold_cells = {
            (dataset, n_ports): winner
            for cell_threshold, dataset, n_ports in winner_by_cell
            if cell_threshold == threshold
            for winner in [winner_by_cell[(cell_threshold, dataset, n_ports)]]
        }
        if set(threshold_cells) != set(reference_cells):
            raise ValueError(f"Threshold {threshold} does not match the reference cell set.")

        changed_count = int(
            sum(1 for cell_key, reference_winner in reference_cells.items() if threshold_cells[cell_key] != reference_winner)
        )
        total_cells = len(reference_cells)
        rows.append(
            {
                "threshold": threshold,
                "reference_threshold": reference,
                "total_cells": int(total_cells),
                "stable_cells": int(total_cells - changed_count),
                "changed_cells": int(changed_count),
                "changed_fraction": f"{float(changed_count / total_cells):.10f}",
            }
        )

    return rows


def plot_winner_counts(winner_count_rows: list[dict[str, Any]], output_base: Path) -> dict[str, Path]:
    """Plot stacked winner counts by threshold.

    Args:
        winner_count_rows (list[dict[str, Any]]): Rows from
            ``build_winner_count_rows``.
        output_base (Path): Output path without suffix.

    Returns:
        dict[str, Path]: Saved figure paths keyed by suffix.

    Raises:
        ValueError: If the count table is empty.
        OSError: If the figure cannot be written.
    """
    if len(winner_count_rows) == 0:
        raise ValueError("winner_count_rows must not be empty.")

    thresholds = sorted({str(row["threshold"]) for row in winner_count_rows}, key=float)
    x_positions = np.arange(len(thresholds), dtype=np.float64)
    bottom = np.zeros(len(thresholds), dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for policy_name in POLICY_ORDER:
        counts = np.array(
            [
                int(next(row["winner_count"] for row in winner_count_rows if row["threshold"] == threshold and row["policy"] == policy_name))
                for threshold in thresholds
            ],
            dtype=np.float64,
        )
        ax.bar(
            x_positions,
            counts,
            bottom=bottom,
            color=POLICY_COLORS[policy_name],
            label=POLICY_LABELS[policy_name],
        )
        bottom += counts

    ax.set_xlabel(r"Threshold $\eta_{\mathrm{th}}$")
    ax.set_ylabel("Winning regime-budget cells")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(thresholds)
    ax.legend(loc="best", frameon=False)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.7)
    fig.tight_layout()
    outputs = save_figure(fig=fig, output_base=output_base)
    plt.close(fig)
    return outputs


def plot_stability(stability_rows: list[dict[str, Any]], output_base: Path) -> dict[str, Path]:
    """Plot classification-change fraction relative to the reference threshold.

    Args:
        stability_rows (list[dict[str, Any]]): Rows from
            ``build_stability_rows``.
        output_base (Path): Output path without suffix.

    Returns:
        dict[str, Path]: Saved figure paths keyed by suffix.

    Raises:
        ValueError: If ``stability_rows`` is empty.
        OSError: If the figure cannot be written.
    """
    if len(stability_rows) == 0:
        raise ValueError("stability_rows must not be empty.")

    rows = sorted(stability_rows, key=lambda row: float(row["threshold"]))
    thresholds = np.array([float(row["threshold"]) for row in rows], dtype=np.float64)
    changed_fraction = np.array([float(row["changed_fraction"]) for row in rows], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.plot(thresholds, 100.0 * changed_fraction, color="black", marker="o", linewidth=1.4)
    ax.set_xlabel(r"Threshold $\eta_{\mathrm{th}}$")
    ax.set_ylabel("Changed classifications vs. 0.8 (%)")
    ax.set_xticks(thresholds)
    max_percent = float(100.0 * np.max(changed_fraction))
    ax.set_ylim(0.0, max(20.0, 5.0 * math.ceil(max_percent / 5.0)))
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    fig.tight_layout()
    outputs = save_figure(fig=fig, output_base=output_base)
    plt.close(fig)
    return outputs


def plot_mean_observed_op(summary_rows: list[dict[str, Any]], output_base: Path) -> dict[str, Path]:
    """Plot average observed outage by policy and threshold.

    Args:
        summary_rows (list[dict[str, Any]]): Aggregated rows returned by
            ``summarize_detail_rows``. Each row contributes one regime/budget
            mean, so the plotted values weight regime-budget cells equally.
        output_base (Path): Output path without suffix.

    Returns:
        dict[str, Path]: Saved figure paths keyed by suffix.

    Raises:
        ValueError: If ``summary_rows`` is empty.
        OSError: If the figure cannot be written.
    """
    if len(summary_rows) == 0:
        raise ValueError("summary_rows must not be empty.")

    thresholds = sorted({str(row["threshold"]) for row in summary_rows}, key=float)
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    for policy_name in POLICY_ORDER:
        means = []
        for threshold in thresholds:
            values = [
                float(row["mean_observed_op"])
                for row in summary_rows
                if row["threshold"] == threshold and row["policy"] == policy_name
            ]
            if len(values) == 0:
                raise ValueError(f"Missing summary values for {policy_name} at threshold {threshold}.")
            means.append(float(np.mean(values)))

        ax.plot(
            np.array([float(value) for value in thresholds], dtype=np.float64),
            np.array(means, dtype=np.float64),
            marker="o",
            linewidth=1.4,
            color=POLICY_COLORS[policy_name],
            label=POLICY_LABELS[policy_name],
        )

    ax.set_xlabel(r"Threshold $\eta_{\mathrm{th}}$")
    ax.set_ylabel("Mean observed OP")
    ax.set_xticks(np.array([float(value) for value in thresholds], dtype=np.float64))
    ax.legend(loc="best", frameon=False)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    fig.tight_layout()
    outputs = save_figure(fig=fig, output_base=output_base)
    plt.close(fig)
    return outputs


def write_discussion(
    output_path: Path,
    winner_count_rows: list[dict[str, Any]],
    stability_rows: list[dict[str, Any]],
) -> Path:
    """Write a short Portuguese discussion of threshold sensitivity.

    Args:
        output_path (Path): Markdown destination path.
        winner_count_rows (list[dict[str, Any]]): Policy winner counts by
            threshold.
        stability_rows (list[dict[str, Any]]): Classification-change fractions
            relative to ``REFERENCE_THRESHOLD``.

    Returns:
        Path: Written discussion path.

    Raises:
        ValueError: If either input table is empty.
        OSError: If the Markdown file cannot be written.
    """
    if len(winner_count_rows) == 0 or len(stability_rows) == 0:
        raise ValueError("winner_count_rows and stability_rows must not be empty.")

    thresholds = sorted({str(row["threshold"]) for row in winner_count_rows}, key=float)
    count_by_threshold_policy = {
        (str(row["threshold"]), str(row["policy"])): int(row["winner_count"])
        for row in winner_count_rows
    }
    stability_by_threshold = {
        str(row["threshold"]): float(row["changed_fraction"])
        for row in stability_rows
    }
    total_cells = int(stability_rows[0]["total_cells"])
    reference = threshold_key(REFERENCE_THRESHOLD)

    lines = [
        "# Sensibilidade da classificacao ao threshold eta_th",
        "",
        f"A analise usa {len(KMS_REGIME_LABELS)} regimes, {len(TARGET_PORTS)} budgets por regime "
        f"e {NUM_MC_REPS} repeticoes Monte Carlo por par regime-threshold.",
        f"Cada threshold classifica {total_cells} celulas regime-budget pela menor OP observada media.",
        "",
        "## Contagem de vencedores",
        "",
        "| eta_th | Policy A | Policy B | Policy C | Mudancas vs. 0.8 |",
        "|---:|---:|---:|---:|---:|",
    ]

    for threshold in thresholds:
        lines.append(
            f"| {threshold} | "
            f"{count_by_threshold_policy[(threshold, 'policy_a')]} | "
            f"{count_by_threshold_policy[(threshold, 'policy_b')]} | "
            f"{count_by_threshold_policy[(threshold, 'policy_c')]} | "
            f"{100.0 * stability_by_threshold[threshold]:.1f}% |"
        )

    reference_counts = {
        policy_name: count_by_threshold_policy[(reference, policy_name)]
        for policy_name in POLICY_ORDER
    }
    dominant_reference_policy = max(POLICY_ORDER, key=lambda policy_name: reference_counts[policy_name])
    largest_shift_threshold = max(thresholds, key=lambda threshold: stability_by_threshold[threshold])
    largest_shift = stability_by_threshold[largest_shift_threshold]
    lines.extend(
        [
            "",
            "## Justificativa para eta_th=0.8",
            "",
            "No pipeline principal, eta_th=0.8 e o parametro que define o proprio evento de outage "
            "usado para treinar e avaliar as politicas. A escolha fixa um criterio unico de sucesso/falha "
            "em todo o fluxo, da binarizacao dos dados ate a comparacao final entre policies.",
            "Como Policies B e C aprendem diretamente a partir desse evento binario, manter eta_th "
            "constante evita misturar efeito de threshold com efeito de politica. Isso preserva "
            "comparabilidade entre regimes, budgets e repeticoes Monte Carlo do pipeline principal.",
            "A escolha de 0.8 deve ser lida como um ponto operacional de projeto para este estudo: "
            "suficientemente exigente para representar confiabilidade pratica sem tornar o criterio "
            "artificialmente extremo. Portanto, trata-se de um threshold de referencia para o pipeline, "
            "nao de um valor universalmente otimo.",
            "",
            "## Discussao",
            "",
            f"No threshold de referencia eta_th={reference}, a politica dominante por contagem de "
            f"celulas vencedoras e {POLICY_LABELS[dominant_reference_policy]}.",
            f"A maior mudanca de classificacao em relacao a eta_th={reference} ocorre em "
            f"eta_th={largest_shift_threshold}, com {100.0 * largest_shift:.1f}% das celulas mudando "
            "de politica vencedora.",
            "Como Policies B e C sao aprendidas a partir de eventos acima do threshold, variar eta_th "
            "altera tanto a metrica avaliada quanto a propria ordem de selecao dessas politicas. "
            "Policy A, por outro lado, nao depende de eta_th na selecao; sua variacao vem apenas da "
            "avaliacao da OP sob um criterio mais ou menos estrito.",
            "Assim, a estabilidade da classificacao ao longo dos thresholds mede se a conclusao sobre "
            "a politica vencedora e especifica do ponto eta_th=0.8 ou se persiste quando o criterio de "
            "outage muda.",
            "",
        ]
    )

    ensure_directory(output_path.parent)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_threshold_sensitivity_analysis() -> dict[str, Any]:
    """Run threshold-sensitivity analysis, plots, and discussion.

    Args:
        None: The analysis uses module-level constants for thresholds, budgets,
        repetitions, paths, and SNR.

    Returns:
        dict[str, Any]: Paths to generated CSVs, figures, and discussion file.

    Raises:
        FileNotFoundError: If a KMS regime file is missing.
        ValueError: If configuration or generated rows are inconsistent.
        OSError: If outputs cannot be written.
    """
    if len(THRESHOLDS) == 0:
        raise ValueError("THRESHOLDS must contain at least one value.")
    if threshold_key(REFERENCE_THRESHOLD) not in {threshold_key(value) for value in THRESHOLDS}:
        raise ValueError("REFERENCE_THRESHOLD must be included in THRESHOLDS.")
    if NUM_MC_REPS < 1:
        raise ValueError("NUM_MC_REPS must be at least 1.")

    output_dir = ensure_directory(OUTPUT_DIR)
    detail_rows: list[dict[str, Any]] = []

    for regime_index, regime_label in enumerate(KMS_REGIME_LABELS):
        print(
            f"[threshold_sensitivity] Loading regime {regime_index + 1}/{len(KMS_REGIME_LABELS)}: {regime_label}",
            flush=True,
        )
        regime_data = load_kms_regime(regime_label=regime_label, common_path=COMMON_DATASET_PATH)
        if regime_data.shape[1] != TOTAL_PORTS:
            raise ValueError(f"Regime {regime_label} has {regime_data.shape[1]} ports, expected {TOTAL_PORTS}.")

        for rep_index in range(NUM_MC_REPS):
            rng = build_rep_rng(base_seed=DATA_SEED, regime_index=regime_index, rep_index=rep_index)
            design_indices, eval_indices = split_design_eval_indices(
                n_samples=regime_data.shape[0],
                eval_fraction=MC_EVAL_FRACTION,
                rng=rng,
            )

            # The row split is shared across thresholds so changes in ranking
            # are attributable to eta_th rather than different Monte Carlo
            # samples.
            design_values = regime_data[design_indices]
            eval_values = regime_data[eval_indices]
            design_means = np.mean(design_values, axis=0, dtype=np.float64)

            for threshold in THRESHOLDS:
                detail_rows.extend(
                    evaluate_threshold_split(
                        threshold=threshold,
                        regime_label=regime_label,
                        regime_index=regime_index,
                        rep_index=rep_index,
                        design_values=design_values,
                        eval_values=eval_values,
                        design_means=design_means,
                    )
                )

            del design_values, eval_values, design_means

        del regime_data

    summary_rows, best_policy_rows, winner_count_rows, stability_rows = summarize_detail_rows(detail_rows)

    detail_path = write_csv_rows_atomic(output_dir / "threshold_sensitivity_details.csv", DETAIL_FIELDNAMES, detail_rows)
    summary_path = write_csv_rows_atomic(output_dir / "threshold_sensitivity_summary.csv", SUMMARY_FIELDNAMES, summary_rows)
    best_policy_path = write_csv_rows_atomic(
        output_dir / "threshold_sensitivity_best_policy.csv",
        BEST_POLICY_FIELDNAMES,
        best_policy_rows,
    )
    winner_count_path = write_csv_rows_atomic(
        output_dir / "threshold_sensitivity_winner_counts.csv",
        WINNER_COUNT_FIELDNAMES,
        winner_count_rows,
    )
    stability_path = write_csv_rows_atomic(
        output_dir / "threshold_sensitivity_stability.csv",
        STABILITY_FIELDNAMES,
        stability_rows,
    )

    figure_dir = ensure_directory(output_dir / "figures")
    winner_count_figures = plot_winner_counts(
        winner_count_rows=winner_count_rows,
        output_base=figure_dir / "winner_counts_by_threshold",
    )
    stability_figures = plot_stability(
        stability_rows=stability_rows,
        output_base=figure_dir / "classification_changes_vs_reference",
    )
    mean_op_figures = plot_mean_observed_op(
        summary_rows=summary_rows,
        output_base=figure_dir / "mean_observed_op_by_threshold",
    )
    discussion_path = write_discussion(
        output_path=output_dir / "threshold_sensitivity_discussion.md",
        winner_count_rows=winner_count_rows,
        stability_rows=stability_rows,
    )

    print("")
    print(f"Saved detail rows: {detail_path}")
    print(f"Saved summary rows: {summary_path}")
    print(f"Saved best-policy rows: {best_policy_path}")
    print(f"Saved winner counts: {winner_count_path}")
    print(f"Saved stability rows: {stability_path}")
    print(f"Saved discussion: {discussion_path}")
    print("Saved figures:")
    for figure_group in (winner_count_figures, stability_figures, mean_op_figures):
        for figure_path in figure_group.values():
            print(f"  {figure_path}")

    return {
        "details": detail_path,
        "summary": summary_path,
        "best_policy": best_policy_path,
        "winner_counts": winner_count_path,
        "stability": stability_path,
        "discussion": discussion_path,
        "winner_count_figures": winner_count_figures,
        "stability_figures": stability_figures,
        "mean_op_figures": mean_op_figures,
    }


if __name__ == "__main__":
    run_threshold_sensitivity_analysis()
