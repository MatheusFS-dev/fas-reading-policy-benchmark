"""Generate publication-ready figures for the IEEE-style paper.

This script is intentionally lightweight: it does not re-run the Monte Carlo
simulation. Instead, it *re-plots* the key figures directly from the analysis
CSVs produced by:

- `src/architectures/dataset_analysis/analyze_policy_bc_vs_policy_a_kms.py`

The goal is to produce article-friendly assets (vector PDF + high-DPI PNG) with
consistent fonts, sizes, and tight bounding boxes, saved under:

- `src/architectures/dataset_analysis/paper/figures/`

Expected inputs (already present after the analysis run completes):
- `<analysis>/run_config.json`
- `<analysis>/best_policy_by_regime_and_budget.csv`
- `<analysis>/cross_regime_summary.csv`
- `<analysis>/<regime>/combined_policy_rows.csv`

Usage:
    python src/architectures/dataset_analysis/paper/generate_paper_figures.py

Notes:
- This file intentionally avoids any CLI argument parsing (no `argparse`).
- To enable LaTeX text rendering in Matplotlib (optional), set:
    `FAS_PAPER_USETEX=1`
  Be aware this requires a working LaTeX installation and can slow rendering.
"""

import csv
import json
import os
import re
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

# SciPy is optional. If unavailable, we fall back to Normal approximations for
# critical values used in the forest plot.
try:
    from scipy.stats import t as student_t
except Exception:
    student_t = None

try:
    import matplotlib

    # Use a non-interactive backend so the script works on headless machines and CI.
    matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
except Exception as exc:
    raise RuntimeError(
        "Matplotlib failed to import. This is commonly caused by a binary mismatch "
        "between NumPy and Matplotlib (for example, NumPy 2.x with Matplotlib extensions "
        "compiled against NumPy 1.x). Run this script in the same conda environment used "
        "by the project, or reinstall NumPy/Matplotlib to compatible versions."
    ) from exc


CURRENT_FILE = Path(__file__).resolve()
REPO_ROOT = next(parent for parent in CURRENT_FILE.parents if (parent / "src").is_dir())

DEFAULT_ANALYSIS_DIR = (
    REPO_ROOT
    / "results"
    / "dataset_analysis"
    / "full_kappa_mu_dataset"
    / "analysis_policy_bc_vs_policy_a_kms"
)
DEFAULT_OUTPUT_DIR = CURRENT_FILE.parent / "figures"

# Keep the example regime aligned with the one referenced in `paper.tex`.
DEFAULT_EXAMPLE_REGIME = "kappa0_mu5_m50"

# PDF is the preferred article format (vector). PNG is kept for quick previews.
DEFAULT_OUTPUT_FORMATS: tuple[str, ...] = ("pdf", "png")


_KAPPA_MU_M_REGEX = re.compile(r"^kappa(?P<kappa>-?\d+)_mu(?P<mu>-?\d+)_m(?P<m>-?\d+)$")


def parse_kappa_mu_m_regime_label(regime_label: str) -> tuple[int, int, int]:
    """Parse a regime label like ``kappa5_mu2_m50`` into numeric parameters.

    Args:
        regime_label (str): Regime identifier used throughout the repository.
            The expected format is ``kappa<K>_mu<U>_m<M>``, where:
            - ``K`` is the integer kappa parameter,
            - ``U`` is the integer mu parameter,
            - ``M`` is the integer shadowing parameter ``m``.

    Returns:
        tuple[int, int, int]: Parsed ``(kappa, mu, m)`` values.

    Raises:
        ValueError: If ``regime_label`` does not match the expected format.

    Examples:
        >>> parse_kappa_mu_m_regime_label("kappa0_mu1_m50")
        (0, 1, 50)
    """
    match = _KAPPA_MU_M_REGEX.match(str(regime_label))
    if match is None:
        raise ValueError(f"Unexpected regime label format: {regime_label!r}")

    return int(match.group("kappa")), int(match.group("mu")), int(match.group("m"))


def format_regime_label_mathtext(regime_label: str) -> str:
    r"""Format a regime label using math symbols for publication-quality plots.

    The analysis artifacts use filesystem-friendly identifiers like
    ``kappa5_mu2_m50``. In the paper figures, we prefer mathematical notation
    with Greek symbols and limit cases:
    - ``kappa0`` is shown as $\kappa \to 0$,
    - ``m0`` is shown as $m \to 0$,
    - large ``m`` (e.g., ``m50``) is shown as $m \to \infty$.

    Args:
        regime_label (str): Regime identifier (e.g., ``"kappa5_mu2_m50"``).

    Returns:
        str: Mathtext string suitable for Matplotlib tick labels.

    Raises:
        ValueError: If ``regime_label`` cannot be parsed.

    Examples:
        >>> format_regime_label_mathtext("kappa0_mu5_m50")
        '$\\kappa \\to 0,\\, \\mu = 5,\\, m \\to \\infty$'
    """
    kappa_value, mu_value, m_value = parse_kappa_mu_m_regime_label(regime_label)

    # Use the same symbolic style used in the paper figures: arrows for limit
    # cases, and equalities for finite parameters.
    if kappa_value == 0:
        kappa_part = r"\kappa \to 0"
    else:
        kappa_part = rf"\kappa = {kappa_value}"

    if m_value == 0:
        m_part = r"m \to 0"
    elif m_value >= 50:
        m_part = r"m \to \infty"
    else:
        m_part = rf"m = {m_value}"

    mu_part = rf"\mu = {mu_value}"
    return rf"${kappa_part},\, {mu_part},\, {m_part}$"


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file into a dictionary.

    Args:
        path (Path): Path to the JSON file.

    Returns:
        dict[str, Any]: Parsed JSON payload.

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If the file content is not valid JSON.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file as a list of dict rows.

    Args:
        path (Path): Path to the CSV file.

    Returns:
        list[dict[str, str]]: Rows keyed by header names. All values are kept as
        strings, mirroring the upstream analysis writer.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the CSV header is missing.
    """
    with open(path, "r", encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        if reader.fieldnames is None:
            raise ValueError(f"Missing CSV header in: {path}")
        return [dict(row) for row in reader]


def configure_matplotlib_for_article() -> None:
    """Configure Matplotlib defaults for IEEE-like, publication-friendly plots.

    The intent is to produce figures that drop into a two-column IEEE paper
    without needing per-figure tweaking:
    - serif fonts
    - small, consistent font sizes
    - vector PDF with editable text (TrueType)
    - tight bounding boxes

    Environment variables:
        FAS_PAPER_USETEX:
            If set to "1", enables `text.usetex=True` for Matplotlib.
            If "0" (default), uses Matplotlib's built-in mathtext.

    Returns:
        None: This function mutates Matplotlib's global rcParams.

    Raises:
        RuntimeError: If `FAS_PAPER_USETEX=1` but LaTeX cannot be initialized.
    """
    use_tex = os.environ.get("FAS_PAPER_USETEX", "0").strip() == "1"

    # These defaults target IEEE-style column widths and typographic scale.
    base_rc = {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Times",
            "Nimbus Roman",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.2,
        "lines.markersize": 4.0,
        "savefig.dpi": 300,
        "figure.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }

    # `text.usetex` is optional because it adds an external dependency (LaTeX).
    # When enabled, we keep the preamble minimal to reduce portability issues.
    if use_tex:
        base_rc.update(
            {
                "text.usetex": True,
                "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
            }
        )

    plt.rcParams.update(base_rc)


def save_figure(
    fig: plt.Figure,
    output_base: Path,
    formats: tuple[str, ...] = DEFAULT_OUTPUT_FORMATS,
    dpi: int = 300,
) -> dict[str, Path]:
    """Save a Matplotlib figure in multiple formats with tight cropping.

    Args:
        fig (plt.Figure): Matplotlib figure to save.
        output_base (Path): Base path (without suffix). The function appends
            `.pdf`, `.png`, etc.
        formats (tuple[str, ...]): Output file extensions to generate.
            If it contains "pdf", a vector PDF is produced.
            If it contains "png", a raster PNG is produced.
        dpi (int): Raster resolution used by backends that honor DPI (PNG).
            For PDF, this mostly affects embedded raster elements.

    Returns:
        dict[str, Path]: Mapping from format (e.g., "pdf") to the saved path.

    Raises:
        OSError: If the output files cannot be written.
        ValueError: If `formats` is empty.
    """
    if len(formats) == 0:
        raise ValueError("At least one output format must be provided.")

    output_base.parent.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Path] = {}
    for fmt in formats:
        fmt_norm = fmt.lower().lstrip(".")
        output_path = output_base.with_suffix(f".{fmt_norm}")

        # `bbox_inches='tight'` and small padding reduce whitespace, which is
        # important when figures are packed into a two-column layout.
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.01)
        outputs[fmt_norm] = output_path

    return outputs


def load_analysis_metadata(analysis_dir: Path) -> tuple[list[str], list[int]]:
    """Load regime order and budgets from the analysis `run_config.json`.

    Args:
        analysis_dir (Path): Directory containing the analysis outputs.

    Returns:
        tuple[list[str], list[int]]: (`regime_labels`, `target_ports`).

    Raises:
        FileNotFoundError: If `run_config.json` is missing.
        KeyError: If required keys are missing in the config.
        ValueError: If budgets cannot be parsed as integers.
    """
    run_config = read_json(analysis_dir / "run_config.json")

    regime_labels = [str(value) for value in run_config["regime_labels"]]
    target_ports = [int(value) for value in run_config["target_ports"]]

    # Keep budgets in ascending order for plotting and consistent LaTeX tables.
    target_ports = sorted(set(target_ports))

    return regime_labels, target_ports


def plot_best_policy_heatmap(
    best_policy_rows: list[dict[str, str]],
    regime_labels: list[str],
    target_ports: list[int],
    output_base: Path,
) -> dict[str, Path]:
    """Plot the best (lowest mean observed OP) policy as a regime-vs-budget heatmap.

    Args:
        best_policy_rows (list[dict[str, str]]): Rows from
            `best_policy_by_regime_and_budget.csv`.
        regime_labels (list[str]): Regime ordering to display on the y-axis.
            The order should match the paper narrative and is loaded from the
            analysis `run_config.json`.
        target_ports (list[int]): Observation budgets for the x-axis.
        output_base (Path): Output path without suffix.

    Returns:
        dict[str, Path]: Saved paths by format.

    Raises:
        ValueError: If the CSV contains an unknown policy name.
        OSError: If outputs cannot be written.
    """
    policy_to_value = {"policy_a": 0.0, "policy_b": 1.0, "policy_c": 2.0}

    # Index the CSV for O(1) access when populating the matrix.
    best_policy_by_key: dict[tuple[str, int], str] = {}
    for row in best_policy_rows:
        dataset = str(row["dataset"])
        n_ports = int(row["n_ports"])
        best_policy_by_key[(dataset, n_ports)] = str(row["best_policy"])

    matrix = np.full((len(regime_labels), len(target_ports)), np.nan, dtype=np.float64)
    for regime_index, regime_label in enumerate(regime_labels):
        for budget_index, n_ports in enumerate(target_ports):
            policy_name = best_policy_by_key.get((regime_label, int(n_ports)))
            if policy_name is None:
                continue
            if policy_name not in policy_to_value:
                raise ValueError(f"Unknown policy '{policy_name}' found in best-policy CSV.")
            matrix[regime_index, budget_index] = policy_to_value[policy_name]

    # Mask NaNs so missing cells render as empty/white.
    masked = np.ma.masked_invalid(matrix)

    # Use a discrete colormap + BoundaryNorm so the legend has three solid
    # blocks (no gradients) and each policy maps to exactly one color.
    cmap = ListedColormap(["tab:blue", "tab:orange", "tab:green"])
    cmap.set_bad(color="white")
    boundaries = np.array([-0.5, 0.5, 1.5, 2.5], dtype=np.float64)
    norm = BoundaryNorm(boundaries, ncolors=cmap.N)

    # Keep the heatmap compact enough for article layouts while preserving
    # readability for long regime labels.
    width_in = 5.4
    height_in = max(3.8, 0.22 * len(regime_labels) + 1.1)

    fig, ax = plt.subplots(figsize=(width_in, height_in))
    x_edges = np.arange(len(target_ports) + 1, dtype=np.float64) - 0.5
    y_edges = np.arange(len(regime_labels) + 1, dtype=np.float64) - 0.5
    image = ax.pcolormesh(
        x_edges,
        y_edges,
        masked,
        cmap=cmap,
        norm=norm,
        shading="flat",
        linewidth=1.0,
        antialiased=False,
    )
    ax.set_xlim(-0.5, len(target_ports) - 0.5)
    ax.set_ylim(len(regime_labels) - 0.5, -0.5)

    ax.set_xlabel("Observed ports $N$", fontsize=14.0)
    ax.set_ylabel("Fading regime", fontsize=14.0)

    ax.set_xticks(np.arange(len(target_ports)))
    ax.set_xticklabels([str(value) for value in target_ports], fontsize=12.0)
    ax.set_yticks(np.arange(len(regime_labels)))

    # Convert filesystem-friendly regime IDs (kappa0_mu1_m50) into the same
    # math notation used in the paper figures.
    ax.set_yticklabels([format_regime_label_mathtext(label) for label in regime_labels], fontsize=12.0)

    colorbar = fig.colorbar(
        image,
        ax=ax,
        ticks=[0.0, 1.0, 2.0],
        boundaries=boundaries,
        orientation="horizontal",
        fraction=0.08,
        pad=0.14,
        drawedges=True,
    )
    colorbar.ax.set_xticklabels(["Policy A", "Policy B", "Policy C"])
    colorbar.ax.tick_params(axis="x", labelsize=13.0)

    fig.tight_layout(pad=0.2)
    outputs = save_figure(fig=fig, output_base=output_base)
    plt.close(fig)

    return outputs


def plot_regime_op_vs_budget(
    cross_regime_rows: list[dict[str, str]],
    regime_label: str,
    target_ports: list[int],
    output_base: Path,
) -> dict[str, Path]:
    """Plot observed-only outage versus budget for one regime.

    Args:
        cross_regime_rows (list[dict[str, str]]): Rows from
            `cross_regime_summary.csv`.
        regime_label (str): Regime identifier (e.g., "kappa0_mu5_m50").
        target_ports (list[int]): Budgets to plot on the x-axis.
        output_base (Path): Output path without suffix.

    Returns:
        dict[str, Path]: Saved paths by format.

    Raises:
        ValueError: If the regime is missing from the CSV or if required fields
            cannot be parsed as floats.
        OSError: If outputs cannot be written.
    """
    regime_rows = [row for row in cross_regime_rows if str(row["dataset"]) == regime_label]
    if len(regime_rows) == 0:
        raise ValueError(f"Regime '{regime_label}' not found in cross-regime summary CSV.")

    policy_styles = {
        "policy_a": {"label": "Policy A", "color": "tab:blue", "marker": "o"},
        "policy_b": {"label": "Policy B", "color": "tab:orange", "marker": "s"},
        "policy_c": {"label": "Policy C", "color": "tab:green", "marker": "^"},
    }

    # IEEE single-column width is ~3.5in.
    fig, ax = plt.subplots(figsize=(3.5, 2.4))

    plotted_policies: list[str] = []

    for policy_name, style in policy_styles.items():
        policy_rows = [row for row in regime_rows if str(row["policy"]) == policy_name]
        if len(policy_rows) == 0:
            continue

        plotted_policies.append(policy_name)

        # Sort to ensure lines are drawn left-to-right by increasing budget.
        policy_rows = sorted(policy_rows, key=lambda item: int(item["n_ports"]))
        x_values = np.array([int(row["n_ports"]) for row in policy_rows], dtype=np.int64)
        y_values = np.array([float(row["mean_observed_op"]) for row in policy_rows], dtype=np.float64)
        y_errors = np.array([float(row["ci95_half_width"]) for row in policy_rows], dtype=np.float64)

        ax.errorbar(
            x_values,
            y_values,
            yerr=y_errors,
            color=style["color"],
            marker=style["marker"],
            linestyle="-",
            linewidth=1.2,
            capsize=2,
            label="_nolegend_",
        )

    # Add the ideal baseline as a dashed black line. We extract it from policy A
    # rows because `mean_ideal_op` is repeated for each budget.
    policy_a_rows = [row for row in regime_rows if str(row["policy"]) == "policy_a"]
    has_ideal_baseline = len(policy_a_rows) > 0
    if has_ideal_baseline:
        policy_a_rows = sorted(policy_a_rows, key=lambda item: int(item["n_ports"]))
        ideal_values = [float(row["mean_ideal_op"]) for row in policy_a_rows]
        ax.plot(
            [int(row["n_ports"]) for row in policy_a_rows],
            ideal_values,
            color="black",
            linestyle="--",
            linewidth=1.0,
            label="_nolegend_",
        )
        ax.set_ylim(bottom=0.0)

    ax.set_xlabel("Observed ports $N$")
    ax.set_ylabel("Outage probability")
    ax.set_xticks(target_ports)
    if has_ideal_baseline:
        ideal_tick = min(ideal_values)
        _, y_top = ax.get_ylim()
        y_ticks = [tick for tick in np.arange(0.05, y_top + 0.001, 0.05) if ideal_tick < tick <= y_top]
        ax.set_yticks([ideal_tick, *y_ticks])
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)

    # Use custom legend handles so the legend shows only marker+line, not the
    # errorbar caps (which can look like oversized plus markers in PNG output).
    legend_handles: list[Line2D] = []
    if has_ideal_baseline:
        legend_handles.append(
            Line2D(
                [0.0],
                [0.0],
                color="black",
                linestyle="--",
                linewidth=1.0,
                label="Ideal OP",
            )
        )

    for policy_name in plotted_policies:
        style = policy_styles[policy_name]
        legend_handles.append(
            Line2D(
                [0.0],
                [0.0],
                color=style["color"],
                marker=style["marker"],
                linestyle="-",
                linewidth=1.2,
                markersize=6.0,
                markerfacecolor=style["color"],
                markeredgecolor=style["color"],
                label=style["label"],
            )
        )

    ax.legend(handles=legend_handles, loc="best", frameon=False)

    fig.tight_layout(pad=0.2)
    outputs = save_figure(fig=fig, output_base=output_base)
    plt.close(fig)

    return outputs


def t_critical_two_sided(confidence: float, df: int) -> float:
    """Compute a two-sided critical value for a mean-based confidence interval.

    This helper is used to draw 95% confidence intervals in the forest plot.
    When SciPy is available, it returns the Student-$t$ critical value.
    Otherwise, it falls back to a Normal critical value, which is a good
    approximation for large degrees of freedom.

    Args:
        confidence (float): Target two-sided confidence level in $(0, 1)$.
            For example, `0.95` yields a 95% interval.
        df (int): Degrees of freedom for the $t$ distribution.
            If SciPy is not available, this parameter is ignored.

    Returns:
        float: Critical value $c$ such that the interval is
        $\bar{x} \pm c\,\mathrm{SE}$.

    Raises:
        ValueError: If `confidence` is not in $(0, 1)$ or if `df < 1`.

    Examples:
        >>> round(t_critical_two_sided(confidence=0.95, df=99), 3)  # doctest: +ELLIPSIS
        1.9...
    """
    if not (0.0 < float(confidence) < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got: {confidence!r}")
    if int(df) < 1:
        raise ValueError(f"df must be >= 1, got: {df!r}")

    alpha = 1.0 - float(confidence)
    quantile = 1.0 - alpha / 2.0

    if student_t is not None:
        return float(student_t.ppf(quantile, df=int(df)))

    # `NormalDist` is available in the Python standard library and avoids
    # adding hard dependencies for simple plotting tasks.
    return float(NormalDist().inv_cdf(quantile))


def plot_mean_regret_vs_budget_across_regimes(
    cross_regime_rows: list[dict[str, str]],
    regime_labels: list[str],
    target_ports: list[int],
    output_base: Path,
) -> dict[str, Path]:
    """Plot the mean regret (gap to ideal OP) versus budget across regimes.

    The analysis step already computes, for each regime and budget, the mean
    observed-only outage (per policy) and the mean ideal outage. We define the
    regret as:

    $$\mathrm{Regret}(N) = \widehat{P}_{\mathrm{out}}^{\mathrm{obs}}(N) - \widehat{P}_{\mathrm{out}}^{\mathrm{ideal}}.$$

    This plot aggregates those regime-wise mean regrets into a single curve per
    policy by averaging across the 14 regimes. Error bars show the *inter-regime*
    standard deviation (heterogeneity across regimes), which is descriptive
    rather than a per-split confidence interval.

    Args:
        cross_regime_rows (list[dict[str, str]]): Rows from
            `cross_regime_summary.csv`.
        regime_labels (list[str]): Regimes to include in the aggregation.
            The order is not used in the computation, but passing this list
            ensures the plot reflects the exact set declared in `run_config.json`.
        target_ports (list[int]): Observation budgets for the x-axis.
        output_base (Path): Output path without suffix.

    Returns:
        dict[str, Path]: Saved paths by format.

    Raises:
        ValueError: If required fields are missing or cannot be parsed.
        OSError: If outputs cannot be written.
    """
    policy_styles = {
        "policy_a": {"label": "Policy A", "color": "tab:blue", "marker": "o"},
        "policy_b": {"label": "Policy B", "color": "tab:orange", "marker": "s"},
        "policy_c": {"label": "Policy C", "color": "tab:green", "marker": "^"},
    }

    regimes_set = {str(label) for label in regime_labels}

    fig, ax = plt.subplots(figsize=(3.5, 2.4))

    for policy_name, style in policy_styles.items():
        means: list[float] = []
        stds: list[float] = []

        for n_ports in target_ports:
            values: list[float] = []

            # We aggregate *regime-level* mean regrets (already averaged across
            # repetitions) to get a cross-regime summary.
            for row in cross_regime_rows:
                if str(row.get("policy")) != policy_name:
                    continue
                if int(row.get("n_ports")) != int(n_ports):
                    continue
                if str(row.get("dataset")) not in regimes_set:
                    continue

                values.append(float(row["mean_gap_to_ideal"]))

            if len(values) != len(regime_labels):
                raise ValueError(
                    "Unexpected number of regimes for regret aggregation: "
                    f"policy={policy_name!r}, n_ports={n_ports!r}, "
                    f"expected={len(regime_labels)}, got={len(values)}"
                )

            means.append(float(np.mean(values)))
            stds.append(float(np.std(values, ddof=1)))

        ax.errorbar(
            np.array(target_ports, dtype=np.int64),
            np.array(means, dtype=np.float64),
            yerr=np.array(stds, dtype=np.float64),
            color=style["color"],
            marker=style["marker"],
            linestyle="-",
            linewidth=1.2,
            capsize=2,
            label=style["label"],
        )

    # The ideal selector has zero regret by construction.
    ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8)

    ax.set_xlabel("Observed ports $N$")
    ax.set_ylabel("Regret to ideal OP")
    ax.set_xticks(target_ports)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    ax.legend(loc="best", frameon=False)

    fig.tight_layout(pad=0.2)
    outputs = save_figure(fig=fig, output_base=output_base)
    plt.close(fig)

    return outputs


def compute_forest_entries_policy_c_minus_a(
    analysis_dir: Path,
    regime_labels: list[str],
    n_ports: int,
) -> list[tuple[int, float]]:
    """Compute per-regime paired mean differences for the forest plot.

    The paired difference is evaluated at the repetition level as

    $$\Delta = \widehat{P}_{\mathrm{out}}^{\mathrm{obs}}(\mathrm{C}) - \widehat{P}_{\mathrm{out}}^{\mathrm{obs}}(\mathrm{A}),$$

    where both policies are measured on the same evaluation split for each
    repetition. The returned values are means only; the plot uses direct point
    markers without uncertainty bars.

    Args:
        analysis_dir (Path): Analysis directory produced by
            `analyze_policy_bc_vs_policy_a_kms.py`.
        regime_labels (list[str]): Regimes to include (order from `run_config.json`).
        n_ports (int): Observation budget $N$ used to filter rows.

    Returns:
        list[tuple[int, float]]: Sorted list of
        `(dataset_index_1based, mean_difference)`.

    Raises:
        FileNotFoundError: If any per-regime `combined_policy_rows.csv` is missing.
        ValueError: If no paired repetition rows are available for any regime.

    Examples:
        >>> entries = compute_forest_entries_policy_c_minus_a(
        ...     analysis_dir=Path("runs/dataset_analysis/analysis_policy_bc_vs_policy_a_kms"),
        ...     regime_labels=["kappa0_mu1_m0"],
        ...     n_ports=3,
        ... )
        >>> len(entries)
        1
    """
    entries: list[tuple[int, float]] = []

    for regime_label in regime_labels:
        combined_csv = analysis_dir / regime_label / "combined_policy_rows.csv"
        if not combined_csv.exists():
            raise FileNotFoundError(f"Missing per-regime CSV: {combined_csv}")

        rows = read_csv_rows(combined_csv)

        # Build repetition-aligned vectors for Policies A and C at this budget.
        policy_a_by_rep: dict[int, float] = {}
        policy_c_by_rep: dict[int, float] = {}
        regime_index: int | None = None

        for row in rows:
            if int(row["n_ports"]) != int(n_ports):
                continue

            if regime_index is None:
                regime_index = int(row["regime_index"])

            rep = int(row["rep"])
            policy = str(row["policy"])
            if policy == "policy_a":
                policy_a_by_rep[rep] = float(row["observed_op"])
            elif policy == "policy_c":
                policy_c_by_rep[rep] = float(row["observed_op"])

        if regime_index is None:
            raise ValueError(f"Regime index not found in: {combined_csv}")

        reps = sorted(set(policy_a_by_rep).intersection(policy_c_by_rep))
        if len(reps) == 0:
            raise ValueError(
                "No paired repetition rows found for forest entries: "
                f"regime={regime_label!r}, n_ports={n_ports!r}"
            )

        diffs = np.array([policy_c_by_rep[r] - policy_a_by_rep[r] for r in reps], dtype=np.float64)
        mean_diff = float(np.mean(diffs))

        entries.append((int(regime_index) + 1, mean_diff))

    entries = sorted(entries, key=lambda item: int(item[0]))
    return entries


def plot_forest_policy_c_minus_a_n3_n4(
    analysis_dir: Path,
    regime_labels: list[str],
    output_base: Path,
) -> dict[str, Path]:
    """Plot a combined forest-style chart for $N=3$ and $N=4$.

    The chart overlays paired mean differences for two budgets on the same
    axis, using dataset index on the x-axis and difference values on the y-axis.
    Error bars represent 95% $t$ intervals across repetitions.

    Args:
        analysis_dir (Path): Analysis directory produced by
            `analyze_policy_bc_vs_policy_a_kms.py`.
        regime_labels (list[str]): Regimes to include (order from `run_config.json`).
        output_base (Path): Output path without suffix.

    Returns:
        dict[str, Path]: Saved paths by format.

    Raises:
        FileNotFoundError: If required per-regime CSV files are missing.
        ValueError: If paired entries are inconsistent across budgets.
        OSError: If output files cannot be written.
    """
    entries_n3 = compute_forest_entries_policy_c_minus_a(
        analysis_dir=analysis_dir,
        regime_labels=regime_labels,
        n_ports=3,
    )
    entries_n4 = compute_forest_entries_policy_c_minus_a(
        analysis_dir=analysis_dir,
        regime_labels=regime_labels,
        n_ports=4,
    )

    x_n3 = np.array([item[0] for item in entries_n3], dtype=np.int64)
    x_n4 = np.array([item[0] for item in entries_n4], dtype=np.int64)
    if not np.array_equal(x_n3, x_n4):
        raise ValueError("Dataset indices for N=3 and N=4 do not align.")

    y_n3 = np.array([item[1] for item in entries_n3], dtype=np.float64)
    y_n4 = np.array([item[1] for item in entries_n4], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))

    ax.errorbar(
        x_n3,
        y_n3,
        fmt="o",
        color="tab:blue",
        markersize=7.0,
        label=r"$N=3$",
    )
    ax.errorbar(
        x_n4,
        y_n4,
        fmt="s",
        color="tab:orange",
        markersize=7.0,
        label=r"$N=4$",
    )

    ax.axhline(0.0, color="tab:red", linestyle="--", linewidth=1.3)

    ax.set_xlabel("Dataset index", fontsize=18.0)
    ax.set_ylabel(r"$\Delta\,\widehat{P}_{\mathrm{out}}^{\mathrm{obs}}$ (C $-$ A)", fontsize=18.0)
    ax.set_xticks(x_n3)
    ax.tick_params(axis="both", labelsize=15.0)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.7)
    ax.legend(loc="best", frameon=False, fontsize=16.0)

    max_extent = float(np.max(np.abs(np.concatenate([y_n3, y_n4]))))
    ax.set_ylim(-1.1 * max_extent, 1.1 * max_extent)

    fig.tight_layout(pad=0.2)
    outputs = save_figure(fig=fig, output_base=output_base)
    plt.close(fig)

    return outputs


def plot_success_rate_above_threshold_across_regimes(
    cross_regime_rows: list[dict[str, str]],
    regime_labels: list[str],
    target_ports: list[int],
    output_base: Path,
) -> dict[str, Path]:
    """Plot mean success rate above threshold across regimes.

    The observed-only outage in the analysis artifacts is
    $\widehat{P}_{\mathrm{out}}^{\mathrm{obs}}$, i.e., the fraction of evaluation
    samples for which all observed ports are below threshold. The complementary
    success rate is therefore:

    $$\mathrm{Success\ Rate}(N)=100\times\left(1-\widehat{P}_{\mathrm{out}}^{\mathrm{obs}}(N)\right).$$

    This figure aggregates regime-level means and reports a single percentage
    curve per policy versus budget.

    Args:
        cross_regime_rows (list[dict[str, str]]): Rows from
            `cross_regime_summary.csv`.
        regime_labels (list[str]): Regimes to include from `run_config.json`.
        target_ports (list[int]): Observation budgets for the x-axis.
        output_base (Path): Output path without suffix.

    Returns:
        dict[str, Path]: Saved paths by format.

    Raises:
        ValueError: If required rows are missing for any policy/budget pair.
        OSError: If output files cannot be written.
    """
    policy_styles = {
        "policy_a": {"label": "Policy A", "color": "tab:blue", "marker": "o"},
        "policy_b": {"label": "Policy B", "color": "tab:orange", "marker": "s"},
        "policy_c": {"label": "Policy C", "color": "tab:green", "marker": "^"},
    }

    regimes_set = {str(label) for label in regime_labels}

    fig, ax = plt.subplots(figsize=(3.6, 2.5))

    for policy_name, style in policy_styles.items():
        mean_success_percent: list[float] = []

        for n_ports in target_ports:
            values: list[float] = []
            for row in cross_regime_rows:
                if str(row.get("policy")) != policy_name:
                    continue
                if int(row.get("n_ports")) != int(n_ports):
                    continue
                if str(row.get("dataset")) not in regimes_set:
                    continue
                observed_op = float(row["mean_observed_op"])
                values.append(100.0 * (1.0 - observed_op))

            if len(values) != len(regime_labels):
                raise ValueError(
                    "Unexpected number of regimes for success-rate aggregation: "
                    f"policy={policy_name!r}, n_ports={n_ports!r}, "
                    f"expected={len(regime_labels)}, got={len(values)}"
                )

            mean_success_percent.append(float(np.mean(values)))

        ax.plot(
            np.array(target_ports, dtype=np.int64),
            np.array(mean_success_percent, dtype=np.float64),
            color=style["color"],
            marker=style["marker"],
            linestyle="-",
            linewidth=1.2,
            markersize=4.5,
            label=style["label"],
        )

    ax.set_xlabel("Observed ports $N$")
    ax.set_ylabel("Above-threshold rate (\\%)")
    ax.set_xticks(target_ports)
    ax.set_ylim(0.0, 100.0)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    ax.legend(loc="best", frameon=False)

    fig.tight_layout(pad=0.2)
    outputs = save_figure(fig=fig, output_base=output_base)
    plt.close(fig)

    return outputs


def generate_paper_figures(
    analysis_dir: Path = DEFAULT_ANALYSIS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    example_regime: str = DEFAULT_EXAMPLE_REGIME,
) -> dict[str, dict[str, Path]]:
    """Generate the paper figures from the analysis outputs.

    Args:
        analysis_dir (Path): Directory containing the analysis CSVs and
            `run_config.json`.
            If it does not exist, the function raises with a message pointing
            to the expected upstream analysis step.
        output_dir (Path): Destination directory for article-ready figures.
            The directory is created if it does not already exist.
        example_regime (str): Regime label used for the representative
            "OP vs budget" plot.
            If this regime is not present in the analysis outputs, a
            `ValueError` is raised.

    Returns:
        dict[str, dict[str, Path]]: Mapping from a logical figure key
        (e.g., "best_policy_heatmap") to saved paths keyed by format.

    Raises:
        FileNotFoundError: If `analysis_dir` or required input files are missing.
        ValueError: If CSV contents cannot be parsed or are inconsistent.
        OSError: If output files cannot be written.

    Examples:
        >>> from pathlib import Path
        >>> outputs = generate_paper_figures(
        ...     analysis_dir=Path("runs/dataset_analysis/analysis_policy_bc_vs_policy_a_kms"),
        ...     output_dir=Path("src/architectures/dataset_analysis/paper/figures"),
        ... )
        >>> sorted(outputs.keys())
        ['best_policy_heatmap', 'forest_policy_c_minus_a_n3_n4', 'op_vs_budget_example', 'success_rate_above_threshold']
    """
    if not analysis_dir.exists():
        raise FileNotFoundError(
            "Analysis directory not found. Run the analysis first: "
            "python src/architectures/dataset_analysis/analyze_policy_bc_vs_policy_a_kms.py"
        )

    configure_matplotlib_for_article()

    regime_labels, target_ports = load_analysis_metadata(analysis_dir=analysis_dir)

    best_policy_csv = analysis_dir / "best_policy_by_regime_and_budget.csv"
    cross_regime_csv = analysis_dir / "cross_regime_summary.csv"

    if not best_policy_csv.exists():
        raise FileNotFoundError(f"Missing input CSV: {best_policy_csv}")
    if not cross_regime_csv.exists():
        raise FileNotFoundError(f"Missing input CSV: {cross_regime_csv}")

    best_policy_rows = read_csv_rows(best_policy_csv)
    cross_regime_rows = read_csv_rows(cross_regime_csv)

    output_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, dict[str, Path]] = {}

    outputs["best_policy_heatmap"] = plot_best_policy_heatmap(
        best_policy_rows=best_policy_rows,
        regime_labels=regime_labels,
        target_ports=target_ports,
        output_base=output_dir / "best_policy_heatmap",
    )

    outputs["op_vs_budget_example"] = plot_regime_op_vs_budget(
        cross_regime_rows=cross_regime_rows,
        regime_label=example_regime,
        target_ports=target_ports,
        output_base=output_dir / f"op_vs_budget_{example_regime}",
    )

    outputs["forest_policy_c_minus_a_n3_n4"] = plot_forest_policy_c_minus_a_n3_n4(
        analysis_dir=analysis_dir,
        regime_labels=regime_labels,
        output_base=output_dir / "forest_policy_c_minus_a_n3_n4",
    )

    outputs["success_rate_above_threshold"] = plot_success_rate_above_threshold_across_regimes(
        cross_regime_rows=cross_regime_rows,
        regime_labels=regime_labels,
        target_ports=target_ports,
        output_base=output_dir / "success_rate_above_threshold",
    )

    return outputs


if __name__ == "__main__":
    generate_paper_figures()
