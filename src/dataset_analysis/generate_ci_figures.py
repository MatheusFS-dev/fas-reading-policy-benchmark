import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

CURRENT_FILE = Path(__file__).resolve()
REPO_ROOT = next(parent for parent in CURRENT_FILE.parents if (parent / "src").is_dir())
ANALYSIS_DIR = REPO_ROOT / "results" / "dataset_analysis" / "full_kappa_mu_dataset" / "analysis_policy_bc_vs_policy_a_kms"
OUTPUT_DIR = CURRENT_FILE.parent / "figures" / "ci_plots"

BUDGETS = np.array([3, 4, 5, 6, 7])
POLICIES = ["policy_a", "policy_b", "policy_c"]


def load_outage_results(analysis_dir, regime_labels):
    n_regimes = len(regime_labels)
    n_reps = 100
    n_budgets = len(BUDGETS)
    n_policies = len(POLICIES)
    
    outage_results = np.full((n_regimes, n_reps, n_budgets, n_policies), np.nan, dtype=np.float64)
    ideal_results = np.full((n_regimes, n_reps), np.nan, dtype=np.float64)
    
    for regime_idx, regime_label in enumerate(regime_labels):
        combined_csv = analysis_dir / regime_label / "combined_policy_rows.csv"
        if not combined_csv.exists():
            continue
            
        with open(combined_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rep_idx = int(row["rep"])
                if rep_idx >= n_reps:
                    continue
                
                policy = str(row["policy"])
                if policy not in POLICIES:
                    continue
                policy_idx = POLICIES.index(policy)
                
                n_ports = int(row["n_ports"])
                if n_ports not in BUDGETS:
                    continue
                budget_idx = np.where(BUDGETS == n_ports)[0][0]
                
                outage_results[regime_idx, rep_idx, budget_idx, policy_idx] = float(row["observed_op"])
                ideal_results[regime_idx, rep_idx] = float(row["ideal_op"])
                
    return outage_results, ideal_results


def mean_and_ci(values, confidence_multiplier=1.96):
    """Compute the mean and normal-approximation confidence interval."""
    values = np.asarray(values)
    n_samples = values.shape[0]

    mean = np.mean(values, axis=0)
    std = np.std(values, axis=0, ddof=1)
    sem = std / np.sqrt(n_samples)
    ci = confidence_multiplier * sem

    return mean, ci


def plot_fig4_with_ci(outage_results, ideal_results, regime_idx, output_path):
    plt.figure(figsize=(5.2, 3.6))

    for policy_idx, policy_name in enumerate(POLICIES):
        values = outage_results[regime_idx, :, :, policy_idx]
        mean, ci = mean_and_ci(values)

        plt.errorbar(
            BUDGETS,
            mean,
            yerr=ci,
            marker="o",
            capsize=3,
            label=policy_name,
        )

    # Ideal baseline is across all ports (not dependent on budget)
    ideal_mean, ideal_ci = mean_and_ci(ideal_results[regime_idx, :])
    plt.axhline(
        ideal_mean,
        linestyle="--",
        label="Ideal OP",
    )

    # Add a shaded region for the ideal baseline
    plt.fill_between(
        BUDGETS,
        ideal_mean - ideal_ci,
        ideal_mean + ideal_ci,
        alpha=0.15,
    )

    plt.xlabel("Observed ports $N$")
    plt.ylabel("Outage probability")
    plt.xticks(BUDGETS)
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_fig2_with_ci(outage_results, output_path):
    # Convert outage to success rate
    success_rate = 100.0 * (1.0 - outage_results)

    # First average repetitions *inside* each fading regime
    # shape: (14, 5, 3)
    regime_means = np.mean(success_rate, axis=1)

    plt.figure(figsize=(5.2, 3.6))

    for policy_idx, policy_name in enumerate(POLICIES):
        # Now we have 14 values per budget, representing the mean performance in each regime
        values = regime_means[:, :, policy_idx]
        
        # Calculate cross-regime statistics
        mean, ci = mean_and_ci(values)

        plt.errorbar(
            BUDGETS,
            mean,
            yerr=ci,
            marker="o",
            capsize=3,
            label=policy_name,
        )

    plt.xlabel("Observed ports $N$")
    plt.ylabel("Above-threshold rate (%)")
    plt.xticks(BUDGETS)
    plt.ylim(0, 100)
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


if __name__ == "__main__":
    run_config_path = ANALYSIS_DIR / "run_config.json"
    with open(run_config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
        regime_labels = config["regime_labels"]
        
    print(f"Loading outage results from {ANALYSIS_DIR}...")
    outage_results, ideal_results = load_outage_results(ANALYSIS_DIR, regime_labels)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    example_regime = "kappa0_mu5_m50"
    regime_idx = regime_labels.index(example_regime)
    
    print(f"Generating Figure 4 for regime '{example_regime}'...")
    plot_fig4_with_ci(outage_results, ideal_results, regime_idx, OUTPUT_DIR / "fig4_op_vs_budget_ci.pdf")
    plot_fig4_with_ci(outage_results, ideal_results, regime_idx, OUTPUT_DIR / "fig4_op_vs_budget_ci.png")
    
    print(f"Generating Figure 2 across all {len(regime_labels)} regimes...")
    plot_fig2_with_ci(outage_results, OUTPUT_DIR / "fig2_success_rate_ci.pdf")
    plot_fig2_with_ci(outage_results, OUTPUT_DIR / "fig2_success_rate_ci.png")
    
    print(f"Done! Figures saved in: {OUTPUT_DIR}")
