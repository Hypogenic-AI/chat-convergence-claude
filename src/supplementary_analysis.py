"""
Supplementary analysis: perplexity-indexed similarity, effect sizes,
bootstrap confidence intervals, and topic-level interaction effects.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)


def bootstrap_slope(x, y, n_boot=5000, ci=95):
    """Bootstrap confidence interval for linear regression slope."""
    slopes = []
    n = len(x)
    for _ in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        slope, _, _, _, _ = stats.linregress(x[idx], y[idx])
        slopes.append(slope)
    lower = np.percentile(slopes, (100 - ci) / 2)
    upper = np.percentile(slopes, 100 - (100 - ci) / 2)
    return np.mean(slopes), lower, upper


def cohens_d(group1, group2):
    """Compute Cohen's d effect size."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return (np.mean(group1) - np.mean(group2)) / pooled_std


def main():
    df = pd.read_csv("results/similarity_metrics.csv")
    print(f"Loaded {len(df)} measurements")

    results = {}

    # ─── 1. Perplexity-indexed analysis ──────────────────────────────
    print("\n1. PERPLEXITY-INDEXED ANALYSIS")
    print("=" * 50)

    # Compute cumulative log-perplexity as an alternative x-axis
    # We'll use the average perplexity of both models as the "effective complexity"
    df["avg_ppl"] = (df["ppl_m1"] + df["ppl_m2"]) / 2
    df["log_avg_ppl"] = np.log(df["avg_ppl"].clip(lower=1))

    # Cumulative perplexity per turn per topic
    # Group by topic and turn, get mean perplexity, then cumsum
    topic_turn_ppl = df.groupby(["topic", "turn"])["avg_ppl"].mean().reset_index()
    topic_turn_ppl["cum_ppl"] = topic_turn_ppl.groupby("topic")["avg_ppl"].cumsum()
    df = df.merge(topic_turn_ppl[["topic", "turn", "cum_ppl"]], on=["topic", "turn"], how="left")

    metrics = ["cosine_sim", "jaccard", "bleu"]
    x_axes = {
        "turn": "turn",
        "avg_cumulative_tokens": "avg_cumulative_tokens",
        "cum_ppl": "cum_ppl",
    }

    print(f"\n{'Metric':<15} {'X-axis':<25} {'Spearman ρ':>12} {'p-value':>12} {'R²':>8}")
    print("-" * 75)

    r2_comparison = {}
    for metric in metrics:
        r2_comparison[metric] = {}
        for x_name, x_col in x_axes.items():
            valid = df[[x_col, metric]].dropna()
            valid = valid[np.isfinite(valid[x_col])]
            if len(valid) < 10:
                continue
            rho, p = stats.spearmanr(valid[x_col], valid[metric])
            _, _, r_val, _, _ = stats.linregress(valid[x_col], valid[metric])
            r2 = r_val ** 2
            r2_comparison[metric][x_name] = r2
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            print(f"{metric:<15} {x_name:<25} {rho:>12.4f} {p:>12.2e} {r2:>8.4f} {sig}")

    results["r2_comparison"] = r2_comparison

    # ─── 2. Effect sizes (early vs late) ─────────────────────────────
    print("\n\n2. EFFECT SIZES: EARLY (turns 1-5) vs LATE (turns 16-20)")
    print("=" * 50)

    early = df[df["turn"] <= 5]
    late = df[df["turn"] >= 16]

    print(f"\n{'Metric':<15} {'Early mean':>12} {'Late mean':>12} {'Cohen d':>10} {'Direction':>15}")
    print("-" * 70)

    effect_sizes = {}
    for metric in metrics + ["length_ratio"]:
        e = early[metric].dropna()
        l = late[metric].dropna()
        d = cohens_d(e, l)
        direction = "CONVERGENCE" if np.mean(l) > np.mean(e) else "DIVERGENCE"
        print(f"{metric:<15} {np.mean(e):>12.4f} {np.mean(l):>12.4f} {d:>10.3f} {direction:>15}")
        effect_sizes[metric] = {"early_mean": float(np.mean(e)), "late_mean": float(np.mean(l)),
                                "cohens_d": float(d), "direction": direction}
    results["effect_sizes"] = effect_sizes

    # ─── 3. Bootstrap CIs for slopes ─────────────────────────────────
    print("\n\n3. BOOTSTRAP 95% CI FOR SLOPE (similarity vs turn)")
    print("=" * 50)

    bootstrap_results = {}
    for metric in metrics:
        valid = df[["turn", metric]].dropna()
        x = valid["turn"].values
        y = valid[metric].values
        mean_slope, lower, upper = bootstrap_slope(x, y, n_boot=5000)
        contains_zero = lower <= 0 <= upper
        print(f"  {metric}: slope = {mean_slope:.6f}  95% CI: [{lower:.6f}, {upper:.6f}]"
              f"  {'(contains 0)' if contains_zero else '(excludes 0)'}")
        bootstrap_results[metric] = {"mean_slope": float(mean_slope),
                                     "ci_lower": float(lower), "ci_upper": float(upper)}
    results["bootstrap_slopes"] = bootstrap_results

    # ─── 4. Topic-level analysis ──────────────────────────────────────
    print("\n\n4. TOPIC-LEVEL CONVERGENCE/DIVERGENCE PATTERNS")
    print("=" * 50)

    topic_results = {}
    for topic in sorted(df["topic"].unique()):
        sub = df[df["topic"] == topic]
        valid = sub[["turn", "cosine_sim"]].dropna()
        rho, p = stats.spearmanr(valid["turn"], valid["cosine_sim"])
        direction = "CONVERGE" if rho > 0 else "DIVERGE"
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        print(f"  {topic:<25} ρ={rho:+.3f} (p={p:.4f}) {sig:>4} → {direction}")
        topic_results[topic] = {"rho": float(rho), "p": float(p), "direction": direction}
    results["topic_analysis"] = topic_results

    # ─── 5. Model pair analysis ───────────────────────────────────────
    print("\n\n5. MODEL PAIR CONVERGENCE/DIVERGENCE")
    print("=" * 50)

    pair_results = {}
    for pair in sorted(df["pair"].unique()):
        sub = df[df["pair"] == pair]
        valid = sub[["turn", "cosine_sim"]].dropna()
        rho, p = stats.spearmanr(valid["turn"], valid["cosine_sim"])
        direction = "CONVERGE" if rho > 0 else "DIVERGE"
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        print(f"  {pair:<35} ρ={rho:+.3f} (p={p:.4f}) {sig:>4} → {direction}")
        pair_results[pair] = {"rho": float(rho), "p": float(p), "direction": direction}
    results["pair_analysis"] = pair_results

    # ─── 6. Visualization: 3-way comparison plot ─────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for i, (x_name, x_col, xlabel) in enumerate([
        ("turn", "turn", "Turn Number"),
        ("tokens", "avg_cumulative_tokens", "Cumulative Tokens"),
        ("perplexity", "cum_ppl", "Cumulative Perplexity"),
    ]):
        ax = axes[i]
        for metric, color, label in [
            ("cosine_sim", "steelblue", "Cosine Similarity"),
            ("jaccard", "coral", "Jaccard"),
            ("bleu", "forestgreen", "BLEU"),
        ]:
            valid = df[[x_col, metric]].dropna()
            valid = valid[np.isfinite(valid[x_col])].sort_values(x_col)
            if x_col == "turn":
                means = valid.groupby(x_col)[metric].mean()
                sems = valid.groupby(x_col)[metric].sem()
                ax.plot(means.index, means.values, "o-", color=color, label=label, markersize=4)
                ax.fill_between(means.index, means - sems, means + sems, alpha=0.2, color=color)
            else:
                n_bins = 15
                valid["bin"] = pd.qcut(valid[x_col], q=n_bins, duplicates="drop")
                binned = valid.groupby("bin", observed=True)[metric].agg(["mean", "sem"])
                centers = [iv.mid for iv in binned.index]
                ax.plot(centers, binned["mean"], "o-", color=color, label=label, markersize=4)
                ax.fill_between(centers, binned["mean"] - binned["sem"],
                               binned["mean"] + binned["sem"], alpha=0.2, color=color)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Similarity")
        ax.set_title(f"Indexed by {x_name.title()}")
        ax.legend(fontsize=9)

    plt.suptitle("Three Indexing Approaches: Turn vs Token vs Perplexity", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/plots/three_way_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\n  Saved three_way_comparison.png")

    # ─── 7. R² comparison bar chart (3-way) ──────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    metric_names = list(r2_comparison.keys())
    x = np.arange(len(metric_names))
    width = 0.25

    for i, (x_name, color) in enumerate([("turn", "steelblue"), ("avg_cumulative_tokens", "coral"),
                                           ("cum_ppl", "forestgreen")]):
        vals = [r2_comparison[m].get(x_name, 0) for m in metric_names]
        ax.bar(x + i * width, vals, width, label=x_name, color=color)

    ax.set_xticks(x + width)
    ax.set_xticklabels(metric_names)
    ax.set_ylabel("R² (linear fit)")
    ax.set_title("Explained Variance by Indexing Method")
    ax.legend()
    plt.tight_layout()
    plt.savefig("results/plots/r2_three_way.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved r2_three_way.png")

    # ─── 8. Topic heatmap ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    topic_metric_data = []
    for topic in sorted(df["topic"].unique()):
        sub = df[df["topic"] == topic]
        row = {"topic": topic}
        for metric in metrics:
            valid = sub[["turn", metric]].dropna()
            rho, _ = stats.spearmanr(valid["turn"], valid[metric])
            row[metric] = rho
        topic_metric_data.append(row)

    tm_df = pd.DataFrame(topic_metric_data).set_index("topic")
    sns.heatmap(tm_df, annot=True, fmt=".3f", cmap="RdBu_r", center=0, ax=ax,
                xticklabels=["Cosine Sim", "Jaccard", "BLEU"])
    ax.set_title("Convergence (>0) vs Divergence (<0) by Topic and Metric\n(Spearman ρ with turn number)")
    plt.tight_layout()
    plt.savefig("results/plots/topic_metric_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved topic_metric_heatmap.png")

    # Save all supplementary results
    with open("results/supplementary_results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    print("\n  Saved supplementary_results.json")

    print("\nDone!")


if __name__ == "__main__":
    main()
