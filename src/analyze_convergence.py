"""
Analyze inter-model convergence/divergence in multi-turn conversations.
Computes pairwise similarity metrics across models at each conversation turn,
then analyzes trends as a function of turn count, cumulative tokens, and perplexity.
"""
import json
import os
import sys
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from itertools import combinations
from collections import Counter
import warnings
warnings.filterwarnings("ignore")

random.seed(42)
np.random.seed(42)

# ─── Similarity Metrics ───────────────────────────────────────────────────────

def bleu_score(ref: str, hyp: str, max_n: int = 4) -> float:
    """Compute BLEU-like score between two texts."""
    ref_tokens = ref.lower().split()
    hyp_tokens = hyp.lower().split()
    if len(hyp_tokens) == 0 or len(ref_tokens) == 0:
        return 0.0

    scores = []
    for n in range(1, max_n + 1):
        ref_ngrams = Counter(zip(*[ref_tokens[i:] for i in range(n)]))
        hyp_ngrams = Counter(zip(*[hyp_tokens[i:] for i in range(n)]))
        overlap = sum((hyp_ngrams & ref_ngrams).values())
        total = max(sum(hyp_ngrams.values()), 1)
        scores.append(overlap / total)

    if any(s == 0 for s in scores):
        return 0.0
    log_avg = sum(np.log(s) for s in scores) / len(scores)
    # Brevity penalty
    bp = min(1.0, np.exp(1 - len(ref_tokens) / max(len(hyp_tokens), 1)))
    return bp * np.exp(log_avg)


def jaccard_similarity(text1: str, text2: str) -> float:
    """Jaccard similarity of token sets."""
    set1 = set(text1.lower().split())
    set2 = set(text2.lower().split())
    if len(set1 | set2) == 0:
        return 0.0
    return len(set1 & set2) / len(set1 | set2)


def length_ratio(text1: str, text2: str) -> float:
    """Ratio of shorter to longer text length (1.0 = same length)."""
    l1 = len(text1.split())
    l2 = len(text2.split())
    if max(l1, l2) == 0:
        return 1.0
    return min(l1, l2) / max(l1, l2)


def distinct_n(text: str, n: int = 2) -> float:
    """Distinct-n metric: unique n-grams / total n-grams."""
    tokens = text.lower().split()
    if len(tokens) < n:
        return 0.0
    ngrams = list(zip(*[tokens[i:] for i in range(n)]))
    if len(ngrams) == 0:
        return 0.0
    return len(set(ngrams)) / len(ngrams)


def type_token_ratio(text: str) -> float:
    """Type-token ratio: unique tokens / total tokens."""
    tokens = text.lower().split()
    if len(tokens) == 0:
        return 0.0
    return len(set(tokens)) / len(tokens)


def compute_cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Cosine similarity between two embedding vectors."""
    norm1 = np.linalg.norm(emb1)
    norm2 = np.linalg.norm(emb2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(emb1, emb2) / (norm1 * norm2))


# ─── Embedding computation ────────────────────────────────────────────────────

def load_embedding_model():
    """Load sentence-transformers model for semantic similarity."""
    from sentence_transformers import SentenceTransformer
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading sentence-transformer on {device}...")
    model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    return model


def compute_embeddings(texts: list, model) -> np.ndarray:
    """Compute embeddings for a list of texts."""
    return model.encode(texts, batch_size=64, show_progress_bar=False)


# ─── Perplexity computation ───────────────────────────────────────────────────

def load_perplexity_model():
    """Load a small GPT-2 model for perplexity computation."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading GPT-2 for perplexity on {device}...")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)
    model.eval()
    return model, tokenizer, device


def compute_perplexity(text: str, model, tokenizer, device, max_length: int = 512) -> float:
    """Compute perplexity of text using GPT-2."""
    import torch
    encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = encodings.input_ids.to(device)
    if input_ids.shape[1] <= 1:
        return float("nan")
    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        loss = outputs.loss
    return float(torch.exp(loss))


# ─── Main Analysis ────────────────────────────────────────────────────────────

def analyze_conversations(data: dict, embedding_model, ppl_model, ppl_tokenizer, ppl_device):
    """Compute all pairwise similarity metrics across models at each turn."""
    records = []

    topics = list(data.keys())
    models = list(data[topics[0]].keys())
    model_pairs = list(combinations(models, 2))

    print(f"\nAnalyzing {len(topics)} topics, {len(models)} models, {len(model_pairs)} pairs")

    for topic in topics:
        topic_data = data[topic]
        # Find minimum turns across models for this topic
        min_turns = min(len(topic_data[m]) for m in models)
        print(f"\n  Topic: {topic} ({min_turns} turns)")

        # Gather all response texts for embedding computation
        all_texts = []
        text_index = {}  # (model, turn) -> index in all_texts
        cumulative_tokens = {m: 0 for m in models}
        cumulative_ppl = {m: 0.0 for m in models}

        for turn_idx in range(min_turns):
            for model in models:
                turn_data = topic_data[model][turn_idx]
                text = turn_data["assistant_message"]
                if text.startswith("ERROR:"):
                    text = ""
                idx = len(all_texts)
                all_texts.append(text)
                text_index[(model, turn_idx)] = idx

        # Compute all embeddings at once
        if all_texts:
            embeddings = compute_embeddings(all_texts, embedding_model)
        else:
            continue

        # Compute perplexity for all texts
        perplexities = {}
        for model in models:
            for turn_idx in range(min_turns):
                text = all_texts[text_index[(model, turn_idx)]]
                if text:
                    ppl = compute_perplexity(text, ppl_model, ppl_tokenizer, ppl_device)
                else:
                    ppl = float("nan")
                perplexities[(model, turn_idx)] = ppl

        # Compute pairwise metrics at each turn
        for turn_idx in range(min_turns):
            # Compute per-model stats at this turn
            for model in models:
                turn_data = topic_data[model][turn_idx]
                cumulative_tokens[model] += turn_data.get("output_tokens", len(turn_data["assistant_message"].split()))

            for m1, m2 in model_pairs:
                text1 = all_texts[text_index[(m1, turn_idx)]]
                text2 = all_texts[text_index[(m2, turn_idx)]]

                if not text1 or not text2:
                    continue

                emb1 = embeddings[text_index[(m1, turn_idx)]]
                emb2 = embeddings[text_index[(m2, turn_idx)]]

                # All metrics
                record = {
                    "topic": topic,
                    "turn": turn_idx + 1,
                    "model_1": m1,
                    "model_2": m2,
                    "pair": f"{m1} vs {m2}",
                    "bleu": bleu_score(text1, text2),
                    "jaccard": jaccard_similarity(text1, text2),
                    "cosine_sim": compute_cosine_similarity(emb1, emb2),
                    "length_ratio": length_ratio(text1, text2),
                    "len_m1": len(text1.split()),
                    "len_m2": len(text2.split()),
                    "distinct2_m1": distinct_n(text1, 2),
                    "distinct2_m2": distinct_n(text2, 2),
                    "ttr_m1": type_token_ratio(text1),
                    "ttr_m2": type_token_ratio(text2),
                    "ppl_m1": perplexities[(m1, turn_idx)],
                    "ppl_m2": perplexities[(m2, turn_idx)],
                    "cumulative_tokens_m1": cumulative_tokens[m1],
                    "cumulative_tokens_m2": cumulative_tokens[m2],
                    "avg_cumulative_tokens": (cumulative_tokens[m1] + cumulative_tokens[m2]) / 2,
                }
                records.append(record)

    return pd.DataFrame(records)


def compute_trend_statistics(df: pd.DataFrame):
    """Compute convergence/divergence trend statistics."""
    results = {}

    similarity_metrics = ["bleu", "jaccard", "cosine_sim", "length_ratio"]
    x_axes = {
        "turn": "turn",
        "avg_cumulative_tokens": "avg_cumulative_tokens",
    }

    for metric in similarity_metrics:
        results[metric] = {}
        for x_name, x_col in x_axes.items():
            # Overall trend
            valid = df[[x_col, metric]].dropna()
            if len(valid) < 5:
                continue

            # Spearman correlation
            rho, p_val = stats.spearmanr(valid[x_col], valid[metric])

            # Linear regression
            slope, intercept, r_value, p_lin, se = stats.linregress(valid[x_col], valid[metric])

            # Per-topic trends
            topic_trends = []
            for topic in df["topic"].unique():
                sub = df[df["topic"] == topic][[x_col, metric]].dropna()
                if len(sub) >= 5:
                    r, p = stats.spearmanr(sub[x_col], sub[metric])
                    topic_trends.append({"topic": topic, "rho": r, "p": p})

            results[metric][x_name] = {
                "spearman_rho": rho,
                "spearman_p": p_val,
                "linear_slope": slope,
                "linear_r2": r_value**2,
                "linear_p": p_lin,
                "linear_se": se,
                "n": len(valid),
                "topic_trends": topic_trends,
            }

    return results


def create_visualizations(df: pd.DataFrame, trend_results: dict, output_dir: str = "results/plots"):
    """Create all analysis plots."""
    os.makedirs(output_dir, exist_ok=True)

    sns.set_theme(style="whitegrid", font_scale=1.1)
    palette = sns.color_palette("husl", n_colors=len(df["topic"].unique()))

    # 1. Similarity over turns (main result)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics = ["cosine_sim", "jaccard", "bleu", "length_ratio"]
    titles = ["Semantic Similarity (Cosine)", "Lexical Overlap (Jaccard)",
              "BLEU Score", "Response Length Ratio"]

    for ax, metric, title in zip(axes.flat, metrics, titles):
        for i, topic in enumerate(df["topic"].unique()):
            sub = df[df["topic"] == topic]
            means = sub.groupby("turn")[metric].mean()
            sems = sub.groupby("turn")[metric].sem()
            ax.plot(means.index, means.values, "o-", label=topic, color=palette[i], markersize=4, alpha=0.7)
            ax.fill_between(means.index, means.values - sems.values, means.values + sems.values,
                           alpha=0.15, color=palette[i])
        ax.set_xlabel("Turn Number")
        ax.set_ylabel(title)
        ax.set_title(title)

    axes[0, 0].legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    plt.suptitle("Inter-Model Response Similarity Over Conversation Turns", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/similarity_over_turns.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved similarity_over_turns.png")

    # 2. Similarity over cumulative tokens
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, metric, title in zip(axes.flat, metrics, titles):
        for i, topic in enumerate(df["topic"].unique()):
            sub = df[df["topic"] == topic].sort_values("avg_cumulative_tokens")
            ax.scatter(sub["avg_cumulative_tokens"], sub[metric], alpha=0.3, s=15, color=palette[i], label=topic)
            # Rolling average
            if len(sub) >= 5:
                rolling = sub.set_index("avg_cumulative_tokens")[metric].rolling(window=10, min_periods=3).mean()
                ax.plot(rolling.index, rolling.values, "-", color=palette[i], alpha=0.8, linewidth=2)
        ax.set_xlabel("Cumulative Tokens (avg of pair)")
        ax.set_ylabel(title)
        ax.set_title(title)

    axes[0, 0].legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    plt.suptitle("Inter-Model Similarity vs Cumulative Token Count", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/similarity_over_tokens.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved similarity_over_tokens.png")

    # 3. Aggregated trend comparison (turn vs tokens)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Turn-based aggregated
    for metric, title in zip(metrics[:3], titles[:3]):
        means = df.groupby("turn")[metric].mean()
        sems = df.groupby("turn")[metric].sem()
        axes[0].plot(means.index, means.values, "o-", label=title, markersize=5)
        axes[0].fill_between(means.index, means.values - sems.values, means.values + sems.values, alpha=0.15)
    axes[0].set_xlabel("Turn Number")
    axes[0].set_ylabel("Similarity Score")
    axes[0].set_title("All Topics Aggregated: Similarity vs Turn")
    axes[0].legend(fontsize=9)

    # Token-based aggregated (binned)
    df_sorted = df.sort_values("avg_cumulative_tokens")
    n_bins = 15
    df_sorted["token_bin"] = pd.qcut(df_sorted["avg_cumulative_tokens"], q=n_bins, duplicates="drop")
    for metric, title in zip(metrics[:3], titles[:3]):
        binned = df_sorted.groupby("token_bin", observed=True)[metric].agg(["mean", "sem"])
        bin_centers = [interval.mid for interval in binned.index]
        axes[1].plot(bin_centers, binned["mean"], "o-", label=title, markersize=5)
        axes[1].fill_between(bin_centers, binned["mean"] - binned["sem"],
                            binned["mean"] + binned["sem"], alpha=0.15)
    axes[1].set_xlabel("Cumulative Tokens (binned)")
    axes[1].set_ylabel("Similarity Score")
    axes[1].set_title("All Topics Aggregated: Similarity vs Tokens")
    axes[1].legend(fontsize=9)

    plt.suptitle("Turn-Based vs Token-Based Similarity Trajectories", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/turn_vs_token_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved turn_vs_token_comparison.png")

    # 4. Model pair comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    pair_palette = sns.color_palette("tab10", n_colors=len(df["pair"].unique()))
    for i, pair in enumerate(df["pair"].unique()):
        sub = df[df["pair"] == pair]
        means = sub.groupby("turn")["cosine_sim"].mean()
        ax.plot(means.index, means.values, "o-", label=pair, markersize=4, color=pair_palette[i])
    ax.set_xlabel("Turn Number")
    ax.set_ylabel("Cosine Similarity")
    ax.set_title("Semantic Similarity by Model Pair Over Turns")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/model_pair_similarity.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved model_pair_similarity.png")

    # 5. Diversity metrics over turns
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    models = df["model_1"].unique().tolist()
    # Get unique models from both columns
    all_models = list(set(df["model_1"].unique().tolist() + df["model_2"].unique().tolist()))

    for model in all_models:
        # Use model_1 data (each model appears as model_1 in some pairs)
        sub = df[df["model_1"] == model]
        if len(sub) == 0:
            continue
        means_d2 = sub.groupby("turn")["distinct2_m1"].mean()
        means_ttr = sub.groupby("turn")["ttr_m1"].mean()
        axes[0].plot(means_d2.index, means_d2.values, "o-", label=model, markersize=4)
        axes[1].plot(means_ttr.index, means_ttr.values, "o-", label=model, markersize=4)

    axes[0].set_xlabel("Turn")
    axes[0].set_ylabel("Distinct-2")
    axes[0].set_title("Lexical Diversity (Distinct-2) per Model Over Turns")
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Turn")
    axes[1].set_ylabel("Type-Token Ratio")
    axes[1].set_title("Type-Token Ratio per Model Over Turns")
    axes[1].legend(fontsize=8)

    plt.suptitle("Output Diversity Metrics Over Conversation Depth", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/diversity_over_turns.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved diversity_over_turns.png")

    # 6. Perplexity over turns
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for model in all_models:
        sub = df[df["model_1"] == model]
        if len(sub) == 0:
            continue
        # Filter out extreme perplexity values
        sub_clean = sub[sub["ppl_m1"] < sub["ppl_m1"].quantile(0.95)]
        means = sub_clean.groupby("turn")["ppl_m1"].mean()
        sems = sub_clean.groupby("turn")["ppl_m1"].sem()
        axes[0].plot(means.index, means.values, "o-", label=model, markersize=4)
        axes[0].fill_between(means.index, means.values - sems.values,
                            means.values + sems.values, alpha=0.15)

    axes[0].set_xlabel("Turn")
    axes[0].set_ylabel("GPT-2 Perplexity")
    axes[0].set_title("Response Perplexity per Model Over Turns")
    axes[0].legend(fontsize=8)

    # Perplexity convergence across models
    for i, topic in enumerate(df["topic"].unique()):
        sub = df[df["topic"] == topic]
        # Compute perplexity spread across models at each turn
        ppl_spread = []
        for turn in sorted(sub["turn"].unique()):
            turn_ppls = []
            for model in all_models:
                model_sub = sub[(sub["model_1"] == model) & (sub["turn"] == turn)]
                if len(model_sub) > 0:
                    ppl_val = model_sub["ppl_m1"].median()
                    if not np.isnan(ppl_val):
                        turn_ppls.append(ppl_val)
            if len(turn_ppls) >= 2:
                ppl_spread.append({"turn": turn, "cv": np.std(turn_ppls) / max(np.mean(turn_ppls), 1e-8)})
        if ppl_spread:
            spread_df = pd.DataFrame(ppl_spread)
            axes[1].plot(spread_df["turn"], spread_df["cv"], "o-", label=topic, markersize=4, color=palette[i])

    axes[1].set_xlabel("Turn")
    axes[1].set_ylabel("Coefficient of Variation")
    axes[1].set_title("Cross-Model Perplexity Spread Over Turns")
    axes[1].legend(fontsize=8)

    plt.suptitle("Perplexity Analysis Over Conversation Depth", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/perplexity_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved perplexity_analysis.png")

    # 7. Heatmap: similarity at first vs last turn by model pair
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, turn_label, turn_filter in [(axes[0], "Turn 1", 1), (axes[1], "Turn 20", df["turn"].max())]:
        sub = df[df["turn"] == turn_filter]
        if len(sub) == 0:
            sub = df[df["turn"] == df["turn"].max()]
            turn_label = f"Turn {df['turn'].max()}"
        pivot = sub.pivot_table(values="cosine_sim", index="model_1", columns="model_2", aggfunc="mean")
        if pivot.shape[0] > 0:
            sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax, vmin=0, vmax=1)
            ax.set_title(f"Cosine Similarity at {turn_label}")

    plt.suptitle("Model Similarity: Early vs Late in Conversation", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/similarity_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved similarity_heatmap.png")

    # 8. R² comparison: turn vs token indexing
    fig, ax = plt.subplots(figsize=(10, 6))
    metric_names = []
    r2_turn = []
    r2_token = []
    for metric in ["cosine_sim", "jaccard", "bleu", "length_ratio"]:
        if metric in trend_results:
            if "turn" in trend_results[metric] and "avg_cumulative_tokens" in trend_results[metric]:
                metric_names.append(metric)
                r2_turn.append(trend_results[metric]["turn"]["linear_r2"])
                r2_token.append(trend_results[metric]["avg_cumulative_tokens"]["linear_r2"])

    if metric_names:
        x = np.arange(len(metric_names))
        width = 0.35
        ax.bar(x - width/2, r2_turn, width, label="Turn-indexed", color="steelblue")
        ax.bar(x + width/2, r2_token, width, label="Token-indexed", color="coral")
        ax.set_xticks(x)
        ax.set_xticklabels(metric_names, rotation=15)
        ax.set_ylabel("R² (linear fit)")
        ax.set_title("Explained Variance: Turn-Based vs Token-Based Indexing")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{output_dir}/r2_comparison.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved r2_comparison.png")


def main():
    print("=" * 60)
    print("LLM Convergence/Divergence Analysis")
    print("=" * 60)

    # Load conversation data
    data_path = "results/conversations.json"
    if not os.path.exists(data_path):
        print(f"ERROR: {data_path} not found. Run generate_conversations.py first.")
        sys.exit(1)

    with open(data_path) as f:
        data = json.load(f)

    print(f"Loaded {len(data)} topics")

    # Load models
    embedding_model = load_embedding_model()
    ppl_model, ppl_tokenizer, ppl_device = load_perplexity_model()

    # Compute all pairwise metrics
    print("\nComputing pairwise similarity metrics...")
    df = analyze_conversations(data, embedding_model, ppl_model, ppl_tokenizer, ppl_device)

    # Save raw metrics
    df.to_csv("results/similarity_metrics.csv", index=False)
    print(f"\nSaved {len(df)} pairwise measurements to results/similarity_metrics.csv")

    # Compute trend statistics
    print("\nComputing trend statistics...")
    trend_results = compute_trend_statistics(df)

    # Save trend results
    # Convert to serializable format
    def make_serializable(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [make_serializable(i) for i in obj]
        return obj

    with open("results/trend_statistics.json", "w") as f:
        json.dump(make_serializable(trend_results), f, indent=2)
    print("Saved trend statistics to results/trend_statistics.json")

    # Print key results
    print("\n" + "=" * 60)
    print("KEY FINDINGS")
    print("=" * 60)
    for metric in ["cosine_sim", "jaccard", "bleu"]:
        if metric in trend_results:
            for x_name in ["turn", "avg_cumulative_tokens"]:
                if x_name in trend_results[metric]:
                    r = trend_results[metric][x_name]
                    direction = "CONVERGENCE" if r["spearman_rho"] > 0 else "DIVERGENCE"
                    sig = "***" if r["spearman_p"] < 0.001 else "**" if r["spearman_p"] < 0.01 else "*" if r["spearman_p"] < 0.05 else "ns"
                    print(f"  {metric} vs {x_name}: ρ={r['spearman_rho']:.3f} (p={r['spearman_p']:.4f}) {sig} → {direction}")
                    print(f"    Linear: slope={r['linear_slope']:.6f}, R²={r['linear_r2']:.4f}")

    # Create visualizations
    print("\nCreating visualizations...")
    create_visualizations(df, trend_results)

    # Summary statistics
    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)
    print(f"\nOverall similarity by metric (mean ± std across all turns):")
    for metric in ["cosine_sim", "jaccard", "bleu", "length_ratio"]:
        print(f"  {metric}: {df[metric].mean():.4f} ± {df[metric].std():.4f}")

    print(f"\nEarly (turns 1-5) vs Late (turns 16-20):")
    early = df[df["turn"] <= 5]
    late = df[df["turn"] >= 16]
    for metric in ["cosine_sim", "jaccard", "bleu"]:
        if len(early) > 0 and len(late) > 0:
            e_mean = early[metric].mean()
            l_mean = late[metric].mean()
            t_stat, t_p = stats.ttest_ind(early[metric].dropna(), late[metric].dropna())
            change = ((l_mean - e_mean) / max(e_mean, 1e-8)) * 100
            print(f"  {metric}: early={e_mean:.4f}, late={l_mean:.4f}, "
                  f"change={change:+.1f}%, t={t_stat:.2f}, p={t_p:.4f}")

    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
