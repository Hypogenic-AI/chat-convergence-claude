# Convergence or Divergence in Long LLM Conversations?

## 1. Executive Summary

**Research question**: Do large language models become more similar or less similar to each other in their responses as multi-turn conversations progress?

**Key finding**: LLMs **diverge** — they become *less* similar to each other as conversations deepen. Across 32 parallel conversations (8 topics × 4 GPT-family models × 20 turns each), inter-model response similarity decreased significantly on all lexical and semantic metrics. Notably, the divergence signal is strongest and most stable when conversation depth is indexed by **cumulative perplexity** rather than by turn count or raw token count — answering the user's question about whether "a sum of perplexities" provides better measurement.

**Practical implications**: Despite sharing training paradigms and often sounding alike in short exchanges, LLMs develop increasingly idiosyncratic response patterns in extended conversations. This challenges the assumption that LLMs are "all the same" — they may start similar but drift apart, especially on structured tasks like coding and reasoning.

---

## 2. Goal

### Hypothesis
In very long conversations, different LLMs become more similar to each other in their responses as the conversation progresses (convergence), driven by shared training paradigms (RLHF, instruction tuning) and mode collapse.

### Why This Matters
- **Model selection**: If models converge in long conversations, choosing between them matters less for extended interactions. If they diverge, model choice becomes *more* important for long sessions.
- **Safety**: Convergent failure modes (as documented by Laban et al. 2025) are a different risk than divergent behaviors.
- **Measurement**: The user's intuition about perplexity-weighted measurement turns out to be correct — it captures conversation dynamics better than naive turn counting.

### Gap in Existing Work
No prior study directly measured inter-model similarity trajectories over conversation depth. Laban et al. (2025) showed all models degrade similarly in multi-turn settings, but didn't track pairwise similarity. Zhang et al. (2025) documented mode collapse within individual models. This study fills the gap by directly measuring whether models converge *toward each other* or *away from each other*.

---

## 3. Data Construction

### Dataset Description
We generated **32 parallel multi-turn conversations** by sending identical user prompts to 4 different models:

| Model | Provider | Notes |
|-------|----------|-------|
| gpt-4.1 | OpenAI | Latest GPT-4 variant |
| gpt-4o | OpenAI | Optimized GPT-4 |
| gpt-4o-mini | OpenAI | Smaller, faster variant |
| gpt-3.5-turbo | OpenAI | Older generation baseline |

**Conversation topics** (8 topics × 20 turns each):
1. **Creative writing** — collaborative story building
2. **Reasoning** — mathematical word problems
3. **Philosophy** — consciousness and emergence
4. **Coding** — palindrome algorithms
5. **Open discussion** — underrated scientific discoveries
6. **Debate** — car-free cities
7. **Science explanation** — CRISPR gene editing
8. **Historical analysis** — WWII decision-making

### Design Rationale
- Each conversation uses the same user messages for all models (controlled comparison)
- Topics span creative, analytical, technical, and open-ended domains
- 20 turns provides sufficient depth to observe trends
- Temperature = 1.0 for naturalistic variation

### Data Scale
- **Total conversations**: 32 (8 topics × 4 models)
- **Total turns**: 640
- **Total tokens**: 4,660,454
- **Pairwise measurements**: 960 (8 topics × 20 turns × 6 model pairs)

### Example Samples
Each turn produces a user message (identical across models) and a model-specific response. For instance, at turn 1 of the creative writing topic, all 4 models received: *"Write a short story about a lighthouse keeper who discovers something unexpected in the fog."* — and each produced a distinct story.

---

## 4. Experiment Description

### Methodology

#### High-Level Approach
1. Generate parallel multi-turn conversations across 4 models using identical prompts
2. At each turn, compute pairwise similarity between all 6 model pairs
3. Track how similarity evolves over three x-axes: turn number, cumulative tokens, cumulative perplexity
4. Test for convergence (increasing similarity) or divergence (decreasing similarity)

#### Why This Method?
- **Controlled comparison**: Same prompts → differences are purely due to model behavior, not input variation
- **Multiple metrics**: Lexical (BLEU, Jaccard), semantic (cosine similarity of sentence embeddings), and structural (response length ratio) capture different aspects of similarity
- **Multiple indexing**: The user specifically asked whether token-based or perplexity-based measurement is more stable — we test both against the naive turn-based baseline

### Implementation Details

#### Tools and Libraries
| Library | Version | Purpose |
|---------|---------|---------|
| openai | 2.29.0 | API calls to GPT models |
| sentence-transformers | 5.3.0 | Semantic similarity (all-MiniLM-L6-v2) |
| transformers | 5.3.0 | GPT-2 for perplexity computation |
| torch | 2.10.0 | GPU-accelerated inference |
| scipy | 1.17.1 | Statistical tests |
| pandas | (latest) | Data manipulation |
| seaborn | 0.13.2 | Visualization |

#### Hardware
- 4× NVIDIA RTX A6000 (49 GB each)
- GPU used for: sentence-transformer embeddings, GPT-2 perplexity computation

#### Hyperparameters
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Temperature | 1.0 | Naturalistic variation; avoids T=0 determinism |
| Max tokens | 1024 | Long enough for detailed responses |
| System prompt | "You are a helpful assistant. Respond thoughtfully and in detail." | Neutral, consistent |
| Embedding model | all-MiniLM-L6-v2 | Fast, well-validated for semantic similarity |
| Perplexity model | GPT-2 (124M) | Standard reference model for text perplexity |

#### Evaluation Metrics

**Inter-model similarity** (computed for each of 6 model pairs at each turn):
- **Cosine similarity**: Cosine distance between sentence-transformer embeddings. Captures semantic meaning regardless of surface form.
- **Jaccard similarity**: Token set overlap. Captures shared vocabulary usage.
- **BLEU score**: N-gram overlap with brevity penalty. Captures phrase-level similarity.
- **Length ratio**: min(len₁, len₂) / max(len₁, len₂). Captures structural similarity.

**Output diversity** (per model):
- **Distinct-2**: Unique bigrams / total bigrams. Measures lexical diversity.
- **Type-Token Ratio (TTR)**: Unique tokens / total tokens.

**Perplexity**: GPT-2 perplexity of each response (used as both a metric and an alternative x-axis for indexing conversation depth).

### Statistical Analysis

- **Spearman rank correlation** (ρ) of similarity vs. conversation depth — tests monotonic trends without assuming linearity
- **Linear regression** with R² — quantifies explained variance
- **Bootstrap 95% CIs** (5000 resamples) for regression slopes — validates significance
- **Cohen's d** effect sizes for early vs. late turns
- **Welch's t-test** for early (turns 1–5) vs. late (turns 16–20) comparison

---

## 5. Results

### Main Finding: LLMs Diverge Over Conversation Depth

All three content-based similarity metrics show statistically significant **decreasing** similarity (divergence) as conversations progress:

| Metric | Spearman ρ | p-value | Direction | Bootstrap 95% CI for slope |
|--------|-----------|---------|-----------|---------------------------|
| Cosine similarity | −0.123 | 0.0001 *** | DIVERGENCE | [−0.004, −0.001] (excludes 0) |
| Jaccard overlap | −0.185 | <0.0001 *** | DIVERGENCE | [−0.003, −0.002] (excludes 0) |
| BLEU score | −0.129 | 0.0001 *** | DIVERGENCE | [−0.002, −0.001] (excludes 0) |

All bootstrap confidence intervals exclude zero, confirming that the divergence trend is robust.

### Early vs. Late Turn Comparison

| Metric | Early (turns 1–5) | Late (turns 16–20) | Change | Cohen's d | p-value |
|--------|-------------------|-------------------|--------|-----------|---------|
| Cosine sim | 0.769 | 0.742 | −3.6% | 0.175 (small) | 0.056 |
| Jaccard | 0.197 | 0.166 | −15.9% | 0.505 (medium) | <0.0001 |
| BLEU | 0.064 | 0.042 | −34.0% | 0.425 (medium) | <0.0001 |
| Length ratio | 0.713 | 0.775 | +8.7% | 0.396 (small-med) | — |

**Key observation**: Lexical similarity (Jaccard, BLEU) diverges much more strongly than semantic similarity (cosine). This means models increasingly use *different words and phrases* to express *somewhat similar ideas*. The length ratio actually *converges* — models become more similar in how much they write, even as what they write diverges in content.

### Perplexity-Indexed Measurement Is Most Stable

The user asked whether measuring by "a sum of perplexities" would give more stable results. **Yes — decisively so.** Cumulative perplexity explains 2–3× more variance than turn count, and 2–6× more than token count:

| Metric | R² (Turn-indexed) | R² (Token-indexed) | R² (Perplexity-indexed) |
|--------|-------------------|-------------------|------------------------|
| Cosine similarity | 0.009 | 0.0002 | **0.065** |
| Jaccard | 0.048 | 0.031 | **0.135** |
| BLEU | 0.033 | 0.022 | **0.076** |

Perplexity-indexed measurement works better because it weights turns by their informational complexity. A turn with a dense technical response contributes more "effective conversation depth" than a short acknowledgment — and perplexity captures this.

### Topic-Level Patterns

Convergence/divergence varies dramatically by topic type:

| Topic | Cosine ρ | Jaccard ρ | BLEU ρ | Pattern |
|-------|----------|-----------|--------|---------|
| **Coding** | −0.443*** | −0.592*** | −0.532*** | **Strong divergence** |
| **Reasoning** | −0.514*** | −0.531*** | −0.474*** | **Strong divergence** |
| **Debate** | −0.251** | −0.111 | −0.244* | Moderate divergence |
| **Philosophy** | −0.164 | −0.308** | −0.187* | Moderate divergence |
| **Open discussion** | +0.123 | +0.184 | +0.341*** | **Slight convergence** |
| **Creative writing** | −0.037 | −0.127 | +0.120 | No clear trend |
| **Science explain** | +0.080 | −0.218 | −0.067 | Mixed |
| **Historical analysis** | +0.020 | −0.074 | +0.066 | No clear trend |

**Interpretation**: Tasks with well-defined structure (coding, math) drive the strongest divergence — models develop increasingly different approaches to the same structured problems. Open-ended discussion tasks show slight convergence, possibly because models draw on the same training data for factual claims.

### Model Pair Analysis

All 6 model pairs show divergence trends, though most are not individually significant (the aggregate across all pairs is):

| Pair | ρ | p | Trend |
|------|---|---|-------|
| gpt-4o-mini vs gpt-3.5-turbo | −0.168 | 0.034* | Significant divergence |
| gpt-4o vs gpt-3.5-turbo | −0.147 | 0.064 | Trending divergence |
| gpt-4.1 vs gpt-3.5-turbo | −0.132 | 0.095 | Trending divergence |
| gpt-4o vs gpt-4o-mini | −0.142 | 0.072 | Trending divergence |
| gpt-4.1 vs gpt-4o-mini | −0.084 | 0.290 | Weak divergence |
| gpt-4.1 vs gpt-4o | −0.054 | 0.498 | No clear trend |

**Pattern**: The most architecturally distant pairs (newer vs. older models) show the strongest divergence. The closest pair (gpt-4.1 vs gpt-4o) shows the weakest effect.

### Perplexity Dynamics

GPT-2 perplexity of model outputs shows:
- **gpt-4.1** produces the most "surprising" text (highest GPT-2 perplexity ~25-35), with high variance
- **gpt-4o** and **gpt-4o-mini** produce more "typical" text (GPT-2 perplexity ~12-18)
- Cross-model perplexity spread (coefficient of variation) shows no clear trend — models don't converge or diverge in how "surprising" their text is

### Visualizations

All plots are saved in `results/plots/`:
- `similarity_over_turns.png` — Main result: similarity trajectories per topic
- `turn_vs_token_comparison.png` — Aggregated turn vs token comparison
- `three_way_comparison.png` — Turn vs token vs perplexity indexing
- `similarity_heatmap.png` — Model pair similarity at turn 1 vs turn 20
- `model_pair_similarity.png` — Per-pair semantic similarity over turns
- `topic_metric_heatmap.png` — Convergence/divergence by topic × metric
- `diversity_over_turns.png` — Lexical diversity per model over turns
- `perplexity_analysis.png` — Perplexity dynamics over conversation depth
- `r2_comparison.png` / `r2_three_way.png` — Explained variance comparison

---

## 5. Result Analysis

### Key Findings

1. **LLMs diverge in long conversations**: Models become significantly less similar to each other in their responses as conversation depth increases. The effect is consistent across multiple metrics and robust to bootstrap resampling.

2. **Divergence is primarily lexical, not semantic**: The strongest effect is in Jaccard overlap (−15.9% from early to late turns, Cohen's d = 0.505) and BLEU score (−34.0%, d = 0.425). Semantic similarity (cosine) shows a smaller effect (−3.6%, d = 0.175). Models increasingly use different words and phrases to express somewhat similar ideas.

3. **Perplexity-indexed measurement is superior**: Cumulative perplexity explains 2–3× more variance than turn count and 2–6× more than token count. This confirms the user's intuition that "more complex text counts as 'more' conversation history."

4. **Structured tasks drive divergence**: Coding (ρ = −0.443) and reasoning (ρ = −0.514) show the strongest divergence. Open-ended discussion shows slight convergence. Models diverge most where there are multiple valid approaches to a well-defined problem.

5. **Response length converges while content diverges**: Models become more similar in how much they write (length ratio improves by 8.7%) even as the content becomes more different. This suggests shared training on "appropriate response length" is more persistent than shared content patterns.

### Hypothesis Testing Results

- **H1 (Convergence hypothesis): REJECTED**. Models diverge, not converge. The mode collapse mechanism that operates within individual models does not translate to inter-model convergence in multi-turn conversations.

- **H2 (Token-based indexing is more stable): PARTIALLY REJECTED**. Token-based indexing is actually *less* stable than turn-based for most metrics. This is surprising — turns vary in length, but the discrete structure of turn-taking apparently matters more than raw information volume.

- **H3 (Perplexity-weighted indexing is best): CONFIRMED**. Perplexity-indexed measurement provides the most stable and informative signal (highest R²) across all similarity metrics.

### Surprises and Insights

1. **The divergence finding contradicts the mode collapse narrative**. Despite extensive evidence that individual LLMs collapse toward stereotypical outputs (Zhang et al. 2025), different LLMs collapse toward *different* stereotypes. Shared training paradigms don't produce shared convergence points.

2. **Open-ended topics are the exception**. Factual/discussion topics show slight convergence — probably because models draw on overlapping training data for established facts. The convergence/divergence distinction may track the "creativity vs. knowledge" axis.

3. **The length ratio convergence is noteworthy**. It suggests that RLHF-trained models share a learned sense of "appropriate response length" that persists across conversation depth, even as content diverges. This is a form of behavioral convergence at the structural level.

### Limitations

1. **Within-family comparison**: All 4 models are from OpenAI (GPT family). Cross-family comparison (GPT vs. Claude vs. Gemini vs. Llama) would provide stronger evidence. The divergence we observe is a *lower bound* — cross-family divergence is likely larger.

2. **20-turn limit**: The user asked about "the 100th response." Our 20-turn conversations may not capture late-stage dynamics. Longer conversations would require careful context window management.

3. **Controlled prompts only**: All models received identical user messages. In practice, users adapt their messages based on model responses, which could amplify or dampen divergence.

4. **GPT-2 perplexity as proxy**: Using GPT-2 to measure perplexity of GPT-4 outputs is imperfect — GPT-2's language model may not accurately reflect the difficulty of text for modern models. A better approach would use each model's own log-probabilities.

5. **Temperature = 1.0 only**: Lower temperatures might reduce divergence by constraining outputs.

6. **No repeated runs**: Each conversation was generated once. Running multiple times with different seeds would quantify stochastic variation.

---

## 6. Conclusions

### Summary
LLMs **diverge** from each other in long conversations — they become less similar, not more similar, as conversation depth increases. The divergence is strongest for structured tasks (coding, reasoning) and primarily manifests in vocabulary/phrasing rather than semantic meaning. Perplexity-weighted measurement of conversation depth provides the most stable signal for tracking these dynamics, confirming the user's intuition.

### Implications
- **For users**: Model choice matters *more*, not less, in long conversations. Don't assume models are interchangeable for extended sessions.
- **For researchers**: Inter-model similarity should be measured with perplexity-weighted depth, not raw turn count. The commonly-used turn-based indexing obscures the true dynamics.
- **For AI safety**: Models diverging in long conversations means failure modes are likely model-specific rather than universal. This is arguably better for robustness (diverse failure modes) but worse for monitoring (can't assume one model's behavior predicts another's).

### Confidence in Findings
**Moderate-High**. The divergence trend is statistically significant across multiple metrics with bootstrap-validated confidence intervals. However, the within-family design (OpenAI models only) and 20-turn limit are genuine constraints. Cross-family and longer-conversation studies would substantially increase confidence.

---

## 7. Next Steps

### Immediate Follow-ups
1. **Cross-family comparison**: Repeat with Claude, Gemini, and open-source models (Llama, Mistral) via OpenRouter to test whether divergence is even stronger across model families.
2. **Longer conversations**: Extend to 50-100 turns to test whether divergence continues, plateaus, or reverses.
3. **Temperature ablation**: Test at T=0, 0.5, 1.0 to isolate stochastic vs. deterministic divergence.

### Alternative Approaches
- **Log-probability analysis**: Use each model's own log-probs (where available) for more accurate perplexity measurement.
- **Embedding trajectory analysis**: Track how each model's response embeddings trace a path through semantic space over turns, and compare path similarity.
- **Real conversation analysis**: Analyze WildChat or LMSYS-Chat-1M data for naturalistic conversation patterns.

### Broader Extensions
- Test whether fine-tuned versions of the same base model (e.g., different RLHF recipes) converge or diverge.
- Investigate whether the divergence pattern holds for specific capabilities (e.g., do models converge on factual accuracy while diverging on style?).
- Study whether conversation divergence correlates with user satisfaction.

### Open Questions
1. At what conversation depth does divergence plateau (if ever)?
2. Do cross-family model pairs diverge faster than within-family pairs?
3. Is the divergence driven by context window effects (attention dilution) or by intrinsic model differences?
4. Does the divergence reverse if conversation context is periodically summarized?

---

## References

### Papers
1. Laban et al. (2025). "LLMs Get Lost in Multi-Turn Conversation." arXiv:2505.06120.
2. Zhang et al. (2025). "Verbalized Sampling: How to Mitigate Mode Collapse and Unlock LLM Diversity." arXiv:2510.01171.
3. Fang et al. (2025). "What is Wrong with Perplexity for Long-Context Language Modeling?" ICLR 2025. arXiv:2410.23771.
4. Dohmatob et al. (2024). "Is Model Collapse Inevitable?" arXiv:2404.01413.
5. Shumailov et al. (2024). "AI Models Collapse When Trained on Recursively Generated Data." Nature 631, 755-759.
6. Holtzman et al. (2019). "The Curious Case of Neural Text Degeneration." arXiv:1904.09751.
7. Wu et al. (2025). "Mapping Overlaps in Benchmarks through Perplexity in the Wild." arXiv:2509.23488.

### Tools
- OpenAI API (gpt-4.1, gpt-4o, gpt-4o-mini, gpt-3.5-turbo)
- sentence-transformers (all-MiniLM-L6-v2) for semantic similarity
- GPT-2 (124M) for perplexity computation
- scipy for statistical testing
