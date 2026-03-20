# LLM Convergence/Divergence in Long Conversations

**Research question**: Do LLMs become more similar or less similar to each other as multi-turn conversations progress? And is this better measured by turn count, token count, or cumulative perplexity?

## Key Findings

- **LLMs diverge** in long conversations — inter-model similarity decreases significantly across all content metrics (Jaccard −15.9%, BLEU −34.0% from early to late turns)
- **Divergence is primarily lexical**: Models increasingly use different words/phrases to express somewhat similar ideas (semantic divergence is smaller at −3.6%)
- **Perplexity-indexed measurement is 2–3× more stable** than turn-based or token-based measurement (highest R² across all metrics), confirming the intuition that "more complex text = more conversation history"
- **Structured tasks drive divergence** the most: coding (ρ=−0.44) and reasoning (ρ=−0.51) diverge strongly; open-ended discussion shows slight convergence
- **Response length converges** (+8.7%) even as content diverges — models share learned norms about "how much to write"

## Experiment Design

- 4 GPT-family models (gpt-4.1, gpt-4o, gpt-4o-mini, gpt-3.5-turbo)
- 8 conversation topics × 20 turns each = 640 total turns, ~4.66M tokens
- Identical user prompts sent to all models (controlled comparison)
- 960 pairwise similarity measurements across 6 model pairs

## Repository Structure

```
├── REPORT.md                    # Full research report with results
├── planning.md                  # Research plan and methodology
├── src/
│   ├── generate_conversations.py   # Multi-turn conversation generation
│   ├── analyze_convergence.py      # Similarity analysis pipeline
│   └── supplementary_analysis.py   # Effect sizes, bootstrap CIs, perplexity indexing
├── results/
│   ├── conversations.json       # Raw conversation data (4.66M tokens)
│   ├── similarity_metrics.csv   # 960 pairwise measurements
│   ├── trend_statistics.json    # Statistical test results
│   ├── supplementary_results.json
│   └── plots/                   # All visualizations
├── literature_review.md         # Background literature synthesis
├── resources.md                 # Resource catalog
├── papers/                      # Downloaded research papers
├── datasets/                    # Pre-gathered datasets
└── code/                        # Reference implementations
```

## Reproduce

```bash
# Setup
uv venv && source .venv/bin/activate
uv add openai numpy scipy matplotlib seaborn pandas scikit-learn sentence-transformers torch

# Run (requires OPENAI_API_KEY)
python src/generate_conversations.py    # ~60 min, ~$23 in API costs
python src/analyze_convergence.py       # ~5 min (GPU recommended)
python src/supplementary_analysis.py    # ~1 min
```

## Full Details

See [REPORT.md](REPORT.md) for complete methodology, statistical analysis, and discussion.
