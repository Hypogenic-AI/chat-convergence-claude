# Resources Catalog

## Summary
This document catalogs all resources gathered for the research project on convergence/divergence of LLM responses in long conversations. Resources include academic papers, datasets, and code repositories.

## Papers
Total papers downloaded: 13

| Title | Authors | Year | File | Key Info |
|-------|---------|------|------|----------|
| LLMs Get Lost in Multi-Turn Conversation | Laban et al. | 2025 | papers/2505.06120_llms_get_lost_multi_turn.pdf | Cross-model convergence in multi-turn; 39% degradation |
| Verbalized Sampling (Mode Collapse) | Zhang et al. | 2025 | papers/2510.01171_verbalized_sampling_mode_collapse.pdf | Typicality bias causes mode collapse; diversity metrics |
| What is Wrong with Perplexity for Long-Context | Fang et al. | 2025 | papers/2410.23771_perplexity_long_context.pdf | LongPPL metric; key tokens; ICLR 2025 |
| Is Model Collapse Inevitable? | Dohmatob et al. | 2024 | papers/2404.01413_model_collapse_inevitable.pdf | Theory of distribution convergence |
| Chatbot Arena | Chiang et al. | 2024 | papers/2403.04132_chatbot_arena.pdf | Multi-model evaluation platform |
| WildChat: 1M ChatGPT Logs | Zhao et al. | 2024 | papers/2405.01470_wildchat.pdf | Real conversation dataset |
| LMSYS-Chat-1M | Zheng et al. | 2023 | papers/2309.11998_lmsys_chat_1m.pdf | Multi-model conversation data |
| Multi-turn Dialogue Survey | Various | 2024 | papers/2402.18013_multi_turn_dialogue_survey.pdf | Comprehensive survey |
| Beyond Single-Turn Survey | Various | 2025 | papers/2504.04717_beyond_single_turn_survey.pdf | Multi-turn degradation patterns |
| LLM Agent Multi-Turn Survey | Various | 2025 | papers/2503.22458_eval_llm_agents_multi_turn_survey.pdf | Agent evaluation methods |
| Reinforcing Diversity and Quality | Various | 2025 | papers/2509.02534_reinforcing_diversity_quality.pdf | Diversity-quality optimization |
| Neural Text Degeneration | Holtzman et al. | 2019 | papers/1904.09751_curious_case_text_degeneration.pdf | Foundational degeneration work |
| Perplexity Benchmark Overlaps | Wu et al. | 2025 | papers/2509.23488_perplexity_benchmark_overlaps.pdf | PPL-based model similarity |

See papers/README.md for detailed descriptions.

## Datasets
Total datasets downloaded: 2 (+ 2 gated datasets identified)

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| lost_in_conversation | Microsoft/HuggingFace | 627 examples | Multi-turn eval | datasets/lost_in_conversation/ | Sharded instructions, 6 tasks |
| WildChat Long Multi-Turn | allenai/WildChat-1M | 200 conversations | Real multi-turn | datasets/wildchat_long_multiturn/ | English, 10+ turns, GPT-3.5/4 |
| LMSYS-Chat-1M | lmsys/HuggingFace | ~1M conversations | Multi-model | (gated - not downloaded) | 25 LLMs, needs auth |
| Chatbot Arena | lmsys/HuggingFace | ~33K conversations | Pairwise comparison | (gated - not downloaded) | Human preferences |

See datasets/README.md for detailed descriptions and download instructions.

## Code Repositories
Total repositories cloned: 2

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| lost_in_conversation | github.com/microsoft/lost_in_conversation | Sharded simulation framework | code/lost_in_conversation/ | MIT license; paired with dataset |
| LongPPL | github.com/PKU-ML/LongPPL | Key-token perplexity metric | code/LongPPL/ | ICLR 2025; useful for PPL-based comparison |

See code/README.md for detailed descriptions.

## Resource Gathering Notes

### Search Strategy
- Used paper-finder service (timed out; fallback to manual)
- Web search across arXiv, Semantic Scholar, Google Scholar
- Searched for: multi-turn LLM evaluation, response similarity/convergence, perplexity in long context, mode collapse, output diversity, model comparison
- Focused on 2024-2025 papers for state-of-the-art

### Selection Criteria
- Direct relevance to convergence/divergence in multi-turn LLM conversations
- Availability of code and datasets
- Methodological contributions (metrics, experimental frameworks)
- Foundational works that provide theoretical grounding

### Challenges Encountered
- LMSYS-Chat-1M and Chatbot Arena datasets are gated (require HuggingFace authentication)
- Paper-finder service timed out; relied on manual web search
- WildChat required tzdata package for timestamp handling
- No existing study directly measures inter-model convergence over conversation turns (this is the research gap)

### Gaps and Workarounds
- No dataset with identical prompts sent to multiple LLMs over many turns — may need to generate this experimentally
- Gated datasets (LMSYS) could provide ideal cross-model data if access is obtained
- The Microsoft/lost_in_conversation dataset provides the closest match with controlled multi-model experiments

## Recommendations for Experiment Design

1. **Primary dataset**: Microsoft/lost_in_conversation — use sharded simulations to generate multi-turn conversations with multiple LLMs, then measure inter-model similarity at each turn
2. **Baseline methods**: Compare token-level metrics (BLEU, distinct-n) vs semantic metrics (BERTScore, cosine similarity) vs perplexity-based metrics (cross-perplexity, LongPPL)
3. **Evaluation metrics**:
   - Inter-model similarity per conversation turn (BERTScore, cosine similarity)
   - Output diversity per turn (distinct-n, self-BLEU, entropy)
   - Cross-model perplexity tracking over turns
   - Aggregate vs token-level metric comparison
4. **Code to adapt/reuse**:
   - `code/lost_in_conversation/` — simulation framework for generating multi-turn conversations
   - `code/LongPPL/` — key-token identification for perplexity-based analysis
