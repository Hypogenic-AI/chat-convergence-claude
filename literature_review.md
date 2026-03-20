# Literature Review: Convergence or Divergence in Long LLM Conversations

## Research Area Overview

This review examines whether large language models (LLMs) become more similar or more dissimilar to each other as multi-turn conversations progress. The question sits at the intersection of several active research areas: multi-turn LLM evaluation, output diversity and mode collapse, perplexity as a similarity metric, and model collapse from recursive training. We synthesize findings from these areas to inform experimental design.

## Key Papers

### Paper 1: LLMs Get Lost in Multi-Turn Conversation (Laban et al., 2025)
- **Authors**: Philippe Laban, Hiroaki Hayashi, Yingbo Zhou, Jennifer Neville
- **Year**: 2025
- **Source**: arXiv:2505.06120 (Microsoft Research / Salesforce)
- **Key Contribution**: Large-scale simulation (200,000+ conversations) showing all 15 tested LLMs exhibit 39% average performance degradation in multi-turn vs single-turn settings.
- **Methodology**: "Sharded simulation" — transforms single-turn instructions into multi-turn underspecified conversations. Tests 15 LLMs (GPT-4.1, Claude 3.7, Gemini 2.5 Pro, DeepSeek-R1, etc.) across 6 generation tasks. Decomposes degradation into aptitude loss (-15%) and unreliability increase (+112%).
- **Critical Finding for Our Research**: In multi-turn settings, **all models converge to similar unreliability levels** (44-63% unreliability), regardless of their single-turn aptitude. This is a form of behavioral convergence — different models become more similar in their failure patterns as conversations lengthen.
- **Datasets Used**: HumanEval, LiveCodeBench, Spider, BFCL, GSM8K, ToTTo, Summary of a Haystack
- **Results**: Even T=0 cannot fix multi-turn unreliability (~30% remains). Reasoning models (o3, R1) do not help. RECAP and SNOWBALL strategies recover only 15-20% of the gap.
- **Code Available**: Yes — github.com/microsoft/lost_in_conversation
- **Data Available**: Yes — HuggingFace `datasets/Microsoft/lost_in_conversation`
- **Relevance**: **Highest**. Directly demonstrates convergence of behavior across models in long conversations. Provides both methodology and datasets for our experiments.

### Paper 2: Verbalized Sampling: How to Mitigate Mode Collapse and Unlock LLM Diversity (Zhang et al., 2025)
- **Authors**: Jiayi Zhang, Simon Yu, Derek Chong, et al.
- **Year**: 2025
- **Source**: arXiv:2510.01171 (Northeastern / Stanford)
- **Key Contribution**: Identifies "typicality bias" in preference data as a fundamental cause of mode collapse. Proposes Verbalized Sampling (VS) to recover diversity.
- **Methodology**: Theoretical framework showing alignment (RLHF, DPO) causes mode collapse via typicality bias. Experiments across creative writing, dialogue simulation, open-ended QA. Measures diversity using distinct-n, self-BLEU, entropy.
- **Critical Finding**: Direct prompting collapses to identical outputs (e.g., same joke 5/5 times). Post-training alignment reduces diversity by 20.8% → 10.8% (DPO). More capable models benefit more from VS. VS increases diversity 1.6-2.1× over direct prompting.
- **Relevance**: **High**. Shows that aligned LLMs converge toward stereotypical outputs — a form of inter-model convergence driven by shared training paradigms (RLHF). Suggests that measuring diversity/convergence requires careful prompting.

### Paper 3: What is Wrong with Perplexity for Long-Context Language Modeling? (Fang et al., 2025)
- **Authors**: Lizhe Fang, Yifei Wang, et al.
- **Year**: 2025 (ICLR 2025)
- **Source**: arXiv:2410.23771
- **Key Contribution**: Shows standard perplexity (PPL) fails to capture long-context performance. Proposes LongPPL that focuses on "key tokens" and achieves -0.96 Pearson correlation with actual benchmark performance.
- **Methodology**: Contrastive method comparing token probabilities under long vs. short context windows. Key tokens = tokens whose prediction significantly improves with long context.
- **Critical Finding**: Standard PPL averages over all tokens, obscuring meaningful differences. Only ~2% of tokens are "key tokens" that actually reflect long-context understanding.
- **Code Available**: Yes — github.com/PKU-ML/LongPPL
- **Relevance**: **High**. Directly addresses our hypothesis about whether perplexity is a stable metric for measuring convergence/divergence. Suggests using key-token-focused metrics rather than aggregate PPL.

### Paper 4: Is Model Collapse Inevitable? (Dohmatob et al., 2024)
- **Authors**: Elvis Dohmatob, Yunzhen Feng, Pu Yang, et al.
- **Year**: 2024
- **Source**: arXiv:2404.01413
- **Key Contribution**: Theoretical analysis showing model collapse (training on synthetic data from previous model generations) leads to convergence of output distributions toward low-variance distributions.
- **Relevance**: **Medium-High**. While about training-time collapse, the mechanism (iterative self-training → distribution narrowing) parallels what happens in long conversations where models increasingly rely on their own prior outputs.

### Paper 5: AI Models Collapse When Trained on Recursively Generated Data (Shumailov et al., 2024)
- **Authors**: Ilia Shumailov, et al.
- **Year**: 2024 (Nature)
- **Source**: Nature 631, 755-759
- **Key Contribution**: Seminal paper showing that training on model-generated data causes "model collapse" — progressive loss of distributional tails, leading to convergence toward mean outputs.
- **Relevance**: **Medium**. Provides theoretical framework for understanding why iterative processes (including long conversations) might drive convergence.

### Paper 6: A Survey on Recent Advances in LLM-Based Multi-turn Dialogue Systems (Meng et al., 2024)
- **Authors**: Various
- **Year**: 2024 (ACM Computing Surveys)
- **Source**: arXiv:2402.18013
- **Key Contribution**: Comprehensive survey of multi-turn dialogue systems, evaluation methods, and challenges.
- **Relevance**: **Medium**. Provides context on evaluation approaches and benchmarks for multi-turn LLM conversations.

### Paper 7: Beyond Single-Turn: A Survey on Multi-Turn Interactions (Zhang et al., 2025)
- **Authors**: Various
- **Year**: 2025
- **Source**: arXiv:2504.04717
- **Key Contribution**: Documents significant performance degradation in multi-turn scenarios with compounding errors over successive exchanges.
- **Relevance**: **Medium**. Corroborates the "lost in conversation" finding and provides additional context.

### Paper 8: Jointly Reinforcing Diversity and Quality in Language Model Generations (2025)
- **Authors**: Various
- **Year**: 2025
- **Source**: arXiv:2509.02534
- **Key Contribution**: Methods to jointly optimize diversity and quality in LLM outputs.
- **Relevance**: **Medium**. Relevant methodology for measuring and improving output diversity.

### Paper 9: The Curious Case of Neural Text Degeneration (Holtzman et al., 2019)
- **Authors**: Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes, Yejin Choi
- **Year**: 2019
- **Source**: arXiv:1904.09751
- **Key Contribution**: Foundational paper on text degeneration — shows that maximizing likelihood leads to repetitive, bland text. Proposes nucleus sampling.
- **Relevance**: **Medium**. Establishes that token-level metrics can reveal convergence patterns in generation.

### Paper 10: Mapping Overlaps in Benchmarks through Perplexity in the Wild (Wu et al., 2025)
- **Authors**: Siyang Wu et al.
- **Year**: 2025
- **Source**: arXiv:2509.23488
- **Key Contribution**: Uses token perplexity across 32 LLMs and 88 benchmarks to characterize model similarities and benchmark overlaps.
- **Methodology**: Perplexity-based "capacity signatures" for comparing models.
- **Relevance**: **Medium-High**. Provides a methodology for using perplexity to measure inter-model similarity — directly applicable to our research question.

## Common Methodologies

### Measuring Inter-Model Similarity
- **Token overlap metrics**: BLEU, ROUGE — surface-level lexical similarity
- **Semantic similarity**: BERTScore, cosine similarity of embeddings
- **Distributional metrics**: KL divergence, Jensen-Shannon divergence between output distributions
- **Perplexity-based**: Cross-perplexity (model A's perplexity on model B's outputs), LongPPL for long-context

### Measuring Output Diversity
- **Distinct-n**: Ratio of unique n-grams to total n-grams
- **Self-BLEU**: Average BLEU score between generated samples (lower = more diverse)
- **Entropy**: Shannon entropy of token/n-gram distributions
- **Type-Token Ratio (TTR)**: Unique tokens / total tokens

### Multi-Turn Evaluation Frameworks
- **Sharded simulation** (Laban et al.): Transforms single-turn into multi-turn via instruction sharding
- **MT-Bench**: Multi-turn question sets evaluated by LLM-as-a-judge
- **WildChat / LMSYS-Chat-1M**: Real user conversation logs

## Standard Baselines
- Single-turn vs multi-turn performance comparison
- Token-level vs aggregate metrics
- Temperature variation (T=0.0, 0.5, 1.0)
- Different model families (GPT, Claude, Gemini, Llama, etc.)

## Evaluation Metrics
- **Performance**: Task-specific accuracy (functional accuracy, exact match, BLEU)
- **Aptitude**: 90th percentile performance (A^90)
- **Unreliability**: Inter-percentile range (U^90_10 = P90 - P10)
- **Diversity**: Distinct-n, self-BLEU, entropy
- **Similarity**: BERTScore, cosine similarity, cross-perplexity
- **Long-context**: LongPPL (key-token focused perplexity)

## Datasets in the Literature
- **Microsoft/lost_in_conversation**: 627 sharded instructions, 6 tasks — best for controlled experiments
- **LMSYS-Chat-1M**: 1M conversations with 25 LLMs — best for cross-model comparison (gated)
- **WildChat**: 1M+ real ChatGPT conversations — best for studying real conversation patterns
- **Chatbot Arena**: 33K pairwise conversations with human preferences (gated)
- **ShareGPT**: ~70K user-shared ChatGPT conversations

## Gaps and Opportunities

1. **No direct study of inter-model convergence over conversation turns**: Existing work studies individual model degradation (Laban et al.) or mode collapse within a model (Zhang et al.), but none directly measures whether different models become more or less similar to each other as conversations progress.

2. **Token-level vs aggregate metric disagreement unexplored**: The LongPPL paper shows that aggregate PPL misses key information. Whether token-level and aggregate similarity metrics tell different convergence/divergence stories across conversation turns is unstudied.

3. **Perplexity as a cross-model similarity metric in conversations**: Using one model's perplexity on another model's outputs as a convergence measure over turn count has not been explored.

4. **Interaction between mode collapse and conversation length**: Whether the mode collapse documented in single-turn settings amplifies or attenuates over multi-turn conversations is unknown.

## Recommendations for Our Experiment

### Recommended Datasets
1. **Microsoft/lost_in_conversation** (primary) — controlled, multi-model, with sharded instructions
2. **WildChat long conversations** (supplementary) — real-world multi-turn patterns
3. **LMSYS-Chat-1M** (if access granted) — ideal for cross-model comparison

### Recommended Baselines
- Compare 3-5 diverse LLMs (e.g., GPT-4, Claude, Gemini, Llama, Mistral)
- Single-turn vs multi-turn similarity at each conversation turn
- Multiple similarity metrics (token overlap, semantic similarity, perplexity)

### Recommended Metrics
1. **Inter-model similarity per turn**: BERTScore / cosine similarity between model pairs at each conversation turn
2. **Diversity per turn**: Distinct-n, self-BLEU across model outputs at each turn
3. **Cross-perplexity**: Model A's perplexity on model B's outputs, tracked over turns
4. **LongPPL variant**: Key-token focused perplexity comparison
5. **Aggregate statistics**: Mean, variance, and trends of the above over conversation depth

### Methodological Considerations
- Use temperature T=1.0 (default) for realistic comparison; also test T=0
- Run multiple simulations per configuration (N≥10) to measure reliability
- Control for conversation topic/domain (different tasks may show different patterns)
- Track convergence/divergence separately for different metric types (token vs semantic vs perplexity)
