# Research Plan: LLM Convergence/Divergence in Long Conversations

## Motivation & Novelty Assessment

### Why This Research Matters
LLMs are increasingly used in long multi-turn conversations, yet we lack empirical understanding of whether different models become more or less distinguishable from each other as conversations deepen. This has practical implications for model selection, safety (if models converge to similar failure modes), and understanding the fundamental dynamics of autoregressive generation in context.

### Gap in Existing Work
Based on the literature review: (1) Laban et al. 2025 show all models degrade similarly in multi-turn settings but don't directly measure inter-model similarity trajectories; (2) Zhang et al. 2025 document mode collapse within models but not cross-model convergence over turns; (3) No study directly tracks pairwise inter-model similarity as a function of conversation depth, nor compares turn-based vs token-based vs perplexity-weighted measurement approaches.

### Our Novel Contribution
We directly measure pairwise inter-model response similarity across conversation turns using multiple metrics (lexical, semantic, structural), and compare whether convergence/divergence patterns are more stable when indexed by turn count, cumulative token count, or cumulative perplexity. This is the first study to systematically quantify the inter-model convergence trajectory in multi-turn conversations.

### Experiment Justification
- **Experiment 1 (Multi-turn conversation generation)**: Generate parallel conversations with identical prompts across 3-4 models to create controlled data for comparison.
- **Experiment 2 (Similarity tracking)**: Compute pairwise similarity at each turn to establish convergence/divergence trajectories.
- **Experiment 3 (Measurement comparison)**: Compare turn-indexed vs token-indexed vs perplexity-indexed similarity to determine which measurement approach yields the most stable signal.

## Research Question
Do large language models become more similar or less similar to each other in their responses as multi-turn conversations progress, and are these trajectories more stable when measured by turn count, cumulative tokens, or cumulative perplexity?

## Hypothesis Decomposition
- **H1**: Inter-model response similarity increases with conversation depth (convergence hypothesis, motivated by mode collapse literature).
- **H2**: Token-based indexing provides more stable similarity trajectories than turn-based indexing (because turns vary greatly in length).
- **H3**: Perplexity-weighted indexing captures "effective conversation complexity" better than raw token count.

## Proposed Methodology

### Approach
1. Generate 15-20 multi-turn conversations (each 20+ turns) using identical prompts sent to 4 different GPT-family models via OpenAI API (gpt-4.1, gpt-4o, gpt-4o-mini, gpt-3.5-turbo).
2. Also analyze pre-existing WildChat conversations for naturalistic comparison.
3. At each turn, compute pairwise similarity between model responses using multiple metrics.
4. Track similarity as a function of: (a) turn number, (b) cumulative tokens, (c) cumulative log-perplexity.
5. Fit trend lines and test for significant convergence/divergence.

### Conversation Design
- Use diverse starter prompts covering: creative writing, reasoning, coding, general knowledge, open-ended discussion.
- Each conversation: user sends same message to all models, each model's response becomes context for the next user message.
- User messages are scripted (pre-determined follow-up questions that work for any response).

### Evaluation Metrics
1. **Lexical similarity**: BLEU, ROUGE-L between model response pairs
2. **Semantic similarity**: Cosine similarity of sentence-transformer embeddings
3. **Structural similarity**: Response length ratio, distinct-n ratio
4. **Vocabulary overlap**: Jaccard similarity of token sets
5. **Perplexity**: Use a local model to compute per-response perplexity

### Statistical Analysis Plan
- Spearman correlation of similarity vs conversation depth for each metric
- Linear mixed-effects model with conversation ID as random effect
- Bootstrap confidence intervals for trend slopes
- Compare R² of turn-indexed vs token-indexed vs perplexity-indexed fits

### Baselines
- Turn 1 similarity (initial baseline)
- Random pairing similarity (shuffled turns)
- Within-model consistency (same model, different runs)

## Expected Outcomes
- If H1 holds: similarity metrics increase monotonically with depth
- If H1 fails: models diverge (each developing idiosyncratic patterns) or no trend
- H2/H3: Compare explained variance across indexing approaches

## Timeline
- Phase 2 (Setup + conversation generation): 60 min
- Phase 3 (Implementation + metrics): 45 min
- Phase 4 (Analysis + statistics): 30 min
- Phase 5 (Documentation): 20 min

## Potential Challenges
- API rate limits → batch with delays
- Conversation context management → careful message history tracking
- Perplexity computation → use small local model (e.g., GPT-2 or distilGPT-2)
- Cost → use gpt-4o-mini for most runs, gpt-4.1 for subset

## Success Criteria
1. Clear trend analysis with statistical significance testing
2. Comparison of at least 3 indexing approaches
3. Multiple similarity metrics showing consistent or interestingly divergent patterns
