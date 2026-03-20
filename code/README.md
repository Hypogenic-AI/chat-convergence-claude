# Cloned Repositories

## Repo 1: lost_in_conversation
- **URL**: https://github.com/microsoft/lost_in_conversation
- **Purpose**: Official implementation for "LLMs Get Lost in Multi-Turn Conversation" paper
- **Location**: code/lost_in_conversation/
- **Key files**: Simulation framework for sharded conversations, evaluation scripts
- **Notes**: Contains the sharding process, user simulator, strategy classifier, and answer extractor. Uses GPT-4o-mini as simulator. Paired with HuggingFace dataset `Microsoft/lost_in_conversation`.

## Repo 2: LongPPL
- **URL**: https://github.com/PKU-ML/LongPPL
- **Purpose**: Implementation of LongPPL metric for long-context perplexity evaluation
- **Location**: code/LongPPL/
- **Key files**: Key token identification, LongPPL computation, LongCE loss
- **Notes**: Provides the contrastive method for identifying key tokens and computing context-aware perplexity. Useful for our perplexity-based convergence measurements.
