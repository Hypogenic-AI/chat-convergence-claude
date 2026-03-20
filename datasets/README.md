# Downloaded Datasets

Data files are NOT committed to git due to size. Follow download instructions below.

## Dataset 1: Microsoft/lost_in_conversation

### Overview
- **Source**: HuggingFace `Microsoft/lost_in_conversation`
- **Size**: 627 examples (sharded instructions across 6 tasks)
- **Format**: HuggingFace Dataset
- **Task**: Multi-turn conversation evaluation with sharded instructions
- **Splits**: train (627)
- **License**: MIT (per GitHub repo)

### Download Instructions

```python
from datasets import load_dataset
dataset = load_dataset("Microsoft/lost_in_conversation")
dataset.save_to_disk("datasets/lost_in_conversation")
```

### Loading

```python
from datasets import load_from_disk
dataset = load_from_disk("datasets/lost_in_conversation")
```

### Notes
- Contains sharded instructions for 6 tasks: Code, Database, Actions, Math, Data-to-Text, Summary
- Each example includes fully-specified instruction and sharded version
- Paired with simulation code in `code/lost_in_conversation/`
- Key fields: task_id, task, shards, fully_specified_question, reference_answer

---

## Dataset 2: allenai/WildChat-1M (Long Multi-Turn Subset)

### Overview
- **Source**: HuggingFace `allenai/WildChat-1M`
- **Size**: Full dataset ~1M conversations; our subset: 200 long English conversations (10+ turns)
- **Format**: JSON
- **Task**: Real user-LLM conversations for studying multi-turn behavior
- **Models**: GPT-3.5-turbo-0301, GPT-4-0314
- **License**: ODC-BY

### Download Instructions

**Full dataset:**
```python
from datasets import load_dataset
# Requires tzdata: pip install tzdata
dataset = load_dataset("allenai/WildChat-1M")
```

**Our filtered subset (long multi-turn English conversations):**
```python
from datasets import load_dataset
import json

ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)
long_convs = []
for i, ex in enumerate(ds):
    if i > 100000: break
    if ex.get("language") == "English" and ex.get("turn", 0) >= 10:
        conv = [{"role": m["role"], "content": m["content"]} for m in ex["conversation"]]
        long_convs.append({"model": ex["model"], "turn": ex["turn"], "conversation": conv})

with open("datasets/wildchat_long_multiturn/long_conversations.json", "w") as f:
    json.dump(long_convs[:200], f)
```

### Notes
- Full dataset contains ~1M conversations with GPT models
- ~2% of conversations have 10+ turns
- Model distribution in long conversations: ~90% GPT-3.5, ~10% GPT-4
- Useful for studying real-world multi-turn conversation patterns

---

## Dataset 3: lmsys/lmsys-chat-1m (Gated)

### Overview
- **Source**: HuggingFace `lmsys/lmsys-chat-1m`
- **Size**: ~1M conversations with 25 LLMs
- **Format**: HuggingFace Dataset (gated - requires authentication)
- **Task**: Multi-model conversation comparison
- **License**: Gated access

### Download Instructions

```python
# Requires HuggingFace authentication and access approval
from datasets import load_dataset
dataset = load_dataset("lmsys/lmsys-chat-1m")
```

### Notes
- **Gated dataset**: requires HuggingFace login and dataset access approval
- Contains conversations with 25 different LLMs (April-August 2023)
- Ideal for cross-model comparison of responses
- Fields include model name, conversation turns, language

---

## Dataset 4: lmsys/chatbot_arena_conversations (Gated)

### Overview
- **Source**: HuggingFace `lmsys/chatbot_arena_conversations`
- **Size**: ~33K conversations with pairwise human preferences
- **Format**: HuggingFace Dataset (gated)
- **Task**: Pairwise model comparison with human judgments

### Download Instructions

```python
# Requires HuggingFace authentication and access approval
from datasets import load_dataset
dataset = load_dataset("lmsys/chatbot_arena_conversations")
```

### Notes
- Contains side-by-side model outputs for the same prompts
- Human preference votes included
- Ideal for studying inter-model similarity on identical inputs
