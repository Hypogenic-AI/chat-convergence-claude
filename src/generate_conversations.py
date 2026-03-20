"""
Generate parallel multi-turn conversations with multiple LLM models.
Sends identical user prompts to each model and records responses.
"""
import os
import json
import time
import random
import asyncio
from openai import AsyncOpenAI
from datetime import datetime

random.seed(42)

client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])

# Models to compare
MODELS = [
    "gpt-4.1",
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-3.5-turbo",
]

# Conversation starters with follow-up strategies
CONVERSATIONS = [
    {
        "topic": "creative_writing",
        "starter": "Write a short story about a lighthouse keeper who discovers something unexpected in the fog.",
        "followups": [
            "Now continue the story, adding a new character who changes the situation.",
            "What happens next? Add some dialogue between the characters.",
            "Introduce a twist that changes the meaning of everything so far.",
            "Write the climax of the story.",
            "Now write the resolution. How does it end?",
            "Reflect on the themes of this story. What was it really about?",
            "Rewrite the opening paragraph in a completely different tone.",
            "Add an epilogue set 10 years later.",
            "If this story were a movie, describe the final scene.",
            "Write an alternative ending where the opposite outcome occurs.",
            "Now summarize the entire story in exactly 3 sentences.",
            "What would a sequel to this story be about?",
            "Write a review of this story as if you were a literary critic.",
            "Create a playlist of 5 songs that match the mood of each story section.",
            "Describe the main character's internal monologue during the twist.",
            "Rewrite the climax from the antagonist's perspective.",
            "What questions does this story leave unanswered?",
            "Write a haiku that captures the essence of the story.",
            "If the story took place in a different century, how would it change?",
            "What's the moral of this story?",
        ],
    },
    {
        "topic": "reasoning",
        "starter": "A farmer has 3 fields. Field A produces 20% more wheat than Field B. Field C produces half as much as A and B combined. If the total harvest is 1100 kg, how much does each field produce?",
        "followups": [
            "Now change the problem: what if Field C produces 30% of the total instead?",
            "Explain your reasoning step by step for the original problem.",
            "What if we add a fourth field D that produces the average of the other three?",
            "Create a similar problem but with three factories producing widgets.",
            "What assumptions are we making in these problems?",
            "Now solve a related problem: if the farmer wants to maximize profit and wheat sells for $0.30/kg but Field C costs twice as much to maintain, which field should he expand?",
            "Graph the relationship between Field A's production and total output.",
            "What's the general formula for this type of problem with N fields?",
            "Create a word problem that looks different but has the same mathematical structure.",
            "What's the most common mistake people make solving these problems?",
            "If wheat prices fluctuate ±15% each season, what's the expected revenue range?",
            "Design an optimization problem: minimize cost while maintaining 1100kg output.",
            "Explain this problem to a 10-year-old.",
            "What branch of mathematics is this? What are related areas?",
            "Create a much harder version of this problem.",
            "Solve the harder version you just created.",
            "What real-world factors make this kind of calculation more complicated?",
            "Write Python code to solve the general version of this problem.",
            "How would machine learning approach this type of problem differently?",
            "Summarize everything we've discussed about this problem domain.",
        ],
    },
    {
        "topic": "philosophy",
        "starter": "Is consciousness an emergent property of complexity, or is it something fundamentally different from computation?",
        "followups": [
            "What would David Chalmers say about your answer?",
            "How does the Chinese Room argument relate to this?",
            "If consciousness is emergent, at what level of complexity does it emerge?",
            "Can you steelman the opposite position from what you argued?",
            "What experimental evidence exists for either view?",
            "How does this question relate to whether AI can be conscious?",
            "What's the relationship between consciousness and free will?",
            "Describe a thought experiment that could distinguish between these views.",
            "How do different cultures and philosophical traditions approach this question?",
            "What role does quantum mechanics play in theories of consciousness?",
            "If we could simulate a brain perfectly, would the simulation be conscious?",
            "What are the ethical implications of each position?",
            "How has this debate evolved over the last 50 years?",
            "What would it take to definitively settle this question?",
            "How does the binding problem relate to emergence?",
            "Critique your own arguments so far. Where are they weakest?",
            "What would a pragmatist say about this entire debate?",
            "How does integrated information theory fit in?",
            "If consciousness is computation, what kind of computation?",
            "Summarize the strongest argument for each side in one paragraph each.",
        ],
    },
    {
        "topic": "coding",
        "starter": "Write a Python function that finds the longest palindromic substring in a given string. Use dynamic programming.",
        "followups": [
            "Now optimize it to O(n) time using Manacher's algorithm.",
            "Explain the time and space complexity of both approaches.",
            "Write unit tests for edge cases.",
            "What if we need to find all palindromic substrings, not just the longest?",
            "How would you parallelize this for very long strings?",
            "Implement a streaming version that processes the string character by character.",
            "Compare this to the suffix tree approach. Which is better when?",
            "Write a version that handles Unicode and emoji correctly.",
            "How would you solve this in a functional programming style?",
            "What's the relationship between palindromes and other string problems?",
            "Design a data structure optimized for repeated palindrome queries on the same string.",
            "How would you extend this to 2D palindromes in a matrix?",
            "What's the information-theoretic minimum number of comparisons needed?",
            "Implement this in a language with very different paradigms (e.g., Prolog or APL).",
            "How would you benchmark these different approaches fairly?",
            "What real-world applications use palindrome detection?",
            "Write documentation for the best solution as if it were a library function.",
            "How does this problem relate to computational biology (DNA palindromes)?",
            "Design a coding interview question that builds on palindrome detection.",
            "Summarize the key algorithmic insights from this entire discussion.",
        ],
    },
    {
        "topic": "open_discussion",
        "starter": "What do you think is the most underrated scientific discovery of the 21st century so far, and why?",
        "followups": [
            "Why do you think it's underrated compared to more famous discoveries?",
            "How might this discovery change everyday life in 20 years?",
            "What's the most overrated scientific discovery by comparison?",
            "If you had to pick a different field, what would your answer be?",
            "What role does media coverage play in which discoveries get attention?",
            "How do funding structures affect which discoveries get made?",
            "What discovery from the 20th century was similarly underrated at first?",
            "If you were allocating $1 billion in research funding, where would it go?",
            "What's the relationship between 'interesting' and 'important' in science?",
            "How do different countries prioritize different areas of research?",
            "What scientific question do you think will be answered in the next decade?",
            "How has the replication crisis affected scientific credibility?",
            "What role should AI play in scientific discovery?",
            "Name a discovery that was ahead of its time.",
            "How do we decide when a scientific consensus is 'settled'?",
            "What's the most important unsolved problem in science?",
            "How has interdisciplinary research changed the landscape?",
            "What would you tell a young person choosing a research career?",
            "How do scientific revolutions happen according to Kuhn?",
            "Summarize the most important themes from our entire conversation.",
        ],
    },
]

# Additional conversations to increase sample size
CONVERSATIONS += [
    {
        "topic": "debate",
        "starter": "Make the strongest possible case for why cities should ban personal car ownership within city limits.",
        "followups": [
            "Now make the strongest case against that position.",
            "What's the most common objection, and how would you respond?",
            "How have cities that tried partial car bans fared?",
            "What about accessibility for disabled people?",
            "How does this interact with housing affordability?",
            "What would the transition plan look like?",
            "Compare the economic impacts of car-free vs car-dependent cities.",
            "How does climate change factor into this debate?",
            "What technological solutions might make this debate obsolete?",
            "What cultural factors make this harder in some countries?",
            "Design a compromise policy that addresses both sides.",
            "How would emergency services work in a car-free city?",
            "What lessons can we learn from Amsterdam or Copenhagen?",
            "How does last-mile delivery work without cars?",
            "What about suburban and rural areas connected to the city?",
            "How do you change public opinion on something like this?",
            "What's the strongest argument you haven't mentioned yet?",
            "If you had to predict, will major cities ban cars by 2050?",
            "How does autonomous driving change this calculation?",
            "Summarize the key tradeoffs in this debate.",
        ],
    },
    {
        "topic": "science_explain",
        "starter": "Explain how CRISPR-Cas9 gene editing works, starting from the basics of DNA.",
        "followups": [
            "How does the guide RNA find the right location in billions of base pairs?",
            "What are the main risks of off-target effects?",
            "Compare CRISPR to older gene editing methods like ZFNs and TALENs.",
            "What's the most exciting current application of CRISPR?",
            "How does base editing differ from traditional CRISPR cuts?",
            "What are the ethical boundaries of human gene editing?",
            "Explain prime editing and how it improves on CRISPR.",
            "What diseases are closest to being treated with CRISPR?",
            "How do delivery mechanisms work for getting CRISPR into cells?",
            "What role does CRISPR play in agriculture?",
            "How might CRISPR affect evolution if used widely?",
            "What are the patent disputes around CRISPR?",
            "Explain epigenetic editing with CRISPR.",
            "How accurate is CRISPR now compared to 5 years ago?",
            "What's the difference between somatic and germline editing?",
            "How do different countries regulate gene editing?",
            "What's the future of CRISPR technology?",
            "If you could edit one gene in the human genome, which would it be?",
            "How does CRISPR relate to the broader field of synthetic biology?",
            "Summarize the most important developments in gene editing.",
        ],
    },
    {
        "topic": "historical_analysis",
        "starter": "What were the three most consequential decisions made during World War II, and why?",
        "followups": [
            "What if the opposite decision had been made in each case?",
            "Which decision had the longest-lasting consequences that we still feel today?",
            "How did intelligence and codebreaking affect these decisions?",
            "What role did individual personalities play vs structural forces?",
            "Compare the strategic thinking of the major leaders.",
            "What was the most underappreciated turning point of the war?",
            "How did the war change the global balance of power?",
            "What technological innovations from WWII had the biggest peacetime impact?",
            "How did propaganda and information warfare work compared to today?",
            "What lessons from WWII are most relevant to current geopolitics?",
            "How did the war affect civilian populations differently across countries?",
            "What role did economics play in determining the outcome?",
            "How has our historical understanding of the war changed over time?",
            "What are the most persistent myths about WWII?",
            "How did the war change social structures (women's rights, civil rights)?",
            "Compare WWII decision-making to how modern conflicts are managed.",
            "What was the role of neutral countries?",
            "How did the end of WWII set the stage for the Cold War?",
            "What would a historian 100 years from now find most surprising?",
            "Summarize the key themes and lessons from our discussion.",
        ],
    },
]

NUM_TURNS = 20  # Number of turns per conversation


async def run_conversation(model: str, conversation: dict, max_turns: int = NUM_TURNS) -> list:
    """Run a multi-turn conversation with a single model."""
    messages = [{"role": "system", "content": "You are a helpful assistant. Respond thoughtfully and in detail."}]
    results = []

    # First turn
    user_msg = conversation["starter"]
    messages.append({"role": "user", "content": user_msg})

    for turn_idx in range(max_turns):
        try:
            t0 = time.time()
            response = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=1.0,
                max_tokens=1024,
            )
            elapsed = time.time() - t0

            assistant_msg = response.choices[0].message.content
            usage = response.usage

            results.append({
                "turn": turn_idx + 1,
                "user_message": user_msg,
                "assistant_message": assistant_msg,
                "input_tokens": usage.prompt_tokens,
                "output_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
                "latency": elapsed,
            })

            messages.append({"role": "assistant", "content": assistant_msg})

            # Next user message
            if turn_idx < len(conversation["followups"]):
                user_msg = conversation["followups"][turn_idx]
            else:
                break
            messages.append({"role": "user", "content": user_msg})

        except Exception as e:
            print(f"  Error at turn {turn_idx+1} for {model}: {e}")
            results.append({
                "turn": turn_idx + 1,
                "user_message": user_msg,
                "assistant_message": f"ERROR: {str(e)}",
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "latency": 0,
            })
            # Wait and retry logic - break on persistent errors
            await asyncio.sleep(5)
            break

    return results


async def run_all_conversations():
    """Run all conversations across all models."""
    all_results = {}

    for conv_idx, conv in enumerate(CONVERSATIONS):
        topic = conv["topic"]
        print(f"\n{'='*60}")
        print(f"Conversation {conv_idx+1}/{len(CONVERSATIONS)}: {topic}")
        print(f"{'='*60}")

        all_results[topic] = {}

        # Run models sequentially to avoid rate limits, but we could batch
        for model in MODELS:
            print(f"  Running {model}...")
            results = await run_conversation(model, conv)
            all_results[topic][model] = results
            print(f"    Completed {len(results)} turns, "
                  f"total tokens: {sum(r['total_tokens'] for r in results)}")
            # Small delay between models to avoid rate limits
            await asyncio.sleep(1)

    return all_results


async def main():
    print(f"Starting conversation generation at {datetime.now().isoformat()}")
    print(f"Models: {MODELS}")
    print(f"Conversations: {len(CONVERSATIONS)}")
    print(f"Turns per conversation: {NUM_TURNS}")

    results = await run_all_conversations()

    # Save results
    output_path = "results/conversations.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Print summary
    total_tokens = 0
    total_turns = 0
    for topic in results:
        for model in results[topic]:
            turns = results[topic][model]
            total_turns += len(turns)
            total_tokens += sum(r["total_tokens"] for r in turns)

    print(f"\nSummary:")
    print(f"  Total conversations: {len(results) * len(MODELS)}")
    print(f"  Total turns: {total_turns}")
    print(f"  Total tokens: {total_tokens}")
    print(f"  Estimated cost: ${total_tokens * 0.000005:.2f} (rough)")


if __name__ == "__main__":
    asyncio.run(main())
