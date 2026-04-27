import json
import re
from pathlib import Path
from mlx_lm import load, generate

# Load model + CURRICULUM adapter (final stage)
model, tokenizer = load(
    "models/qwen2.5-1.5b-instruct",
    adapter_path="adapters/curriculum/stage5_number_theory"
)

# Load same test data as baseline for fair comparison
test_data = []
with open("data/baseline_test.jsonl") as f:
    for line in f:
        test_data.append(json.loads(line))

# Prompt strategies
def make_prompts(question):
    return {
        "direct":   f"Answer this math problem:\n{question}",
        "cot":      f"Solve this step by step:\n{question}",
        "few_shot": f"""Here are some examples:
Q: What is 2 + 2?
A: 4

Q: Solve x + 3 = 7
A: x = 4

Now solve:
Q: {question}
A:""",
    }

def extract_answer(text):
    boxed = re.search(r'\\boxed\{([^}]+)\}', text)
    if boxed:
        return boxed.group(1).strip()
    lines = [l.strip() for l in text.strip().split('\n') if l.strip()]
    return lines[-1] if lines else text.strip()

def exact_match(pred, gold):
    pred_ans = extract_answer(pred).lower().replace(" ", "")
    gold_ans = extract_answer(gold).lower().replace(" ", "")
    return pred_ans == gold_ans

def llm_judge(question, pred, gold, model, tokenizer):
    prompt = f"""Is the predicted answer correct for this math problem?
Problem: {question}
Correct answer: {gold}
Predicted answer: {pred}
Reply with only YES or NO."""
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    response = generate(model, tokenizer, prompt=formatted, max_tokens=10, verbose=False)
    return "yes" in response.lower()

# Evaluate
results = {topic: {"direct": [], "cot": [], "few_shot": []}
           for topic in set(d["topic"] for d in test_data)}

print(f"Evaluating {len(test_data)} test samples with CURRICULUM model...\n")

for i, sample in enumerate(test_data):
    question = sample["question"]
    gold     = sample["answer"]
    topic    = sample["topic"]
    prompts  = make_prompts(question)

    for strategy, prompt in prompts.items():
        messages  = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        pred      = generate(model, tokenizer, prompt=formatted, max_tokens=256, verbose=False)

        em    = exact_match(pred, gold)
        lj    = llm_judge(question, pred, gold, model, tokenizer)
        score = 0.7 * int(em) + 0.3 * int(lj)
        results[topic][strategy].append(score)

    if (i + 1) % 10 == 0:
        print(f"Progress: {i+1}/{len(test_data)}")

# Report
print("\n=== CURRICULUM EVALUATION RESULTS ===\n")
all_scores = {"direct": [], "cot": [], "few_shot": []}

for topic, strategies in sorted(results.items()):
    print(f"Topic: {topic}")
    for strategy, scores in strategies.items():
        avg = sum(scores) / len(scores) if scores else 0
        all_scores[strategy].extend(scores)
        print(f"  {strategy:12s} → {avg:.3f}")
    print()

print("=== OVERALL ===")
for strategy, scores in all_scores.items():
    avg = sum(scores) / len(scores) if scores else 0
    print(f"  {strategy:12s} → {avg:.3f}")

# Save
Path("results").mkdir(exist_ok=True)
with open("results/curriculum_eval.json", "w") as f:
    json.dump({
        "per_topic": {t: {s: sum(v)/len(v) for s, v in sv.items()}
                      for t, sv in results.items()},
        "overall":   {s: sum(v)/len(v) for s, v in all_scores.items()}
    }, f, indent=2)

print("\nSaved to results/curriculum_eval.json")