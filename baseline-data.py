import random
import json
import os
from datasets import load_dataset

# Topics mapped to their config names in MATH-lighteval
# Intentionally NO integration — that's the gap we want to expose
TOPICS = {
    "prealgebra":          "prealgebra",
    "algebra":             "algebra",
    "intermediate_algebra":"intermediate_algebra",
    "counting_probability":"counting_and_probability",
    "number_theory":       "number_theory",
}

SAMPLES_PER_TOPIC = 500  # ~2500 total, manageable on M4 Pro
TRAIN_RATIO = 0.9
SEED = 42

random.seed(SEED)
os.makedirs("data", exist_ok=True)

all_samples = []

for topic_name, config in TOPICS.items():
    print(f"Loading: {topic_name}")
    ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", config, split="train")
    indices = list(range(min(SAMPLES_PER_TOPIC, len(ds))))
    samples = [
        {
            "question": ds[i]["problem"],
            "answer":   ds[i]["solution"],
            "topic":    topic_name,
            "level":    ds[i]["level"]
        }
        for i in indices
    ]
    all_samples.extend(samples)
    print(f"  Loaded {len(samples)} samples")

# Shuffle flat — this is the baseline (no curriculum order)
random.shuffle(all_samples)

# Train/test split
split_idx = int(len(all_samples) * TRAIN_RATIO)
train_data = all_samples[:split_idx]
test_data  = all_samples[split_idx:]

def save_jsonl(data, path):
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")

save_jsonl(train_data, "data/baseline_train.jsonl")
save_jsonl(test_data,  "data/baseline_test.jsonl")

print(f"\nDone. Train: {len(train_data)} | Test: {len(test_data)}")
print("Saved to data/baseline_train.jsonl and data/baseline_test.jsonl")