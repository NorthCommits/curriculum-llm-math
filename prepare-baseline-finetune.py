import json
import random
import os

SEED = 42
random.seed(SEED)

os.makedirs("data/baseline_mlx", exist_ok=True)

def to_chat_format(item):
    return {
        "messages": [
            {"role": "user",      "content": item["question"]},
            {"role": "assistant", "content": item["answer"]}
        ]
    }

with open("data/baseline_train.jsonl") as f:
    data = [json.loads(line) for line in f]

random.shuffle(data)
split = int(len(data) * 0.9)
train = data[:split]
valid = data[split:]

def save(records, path):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(to_chat_format(r)) + "\n")

save(train, "data/baseline_mlx/train.jsonl")
save(valid, "data/baseline_mlx/valid.jsonl")

print(f"Train: {len(train)} | Valid: {len(valid)}")
print("Saved to data/baseline_mlx/")