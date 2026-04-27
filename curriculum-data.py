import json
import random
import os
from datasets import load_dataset

# Curriculum order — prerequisite chain
CURRICULUM = [
    ("stage1_prealgebra",           "prealgebra"),
    ("stage2_algebra",              "algebra"),
    ("stage3_intermediate_algebra", "intermediate_algebra"),
    ("stage4_counting_probability", "counting_and_probability"),
    ("stage5_number_theory",        "number_theory"),
]

SAMPLES_PER_TOPIC = 500
TRAIN_RATIO = 0.9
SEED = 42

random.seed(SEED)

def to_chat_format(item):
    return {
        "messages": [
            {"role": "user",      "content": item["question"]},
            {"role": "assistant", "content": item["answer"]}
        ]
    }

def save_jsonl(data, path):
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(to_chat_format(item)) + "\n")

os.makedirs("data/curriculum", exist_ok=True)

for stage_name, config in CURRICULUM:
    print(f"Loading: {stage_name} ({config})")
    ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", config, split="train")

    samples = [
        {
            "question": ds[i]["problem"],
            "answer":   ds[i]["solution"],
            "topic":    stage_name,
            "level":    ds[i]["level"]
        }
        for i in range(min(SAMPLES_PER_TOPIC, len(ds)))
    ]

    random.shuffle(samples)
    split_idx = int(len(samples) * TRAIN_RATIO)
    train = samples[:split_idx]
    valid = samples[split_idx:]

    stage_dir = f"data/curriculum/{stage_name}"
    os.makedirs(stage_dir, exist_ok=True)

    save_jsonl(train, f"{stage_dir}/train.jsonl")
    save_jsonl(valid, f"{stage_dir}/valid.jsonl")

    print(f"  Train: {len(train)} | Valid: {len(valid)} → {stage_dir}/")

print("\nCurriculum data ready.")