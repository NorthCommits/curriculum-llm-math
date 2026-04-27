import os
import json
import subprocess

STAGES = [
    "stage1_prealgebra",
    "stage2_algebra",
    "stage3_intermediate_algebra",
    "stage4_counting_probability",
    "stage5_number_theory",
]

ITERS_PER_STAGE     = 200
BASE_MODEL          = "./models/qwen2.5-1.5b-instruct"
CURRICULUM_DATA_DIR = "./data/curriculum"
ADAPTER_BASE        = "./adapters/curriculum"
LOG_FILE            = "results/curriculum_train_log.json"

os.makedirs(ADAPTER_BASE, exist_ok=True)
os.makedirs("results", exist_ok=True)

train_log = []
prev_adapter = None

def write_config(stage, data_dir, adapter_path, resume_adapter=None):
    lines = [
        f"model: {BASE_MODEL}",
        f"train: true",
        f"data: {data_dir}",
        f"iters: {ITERS_PER_STAGE}",
        f"batch_size: 2",
        f"learning_rate: 1e-4",
        f"num_layers: 16",
        f"max_seq_length: 512",
        f"grad_checkpoint: true",
        f"adapter_path: {adapter_path}",
        f"save_every: 100",
        f"lora_parameters:",
        f"  rank: 16",
        f"  scale: 16.0",
        f"  dropout: 0.0",
    ]
    if resume_adapter:
        lines.append(f"resume_adapter_file: {resume_adapter}/adapters.safetensors")

    config_path = f"lora_config_{stage}.yaml"
    with open(config_path, "w") as f:
        f.write("\n".join(lines))
    return config_path

def extract_val_losses(output):
    losses = []
    for line in output.split("\n"):
        if "Val loss" in line and "Iter" in line:
            try:
                val = float(line.split("Val loss")[1].split(",")[0].strip())
                losses.append(val)
            except:
                pass
    return losses

def run_stage(stage):
    global prev_adapter
    data_dir     = f"{CURRICULUM_DATA_DIR}/{stage}"
    adapter_path = f"{ADAPTER_BASE}/{stage}"

    print(f"\n{'='*50}")
    print(f"Training stage: {stage}")
    print(f"Resume from:    {prev_adapter or 'base model'}")
    print(f"{'='*50}")

    config_path = write_config(stage, data_dir, adapter_path, resume_adapter=prev_adapter)

    result = subprocess.run(
        ["mlx_lm.lora", "-c", config_path],
        capture_output=True, text=True
    )

    output = result.stdout + result.stderr
    for line in output.split("\n"):
        if "WARNING" not in line and line.strip():
            print(line)

    val_losses = extract_val_losses(output)
    final_val_loss = val_losses[-1] if val_losses else None

    os.remove(config_path)

    log_entry = {
        "stage":          stage,
        "val_losses":     val_losses,
        "final_val_loss": final_val_loss,
        "resumed_from":   prev_adapter
    }
    train_log.append(log_entry)

    with open(LOG_FILE, "w") as f:
        json.dump(train_log, f, indent=2)

    prev_adapter = adapter_path
    print(f"\n[DONE] {stage} | Final val loss: {final_val_loss:.3f}")

# Run all stages
print("Starting curriculum fine-tuning...\n")
for stage in STAGES:
    run_stage(stage)

print("\n" + "="*50)
print("All stages complete.")
print(f"Final adapter: {prev_adapter}")
print(f"Log saved to:  {LOG_FILE}")
print("="*50)