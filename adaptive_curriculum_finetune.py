"""
adaptive_curriculum_finetune.py
================================
State-of-the-art adaptive curriculum fine-tuning for LLMs.

Architecture:
  - Patience-based epoch gating per stage
  - Probe-eval forgetting detection across previous stages
  - Automatic rollback to global best adapter on forgetting
  - Full audit log with decisions, loss curves, and forgetting scores

Author: Swapnil Bhattacharya
Experiment: Curriculum LLM Math — Adaptive Gating
"""

import os
import json
import shutil
import subprocess
import re
from datetime import datetime
from pathlib import Path


# ── CONFIG ────────────────────────────────────────────────────────────────────

BASE_MODEL          = "./models/qwen2.5-1.5b-instruct"
CURRICULUM_DATA_DIR = "./data/curriculum"
ADAPTER_BASE        = "./adapters/adaptive"
LOG_FILE            = "results/adaptive_train_log.json"

STAGES = [
    "stage1_prealgebra",
    "stage2_algebra",
    "stage3_intermediate_algebra",
    "stage4_counting_probability",
    "stage5_number_theory",
]

# ── Adaptive Gating Parameters ────────────────────────────────────────────────
ITERS_PER_EPOCH        = 100    # one epoch = 100 iters
MAX_EPOCHS_PER_STAGE   = 4      # never train more than 4 epochs on one stage
PATIENCE               = 2      # stop stage if no improvement for N epochs
MIN_IMPROVEMENT        = 0.01   # minimum val loss drop to count as improvement

# ── Forgetting Detection Parameters ──────────────────────────────────────────
FORGETTING_THRESHOLD   = 0.15   # if probe val loss rises > 15% → forgetting detected
PROBE_STAGE_LOOKBACK   = 2      # probe the last N completed stages

# ── LoRA Config ───────────────────────────────────────────────────────────────
LORA_CONFIG = {
    "batch_size":      2,
    "learning_rate":   "1e-4",
    "num_layers":      16,
    "max_seq_length":  512,
    "grad_checkpoint": True,
    "save_every":      100,
    "lora_parameters": {
        "rank":    16,
        "scale":   16.0,
        "dropout": 0.0,
    }
}


# ── State ─────────────────────────────────────────────────────────────────────
os.makedirs(ADAPTER_BASE, exist_ok=True)
os.makedirs("results", exist_ok=True)

audit_log = []                  # full decision trail
prev_adapter       = None       # current chained adapter
global_best_adapter  = None     # best adapter seen across all stages
global_best_val_loss = float("inf")
stage_baseline_losses = {}      # {stage_name: val_loss_at_completion} for probe


# ── Helpers ───────────────────────────────────────────────────────────────────

def log(msg, level="INFO"):
    ts = datetime.now().strftime("%H:%M:%S")
    prefix = {"INFO": "│  ", "GATE": "├─ 🔍", "FORGET": "├─ ⚠️ ", "BEST": "├─ ⭐",
              "STOP": "├─ 🛑", "ADVANCE": "├─ ✅", "ROLLBACK": "├─ 🔄"}.get(level, "│  ")
    print(f"[{ts}] {prefix} {msg}")


def write_yaml_config(stage, data_dir, adapter_path, resume_adapter=None, iters=None):
    config_lines = [
        f"model: {BASE_MODEL}",
        f"train: true",
        f"data: {data_dir}",
        f"iters: {iters or ITERS_PER_EPOCH}",
        f"batch_size: {LORA_CONFIG['batch_size']}",
        f"learning_rate: {LORA_CONFIG['learning_rate']}",
        f"num_layers: {LORA_CONFIG['num_layers']}",
        f"max_seq_length: {LORA_CONFIG['max_seq_length']}",
        f"grad_checkpoint: {'true' if LORA_CONFIG['grad_checkpoint'] else 'false'}",
        f"adapter_path: {adapter_path}",
        f"save_every: {LORA_CONFIG['save_every']}",
        "lora_parameters:",
        f"  rank: {LORA_CONFIG['lora_parameters']['rank']}",
        f"  scale: {LORA_CONFIG['lora_parameters']['scale']}",
        f"  dropout: {LORA_CONFIG['lora_parameters']['dropout']}",
    ]
    if resume_adapter:
        config_lines.append(f"resume_adapter_file: {resume_adapter}/adapters.safetensors")

    config_path = f"adaptive_config_{stage}.yaml"
    Path(config_path).write_text("\n".join(config_lines))
    return config_path


def run_training(stage, data_dir, adapter_path, resume_adapter=None, iters=None):
    config_path = write_yaml_config(stage, data_dir, adapter_path, resume_adapter, iters)
    result = subprocess.run(
        ["mlx_lm.lora", "-c", config_path],
        capture_output=True, text=True
    )
    output = result.stdout + result.stderr
    os.remove(config_path)
    return output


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


def probe_eval(probe_stage, current_adapter):
    """
    Run a quick val loss probe on a previously completed stage
    using the current adapter. Detects forgetting.
    """
    data_dir    = f"{CURRICULUM_DATA_DIR}/{probe_stage}"
    adapter_out = f"{ADAPTER_BASE}/_probe_tmp"
    os.makedirs(adapter_out, exist_ok=True)

    output = run_training(
        stage        = f"probe_{probe_stage}",
        data_dir     = data_dir,
        adapter_path = adapter_out,
        resume_adapter = current_adapter,
        iters        = 1  # minimal — just to get val loss
    )

    losses = extract_val_losses(output)
    shutil.rmtree(adapter_out, ignore_errors=True)
    return losses[0] if losses else None


def save_global_best(adapter_path, val_loss):
    global global_best_adapter, global_best_val_loss
    best_path = f"{ADAPTER_BASE}/_global_best"
    os.makedirs(best_path, exist_ok=True)
    src = f"{adapter_path}/adapters.safetensors"
    if Path(src).exists():
        shutil.copy2(src, f"{best_path}/adapters.safetensors")
        global_best_adapter  = best_path
        global_best_val_loss = val_loss
        log(f"New global best → val loss {val_loss:.4f} | saved to {best_path}", "BEST")


def check_forgetting(current_adapter, completed_stages):
    """
    Probe the last N completed stages.
    Returns (forgetting_detected: bool, probe_results: dict)
    """
    probe_stages  = completed_stages[-PROBE_STAGE_LOOKBACK:]
    probe_results = {}
    forgetting    = False

    for s in probe_stages:
        baseline_loss = stage_baseline_losses.get(s)
        if baseline_loss is None:
            continue

        current_loss = probe_eval(s, current_adapter)
        if current_loss is None:
            continue

        rise_pct = (current_loss - baseline_loss) / (baseline_loss + 1e-8)
        probe_results[s] = {
            "baseline_loss": baseline_loss,
            "current_loss":  current_loss,
            "rise_pct":      round(rise_pct, 4),
        }

        if rise_pct > FORGETTING_THRESHOLD:
            forgetting = True
            log(f"Forgetting on {s}: {baseline_loss:.3f} → {current_loss:.3f} "
                f"(+{rise_pct*100:.1f}%)", "FORGET")

    return forgetting, probe_results


# ── Main Training Loop ────────────────────────────────────────────────────────

def run_adaptive_curriculum():
    global prev_adapter

    print("\n" + "="*60)
    print("  ADAPTIVE CURRICULUM FINE-TUNING")
    print("  Patience-based gating + Forgetting detection")
    print("="*60 + "\n")

    completed_stages = []

    for stage_idx, stage in enumerate(STAGES):
        data_dir     = f"{CURRICULUM_DATA_DIR}/{stage}"
        stage_log    = {
            "stage":        stage,
            "epochs":       [],
            "gate_decisions": [],
            "forgetting":   None,
            "final_adapter": None,
            "outcome":      None,
        }

        print(f"\n{'='*60}")
        log(f"STAGE {stage_idx+1}/5 — {stage.upper()}")
        log(f"Resume from: {prev_adapter or 'base model'}")
        print(f"{'='*60}")

        best_val_loss_this_stage = float("inf")
        best_adapter_this_stage  = None
        patience_counter         = 0
        epochs_run               = 0

        for epoch in range(1, MAX_EPOCHS_PER_STAGE + 1):
            epochs_run   = epoch
            adapter_path = f"{ADAPTER_BASE}/{stage}_epoch{epoch}"
            os.makedirs(adapter_path, exist_ok=True)

            log(f"Epoch {epoch}/{MAX_EPOCHS_PER_STAGE} — training {ITERS_PER_EPOCH} iters...")

            output = run_training(
                stage          = f"{stage}_e{epoch}",
                data_dir       = data_dir,
                adapter_path   = adapter_path,
                resume_adapter = prev_adapter,
                iters          = ITERS_PER_EPOCH,
            )

            # Print training output (filter warnings)
            for line in output.split("\n"):
                if "WARNING" not in line and line.strip():
                    print(f"    {line}")

            val_losses = extract_val_losses(output)
            val_loss   = val_losses[-1] if val_losses else None

            epoch_record = {
                "epoch":      epoch,
                "val_losses": val_losses,
                "final_val":  val_loss,
            }
            stage_log["epochs"].append(epoch_record)

            if val_loss is None:
                log(f"Epoch {epoch} — could not extract val loss, skipping gate", "GATE")
                prev_adapter = adapter_path
                continue

            log(f"Epoch {epoch} val loss: {val_loss:.4f}", "GATE")

            # ── Update global best ────────────────────────────────────────
            if val_loss < global_best_val_loss:
                save_global_best(adapter_path, val_loss)

            # ── Patience gate ─────────────────────────────────────────────
            improvement = best_val_loss_this_stage - val_loss

            if val_loss < best_val_loss_this_stage:
                best_val_loss_this_stage = val_loss
                best_adapter_this_stage  = adapter_path
                patience_counter         = 0
                decision = f"Improved by {improvement:.4f} — continue"
                log(decision, "GATE")
            else:
                patience_counter += 1
                decision = (f"No improvement ({improvement:.4f} < {MIN_IMPROVEMENT}) "
                            f"— patience {patience_counter}/{PATIENCE}")
                log(decision, "GATE")

            stage_log["gate_decisions"].append({
                "epoch": epoch, "val_loss": val_loss,
                "improvement": round(improvement, 4),
                "patience": patience_counter,
                "decision": decision,
            })

            prev_adapter = adapter_path

            if patience_counter >= PATIENCE:
                log(f"Patience exhausted after {epoch} epochs — stopping stage", "STOP")
                stage_log["outcome"] = f"early_stop_epoch_{epoch}"
                break

        # ── Revert to best adapter for this stage ────────────────────────
        if best_adapter_this_stage and best_adapter_this_stage != prev_adapter:
            prev_adapter = best_adapter_this_stage
            log(f"Reverted to best adapter: {best_adapter_this_stage} "
                f"(val loss {best_val_loss_this_stage:.4f})")

        # ── Record stage baseline loss for future probe evals ────────────
        stage_baseline_losses[stage] = best_val_loss_this_stage
        completed_stages.append(stage)

        # ── Forgetting detection (skip stage 1 — nothing to probe) ───────
        if stage_idx > 0 and len(completed_stages) > 1:
            log("Running forgetting probe on previous stages...", "FORGET")
            forgetting, probe_results = check_forgetting(prev_adapter, completed_stages[:-1])
            stage_log["forgetting"] = {
                "detected":    forgetting,
                "probe_results": probe_results,
            }

            if forgetting:
                log(f"Forgetting detected! Rolling back to global best adapter "
                    f"(val loss {global_best_val_loss:.4f})", "ROLLBACK")
                prev_adapter = global_best_adapter
                stage_log["outcome"] = "rollback_forgetting"

                # Save log and exit — we've hit the retention horizon
                stage_log["final_adapter"] = prev_adapter
                audit_log.append(stage_log)
                _save_log()

                print(f"\n{'='*60}")
                log("KNOWLEDGE RETENTION HORIZON DETECTED")
                log(f"Training halted at {stage} (epoch {epochs_run})")
                log(f"Best adapter restored: {prev_adapter}")
                log(f"Global best val loss: {global_best_val_loss:.4f}")
                print(f"{'='*60}\n")
                return prev_adapter

        if not stage_log["outcome"]:
            stage_log["outcome"] = f"completed_{epochs_run}_epochs"

        stage_log["final_adapter"] = prev_adapter
        audit_log.append(stage_log)
        _save_log()

        log(f"Stage complete — best val loss: {best_val_loss_this_stage:.4f}", "ADVANCE")

    print(f"\n{'='*60}")
    log("ALL STAGES COMPLETE — no forgetting detected")
    log(f"Final adapter: {prev_adapter}")
    log(f"Global best val loss: {global_best_val_loss:.4f}")
    print(f"{'='*60}\n")
    return prev_adapter


def _save_log():
    with open(LOG_FILE, "w") as f:
        json.dump({
            "config": {
                "iters_per_epoch":      ITERS_PER_EPOCH,
                "max_epochs_per_stage": MAX_EPOCHS_PER_STAGE,
                "patience":             PATIENCE,
                "min_improvement":      MIN_IMPROVEMENT,
                "forgetting_threshold": FORGETTING_THRESHOLD,
                "probe_lookback":       PROBE_STAGE_LOOKBACK,
            },
            "global_best_val_loss":  global_best_val_loss,
            "global_best_adapter":   global_best_adapter,
            "stage_baseline_losses": stage_baseline_losses,
            "stages":                audit_log,
        }, f, indent=2)
    log(f"Audit log saved → {LOG_FILE}")


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    final_adapter = run_adaptive_curriculum()

    print("\n" + "="*60)
    print("  ADAPTIVE CURRICULUM COMPLETE")
    print(f"  Final adapter : {final_adapter}")
    print(f"  Global best   : {global_best_val_loss:.4f} val loss")
    print(f"  Full log      : {LOG_FILE}")
    print("="*60 + "\n")