import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import os

os.makedirs("results/plots", exist_ok=True)

# ── Palette ───────────────────────────────────────────────────────────────────
BASELINE_COLOR   = "#2E86AB"   # steel blue   — baseline
CURRICULUM_COLOR = "#E84855"   # crimson      — curriculum stage 3
FORGET_COLOR     = "#6B4226"   # brown        — catastrophic forgetting (stage 5)
ADAPTIVE_COLOR   = "#7B2D8B"   # purple       — adaptive model
ACCENT           = "#F4A261"   # amber        — CoT
MUTED            = "#B5C0C1"   # grey         — few-shot
SUCCESS          = "#2DC653"   # green        — improvement
BG               = "#F8F9FA"
DARK             = "#1A1A2E"
GRID_COLOR       = "#DEE2E6"

plt.rcParams.update({
    "font.family":       "Georgia",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.facecolor":    BG,
    "figure.facecolor":  "white",
    "axes.grid":         True,
    "grid.color":        GRID_COLOR,
    "grid.linewidth":    0.7,
    "axes.labelcolor":   DARK,
    "xtick.color":       DARK,
    "ytick.color":       DARK,
    "text.color":        DARK,
})

# ── DATA ──────────────────────────────────────────────────────────────────────

topics_short = ["Prealgebra", "Algebra", "Intermediate\nAlgebra",
                "Counting &\nProbability", "Number\nTheory"]

# Baseline training val loss
baseline_iters    = [1, 200, 400, 600, 800, 1000]
baseline_val_loss = [1.308, 0.797, 0.732, 0.644, 0.736, 0.687]

# Baseline evaluation
baseline_direct   = [0.252, 0.243, 0.023, 0.178, 0.198]
baseline_cot      = [0.221, 0.202, 0.023, 0.193, 0.146]
baseline_few_shot = [0.166, 0.184, 0.023, 0.154, 0.119]
baseline_overall  = {"Direct": 0.186, "Chain-of-Thought": 0.162, "Few-Shot": 0.133}

# Curriculum training val loss per stage
curriculum_stages     = ["Stage 1\nPrealgebra", "Stage 2\nAlgebra",
                          "Stage 3\nIntermediate\nAlgebra",
                          "Stage 4\nCounting &\nProbability", "Stage 5\nNumber\nTheory"]
curriculum_val_losses = [0.721, 0.803, 0.657, 1.005, 0.989]

# Curriculum Stage 3 (best manual)
curr_s3_direct   = [0.232, 0.245, 0.174, 0.326, 0.143]
curr_s3_cot      = [0.200, 0.194, 0.181, 0.324, 0.130]
curr_s3_few_shot = [0.179, 0.161, 0.198, 0.274, 0.069]
curr_s3_overall  = {"Direct": 0.223, "Chain-of-Thought": 0.203, "Few-Shot": 0.172}

# Curriculum Stage 5 (catastrophic forgetting)
curr_s5_direct   = [0.029, 0.006, 0.000, 0.063, 0.052]
curr_s5_overall  = {"Direct": 0.030, "Chain-of-Thought": 0.029, "Few-Shot": 0.028}

# Adaptive model (automatic gating + rollback)
adaptive_direct   = [0.277, 0.227, 0.230, 0.276, 0.187]
adaptive_cot      = [0.343, 0.298, 0.251, 0.265, 0.241]
adaptive_few_shot = [0.230, 0.176, 0.188, 0.259, 0.248]
adaptive_overall  = {"Direct": 0.239, "Chain-of-Thought": 0.282, "Few-Shot": 0.221}

stage_x = np.arange(1, 6)


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 1 — Baseline training val loss curve
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 4.5))

ax.fill_between(baseline_iters, baseline_val_loss, alpha=0.12, color=BASELINE_COLOR)
ax.plot(baseline_iters, baseline_val_loss,
        color=BASELINE_COLOR, linewidth=2.5, zorder=3)
ax.scatter(baseline_iters, baseline_val_loss,
           color=BASELINE_COLOR, s=60, zorder=4, edgecolors="white", linewidths=1.5)

ax.annotate(f"{baseline_val_loss[0]:.3f}",
            xy=(baseline_iters[0], baseline_val_loss[0]),
            xytext=(30, 8), textcoords="offset points",
            fontsize=9, color=BASELINE_COLOR, fontweight="bold")
ax.annotate(f"{baseline_val_loss[-1]:.3f}",
            xy=(baseline_iters[-1], baseline_val_loss[-1]),
            xytext=(-45, 8), textcoords="offset points",
            fontsize=9, color=BASELINE_COLOR, fontweight="bold")
ax.annotate("", xy=(1000, 0.687), xytext=(1, 1.308),
            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
ax.text(560, 1.05, f"↓ {((1.308-0.687)/1.308*100):.1f}% improvement",
        fontsize=9, color=MUTED, style="italic")

ax.set_title("Baseline Fine-tuning: Validation Loss Over 1000 Iterations",
             fontsize=13, fontweight="bold", pad=14, loc="left")
ax.set_xlabel("Training Iteration", fontsize=10)
ax.set_ylabel("Validation Loss", fontsize=10)
ax.set_xlim(-20, 1050)
ax.set_ylim(0.5, 1.45)
ax.yaxis.set_minor_locator(MultipleLocator(0.05))

plt.tight_layout()
plt.savefig("results/plots/01_baseline_training_val_loss.png", dpi=180, bbox_inches="tight")
plt.close()
print("✓ Plot 1 saved")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 2 — Baseline evaluation per topic (grouped bars)
# ─────────────────────────────────────────────────────────────────────────────
x     = np.arange(len(topics_short))
width = 0.26

fig, ax = plt.subplots(figsize=(11, 5.5))

bars1 = ax.bar(x - width, baseline_direct,   width, label="Direct",          color=BASELINE_COLOR, zorder=3)
bars2 = ax.bar(x,         baseline_cot,      width, label="Chain-of-Thought", color=ACCENT,         zorder=3)
bars3 = ax.bar(x + width, baseline_few_shot, width, label="Few-Shot",         color=MUTED,          zorder=3)

ax.annotate("⚠ Near-zero\n(prerequisite gap)",
            xy=(2, 0.023), xytext=(2.65, 0.13),
            arrowprops=dict(arrowstyle="-|>", color=CURRICULUM_COLOR, lw=1.3),
            fontsize=8.5, color=CURRICULUM_COLOR, fontweight="bold")

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        h = bar.get_height()
        if h > 0.03:
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.006,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, color=DARK)

ax.axhline(baseline_overall["Direct"], color=BASELINE_COLOR,
           linestyle="--", linewidth=1, alpha=0.55)
ax.text(4.62, baseline_overall["Direct"] + 0.007, "avg",
        fontsize=7.5, color=BASELINE_COLOR, alpha=0.7)

ax.set_title("Baseline Evaluation: Per-Topic Accuracy Across Prompt Strategies\n"
             "(Weighted Score = 0.7 × Exact Match + 0.3 × LLM Judge)",
             fontsize=12, fontweight="bold", pad=14, loc="left")
ax.set_ylabel("Weighted Accuracy Score", fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(topics_short, fontsize=9.5)
ax.set_ylim(0, 0.38)
ax.legend(frameon=False, fontsize=9, loc="upper right")

plt.tight_layout()
plt.savefig("results/plots/02_baseline_eval_per_topic.png", dpi=180, bbox_inches="tight")
plt.close()
print("✓ Plot 2 saved")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 3 — Overall scores by prompt strategy (horizontal bar)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 3.5))

strategies = list(baseline_overall.keys())
scores     = list(baseline_overall.values())
colors     = [BASELINE_COLOR, ACCENT, MUTED]

bars = ax.barh(strategies, scores, color=colors, height=0.45, zorder=3)
for bar, score in zip(bars, scores):
    ax.text(score + 0.003, bar.get_y() + bar.get_height()/2,
            f"{score:.3f}", va="center", fontsize=10.5,
            color=DARK, fontweight="bold")

ax.annotate("Best strategy", xy=(scores[0], 0),
            xytext=(0.21, 0.4),
            arrowprops=dict(arrowstyle="-|>", color=BASELINE_COLOR, lw=1.2),
            fontsize=8.5, color=BASELINE_COLOR)

ax.set_title("Baseline: Overall Weighted Accuracy by Prompt Strategy",
             fontsize=12, fontweight="bold", pad=12, loc="left")
ax.set_xlabel("Weighted Accuracy Score", fontsize=10)
ax.set_xlim(0, 0.26)
ax.invert_yaxis()

plt.tight_layout()
plt.savefig("results/plots/03_baseline_overall_prompt_strategies.png", dpi=180, bbox_inches="tight")
plt.close()
print("✓ Plot 3 saved")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 4 — Curriculum val loss per stage
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

ax.fill_between(stage_x, curriculum_val_losses, alpha=0.12, color=CURRICULUM_COLOR)
ax.plot(stage_x, curriculum_val_losses,
        color=CURRICULUM_COLOR, linewidth=2.5, zorder=3)
ax.scatter(stage_x, curriculum_val_losses,
           color=CURRICULUM_COLOR, s=80, zorder=4,
           edgecolors="white", linewidths=1.8)
ax.scatter([3], [0.657], color=SUCCESS, s=130, zorder=5,
           edgecolors="white", linewidths=2)

for i, (x_val, y_val) in enumerate(zip(stage_x, curriculum_val_losses)):
    offset = (0, 12) if y_val < 0.9 else (0, -18)
    ax.annotate(f"{y_val:.3f}", xy=(x_val, y_val),
                xytext=offset, textcoords="offset points",
                ha="center", fontsize=9,
                color=CURRICULUM_COLOR, fontweight="bold")

ax.axhline(0.687, color=BASELINE_COLOR, linestyle="--",
           linewidth=1.5, alpha=0.7, label="Baseline final val loss (0.687)")

ax.annotate("★ Optimal stopping point\n(best val loss: 0.657)",
            xy=(3, 0.657), xytext=(3.5, 0.575),
            arrowprops=dict(arrowstyle="-|>", color=SUCCESS, lw=1.2),
            fontsize=8.5, color=SUCCESS, fontweight="bold")
ax.annotate("Catastrophic forgetting\nbegins →",
            xy=(4, 1.005), xytext=(2.9, 1.07),
            arrowprops=dict(arrowstyle="-|>", color=FORGET_COLOR, lw=1.1),
            fontsize=8.5, color=FORGET_COLOR)

ax.set_title("Curriculum Fine-tuning: Validation Loss Across 5 Prerequisite Stages\n"
             "Each stage resumes from previous adapter (knowledge chaining)",
             fontsize=12, fontweight="bold", pad=14, loc="left")
ax.set_xlabel("Curriculum Stage", fontsize=10)
ax.set_ylabel("Validation Loss", fontsize=10)
ax.set_xticks(stage_x)
ax.set_xticklabels([s.replace("\n", " ") for s in curriculum_stages], fontsize=8.5)
ax.set_ylim(0.5, 1.2)
ax.legend(frameon=False, fontsize=9, loc="upper left")

plt.tight_layout()
plt.savefig("results/plots/04_curriculum_val_loss_per_stage.png", dpi=180, bbox_inches="tight")
plt.close()
print("✓ Plot 4 saved")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 5 — Four-way per topic comparison (Direct prompt)
# ─────────────────────────────────────────────────────────────────────────────
x     = np.arange(len(topics_short))
width = 0.19

fig, ax = plt.subplots(figsize=(13, 5.5))

bars1 = ax.bar(x - 1.5*width, baseline_direct,  width,
               label="Baseline (flat)",                  color=BASELINE_COLOR,   zorder=3)
bars2 = ax.bar(x - 0.5*width, curr_s3_direct,   width,
               label="Curriculum Stage 3 (manual best)", color=CURRICULUM_COLOR, zorder=3)
bars3 = ax.bar(x + 0.5*width, adaptive_direct,  width,
               label="Adaptive (automatic)",             color=ADAPTIVE_COLOR,   zorder=3)
bars4 = ax.bar(x + 1.5*width, curr_s5_direct,   width,
               label="Curriculum Stage 5 (forgetting)",  color=FORGET_COLOR,     zorder=3, alpha=0.7)

ax.annotate("10x improvement\n(hypothesis confirmed ✓)",
            xy=(2 - 0.5*width, 0.230), xytext=(2.7, 0.30),
            arrowprops=dict(arrowstyle="-|>", color=SUCCESS, lw=1.4),
            fontsize=8.5, color=SUCCESS, fontweight="bold")

for bars in [bars1, bars2, bars3, bars4]:
    for bar in bars:
        h = bar.get_height()
        if h > 0.02:
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.004,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=6.5, color=DARK)

ax.set_title("Direct Prompt Accuracy: Four-Way Model Comparison Per Topic\n"
             "Adaptive model achieves best intermediate algebra (0.230) with no manual intervention",
             fontsize=12, fontweight="bold", pad=14, loc="left")
ax.set_ylabel("Weighted Accuracy Score (Direct Prompt)", fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(topics_short, fontsize=9.5)
ax.set_ylim(0, 0.44)
ax.legend(frameon=False, fontsize=8.5, loc="upper right")

plt.tight_layout()
plt.savefig("results/plots/05_four_way_per_topic_comparison.png", dpi=180, bbox_inches="tight")
plt.close()
print("✓ Plot 5 saved")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 6 — Overall accuracy: all four models × all strategies
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4.5))

strategies  = ["Direct", "Chain-of-Thought", "Few-Shot"]
base_scores = [baseline_overall[s]  for s in strategies]
curr_scores = [curr_s3_overall[s]   for s in strategies]
adap_scores = [adaptive_overall[s]  for s in strategies]
s5_scores   = [curr_s5_overall[s]   for s in strategies]

x     = np.arange(len(strategies))
width = 0.19

bars1 = ax.bar(x - 1.5*width, base_scores, width,
               label="Baseline",           color=BASELINE_COLOR,   zorder=3)
bars2 = ax.bar(x - 0.5*width, curr_scores, width,
               label="Curriculum Stage 3", color=CURRICULUM_COLOR, zorder=3)
bars3 = ax.bar(x + 0.5*width, adap_scores, width,
               label="Adaptive",           color=ADAPTIVE_COLOR,   zorder=3)
bars4 = ax.bar(x + 1.5*width, s5_scores,   width,
               label="Curriculum Stage 5", color=FORGET_COLOR,     zorder=3, alpha=0.7)

for bars in [bars1, bars2, bars3, bars4]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.003,
                f"{h:.3f}", ha="center", va="bottom",
                fontsize=7.5, color=DARK, fontweight="bold")

# Highlight adaptive CoT as overall best
ax.annotate("★ Best result\nacross all models",
            xy=(1 + 0.5*width, 0.282), xytext=(1.55, 0.30),
            arrowprops=dict(arrowstyle="-|>", color=ADAPTIVE_COLOR, lw=1.3),
            fontsize=8.5, color=ADAPTIVE_COLOR, fontweight="bold")

ax.set_title("Overall Weighted Accuracy: All Models × All Prompt Strategies\n"
             "Adaptive CoT (0.282) is the best result across all experiments",
             fontsize=12, fontweight="bold", pad=14, loc="left")
ax.set_ylabel("Weighted Accuracy Score", fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(strategies, fontsize=10)
ax.set_ylim(0, 0.36)
ax.legend(frameon=False, fontsize=9, loc="upper right")

plt.tight_layout()
plt.savefig("results/plots/06_overall_accuracy_all_models.png", dpi=180, bbox_inches="tight")
plt.close()
print("✓ Plot 6 saved")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 7 — Three-way heatmap: Baseline vs Curriculum S3 vs Adaptive
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 4), gridspec_kw={"wspace": 0.4})

for ax, data_rows, title, vmax in [
    (axes[0],
     [baseline_direct,  baseline_cot,  baseline_few_shot],
     "Baseline\n(Flat Training)", 0.35),
    (axes[1],
     [curr_s3_direct,   curr_s3_cot,   curr_s3_few_shot],
     "Curriculum Stage 3\n(Manual Best)", 0.35),
    (axes[2],
     [adaptive_direct,  adaptive_cot,  adaptive_few_shot],
     "Adaptive\n(Automatic Gating)", 0.35),
]:
    data = np.array(data_rows)
    im   = ax.imshow(data, cmap="RdYlGn", aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(np.arange(len(topics_short)))
    ax.set_xticklabels(topics_short, fontsize=7.5)
    ax.set_yticks(np.arange(3))
    ax.set_yticklabels(["Direct", "CoT", "Few-Shot"], fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold", color=DARK, pad=10)
    plt.colorbar(im, ax=ax, shrink=0.85)

    for i in range(3):
        for j in range(len(topics_short)):
            val        = data[i, j]
            text_color = "white" if val < 0.06 else DARK
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=8.5, color=text_color, fontweight="bold")

fig.suptitle("Accuracy Heatmap: Baseline vs Curriculum Stage 3 vs Adaptive\n"
             "Intermediate Algebra column (col 3) shows the clearest progression",
             fontsize=11, fontweight="bold", y=1.04)

plt.savefig("results/plots/07_three_way_heatmap.png", dpi=180, bbox_inches="tight")
plt.close()
print("✓ Plot 7 saved")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 8 — Intermediate algebra spotlight across all four models
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))

models  = ["Baseline\n(flat)", "Curriculum\nStage 3\n(manual)",
           "Adaptive\n(automatic)", "Curriculum\nStage 5\n(forgetting)"]
d_vals  = [0.023, 0.174, 0.230, 0.000]
c_vals  = [0.023, 0.181, 0.251, 0.014]
f_vals  = [0.023, 0.198, 0.188, 0.030]
colors  = [BASELINE_COLOR, CURRICULUM_COLOR, ADAPTIVE_COLOR, FORGET_COLOR]

x     = np.arange(len(models))
width = 0.25

bars1 = ax.bar(x - width, d_vals, width, label="Direct",          color=BASELINE_COLOR, zorder=3)
bars2 = ax.bar(x,         c_vals, width, label="Chain-of-Thought", color=ACCENT,         zorder=3)
bars3 = ax.bar(x + width, f_vals, width, label="Few-Shot",         color=MUTED,          zorder=3)

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.003,
                f"{h:.3f}", ha="center", va="bottom",
                fontsize=8, fontweight="bold", color=DARK)

# Arrows showing progression
ax.annotate("", xy=(1 - width, 0.174), xytext=(0 - width, 0.023),
            arrowprops=dict(arrowstyle="-|>", color=CURRICULUM_COLOR, lw=2))
ax.text(0.28, 0.095, "+656%", fontsize=9, color=CURRICULUM_COLOR,
        fontweight="bold", rotation=72)

ax.annotate("", xy=(2 - width, 0.230), xytext=(1 - width, 0.174),
            arrowprops=dict(arrowstyle="-|>", color=ADAPTIVE_COLOR, lw=2))
ax.text(1.28, 0.20, "+32%", fontsize=9, color=ADAPTIVE_COLOR,
        fontweight="bold", rotation=35)

# Adaptive best marker
ax.scatter([2], [0.251], color=SUCCESS, s=120, zorder=5,
           edgecolors="white", linewidths=2, marker="*")
ax.text(2, 0.265, "★ Best", ha="center", fontsize=8.5,
        color=SUCCESS, fontweight="bold")

ax.set_title("Intermediate Algebra Accuracy: Progression Across All Models\n"
             "Adaptive gating (0.230–0.251) surpasses manual curriculum (0.174–0.198)",
             fontsize=12, fontweight="bold", pad=12, loc="left")
ax.set_ylabel("Weighted Accuracy Score", fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=9.5)
ax.set_ylim(0, 0.32)
ax.legend(frameon=False, fontsize=9, loc="upper left")

plt.tight_layout()
plt.savefig("results/plots/08_intermediate_algebra_four_model_progression.png",
            dpi=180, bbox_inches="tight")
plt.close()
print("✓ Plot 8 saved")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 9 — Adaptive model: per topic CoT (best strategy) vs baseline
# ─────────────────────────────────────────────────────────────────────────────
x     = np.arange(len(topics_short))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 5))

bars1 = ax.bar(x - width/2, baseline_cot,  width,
               label="Baseline (CoT)",  color=BASELINE_COLOR, zorder=3, alpha=0.85)
bars2 = ax.bar(x + width/2, adaptive_cot, width,
               label="Adaptive (CoT)",  color=ADAPTIVE_COLOR, zorder=3)

for bars in [bars1, bars2]:
    for bar in bars:
        h = bar.get_height()
        if h > 0.01:
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=8, color=DARK)

# Delta annotations
deltas = [a - b for a, b in zip(adaptive_cot, baseline_cot)]
for i, (xi, delta) in enumerate(zip(x, deltas)):
    sign  = "+" if delta >= 0 else ""
    color = SUCCESS if delta > 0 else CURRICULUM_COLOR
    ax.text(xi, max(baseline_cot[i], adaptive_cot[i]) + 0.022,
            f"{sign}{delta:.3f}", ha="center", fontsize=8,
            color=color, fontweight="bold")

ax.set_title("Chain-of-Thought Accuracy: Baseline vs Adaptive Model Per Topic\n"
             "Adaptive model outperforms baseline on every topic except prealgebra",
             fontsize=12, fontweight="bold", pad=14, loc="left")
ax.set_ylabel("Weighted Accuracy Score (CoT Prompt)", fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(topics_short, fontsize=9.5)
ax.set_ylim(0, 0.42)
ax.legend(frameon=False, fontsize=9)

plt.tight_layout()
plt.savefig("results/plots/09_adaptive_vs_baseline_cot.png", dpi=180, bbox_inches="tight")
plt.close()
print("✓ Plot 9 saved")


print("\n✅ All 9 plots saved to results/plots/")
print("   01 — Baseline training val loss curve")
print("   02 — Baseline per-topic accuracy")
print("   03 — Baseline overall by prompt strategy")
print("   04 — Curriculum val loss per stage (with forgetting annotation)")
print("   05 — Four-way per topic comparison (direct prompt)")
print("   06 — Overall accuracy all four models × all strategies")
print("   07 — Three-way heatmap: baseline vs curriculum vs adaptive")
print("   08 — Intermediate algebra progression across all four models")
print("   09 — Adaptive vs baseline CoT per topic with delta labels")