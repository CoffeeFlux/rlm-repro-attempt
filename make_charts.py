"""Render score + cost + wall-time charts: vanilla vs RLM, by task type.

Outputs:
  user-docs/charts/rlm_mini_vs_mini_base_score.png
  user-docs/charts/rlm_mini_vs_mini_base_cost.png
  user-docs/charts/rlm_mini_vs_gpt5_base_score.png
  user-docs/charts/rlm_mini_vs_gpt5_base_cost.png
  user-docs/charts/rlm_gpt5_vs_gpt5_base_score.png
  user-docs/charts/rlm_gpt5_vs_gpt5_base_cost.png
  user-docs/charts/wall_time_per_run.png
"""

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).parent / "charts"
OUT_DIR.mkdir(exist_ok=True)
ROOT = Path(__file__).parent  # repo root

TASK_LABELS = ["Label classification\n(binary, 6 classes)",
               "Cross-month aggregation\n(numeric, partial credit)"]

CONFIGS = [
    {
        "key": "rlm_mini_vs_mini_base",
        "title_suffix": "Vanilla GPT-5-mini vs RLM(GPT-5-mini) on OOLONG trec_coarse",
        "subtitle": "n=25 per task type, 131K-token context",
        "left_label":  "Vanilla GPT-5-mini",
        "right_label": "RLM(GPT-5-mini)",
        "left_scores":  [32.0, 11.0],            # mini base counting, temporal
        "right_scores": [36.0, 19.9],
        "left_cost_per_query":  [0.024, 0.025],  # mini base counting, temporal
        "right_cost_per_query": [0.214, 0.250],
        "left_color":  "#888",
        "right_color": "#cc4444",
    },
    {
        "key": "rlm_mini_vs_gpt5_base",
        "title_suffix": "Vanilla GPT-5 vs RLM(GPT-5-mini) on OOLONG trec_coarse",
        "subtitle": "n=25 per task type, 131K-token context",
        "left_label":  "Vanilla GPT-5",
        "right_label": "RLM(GPT-5-mini)",
        "left_scores":  [32.0, 49.2],
        "right_scores": [36.0, 19.9],
        "left_cost_per_query":  [0.125, 0.126],
        "right_cost_per_query": [0.214, 0.250],
        "left_color":  "#444",
        "right_color": "#cc4444",
    },
    {
        "key": "rlm_gpt5_vs_gpt5_base",
        "title_suffix": "Vanilla GPT-5 vs RLM(GPT-5) on OOLONG trec_coarse",
        "subtitle": "n=25 per task type, 131K-token context; sub-LM = GPT-5-mini",
        "left_label":  "Vanilla GPT-5",
        "right_label": "RLM(GPT-5)",
        "left_scores":  [32.0, 49.2],
        "right_scores": [64.0, 63.9],
        "left_cost_per_query":  [0.125, 0.126],
        "right_cost_per_query": [0.523, 0.447],
        "left_color":  "#444",
        "right_color": "#2a7a2a",
    },
]


def grouped_bars(cfg, kind: str):
    """kind in {'score', 'cost'}"""
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(TASK_LABELS))
    w = 0.36

    if kind == "score":
        left_vals  = cfg["left_scores"]
        right_vals = cfg["right_scores"]
        ax.set_ylabel("OOLONG score (%)", fontsize=11)
        ax.set_ylim(0, 80)
        label_fmt = lambda v: f"{v:.1f}%"
        ax.set_title(f"Score: {cfg['title_suffix']}\n({cfg['subtitle']})", fontsize=11)
    else:  # cost
        left_vals  = cfg["left_cost_per_query"]
        right_vals = cfg["right_cost_per_query"]
        ax.set_ylabel("Mean cost per query (USD)", fontsize=11)
        ymax = max(left_vals + right_vals) * 1.25
        ax.set_ylim(0, ymax)
        label_fmt = lambda v: f"${v:.3f}"
        ax.set_title(f"Cost: {cfg['title_suffix']}\n({cfg['subtitle']})", fontsize=11)

    bars_l = ax.bar(x - w/2, left_vals, w, label=cfg["left_label"], color=cfg["left_color"])
    bars_r = ax.bar(x + w/2, right_vals, w, label=cfg["right_label"], color=cfg["right_color"])

    for bars, vals in ((bars_l, left_vals), (bars_r, right_vals)):
        for b, v in zip(bars, vals):
            h = b.get_height()
            offset = ax.get_ylim()[1] * 0.015
            ax.text(b.get_x() + b.get_width()/2, h + offset, label_fmt(v),
                    ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(TASK_LABELS, fontsize=10)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)

    if kind == "cost":
        ratios = [r / l for l, r in zip(cfg["left_cost_per_query"], cfg["right_cost_per_query"])]
        footer = (f"{cfg['right_label']} is {ratios[0]:.1f}× more expensive on label classification, "
                  f"{ratios[1]:.1f}× on cross-month aggregation.")
        fig.text(0.5, -0.02, footer, ha="center", fontsize=9, style="italic",
                 color="#555", parse_math=False)

    plt.tight_layout()
    out = OUT_DIR / f"{cfg['key']}_{kind}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"wrote {out}")


for cfg in CONFIGS:
    grouped_bars(cfg, "score")
    grouped_bars(cfg, "cost")


# ---------------------------------------------------------------------------
# Token chart: stacked input/output, all 200 runs, grouped by condition
# ---------------------------------------------------------------------------

TOKEN_CONDITIONS = [
    ("Vanilla mini\nlabel class.",   "runs/base_gpt-5-mini_counting+0_128k/summary.jsonl"),
    ("Vanilla mini\nx-month",        "runs/base_gpt-5-mini_temporal-1_128k/summary.jsonl"),
    ("Vanilla GPT-5\nlabel class.",  "runs/base_gpt-5_counting+0_128k/summary.jsonl"),
    ("Vanilla GPT-5\nx-month",       "runs/base_gpt-5_temporal-1_128k/summary.jsonl"),
    ("RLM(mini)\nlabel class.",      "runs/rlm_gpt-5-mini_counting+0_128k/summary.jsonl"),
    ("RLM(mini)\nx-month",           "runs/rlm_gpt-5-mini_temporal-1_128k/summary.jsonl"),
    ("RLM(GPT-5)\nlabel class.",     "runs/rlm_gpt-5_sub_gpt-5-mini_counting+0_128k/summary.jsonl"),
    ("RLM(GPT-5)\nx-month",          "runs/rlm_gpt-5_sub_gpt-5-mini_temporal-1_128k/summary.jsonl"),
]

INPUT_COLOR  = "#5b9bd5"   # blue
OUTPUT_COLOR = "#ed7d31"   # orange

fig, ax = plt.subplots(figsize=(16, 6))
GROUP_W = 25                 # 25 runs per group
GROUP_GAP = 4                # gap between groups (in bar slots)
BAR_W = 0.85
xticks = []
xlabels = []

cursor = 0
for label, path in TOKEN_CONDITIONS:
    rows = [json.loads(l) for l in (ROOT / path).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if "error" not in r]
    # sort by total tokens descending so the distribution shape is visible
    rows.sort(key=lambda r: -(r["input_tokens"] + r["output_tokens"]))
    n = len(rows)
    xs = np.arange(cursor, cursor + n)
    in_tok  = np.array([r["input_tokens"]  for r in rows]) / 1000  # to k-tokens
    out_tok = np.array([r["output_tokens"] for r in rows]) / 1000

    ax.bar(xs, in_tok,  width=BAR_W, color=INPUT_COLOR,  edgecolor="none",
           label="Input tokens"  if cursor == 0 else None)
    ax.bar(xs, out_tok, width=BAR_W, color=OUTPUT_COLOR, edgecolor="none",
           bottom=in_tok,
           label="Output tokens" if cursor == 0 else None)

    xticks.append(cursor + (n - 1) / 2)
    xlabels.append(label)
    cursor += n + GROUP_GAP

ax.set_xticks(xticks)
ax.set_xticklabels(xlabels, fontsize=9)
ax.set_ylabel("Tokens per run (thousands)", fontsize=11)
ax.set_title("Tokens consumed per run across all 200 runs\n"
             "(stacked: input + output; within each group, runs sorted by total tokens descending)",
             fontsize=11)
ax.legend(loc="upper left", fontsize=10)
ax.grid(axis="y", linestyle=":", alpha=0.4)
ax.set_axisbelow(True)
ax.set_xlim(-1, cursor - GROUP_GAP)

# Lighter group separators
for i in range(1, len(TOKEN_CONDITIONS)):
    sep_x = (i * (GROUP_W + GROUP_GAP)) - GROUP_GAP/2 - 0.5
    ax.axvline(sep_x, color="#ccc", linewidth=0.6, zorder=0)

plt.tight_layout()
out = OUT_DIR / "tokens_per_run.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"wrote {out}")


# ---------------------------------------------------------------------------
# Wall time chart: per-run wall time in minutes, grouped by condition
# ---------------------------------------------------------------------------

# Color each group by method (vanilla = gray, RLM-mini = red, RLM-gpt5 = green).
METHOD_COLORS = ["#888", "#888", "#444", "#444", "#cc4444", "#cc4444", "#2a7a2a", "#2a7a2a"]

fig, ax = plt.subplots(figsize=(16, 6))
cursor = 0
xticks, xlabels = [], []
for (label, path), color in zip(TOKEN_CONDITIONS, METHOD_COLORS):
    rows = [json.loads(l) for l in (ROOT / path).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if "error" not in r]
    rows.sort(key=lambda r: -r["wall_sec"])
    n = len(rows)
    xs = np.arange(cursor, cursor + n)
    walls_min = np.array([r["wall_sec"] / 60 for r in rows])
    ax.bar(xs, walls_min, width=BAR_W, color=color, edgecolor="none")
    # mean marker
    mean_min = walls_min.mean()
    ax.hlines(mean_min, xs[0] - 0.4, xs[-1] + 0.4, color="black",
              linewidth=1.3, linestyle="--", alpha=0.65,
              label="Mean (per group)" if cursor == 0 else None)
    xticks.append(cursor + (n - 1) / 2)
    xlabels.append(label)
    cursor += n + GROUP_GAP

ax.set_xticks(xticks)
ax.set_xticklabels(xlabels, fontsize=9)
ax.set_ylabel("Wall time per run (minutes)", fontsize=11)
ax.set_title("Wall-clock time per run across all 200 runs\n"
             "(within each group, runs sorted by wall time descending; dashed line = group mean)",
             fontsize=11)
ax.legend(loc="upper right", fontsize=10)
ax.grid(axis="y", linestyle=":", alpha=0.4)
ax.set_axisbelow(True)
ax.set_xlim(-1, cursor - GROUP_GAP)

for i in range(1, len(TOKEN_CONDITIONS)):
    sep_x = (i * (GROUP_W + GROUP_GAP)) - GROUP_GAP/2 - 0.5
    ax.axvline(sep_x, color="#ccc", linewidth=0.6, zorder=0)

plt.tight_layout()
out = OUT_DIR / "wall_time_per_run.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"wrote {out}")

