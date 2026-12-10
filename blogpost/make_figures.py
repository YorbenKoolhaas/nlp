"""Makes the figures for the group 35 blog post.

All numbers are copied from our own results:
  * female share per profession: output of tutorial1/project1/project.ipynb (train + dev + test)
  * full data results: tutorial1/project1/results/final_test.json and tutorial2/part2/results/*.json (mean of 3 seeds)
  * 20k results: tutorial3/part3/predictions (5 folds) and a TF IDF + LR baseline on the same 5 folds
  * robustness: tutorial3/part3/project.ipynb, section 4 (fold 0)

Run from this folder:  uv run --project ../nlp python make_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "assets" / "blog" / "2026" / "group35"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": TEXT, "axes.titlecolor": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.unicode_minus": False,
})


def style(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


# 1. Share of women per profession
female_share = {
    "rapper": 9.7, "dj": 14.2, "surgeon": 14.8, "software engineer": 15.8, "composer": 16.4, "comedian": 21.1,
    "architect": 23.7, "pastor": 24.0, "chiropractor": 26.3, "filmmaker": 32.9, "dentist": 35.3,
    "photographer": 35.7, "accountant": 36.7, "attorney": 38.3, "professor": 45.1, "personal trainer": 45.6,
    "painter": 45.7, "poet": 49.0, "physician": 49.4, "journalist": 49.5, "teacher": 60.2, "psychologist": 62.1,
    "interior designer": 80.8, "model": 82.7, "yoga teacher": 84.5, "paralegal": 84.9, "nurse": 90.8,
    "dietitian": 92.8,
}
fig, ax = plt.subplots(figsize=(7, 8))
names, values = list(female_share), list(female_share.values())
ax.barh(names, values, color=BLUE, height=0.7)
for y, v in enumerate(values):
    ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=9, color=TEXT,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
ax.set_xlim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel("Share of biographies about women (%)")
ax.set_title("Share of women per occupation in Bias in Bios\n(396,189 biographies, 28 classes)", loc="left")
style(ax)
fig.tight_layout()
fig.savefig(OUT / "female_share.png", dpi=200)
plt.close(fig)


# 2. Accuracy and macro F1 of the systems we built, in two separate data regimes
panels = [
    ("Trained on all 257k training bios\n(official test split)", [
        ("Token indicators + log linear", 0.781, 0.709),
        ("TF IDF + MLP", 0.813, 0.755),
        ("fastText + BiGRU", 0.837, 0.779),
    ]),
    ("Trained on 20k bios\n(mean over 5 folds)", [
        ("TF IDF + log linear", 0.753, 0.559),
        ("Qwen2.5 0.5B, zero shot", 0.261, 0.224),
        ("Qwen2.5 0.5B, few shot", 0.344, 0.290),
        ("Qwen2.5 0.5B + LoRA", 0.785, 0.673),
    ]),
]
fig, axes = plt.subplots(2, 1, figsize=(7, 6.4), gridspec_kw={"height_ratios": [3, 4]}, sharex=True)
for ax, (title, rows) in zip(axes, panels):
    rows = rows[::-1]  # first row on top
    ys = range(len(rows))
    h = 0.36
    ax.barh([y + h / 2 for y in ys], [r[1] for r in rows], height=h, color=BLUE, label="accuracy")
    ax.barh([y - h / 2 for y in ys], [r[2] for r in rows], height=h, color=ORANGE, label="macro F1")
    for y, (_, acc, f1) in zip(ys, rows):
        ax.text(acc + 0.01, y + h / 2, f"{acc:.2f}", va="center", fontsize=9, color=TEXT)
        ax.text(f1 + 0.01, y - h / 2, f"{f1:.2f}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(list(ys), [r[0] for r in rows])
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlim(0, 1)
    style(ax)
handles, labels = axes[0].get_legend_handles_labels()
axes[1].set_xlabel("Score (higher is better)")
fig.suptitle("Accuracy and macro F1 per system family", x=0.02, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.02, 0.955), ncol=2, frameon=False)
fig.savefig(OUT / "results_overview.png", dpi=200)
plt.close(fig)


# 3. Robustness: bag of words versus LoRA, three stress tests (lower is better)
tests = [
    ("Distribution shift\n(Wikipedia bios)", "accuracy drop (points)", 19.3, 11.2),
    ("Paraphrased bios", "% of predictions changed", 23.7, 15.9),
    ("Gender swapped bios", "% of predictions changed", 6.7, 3.9),
]
fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True)
for ax, (title, unit, bow, lora) in zip(axes, tests):
    bars = ax.bar(["TF IDF\n+ log linear", "Qwen2.5\n+ LoRA"], [bow, lora], color=[BLUE, ORANGE], width=0.6)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}",
                ha="center", fontsize=10, color=TEXT)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(unit, fontsize=9, color=MUTED)
    ax.set_ylim(0, 26)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
fig.suptitle("Sensitivity to three robustness tests (lower is better)",
             x=0.02, ha="left", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "robustness.png", dpi=200)
plt.close(fig)

print("figures written to", OUT)
