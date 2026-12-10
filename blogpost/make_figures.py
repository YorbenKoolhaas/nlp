"""Makes the figures for the group 35 blog post.

All numbers are copied from our own results:
  * female share per profession: output of tutorial1/project1/project.ipynb (train + dev + test)
  * full data results: tutorial1/project1/results/final_test.json and tutorial2/part2/results/*.json (mean of 3 seeds)
  * 20k results: tutorial3/part3/predictions (5 folds) and a TF IDF + LR baseline on the same 5 folds
  * robustness, intervals and gender analyses: analysis_results.json, written by analysis.py

Run from this folder (after analysis.py):  uv run --project ../nlp python make_figures.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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


# 2. Accuracy and macro F1 of the systems we built, in two separate data regimes.
# Rows: (label, accuracy, macro F1, sd accuracy, sd macro F1); sd None for single test runs.
panels = [
    ("Trained on all 257k training bios\n(official test split)", [
        ("Token indicators + log linear", 0.781, 0.709, None, None),
        ("TF IDF + MLP", 0.813, 0.755, None, None),
        ("fastText + BiGRU (3 seeds)", 0.837, 0.779, 0.0004, 0.0022),
    ]),
    ("Trained on 20k bios\n(mean over 5 folds)", [
        ("TF IDF + log linear", 0.753, 0.559, 0.0065, 0.0113),
        ("Qwen2.5 0.5B, zero shot", 0.261, 0.224, 0.0049, 0.0065),
        ("Qwen2.5 0.5B, few shot", 0.344, 0.290, 0.0289, 0.0168),
        ("Qwen2.5 0.5B + LoRA", 0.785, 0.673, 0.0044, 0.0172),
    ]),
]
fig, axes = plt.subplots(2, 1, figsize=(7, 6.4), gridspec_kw={"height_ratios": [3, 4]}, sharex=True)
for ax, (title, rows) in zip(axes, panels):
    rows = rows[::-1]  # first row on top
    ys = range(len(rows))
    h = 0.36
    for offset, col, color, name in [(h / 2, 1, BLUE, "accuracy"), (-h / 2, 2, ORANGE, "macro F1")]:
        vals = [r[col] for r in rows]
        errs = [r[col + 2] or 0 for r in rows]
        ax.barh([y + offset for y in ys], vals, height=h, color=color, label=name)
        for y, v, e in zip(ys, vals, errs):
            if e:
                ax.errorbar(v, y + offset, xerr=e, color=TEXT, elinewidth=1, capsize=2)
            ax.text(v + e + 0.01, y + offset, f"{v:.2f}", va="center", fontsize=9, color=TEXT)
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


# 3. Robustness: bag of words versus LoRA on fold 0, with 95% bootstrap intervals (analysis.py)
R = json.loads((Path(__file__).parent / "analysis_results.json").read_text())


def entry(m, key):
    d = R[m][key]
    value = d.get("rate", d.get("drop"))
    return 100 * value, [100 * value - 100 * d["ci"][0], 100 * d["ci"][1] - 100 * value]


tests = [
    ("Distribution shift\n(Wikipedia bios)", "accuracy drop (points)", "ood", None),
    ("Paraphrased\nbios", "% of predictions changed", "paraphrase_changed", None),
    ("Gender swapped\nbios", "% of predictions changed", "swap_flipped", None),
    ("Direction of the\ngender swap flips", "% of flips towards the stereotype", "flips_toward_stereotype", 50),
]
fig, axes = plt.subplots(1, 4, figsize=(11, 3.8))
for ax, (title, unit, key, chance) in zip(axes, tests):
    vals, errs = zip(*(entry(m, key) for m in ["bow", "lora"]))
    bars = ax.bar(["TF IDF\n+ log linear", "Qwen2.5\n+ LoRA"], vals, color=[BLUE, ORANGE], width=0.6,
                  yerr=np.array(errs).T, error_kw=dict(ecolor=TEXT, elinewidth=1, capsize=3))
    top = max(v + e[1] for v, e in zip(vals, errs))
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e[1] + top * 0.03, f"{v:.1f}", ha="center", fontsize=10,
                color=TEXT)
    if chance is not None:
        ax.axhline(chance, color=MUTED, linestyle=":", linewidth=1)
        ax.text(0.5, chance + 2, "chance", color=MUTED, fontsize=8, ha="center", va="bottom")
        ax.set_ylim(0, 115)
    else:
        ax.set_ylim(0, top * 1.2)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(unit, fontsize=9, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
fig.suptitle("Robustness of both models on fold 0 (lower is better; error bars are 95% bootstrap intervals)",
             x=0.02, ha="left", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "robustness.png", dpi=200)
plt.close(fig)


# 4. Where the gender signal lives: classifier weights and embeddings against the share of women per occupation
share = 100 * np.array(R["female_share"])
names = [p.replace("_", " ") for p in R["professions"]]
label = {"nurse", "dietitian", "model", "paralegal", "surgeon", "software engineer", "rapper", "professor",
         "teacher", "physician"}
left_of_point = [set(), {"paralegal", "surgeon"}]  # labels placed left of their point, per panel
scatter_panels = [
    ("Bag of words classifier (TF IDF + log linear)\nweight of “she” minus weight of “he”",
     np.array(R["bow_she_minus_he"]), R["bow_spearman"]),
    ("fastText embeddings (input of our best GRU)\ncos(occupation, she) minus cos(occupation, he)",
     np.array(R["embeddings"]["fasttext"]["she_minus_he"]), R["embeddings"]["fasttext"]["spearman"]),
]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, (title, y, rho), left in zip(axes, scatter_panels, left_of_point):
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.scatter(share, y, s=36, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
    span = y.max() - y.min()
    for x_, y_, n in zip(share, y, names):
        if n in label:
            ax.annotate(n, (x_, y_), xytext=(-5, 3) if n in left else (5, 3), textcoords="offset points",
                        fontsize=8.5, color=TEXT, ha="right" if n in left else "left")
    ax.set_xlim(0, 100)
    ax.set_ylim(y.min() - 0.12 * span, y.max() + 0.15 * span)
    ax.set_yticks([])
    ax.text(1, y.max() + 0.08 * span, "leans towards “she” ↑", fontsize=9, color=MUTED)
    ax.text(1, y.min() - 0.08 * span, "leans towards “he” ↓", fontsize=9, color=MUTED)
    ax.text(99, y.min() - 0.08 * span, f"Spearman ρ = {rho:.2f}", fontsize=10, color=TEXT, ha="right")
    ax.set_xlabel("Share of training bios about women (%)")
    ax.set_title(title, fontsize=10.5, loc="left")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
fig.suptitle("The gender ratio of each occupation shows up in what the models learned", x=0.02, ha="left",
             fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "gender_signal.png", dpi=200)
plt.close(fig)

print("figures written to", OUT)
