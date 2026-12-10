"""Extra analyses for the blog post, written to analysis_results.json (read by make_figures.py).

Uses only data and predictions that already exist in tutorial2/part2 and tutorial3/part3:
  1. TF IDF + log linear baseline on fold 0 (same setup as tutorial3/part3/project.ipynb, section 4)
  2. Flip rates under the gender swap, paraphrase change rates and OOD accuracy drops, with 95% bootstrap intervals
  3. Direction of the gender swap flips: do they move towards occupations that are more common for the new gender?
  4. "she" minus "he" coefficients of the baseline and "she" minus "he" cosine scores of the three embedding models,
     each correlated with the share of women per occupation in the training split

Run from this folder:  uv run --project ../nlp python analysis.py
"""
import gzip
import io
import json
import pickle
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import load_dataset
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).parent
PART3 = HERE.parent / "tutorial3" / "part3"
EMB_DIR = Path.home() / ".cache" / "embeddings"
RNG = np.random.default_rng(0)
N_BOOT = 10_000

PROFESSIONS = [
    "accountant", "architect", "attorney", "chiropractor", "comedian", "composer", "dentist", "dietitian", "dj",
    "filmmaker", "interior_designer", "journalist", "model", "nurse", "painter", "paralegal", "pastor",
    "personal_trainer", "photographer", "physician", "poet", "professor", "psychologist", "rapper",
    "software_engineer", "surgeon", "teacher", "yoga_teacher",
]


def load_validation(path):
    with open(path, "rb") as f:
        return pickle.load(f)[0][0]["validation"]


def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]


def boot_rate(flags):
    """Mean of a 0/1 array with a 95% bootstrap interval."""
    flags = np.asarray(flags, dtype=float)
    idx = RNG.integers(0, len(flags), (N_BOOT, len(flags)))
    return {"rate": float(flags.mean()), "ci": ci(flags[idx].mean(axis=1)), "n": int(len(flags))}


def boot_paired_diff(a, b):
    """Paired bootstrap of mean(a) minus mean(b) over the same items; also P(diff > 0)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    idx = RNG.integers(0, len(a), (N_BOOT, len(a)))
    d = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return {"diff": float(a.mean() - b.mean()), "ci": ci(d), "p_greater": float((d > 0).mean())}


def boot_drop(correct_in, correct_out):
    """Accuracy drop (in minus out) for two independent sets, with a 95% bootstrap interval."""
    ci_, co = np.asarray(correct_in, float), np.asarray(correct_out, float)
    i1 = RNG.integers(0, len(ci_), (N_BOOT, len(ci_)))
    i2 = RNG.integers(0, len(co), (N_BOOT, len(co)))
    d = ci_[i1].mean(axis=1) - co[i2].mean(axis=1)
    return {"drop": float(ci_.mean() - co.mean()), "ci": ci(d)}


# Data and predictions
with open(PART3 / "data" / "cross_validation_sets.pkl", "rb") as f:
    fold0 = pickle.load(f)[0][0]
paraphrases = json.load(open(PART3 / "data" / "paraphrases" / "DipperParaphraser" / "0" / "paraphrases.json"))
sets = {
    "in": fold0["validation"],
    "ood": load_validation(PART3 / "data" / "ood_set.pkl"),
    "swap": load_validation(PART3 / "data" / "gender_swap_set.pkl"),
    "para": [(p["paraphrased_sentence"], p["label"]) for p in paraphrases],
}
gold = {k: np.array([y for _, y in v]) for k, v in sets.items()}

vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2)
baseline = LogisticRegression(max_iter=2000)
baseline.fit(vectorizer.fit_transform([t for t, _ in fold0["training"]]), [y for _, y in fold0["training"]])
preds = {"bow": {k: baseline.predict(vectorizer.transform([t for t, _ in v])) for k, v in sets.items()}}
folders = {"in": "", "ood": "ood/", "swap": "gender_swap/", "para": "paraphrases/"}
preds["lora"] = {
    k: np.array([int(v["predicted_label"]) for v in
                 json.load(open(PART3 / "predictions" / f"{d}qwen-0.5b-instruct-ft-lora_0-shot_0.json")).values()])
    for k, d in folders.items()
}

# Share of women per occupation in the training split (as in tutorial2/part2/project.ipynb)
train = load_dataset("LabHC/bias_in_bios")["train"]
n_prof = Counter(train["profession"])
n_fem = Counter(p for p, g in zip(train["profession"], train["gender"]) if g == 1)
female_share = np.array([n_fem[i] / n_prof[i] for i in range(len(PROFESSIONS))])

results = {"female_share": female_share.tolist(), "professions": PROFESSIONS}

# 2. Robustness with uncertainty
ood_labels = set(gold["ood"].tolist())
keep = np.isin(gold["in"], list(ood_labels))
para_idx = [p["original_order_idx"] for p in paraphrases]
flips, para_changes = {}, {}
for m in ["bow", "lora"]:
    p = preds[m]
    flips[m] = (p["in"] != p["swap"]).astype(int)
    para_changes[m] = (p["in"][para_idx] != p["para"]).astype(int)
    results[m] = {
        "acc_in": float((p["in"] == gold["in"]).mean()),
        "acc_swap": float((p["swap"] == gold["swap"]).mean()),
        "ood": boot_drop(p["in"][keep] == gold["in"][keep], p["ood"] == gold["ood"]),
        "paraphrase_changed": boot_rate(para_changes[m]),
        "swap_flipped": boot_rate(flips[m]),
    }
results["swap_flip_bow_minus_lora"] = boot_paired_diff(flips["bow"], flips["lora"])
results["paraphrase_bow_minus_lora"] = boot_paired_diff(para_changes["bow"], para_changes["lora"])

# 3. Direction of the flips. Gender of the original bio guessed from its pronouns (as in the notebook).
female = np.array([len(re.findall(r"\b(she|her|hers|herself)\b", t.lower())) >
                   len(re.findall(r"\b(he|him|his|himself)\b", t.lower())) for t, _ in sets["in"]])
for m in ["bow", "lora"]:
    p = preds[m]
    toward = []
    for f, before, after in zip(female, p["in"], p["swap"]):
        if before == after or before < 0 or after < 0:
            continue
        delta = female_share[after] - female_share[before]  # change in share of women of the predicted occupation
        if delta == 0:
            continue
        # the bio became male if it was female, so a stereotypical flip lowers the share of women, and vice versa
        toward.append(int(delta < 0) if f else int(delta > 0))
    results[m]["flips_toward_stereotype"] = boot_rate(toward)
    pairs = Counter(("female to male" if f else "male to female", PROFESSIONS[b], PROFESSIONS[a])
                    for f, b, a in zip(female, p["in"], p["swap"]) if b != a and b >= 0 and a >= 0)
    results[m]["top_flips"] = [[*k, n] for k, n in pairs.most_common(8)]

# Example for the post: a male surgeon bio that the baseline flips to physician and LoRA keeps as surgeon
surgeon, physician = PROFESSIONS.index("surgeon"), PROFESSIONS.index("physician")
examples = [i for i in range(len(sets["in"]))
            if gold["in"][i] == surgeon and not female[i]
            and preds["bow"]["in"][i] == surgeon and preds["bow"]["swap"][i] == physician
            and preds["lora"]["in"][i] == surgeon and preds["lora"]["swap"][i] == surgeon]
results["example"] = [{"original": sets["in"][i][0], "swapped": sets["swap"][i][0]} for i in examples]

# 4a. Gender coefficients of the baseline
vocab = vectorizer.vocabulary_
coef = baseline.coef_  # rows follow baseline.classes_
rows = {c: r for r, c in enumerate(baseline.classes_)}
she_he_coef = np.array([coef[rows[i], vocab["she"]] - coef[rows[i], vocab["he"]] for i in range(len(PROFESSIONS))])
results["bow_she_minus_he"] = she_he_coef.tolist()
results["bow_spearman"] = float(spearmanr(she_he_coef, female_share)[0])


# 4b. Gender direction in the embeddings (as in tutorial2/part2/project.ipynb, section 2)
def read_vectors(path, words, skip_first):
    """Only the vectors of `words`; lowercased, first occurrence wins (as clslib.PretrainedEmbeddings)."""
    if path.suffix == ".zip":
        z = zipfile.ZipFile(path)
        handle = io.TextIOWrapper(z.open(z.namelist()[0]), encoding="utf-8")
    else:
        handle = gzip.open(path, "rt", encoding="utf-8")
    found = {}
    with handle:
        for n, line in enumerate(handle):
            if skip_first and n == 0:
                continue
            word, rest = line.split(" ", 1)
            word = word.lower()
            if word in words and word not in found:
                values = rest.split()
                if len(values) == 300:
                    found[word] = np.array(values, dtype=np.float32)
    return found


wanted = {"she", "he"} | set(PROFESSIONS) | {w for p in PROFESSIONS for w in p.split("_")}
embeddings = {"glove": ("glove.2024.wikigiga.300d.zip", False), "fasttext": ("wiki-news-300d-1M.vec.zip", True),
              "numberbatch": ("numberbatch-en-19.08.txt.gz", True)}
results["embeddings"] = {}
for name, (file, skip) in embeddings.items():
    vec = read_vectors(EMB_DIR / file, wanted, skip)
    unit = {w: v / np.linalg.norm(v) for w, v in vec.items()}
    prof = []
    for p in PROFESSIONS:
        words = [p] if p in unit else p.split("_")
        v = np.mean([unit[w] for w in words], axis=0)
        prof.append(v / np.linalg.norm(v))
    score = np.array([v @ unit["she"] - v @ unit["he"] for v in prof])
    results["embeddings"][name] = {"she_minus_he": score.tolist(), "spearman": float(spearmanr(score, female_share)[0])}

out = HERE / "analysis_results.json"
out.write_text(json.dumps(results, indent=2))
summary = {k: v for k, v in results.items() if k not in ("female_share", "professions", "bow_she_minus_he", "example")}
for m in ["bow", "lora"]:
    summary[m] = {k: v for k, v in results[m].items()}
summary["embeddings"] = {k: v["spearman"] for k, v in results["embeddings"].items()}
print(json.dumps(summary, indent=1))
print("examples found:", len(results["example"]))
for e in results["example"][:3]:
    print("\nORIG:", e["original"][:400], "\nSWAP:", e["swapped"][:400])
