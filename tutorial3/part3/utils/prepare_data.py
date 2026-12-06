"""Builds, in the layout generate.py and fine_tuning.py expect:
data/cross_validation_sets.pkl: Bias in Bios cross-validation folds
data/gender_swap_set.pkl: the validation bios of fold 0 with all gendered words swapped
data/ood_set.pkl: Wikipedia biographies whose occupation is one of our professions"""
import os
import pickle
import random
import re
import sys
from pathlib import Path

from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import part1
from generate import PROFESSIONS

# A sample of 25k bios gives 5 folds of 20k training and 5k validation bios, the same sizes as
# the probe in Project 2. The full training split (257k bios) is too slow to run an LLM on 5 times.
NUM_BIOS = 25_000
NUM_FOLDS = 5
SEED = 0

# Only words about the person and their family. man/woman/men/women are left out: in bios they mostly
# describe clients ("care to women of all ages"), and swapping them would change what the job is about.
SWAP = {
    "he": "she", "she": "he", "him": "her", "his": "her", "hers": "his", "himself": "herself", "herself": "himself",
    "mr": "ms", "ms": "mr", "mrs": "mr", "husband": "wife", "wife": "husband", "father": "mother",
    "mother": "father", "son": "daughter", "daughter": "son", "brother": "sister", "sister": "brother",
}
# "her" is "him" before punctuation or a function word ("thanked her for"), otherwise "his" ("her clinic")
HER_AS_OBJECT = re.compile(
    r"\s*([^\w\s]|$|(to|and|or|but|in|into|with|for|as|at|on|from|that|about|by|during|after|before|"
    r"through|over|when|while|since|is|was)\b)",
    re.IGNORECASE,
)
# WikiBioOccupation occupations that are also one of our 28 professions
OOD_PROFESSIONS = {
    "lawyer": "attorney", "film director": "filmmaker", "teacher": "teacher", "journalist": "journalist",
    "poet": "poet", "physician": "physician", "composer": "composer", "rapper": "rapper", "model": "model",
}
# WikiBio is tokenized in Penn Treebank style; we undo that so the test is about the domain, not about tokenization
PTB_TOKENS = {"-lrb-": "(", "-rrb-": ")", "``": '"', "''": '"'}

GENDERED_WORD = re.compile(rf"\b({'|'.join(SWAP)}|her)\b", re.IGNORECASE)


def swap_word(match):
    word = match.group(0)
    if word.isupper() and len(word) > 1:  # MS is mostly the degree, not the title
        return word
    if word.lower() == "her":
        new = "him" if HER_AS_OBJECT.match(match.string, match.end()) else "his"
    else:
        new = SWAP[word.lower()]
    return new.capitalize() if word[0].isupper() else new


def gender_swap(text):
    """Swaps pronouns, titles and family words. Names are not changed."""
    return GENDERED_WORD.sub(swap_word, text)

train = load_dataset("LabHC/bias_in_bios")["train"]
random.seed(SEED)
sample = train.select(random.sample(range(len(train)), NUM_BIOS))
pairs = list(zip(sample["hard_text"], sample["profession"]))

cross_validation_sets = [part1.experiment.cross_validation_split(pairs, k=NUM_FOLDS, seed=SEED)]

data_dir = Path(__file__).resolve().parents[1] / "data"
os.makedirs(data_dir, exist_ok=True)
with open(data_dir / "cross_validation_sets.pkl", "wb") as f:
    pickle.dump(cross_validation_sets, f)

# Same bios and order as the fold 0 validation set, so prediction i can be compared with the original prediction i
swapped = [(gender_swap(text), label) for text, label in cross_validation_sets[0][0]["validation"]]
with open(data_dir / "gender_swap_set.pkl", "wb") as f:
    pickle.dump([{0: {"validation": swapped}}], f)

wiki = load_dataset("shunshao/WikiBioOccupation-natural")["test"]
ood = []
for text, occupation in zip(wiki["text"], wiki["label"]):
    if occupation in OOD_PROFESSIONS:
        for token, char in PTB_TOKENS.items():
            text = text.replace(token, char)
        ood.append((text, PROFESSIONS.index(OOD_PROFESSIONS[occupation])))
with open(data_dir / "ood_set.pkl", "wb") as f:
    pickle.dump([{0: {"validation": ood}}], f)
