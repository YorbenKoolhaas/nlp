---
layout: post
title: "Swap the Pronoun, Change the Prediction? Six Weeks with Bias in Bios"
tldr: We trained models to predict a person's occupation from a short biography, from bag of words classifiers to a LoRA fine tuned LLM. Performance improved at every step, but our most informative result came from a counterfactual test in which a single pronoun changed the prediction.
---

*Group 35: Yorben Koolhaas, Mick [SURNAME], Tom de Lange*

Take the biography of a male surgeon, replace every "he" with "she" and every "his" with "her", and keep all other tokens fixed. Yet the bag of words (BoW) classifier from our first week now predicts physician. On our validation fold, this exact label flip occurred ten times.

Over six weeks we built increasingly complex models for one task, predicting a person's occupation from a short biography: from sparse count features via recurrent encoders to a fine tuned LLM. This post summarises what each step gained, and why we learned the most from an experiment in which performance hardly changed.

## The dataset: 28 class occupation classification

We used [Bias in Bios](https://huggingface.co/datasets/LabHC/bias_in_bios) (De Arteaga et al., 2019): 396,189 English biographies from Common Crawl, each annotated with one of 28 occupations and a binary gender label derived from pronouns. The first sentence, which typically states the occupation, is removed, leaving about 61 words per instance.

Three properties make this a challenging classification problem.

* Class imbalance. Professor accounts for 30% of the instances, rapper for 0.4%. Accuracy is dominated by the frequent classes, so we always report macro F1 (the unweighted mean of the per class F1 scores) alongside it.
* Overlapping classes and label noise. Physician, surgeon and professor share much of their vocabulary. One instance labelled professor reads: "He specializes in facial plastic and reconstructive surgery."
* Gender skew. Over 90% of nurse and dietitian bios are about women, against at most 16% of surgeon and software engineer bios (Figure 1). Gender is therefore strongly correlated with the label.

![Share of women per profession]({{ '/assets/blog/2026/group35/female_share.png' | relative_url }})
*Figure 1. Share of bios about women per occupation, over all splits of the dataset.*

De Arteaga et al. created the dataset to show that classifiers trained on it have a lower true positive rate for the gender that is underrepresented in an occupation, and that this gap correlates with the existing imbalance. Used for candidate screening, such a model would reinforce the very imbalance it learned from.

## Weeks 1 and 2: sparse features

We trained a byte pair encoding (BPE) tokenizer (Sennrich et al., 2016) with a vocabulary of 8,000 subwords on the training split. Each bio was encoded as an 8,000 dimensional vector of token indicators, raw counts or TF IDF weights. On each representation we trained a log linear model (multinomial logistic regression), an MLP with one hidden layer of 128 ReLU units, and a deeper MLP with hidden layers of 256 and 128 units and layer normalisation.

We evaluated all nine combinations with 5 fold cross validation on the 257k training bios and compared them with a Bayesian correlated t test (Benavoli et al., 2017), using a region of practical equivalence (ROPE) of one macro F1 point. TF IDF with the shallow MLP scored highest (macro F1 0.749), but it was practically equivalent to the same MLP on indicators or counts (posterior probability within the ROPE above 0.99). Only the log linear models on indicators and counts were clearly worse, and the deeper MLP never won. A nonlinearity mattered more than the feature weighting; additional depth did not help.

## Weeks 3 and 4: pretrained embeddings and recurrent encoders

Next we compared three pretrained 300 dimensional word embedding models: GloVe 2024 (Pennington et al., 2014), fastText trained on Wikipedia and news (Mikolov et al., 2018) and ConceptNet Numberbatch (Speer et al., 2017).

We first probed the embeddings for gender bias: for every occupation we computed cos(occupation, she) minus cos(occupation, he) and correlated this score with the share of women per occupation in our data. The Spearman correlation was 0.60 for GloVe, 0.78 for fastText and 0.52 for Numberbatch. In line with Bolukbasi et al. (2016) and Caliskan et al. (2017), embeddings trained on human text encode occupational stereotypes that downstream classifiers can inherit.

An embed and pool baseline (mean pooled word vectors with logistic regression) reached a macro F1 of about 0.65 in a quick probe on 20k bios. Recurrent encoders performed much better. We trained 43 GRU and LSTM configurations (Cho et al., 2014; Hochreiter & Schmidhuber, 1997) on the full training split, varying the embedding model, hidden size, depth, directionality and batch size, each with three seeds. The best configuration, a two layer bidirectional GRU on frozen fastText embeddings, reached 0.837 accuracy and 0.779 macro F1 on the held out test split, 2.4 macro F1 points above our best sparse model.

Unfreezing the embeddings caused overfitting within two to three epochs. Moreover, GloVe, which looked best in our intrinsic evaluation (coverage, nearest neighbours, a linear probe), was outperformed by fastText downstream. Intrinsic evaluation is a heuristic, not a verdict.

## Weeks 5 and 6: prompting and fine tuning an LLM

Finally, we used Qwen2.5 0.5B Instruct (Qwen Team, 2024) on a single A100 GPU. Inference on 257k bios for five folds was too expensive, so we sampled 25k bios and created 5 folds of 20k training and 5k validation instances.

In context learning alone was not sufficient. With zero shot prompting (an instruction plus the label set), the model reached 0.26 accuracy, and 18% of its generations were not a valid label, even after up to three sampled retries. Few shot prompting with one demonstration per class increased accuracy to 0.34, but invalid outputs rose to 23%. Parameter efficient fine tuning with LoRA (Hu et al., 2022), which freezes the pretrained weights and learns rank 8 updates for the attention projections (less than 1% of the parameters), made the difference. After a single epoch the model reached 0.785 accuracy and 0.673 macro F1, while a TF IDF log linear baseline on the same folds reached 0.753 and 0.559 (Figure 2).

![Accuracy and macro F1 of all system families]({{ '/assets/blog/2026/group35/results_overview.png' | relative_url }})
*Figure 2. Accuracy and macro F1 per system family. The panels use very different amounts of training data, so compare bars within a panel, not across panels.*

With equal training data, LoRA outperforms the sparse baseline, mainly on minority classes. Whether that justifies the additional compute cannot be answered with in distribution metrics alone, so we tested robustness.

## The highlight: three robustness tests

We compared the TF IDF log linear baseline with LoRA, both trained on the same 20k bios of the first fold.

1. Distribution shift. 3,194 Wikipedia biographies from [WikiBioOccupation](https://huggingface.co/datasets/shunshao/WikiBioOccupation-natural), derived from WikiBio (Lebret et al., 2016), restricted to the 9 occupations that map onto our label set (for example lawyer to attorney).
2. Paraphrasing. 541 bios rewritten by DIPPER (Krishna et al., 2023), a paraphrase model based on T5.
3. Counterfactual gender swap. 5,000 bios in which pronouns, titles and kinship terms are swapped (he and she, Mr and Ms, husband and wife). Following Garg et al. (2019), a fair classifier should be invariant to this intervention.

![Results of the three robustness tests]({{ '/assets/blog/2026/group35/robustness.png' | relative_url }})
*Figure 3. Lower is better in every panel. Left: accuracy drop on out of distribution Wikipedia bios. Middle and right: share of predictions that changed.*

LoRA was more robust on all three tests (Figure 3). Out of distribution, the BoW baseline lost 19 accuracy points against 11 for LoRA. Under paraphrasing, the baseline changed 24% of its predictions against 16% for LoRA. This is consistent with Hendrycks et al. (2020), who showed that pretrained transformers are more robust to distribution shift than BoW models and LSTMs. The test sets are imperfect, though: DIPPER occasionally hallucinated content, and 7% of the paraphrases contained an occupation word that was absent from the original.

## What a pronoun does

The gender swap shows why aggregate metrics are insufficient. Accuracy barely changed: from 0.754 to 0.738 for the baseline and from 0.783 to 0.781 for LoRA. Yet the baseline changed its prediction for 6.7% of the bios, and these flips follow stereotypes. Male to female: photographer became teacher (17 times) and surgeon became physician (10 times). Female to male: nurse became professor and model became photographer (13 times each).

The learned coefficients explain this. The token "she" has large positive weights for nurse (3.8) and model (3.2), while "he" has large positive weights for surgeon (3.0) and software engineer (3.2). The classifier exploits a spurious correlation, a textbook case of shortcut learning (Geirhos et al., 2020): in this data, the pronoun is a cheap proxy for the label.

LoRA flipped only 3.9% of its predictions, but it is not invariant either: nine male physicians were predicted as nurse after the swap. It relies less on the shortcut, but has not unlearned it. Our estimate is a lower bound, since first names were not swapped: a bio about "Megan" that now uses "he" still contains a gender signal.

For us, this was the key insight of the course: aggregate performance can remain unchanged while individual predictions depend on gender. A cheap mitigation we would like to test next is a consistency check: predict on both the original and the gender swapped input, and abstain when they disagree. For LoRA this would retain a coverage of about 96%.

## What we take away

Beyond the specific techniques, three lessons will stay with us.

* Quantify uncertainty before claiming an improvement: several apparent gains fell within the ROPE or the variance across seeds.
* Choose the evaluation metric based on the label distribution: with a long tail of rare classes, macro F1 and accuracy often told different stories.
* Evaluate invariances, not only performance: our most informative experiment was a short script that swapped pronouns.

We really enjoyed applying such a wide range of methods to one dataset, from training a tokenizer to fine tuning an LLM on a GPU cluster. The highlight was the gender swap experiment: a few lines of code exposed what weeks of accuracy tables had hidden. Bias in Bios is more than a benchmark; every prediction in it concerns a person.

The code for all experiments is available at [github.com/YorbenKoolhaas/nlp](https://github.com/YorbenKoolhaas/nlp).

## References

* Benavoli, A., Corani, G., Demšar, J., & Zaffalon, M. (2017). Time for a change: a tutorial for comparing multiple classifiers through Bayesian analysis. *JMLR*. [arXiv:1606.04316](https://arxiv.org/abs/1606.04316)
* Bolukbasi, T., Chang, K. W., Zou, J., Saligrama, V., & Kalai, A. (2016). Man is to computer programmer as woman is to homemaker? Debiasing word embeddings. *NeurIPS*. [arXiv:1607.06520](https://arxiv.org/abs/1607.06520)
* Caliskan, A., Bryson, J. J., & Narayanan, A. (2017). Semantics derived automatically from language corpora contain humanlike biases. *Science*. [arXiv:1608.07187](https://arxiv.org/abs/1608.07187)
* Cho, K., et al. (2014). Learning phrase representations using RNN encoder decoder for statistical machine translation. *EMNLP*. [arXiv:1406.1078](https://arxiv.org/abs/1406.1078)
* De Arteaga, M., Romanov, A., Wallach, H., Chayes, J., Borgs, C., Chouldechova, A., Geyik, S., Kenthapadi, K., & Kalai, A. T. (2019). Bias in bios: A case study of semantic representation bias in a high stakes setting. *FAccT*. [arXiv:1901.09451](https://arxiv.org/abs/1901.09451)
* Garg, S., Perot, V., Limtiaco, N., Taly, A., Chi, E. H., & Beutel, A. (2019). Counterfactual fairness in text classification through robustness. *AIES*. [arXiv:1809.10610](https://arxiv.org/abs/1809.10610)
* Geirhos, R., et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*. [arXiv:2004.07780](https://arxiv.org/abs/2004.07780)
* Hendrycks, D., Liu, X., Wallace, E., Dziedzic, A., Krishnan, R., & Song, D. (2020). Pretrained transformers improve out of distribution robustness. *ACL*. [arXiv:2004.06100](https://arxiv.org/abs/2004.06100)
* Hochreiter, S., & Schmidhuber, J. (1997). Long short term memory. *Neural Computation*.
* Hu, E. J., et al. (2022). LoRA: Low rank adaptation of large language models. *ICLR*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
* Krishna, K., Song, Y., Karpinska, M., Wieting, J., & Iyyer, M. (2023). Paraphrasing evades detectors of AI generated text, but retrieval is an effective defense. *NeurIPS*. [arXiv:2303.13408](https://arxiv.org/abs/2303.13408)
* Lebret, R., Grangier, D., & Auli, M. (2016). Neural text generation from structured data with application to the biography domain. *EMNLP*. [arXiv:1603.07771](https://arxiv.org/abs/1603.07771)
* Mikolov, T., Grave, E., Bojanowski, P., Puhrsch, C., & Joulin, A. (2018). Advances in pre training distributed word representations. *LREC*. [arXiv:1712.09405](https://arxiv.org/abs/1712.09405)
* Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global vectors for word representation. *EMNLP*. [Project page](https://nlp.stanford.edu/projects/glove/)
* Qwen Team (2024). Qwen2.5 technical report. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115)
* Sennrich, R., Haddow, B., & Birch, A. (2016). Neural machine translation of rare words with subword units. *ACL*. [arXiv:1508.07909](https://arxiv.org/abs/1508.07909)
* Speer, R., Chin, J., & Havasi, C. (2017). ConceptNet 5.5: An open multilingual graph of general knowledge. *AAAI*. [arXiv:1612.03975](https://arxiv.org/abs/1612.03975)
