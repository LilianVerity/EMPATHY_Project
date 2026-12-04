# Does Audio Reduce Inappropriate Empathic Responses?

**A cost-based evaluation of text-only vs. text+audio emotion recognition for empathic response selection, on the MELD dataset.**

Term project for an Empathic Computing course.

---

## The idea in one paragraph

An empathic system reads a person's emotion and then picks a response strategy: *Comfort* if they're sad, *Celebrate* if they're happy, and so on. When it misreads the emotion, it picks the wrong strategy, and some mistakes hurt more than others. Celebrating someone who is angry is much worse than comforting someone who is scared. Standard metrics (accuracy, F1) treat every mistake the same. This project instead scores every mistake by **how inappropriate the resulting response would be**, then asks:

1. Does adding **audio** (tone of voice) reduce inappropriate responses compared to text alone?
2. Which emotions does a text-only system confuse that audio helps separate?
3. Does higher accuracy always mean fewer inappropriate responses?
4. Does **asking a clarifying question when unsure** reduce inappropriate responses?

Every experiment is run twice: with classic features (GloVe + openSMILE) and with modern pretrained models (RoBERTa + wav2vec2).

---

## Key findings

| Features | Condition | Macro-F1 ↑ | IRR % ↓ | Severe % ↓ | IRR % with "ask if unsure" ↓ |
|---|---|---|---|---|---|
| Classic (GloVe + openSMILE) | Text | 0.358 | 12.3 | 3.1 | 10.8 |
| Classic (GloVe + openSMILE) | Text + audio | 0.340 | **10.6** | **1.6** | 10.3 |
| Modern (RoBERTa + wav2vec2) | Text | 0.409 | 10.1 | 2.5 | **8.6** |
| Modern (RoBERTa + wav2vec2) | Text + audio | **0.426** | 10.6 | 2.4 | 8.9 |

**IRR (Inappropriate Response Rate)** = % of test lines where the chosen response has a cost of 2 (moderate) or 3 (severe). Test set: 2,610 lines.

1. **Accuracy ≠ appropriateness.** With classic features, audio made the system *less* accurate (macro-F1 0.358 → 0.340) but *less* inappropriate (IRR 12.3% → 10.6%; severe errors halved). With modern features it was the reverse: audio made the system *more* accurate (0.409 → 0.426) but did *not* reduce inappropriate responses (10.1% → 10.6%, not significant). In both cases, accuracy alone gave the wrong picture of empathic quality.
2. **Audio's benefit depends on the text model.** Audio reduced inappropriate responses only with weak text features. With RoBERTa, the text alone already avoided most of the errors audio used to fix. With classic features, audio helped most on short (1–2 word) and exclamatory lines, where the words carry little emotional information.
3. **"Ask if unsure" worked in every setup.** Choosing a clarifying question when confidence is low significantly reduced IRR in all four configurations. With modern features, **text + asking (8.6%) beat text + audio (10.6%)**, a significant difference of 2.0 points (95% CI [−2.9, −1.1]).

All significance claims use a paired bootstrap over test utterances (5,000 resamples).

---

## How it works

```
MELD utterance ──► features ──► classifier ──► predicted emotion ──► response strategy ──► cost (0–3)
                  text / text+audio   (same for every condition)
```

**Dataset.** [MELD](https://affective-meld.github.io/) (Poria et al., 2019): about 13.7k utterances from *Friends*, each labeled with one of 7 emotions. Official train/dev/test splits (9,989 / 1,109 / 2,610).

**Features**

| | Text | Audio |
|---|---|---|
| Classic | 300-d GloVe average (MELD-provided) | 1611-d openSMILE (MELD-provided), PCA to 100-d |
| Modern | `roberta-base`, mean of last-layer token embeddings (768-d) | `facebook/wav2vec2-base`, mean over time of all 12 layers (768-d) |

Neither modern model was trained on MELD, so there is no test-set leakage.

**Classifier.** Class-balanced logistic regression, the same for every condition. The regularization strength C is tuned on dev macro-F1, and features are standardized on train. Text+audio is early fusion (concatenation).

**Emotion → strategy** (strategy names from Liu et al., 2021)

| Emotion | Strategy | Example |
|---|---|---|
| Anger | Validate | "That sounds really frustrating." |
| Disgust | Acknowledge | "Yeah, that sounds unpleasant." |
| Fear | Reassure | "It's going to be okay." |
| Joy | Celebrate | "That's amazing, congrats!" |
| Neutral | Inform | "Okay. Here's the information." |
| Sadness | Comfort | "I'm so sorry, that must be hard." |
| Surprise | Clarify | "Wait, what happened?" |

**Cost matrix** (rows = true emotion, columns = predicted). 0 = correct, 1 = mild, 2 = moderate, 3 = severe. Celebrating a negative emotion = 3. An informational reply to distress = 2. Clarify costs at most 1 for any emotion. It is defined in `config.py` and was reviewed and agreed on by the project team.

**Decision rules**
- *Always guess:* pick the most likely emotion.
- *Ask if unsure:* choose Clarify when the top probability is below a threshold. The threshold is tuned on dev to minimize IRR while asking on at most 25% of lines.
- *Safest choice:* minimum expected cost (Elkan, 2001), with no limit on asking. This one reduces IRR most but asks on 30–60% of lines.

**Robustness and checks:** binary and flattened cost matrices, results with and without very short lines, a data quality report, an audio-only diagnostic, and per-emotion and per-line-type breakdowns.

---

## Repository structure

```
├── notebooks/
│   ├── EMPATHY_v4_Modern_Features.ipynb   # main notebook: classic + modern + comparison (GPU)
│   └── EMPATHY_v3_Classic_Features.ipynb  # classic features only (CPU, ~15 min)
├── config.py              # emotions, strategies, cost matrix, settings
├── download_data.py       # downloads MELD's pre-extracted features + label CSVs
├── data.py                # loads and aligns features with labels
├── run_experiment.py      # training, evaluation, statistics, figures
├── compare_results.py     # classic vs. modern side by side
├── demo.py                # shows real lines with each system's response
├── modern/
│   ├── prepare_raw.py     # downloads MELD raw videos (~11 GB)
│   └── extract_features.py# RoBERTa + wav2vec2 features (resumable)
├── cost_agreement.py, Cost_Matrix_Rating_Form.xlsx, cost_rating_template.csv, RATING_INSTRUCTIONS.md
│                          # optional: collect independent cost ratings + agreement
├── results/               # classic-feature results (CSVs, figures, log)
├── results_modern/        # modern-feature results
└── results_compare/       # comparison table + figure
```

---

## How to run

### Option A: Google Colab (recommended)

1. Open `notebooks/EMPATHY_v4_Modern_Features.ipynb` in Colab.
2. **Runtime → Change runtime type → T4 GPU.**
3. In the setup cell, paste this repo's link into `REPO_URL` (or upload the project as a zip).
4. **Runtime → Run all.** The first run takes about 1.5–2 hours; features are cached in Google Drive, so reruns take about 15 minutes.

For the classic features only (no GPU, about 15 minutes), use `notebooks/EMPATHY_v3_Classic_Features.ipynb`.

### Option B: local (classic features)

```bash
pip install -r requirements.txt
python download_data.py
python run_experiment.py        # -> results/
python demo.py                  # interactive demo
```

Modern features need a GPU plus `torch` and `transformers`:
```bash
python modern/prepare_raw.py --raw-dir <raw dir>
python modern/extract_features.py --raw-dir <raw dir> --out <features dir>
MELD_FEATURES=modern MELD_MODERN_DIR=<features dir> python run_experiment.py   # -> results_modern/
python compare_results.py                                                     # -> results_compare/
```

### Demo

```bash
python demo.py fixed     # audio fixed an inappropriate response
python demo.py worse     # audio made a correct response inappropriate
python demo.py asked     # "ask if unsure" replaced a bad guess with a question
python demo.py 42        # any test line
```
Add `MELD_FEATURES=modern` in front to use the modern system.

---

## Limitations

- Utterance-level classification only; no conversational context.
- Simple classifier (logistic regression) and one run per configuration.
- The cost matrix reflects the research team's judgment. Independent multi-rater validation is future work.
- No human evaluation of perceived appropriateness; IRR is a proxy.
- MELD is acted TV dialogue in English. Vocal and cultural expression of emotion vary, and real distress may differ.

---

## References

- Baevski, A., Zhou, H., Mohamed, A., & Auli, M. (2020). wav2vec 2.0: A framework for self-supervised learning of speech representations. *Advances in Neural Information Processing Systems, 33*.
- Elkan, C. (2001). The foundations of cost-sensitive learning. In *Proceedings of the 17th International Joint Conference on Artificial Intelligence* (pp. 973–977). Morgan Kaufmann.
- Liu, S., Zheng, C., Demasi, O., Sabour, S., Li, Y., Yu, Z., Jiang, Y., & Huang, M. (2021). Towards emotional support dialog systems. In *Proceedings of ACL-IJCNLP 2021* (pp. 3469–3483). https://doi.org/10.18653/v1/2021.acl-long.269
- Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. *arXiv:1907.11692*.
- Poria, S., Hazarika, D., Majumder, N., Naik, G., Cambria, E., & Mihalcea, R. (2019). MELD: A multimodal multi-party dataset for emotion recognition in conversations. In *Proceedings of ACL 2019* (pp. 527–536). https://doi.org/10.18653/v1/P19-1050
- Schuller, B. W. (2018). Speech emotion recognition: Two decades in a nutshell, benchmarks, and ongoing trends. *Communications of the ACM, 61*(5), 90–99. https://doi.org/10.1145/3129340

The full reference list is in the paper.

---

## AI use

Generative AI (Claude) was used to help write the code, search the literature, and draft documentation. All results were produced by running the code in this repository.
