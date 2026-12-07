# Supervised Prediction of Individual Privacy Disclosure Preferences

CS 6120 Natural Language Processing, Fall 2026. Final project code for
*Huang, Zihao; Shrestha, Tenzin; Jayakumar, Nipun*.

We ask whether **supervised NLP models** can learn a person's privacy
disclosure preferences from a *small* history of their earlier decisions
(RQ1), and whether **calibration + selective classification** can cut the
false-positive predictions ("the model says the user would share, but they
would not") that in-context LLM prompting leaves behind (RQ2).

Data: **CIDER** (Guo et al., 2026), 14,850 YES/NO disclosure annotations from
169 participants, 60 scenarios x 9 message variants (3 granularity levels x
3 identifiability levels). MIT license, https://huggingface.co/datasets/peach-lab/CIDER

## Layout

```
data/                 scenarios.jsonl, user_ratings.jsonl  (downloaded from Hugging Face)
src/data.py           long table (one row per annotation) + MiniLM sentence embeddings
src/features.py       target-context, population-prior and *history* features; history size k
src/run_models.py     trivial baselines, history-only predictors, logistic regression, gradient boosting
src/train_transformer.py  fine-tuned DistilRoBERTa / RoBERTa-base + history-feature head ("hybrid")
src/evaluate.py       accuracy / F1 / FPR / FNR / AUROC / Brier / ECE, temperature scaling,
                      risk-coverage and false-positive-coverage curves, all figures
src/analysis_a_atypicality.py     error analysis by user atypicality (population norm vs. history)
src/analysis_b_fit_diagnostic.py  train / val / test fit over a C grid and feature subsets
src/analysis_c_learning_curve.py  learning curve over the number of training users
src/analysis_utils.py             shared helpers (fold reconstruction, prediction loading)
results/              preds_<model>.csv, metrics.csv, calibration.csv, selective*.csv, figures/,
                      error_user_atypicality*.csv, diagnostic_fit.csv, learning_curve.csv
figures/              fig6_atypicality.png, fig8_learning_curve.png (analysis figures)
logs/                 printed summaries of the analysis scripts
report/               final paper: final_report.{pdf,docx,md,tex}; final_report_latex.zip is a
                      self-contained LaTeX bundle (tex + figures) for Overleaf; compile with tectonic or pdflatex
slides/               presentation
```

## Reproduce

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data && cd data \
  && curl -sLO https://huggingface.co/datasets/peach-lab/CIDER/resolve/main/data/scenarios.jsonl \
  && curl -sLO https://huggingface.co/datasets/peach-lab/CIDER/resolve/main/data/user_ratings.jsonl && cd ..
.venv/bin/python src/data.py              # builds cache/long.parquet and cache/variant_emb.npz
.venv/bin/python src/run_models.py        # ~5 min on a laptop
.venv/bin/python src/train_transformer.py --epochs 2                                   # DistilRoBERTa, ~70 min on an Apple-silicon GPU (MPS)
.venv/bin/python src/train_transformer.py --epochs 2 --model roberta-base --out roberta # RoBERTa-base, ~2.5 h
.venv/bin/python src/evaluate.py          # tables + figures into results/
.venv/bin/python src/analysis_a_atypicality.py     # < 1 min, uses the saved predictions
.venv/bin/python src/analysis_b_fit_diagnostic.py  # ~8 min, refits logreg (C grid) and GBM per fold
.venv/bin/python src/analysis_c_learning_curve.py  # ~10 min, 125 refits of logreg no-text
```

## Evaluation protocol

* **5-fold cross-validation over participants.** Every participant is a test
  user in exactly one fold. Models are fit on the other users only, with 20% of
  those held out as *calibration* users (epoch selection, temperature scaling).
* **Leave-one-scenario-out within a user.** For a test user, each of their
  ~10 scenarios is the *target* in turn; the history is a random subset of
  size k of their *other* scenarios (k in {0, 1, 2, 4, 6, all}). Training
  examples are built the same way, so a single model serves every k.
* **Metrics** follow Guo et al.: per-prediction accuracy (also averaged per
  user), plus F1, false-positive and false-negative rates, AUROC, Brier score,
  expected calibration error (15 bins), negative log-likelihood, and
  risk-coverage curves for selective classification.
