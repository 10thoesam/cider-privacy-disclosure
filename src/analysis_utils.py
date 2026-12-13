"""Shared helpers for the analysis scripts (analysis_a_atypicality.py,
analysis_b_fit_diagnostic.py, analysis_c_learning_curve.py).

The main pipeline (run_models.py) uses 5-fold cross-validation over participants:
  * test users   = one fold (make_folds, seed 13);
  * val users    = 20% of the remaining users (split_cal, seed 13 + fold), called
                   "cal" in the prediction files;
  * train users  = the other 80%, the only users any model is fit on.
All three sets are user-disjoint within a fold, and every user is a test user in
exactly one fold.  These helpers rebuild that split and load the saved predictions.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from data import RESULTS_DIR, ROOT, get_long
from run_models import SEED, make_folds, split_cal

FIG_DIR = os.path.join(ROOT, "figures")
LOG_DIR = os.path.join(ROOT, "logs")

MODEL_LABEL = {
    "always_yes": "Always YES", "always_no": "Always NO",
    "pop_cell": "Population prior (cell)", "pop_sv": "Population prior (scenario x variant)",
    "user_cell": "User history: same cell", "user_sim": "User history: similarity-weighted",
    "user_cf": "Collaborative filtering",
    "logreg_nohist": "LogReg, no history", "logreg_notext": "LogReg, no text",
    "logreg": "LogReg + text", "logreg_cf": "LogReg + collab",
    "gbm_nohist": "GBM, no history", "gbm_notext": "GBM, no text", "gbm": "GBM + embeddings",
    "transformer": "DistilRoBERTa hybrid", "roberta": "RoBERTa-base hybrid",
}


def fold_splits(long=None):
    """Return a list of (fold, train_pids, val_pids, test_pids), identical to run_models.run."""
    long = long if long is not None else get_long()
    folds = make_folds(long)
    out = []
    for fi, test_pids in enumerate(folds):
        train_all = [p for f in folds if f is not test_pids for p in f]
        fit_pids, cal_pids = split_cal(train_all, SEED + fi)
        out.append((fi, list(fit_pids), list(cal_pids), list(test_pids)))
    return out


# models left out of every analysis and report (their prediction files stay in results/)
EXCLUDE = {"gbm", "gbm_nohist", "gbm_notext"}


def available_models():
    return sorted(f[6:-4] for f in os.listdir(RESULTS_DIR)
                  if f.startswith("preds_") and f.endswith(".csv") and f[6:-4] not in EXCLUDE)


def load_preds(model, split=None):
    df = pd.read_csv(os.path.join(RESULTS_DIR, f"preds_{model}.csv"), dtype={"k": str, "variant": str})
    if split is not None:
        df = df[df.split == split]
    return df


def acc(y, p, thr=0.5):
    return float(((np.asarray(p) >= thr).astype(int) == np.asarray(y)).mean())


def auroc(y, p):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def ensure_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
