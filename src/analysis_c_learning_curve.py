"""Analysis C: learning curve over the number of training USERS.

Model: logistic regression without text (the cheapest supervised model and the
best one, C = 0.3, hyperparameters fixed).  For every fold, the fold's training
users are subsampled by user (never by example) at fractions 0.10, 0.25, 0.50,
0.75, 1.00, with 5 random subsets per fraction (seeds 0-4).  The WHOLE pipeline
is refit on the subset: population priors / norms, every history feature (they
shrink toward the priors), the scaler and the classifier.  Val and test users are
unchanged; their features are rebuilt with the subset's priors, exactly as the
pipeline would do for a deployment trained on that many users.  Metrics are
pooled across the five folds, so one row = one (fraction, repeat) over all 169
test users.

Outputs
  results/learning_curve.csv        one row per (fraction, repeat)
  figures/fig8_learning_curve.png   mean train / test accuracy with +/- 1 std over repeats
"""
from __future__ import annotations

import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_utils import FIG_DIR, acc, auroc, ensure_dirs, fold_splits
from data import RESULTS_DIR, get_embeddings, get_long
from features import PopulationPriors, build_examples, participant_meta, scenario_meta, user_tables
from run_models import EVAL_KS, TRAIN_KS, fit_logreg, text_of

FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]
REPEATS = [0, 1, 2, 3, 4]
C = 0.3


def main():
    ensure_dirs()
    t0 = time.time()
    long, emb = get_long(), get_embeddings()
    tables, smeta, pmeta = user_tables(long), scenario_meta(long), participant_meta(long)
    splits = fold_splits(long)
    store = {}   # (frac, rep) -> {split: [(y, p, k)]}, n_users
    for fi, fit_pids, cal_pids, test_pids in splits:
        fit_pids = np.array(fit_pids)
        for frac in FRACTIONS:
            n = max(2, int(round(frac * len(fit_pids))))
            for rep in REPEATS:
                rng = np.random.default_rng(1000 * rep + fi)
                sub = list(rng.choice(fit_pids, size=n, replace=False)) if frac < 1 else list(fit_pids)
                priors = PopulationPriors(long[long.pid.isin(sub)])
                Xtr, mtr = build_examples(long, sub, priors, emb, TRAIN_KS, seed=100 + fi, draws_per_k=2,
                                          tables=tables, smeta=smeta, pmeta=pmeta, loo=True)
                Xca, mca = build_examples(long, cal_pids, priors, emb, EVAL_KS, seed=200 + fi, draws_per_k=1,
                                          tables=tables, smeta=smeta, pmeta=pmeta)
                Xte, mte = build_examples(long, test_pids, priors, emb, EVAL_KS, seed=300 + fi, draws_per_k=1,
                                          tables=tables, smeta=smeta, pmeta=pmeta)
                f = fit_logreg(Xtr, mtr, text_of(mtr, long), use_text=False, C=C)
                d = store.setdefault((frac, rep), {"n_users": [], "n_rows": []})
                d["n_users"].append(n); d["n_rows"].append(len(Xtr))
                for split, X, m in (("train", Xtr, mtr), ("val", Xca, mca), ("test", Xte, mte)):
                    d.setdefault(split, []).append((m.y.to_numpy(), f(X, None), m.k.to_numpy()))
            print(f"fold {fi}: fraction {frac:.2f} ({n} users) x {len(REPEATS)} repeats done "
                  f"[{time.time() - t0:.0f}s]", flush=True)

    rows = []
    for (frac, rep), d in store.items():
        r = {"fraction": frac, "repeat": rep, "n_train_users_per_fold": float(np.mean(d["n_users"])),
             "n_train_users_total": int(np.sum(d["n_users"])), "n_train_rows_per_fold": float(np.mean(d["n_rows"]))}
        for split in ("train", "val", "test"):
            y = np.concatenate([a for a, _, _ in d[split]]); p = np.concatenate([b for _, b, _ in d[split]])
            k = np.concatenate([c for _, _, c in d[split]]).astype(str)
            r[f"{split}_acc"] = acc(y, p)
            if split != "train":
                r[f"{split}_auroc"] = auroc(y, p)
            if split == "test":
                r["test_acc_k0"] = acc(y[k == "0"], p[k == "0"])
                r["test_acc_kall"] = acc(y[k == "all"], p[k == "all"])
        r["gap"] = r["train_acc"] - r["test_acc"]
        rows.append(r)
    D = pd.DataFrame(rows).sort_values(["fraction", "repeat"])
    out = os.path.join(RESULTS_DIR, "learning_curve.csv")
    D.to_csv(out, index=False)

    agg = D.groupby("fraction").agg(n_users=("n_train_users_per_fold", "mean"),
                                    train_acc=("train_acc", "mean"), train_sd=("train_acc", "std"),
                                    val_acc=("val_acc", "mean"), test_acc=("test_acc", "mean"), test_sd=("test_acc", "std"),
                                    test_auroc=("test_auroc", "mean"), test_k0=("test_acc_k0", "mean"),
                                    test_kall=("test_acc_kall", "mean"), gap=("gap", "mean")).reset_index()
    pd.set_option("display.width", 200)
    P = agg.copy()
    for c in ("train_acc", "train_sd", "val_acc", "test_acc", "test_sd", "test_k0", "test_kall", "gap"):
        P[c] = (100 * P[c]).round(2)
    P["test_auroc"] = P["test_auroc"].round(3)
    print("\nLearning curve, LogReg no text (accuracy %, mean over 5 repeats; sd over repeats; users = per fold)")
    print(P.to_string(index=False))
    last, prev = agg.iloc[-1], agg.iloc[-2]
    print(f"\nTest accuracy from {prev.n_users:.0f} to {last.n_users:.0f} training users per fold: "
          f"{100*prev.test_acc:.2f} -> {100*last.test_acc:.2f} ({100*(last.test_acc-prev.test_acc):+.2f} points). "
          f"Train-test gap: {100*agg.iloc[0].gap:.1f} points at {agg.iloc[0].n_users:.0f} users, "
          f"{100*last.gap:.1f} at {last.n_users:.0f}.")

    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.errorbar(agg.n_users, 100 * agg.train_acc, yerr=100 * agg.train_sd.fillna(0), marker="o", capsize=3,
                color="#9aa5b1", label="train (rows of the subsampled users)")
    ax.errorbar(agg.n_users, 100 * agg.test_acc, yerr=100 * agg.test_sd.fillna(0), marker="o", capsize=3,
                color="#1f77b4", label="test (all 169 held-out users, pooled over folds)")
    ax.plot(agg.n_users, 100 * agg.test_kall, ls="--", marker="s", ms=4, color="#1f77b4", alpha=0.6,
            label="test, k = all only")
    ax.plot(agg.n_users, 100 * agg.test_k0, ls=":", marker="^", ms=4, color="#1f77b4", alpha=0.6,
            label="test, k = 0 only")
    ax.set_xlabel("number of training users (per fold)")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Learning curve over training users\nlogistic regression, no text; mean of 5 user subsets, +/- 1 sd", fontsize=11)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fout = os.path.join(FIG_DIR, "fig8_learning_curve.png")
    fig.savefig(fout, dpi=160); plt.close(fig)
    print(f"wrote {out}\nwrote {fout}  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
