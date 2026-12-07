"""Analysis B, diagnostic 1: train vs val vs test fit (over- or underfitting?).

For every fold the models are refit exactly as in run_models.py (same training
rows, same seeds), then applied to the training rows, the validation ("cal")
users and the test users with a 0.5 threshold.  Predictions are pooled across
the five folds before computing accuracy and AUROC, so "test" covers every user
once and "train"/"val" cover every user four times / once.

Logistic regression is refit over a regularization grid and four feature
subsets; gradient boosting is refit as-is (trees chosen on the val users); the
two fine-tuned transformers are read from their saved predictions (val and test
only, no training-set predictions were saved and refitting takes hours).

Rows are pooled over all history sizes k (the same mixture the models were
trained on); the test accuracy at k = all is added as an extra column.

Output: results/diagnostic_fit.csv
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from analysis_utils import acc, auroc, ensure_dirs, fold_splits, load_preds
from data import RESULTS_DIR, get_embeddings, get_long
from features import PopulationPriors, build_examples, participant_meta, scenario_meta, user_tables
from run_models import EVAL_KS, SEED, TRAIN_KS, emb_matrix, fit_gbm, fit_logreg, text_of
from sklearn.decomposition import PCA

C_GRID = [0.01, 0.1, 0.3, 1.0, 10.0, 100.0]
FEATURE_SETS = ["all", "no_text", "no_hist", "hist_only"]


def main():
    ensure_dirs()
    t0 = time.time()
    long, emb = get_long(), get_embeddings()
    tables, smeta, pmeta = user_tables(long), scenario_meta(long), participant_meta(long)
    store = {}   # (model, features, C) -> {split: [(y, p, k)]}
    nfeat = {}

    def put(key, split, m, p):
        store.setdefault(key, {}).setdefault(split, []).append((m.y.to_numpy(), np.asarray(p), m.k.to_numpy()))

    for fi, fit_pids, cal_pids, test_pids in fold_splits(long):
        priors = PopulationPriors(long[long.pid.isin(fit_pids)])
        Xtr, mtr = build_examples(long, fit_pids, priors, emb, TRAIN_KS, seed=100 + fi, draws_per_k=2,
                                  tables=tables, smeta=smeta, pmeta=pmeta, loo=True)
        Xca, mca = build_examples(long, cal_pids, priors, emb, EVAL_KS, seed=200 + fi, draws_per_k=1,
                                  tables=tables, smeta=smeta, pmeta=pmeta)
        Xte, mte = build_examples(long, test_pids, priors, emb, EVAL_KS, seed=300 + fi, draws_per_k=1,
                                  tables=tables, smeta=smeta, pmeta=pmeta)
        Ttr, Tca, Tte = (text_of(m, long) for m in (mtr, mca, mte))
        hcols = [c for c in Xtr.columns if c.startswith("h_")]
        nohist = [c for c in Xtr.columns if c not in hcols]
        cols_of = {"all": list(Xtr.columns), "no_text": list(Xtr.columns), "no_hist": nohist, "hist_only": hcols}
        text_of_set = {"all": True, "no_text": False, "no_hist": True, "hist_only": False}
        splits = (("train", Xtr, mtr, Ttr), ("val", Xca, mca, Tca), ("test", Xte, mte, Tte))
        print(f"fold {fi}: train {len(Xtr)} rows / {len(fit_pids)} users, val {len(cal_pids)} users, "
              f"test {len(test_pids)} users [{time.time() - t0:.0f}s]", flush=True)

        for fs in FEATURE_SETS:
            cols, use_text = cols_of[fs], text_of_set[fs]
            for C in C_GRID:
                f = fit_logreg(Xtr[cols], mtr, Ttr, use_text=use_text, C=C)
                for split, X, m, T in splits:
                    put(("logreg", fs, C), split, m, f(X[cols], T))
                if ("logreg", fs) not in nfeat:
                    n_text = 0
                    if use_text:
                        from sklearn.feature_extraction.text import TfidfVectorizer
                        n_text = len(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                                     max_features=20000).fit(Ttr).vocabulary_)
                    nfeat[("logreg", fs)] = len(cols) + n_text
            print(f"  logreg {fs} x {len(C_GRID)} C values done [{time.time() - t0:.0f}s]", flush=True)

        # gradient boosting as-is (two variants)
        uniq = np.stack(list(emb.values()))
        pca = PCA(n_components=24, random_state=SEED).fit(uniq)
        Z = {"train": pca.transform(emb_matrix(mtr, emb)), "val": pca.transform(emb_matrix(mca, emb)),
             "test": pca.transform(emb_matrix(mte, emb))}
        for name, use_emb in (("gbm", True), ("gbm_notext", False)):
            A = np.hstack([Xtr.to_numpy()] + ([Z["train"]] if use_emb else []))
            B = np.hstack([Xca.to_numpy()] + ([Z["val"]] if use_emb else []))
            clf, n = fit_gbm(A, mtr.y, B, mca.y)
            for split, X, m, T in splits:
                M = np.hstack([X.to_numpy()] + ([Z[split]] if use_emb else []))
                put((name, "all" if use_emb else "no_text", np.nan), split, m, clf.predict_proba(M)[:, 1])
            nfeat[(name, "all" if use_emb else "no_text")] = A.shape[1]
            print(f"  {name} done ({n} trees) [{time.time() - t0:.0f}s]", flush=True)

    # transformers from saved predictions (no train predictions available)
    for name in ("transformer", "roberta"):
        path = os.path.join(RESULTS_DIR, f"preds_{name}.csv")
        if not os.path.exists(path):
            continue
        df = load_preds(name)
        for split, tag in (("val", "cal"), ("test", "test")):
            m = df[df.split == tag]
            put((name, "all", np.nan), split, m, m.p.to_numpy())
        nfeat[(name, "all")] = np.nan

    rows = []
    for (model, fs, C), d in store.items():
        r = {"model": model, "features": fs, "n_features": nfeat.get((model, fs), np.nan), "C": C}
        for split in ("train", "val", "test"):
            if split not in d:
                r[f"{split}_acc"] = r[f"{split}_auroc"] = np.nan
                continue
            y = np.concatenate([a for a, _, _ in d[split]]); p = np.concatenate([b for _, b, _ in d[split]])
            k = np.concatenate([c for _, _, c in d[split]]).astype(str)
            r[f"{split}_acc"], r[f"{split}_auroc"] = acc(y, p), auroc(y, p)
            if split == "test":
                r["test_acc_k_all"] = acc(y[k == "all"], p[k == "all"])
        r["gap"] = r["train_acc"] - r["test_acc"]
        rows.append(r)
    D = pd.DataFrame(rows)
    out = os.path.join(RESULTS_DIR, "diagnostic_fit.csv")
    D.to_csv(out, index=False)

    pd.set_option("display.width", 220)
    P = D.copy()
    for c in ("train_acc", "val_acc", "test_acc", "test_acc_k_all", "gap"):
        P[c] = (100 * P[c]).round(1)
    for c in ("train_auroc", "val_auroc", "test_auroc"):
        P[c] = P[c].round(3)
    print("\nTrain / val / test fit (accuracy in %, pooled over folds and history sizes)")
    print(P.to_string(index=False))

    # interpretation
    lr = D[(D.model == "logreg") & (D.features == "all")].sort_values("C")
    weak = lr.iloc[-1]; used = lr[lr.C == 0.3].iloc[0]
    print("\nInterpretation rule: train >> val/test = overfitting (more data or regularization would help); "
          "train ~= val/test and train stays low even with weak regularization = underfitting / information-limited "
          "(better features, not a bigger model).")
    print(f"LogReg all features, C = 0.3 (the model used): train {100*used.train_acc:.1f}, val {100*used.val_acc:.1f}, "
          f"test {100*used.test_acc:.1f}, gap {100*used.gap:.1f} points.")
    print(f"LogReg all features, weakest regularization C = {weak.C:g}: train {100*weak.train_acc:.1f}, "
          f"test {100*weak.test_acc:.1f}, gap {100*weak.gap:.1f} points.")
    print(f"wrote {out}  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
