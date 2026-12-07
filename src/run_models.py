"""Train and evaluate the non-neural models with 5-fold cross-validation over
participants: every participant is a *test* user in exactly one fold, and the
supervised models never see a test user's decisions at training time.  Within
the test fold, every annotation of a test user is predicted once per history
size k, with history drawn from that same user's other scenarios.

Models
  always_yes / always_no   trivial baselines (as in Guo et al. 2026)
  pop_cell                 population YES-rate of the (g, i) cell          (training users)
  pop_sv                   population YES-rate of (scenario, variant)      (training users)
  user_cell                the user's own shrunk YES-rate on the same cell (history only)
  user_sim                 similarity-weighted YES-rate over the user's history (MiniLM cosine)
  user_cf                  collaborative filtering: YES-rate of *similar training users* on the
                           same (scenario, variant); similarity = kernel on 9-cell leniency profiles
  logreg                   logistic regression on structured + history + TF-IDF text
  logreg_cf                logreg + the collaborative-filtering feature
  logreg_nohist / _notext  ablations of logreg
  gbm                      histogram gradient boosting on structured + history + PCA(MiniLM) text,
                           number of trees chosen on the calibration users
  gbm_nohist / gbm_notext  ablations of gbm

Outputs results/preds_<model>.csv with columns pid, scenario_id, variant, k, y, p, fold, split.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from data import RESULTS_DIR, VARIANTS, get_embeddings, get_long
from features import PopulationPriors, build_examples, participant_meta, scenario_meta, user_tables

TRAIN_KS = [0, 1, 2, 4, 6, "all"]
EVAL_KS = [0, 1, 2, 4, 6, "all"]
N_FOLDS = 5
SEED = 13
PROF_COLS = [f"h_prof_{v}" for v in VARIANTS]


def make_folds(long, n_folds=N_FOLDS, seed=SEED):
    pids = np.array(sorted(long.pid.unique(), key=lambda p: int(p[1:])))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pids))
    folds = [[] for _ in range(n_folds)]
    for j, idx in enumerate(perm):
        folds[j % n_folds].append(pids[idx])
    return folds


def split_cal(train_pids, seed):
    """Hold out ~20% of training users as a calibration / validation set."""
    rng = np.random.default_rng(seed)
    p = np.array(train_pids)
    rng.shuffle(p)
    n_cal = max(1, int(round(0.2 * len(p))))
    return list(p[n_cal:]), list(p[:n_cal])


def text_of(meta, long):
    tm = long.drop_duplicates(["scenario_id", "variant"]).set_index(["scenario_id", "variant"])
    return [tm.loc[(s, v), "variant_text"] for s, v in zip(meta.scenario_id, meta.variant)]


def emb_matrix(meta, emb):
    return np.stack([emb[(s, v)] for s, v in zip(meta.scenario_id, meta.variant)])


# ---------------------------------------------------------------- collaborative filtering
class CollabFilter:
    """For a target (user u, scenario s, variant v) with history profile prof_u (9 shrunk
    YES-rates), predict the kernel-weighted YES-rate of training users u' != u who rated s,
    where the weight is exp(-||prof_u - prof_u'||^2 / (2 bw^2)) and prof_u' is u''s profile
    on all of their scenarios *except* s.  Shrunk toward the population (s, v) prior."""

    def __init__(self, long, fit_pids, priors, bw=0.35, shrink=2.0):
        self.bw, self.shrink, self.priors = bw, shrink, priors
        tables = user_tables(long[long.pid.isin(fit_pids)])
        self.raters = {}  # scenario -> list of (pid, profile_excluding_s (9,), labels (9,))
        for pid, scen in tables.items():
            sids = list(scen)
            Y = np.stack([scen[s] for s in sids])
            for j, s in enumerate(sids):
                others = np.delete(Y, j, axis=0)
                prof = (others.sum(axis=0) + np.array([priors.p_cell[v] for v in VARIANTS])) / (len(others) + 1)
                self.raters.setdefault(s, []).append((pid, prof, Y[j]))
        for s in self.raters:
            pids_, profs, labs = zip(*self.raters[s])
            self.raters[s] = (np.array(pids_), np.stack(profs), np.stack(labs))

    def predict(self, X, meta):
        out = np.zeros(len(X))
        P = X[PROF_COLS].to_numpy()
        for (pid, s), idx in meta.groupby(["pid", "scenario_id"]).indices.items():
            # all rows of this (pid, s) share k/draw groups; handle per row (profiles differ by draw)
            if s not in self.raters:
                out[idx] = [self.priors.sv(s, v) for v in meta.variant.to_numpy()[idx]]
                continue
            pids_, profs, labs = self.raters[s]
            keep = pids_ != pid
            profs_, labs_ = profs[keep], labs[keep]
            vcol = np.array([VARIANTS.index(v) for v in meta.variant.to_numpy()[idx]])
            for r, vi in zip(idx, vcol):
                d2 = ((profs_ - P[r]) ** 2).sum(axis=1)
                w = np.exp(-d2 / (2 * self.bw ** 2))
                prior = self.priors.sv(s, VARIANTS[vi])
                out[r] = (np.dot(w, labs_[:, vi]) + self.shrink * prior) / (w.sum() + self.shrink)
        return out


def pick_bandwidth(long, fit_pids, priors, Xca, mca):
    best = None
    for bw in (0.15, 0.25, 0.35, 0.5, 0.8):
        cf = CollabFilter(long, fit_pids, priors, bw=bw)
        p = cf.predict(Xca, mca)
        ll = log_loss(mca.y, np.clip(p, 1e-6, 1 - 1e-6))
        if best is None or ll < best[0]:
            best = (ll, bw, cf)
    return best[1], best[2]


# ---------------------------------------------------------------- learners
def fit_logreg(Xtr, mtr, texts_tr, use_text=True, C=0.3):
    sc = StandardScaler().fit(Xtr)
    parts = [csr_matrix(sc.transform(Xtr))]
    tf = None
    if use_text:
        tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=20000)
        parts.append(tf.fit_transform(texts_tr))
    clf = LogisticRegression(C=C, max_iter=3000).fit(hstack(parts).tocsr(), mtr.y)

    def predict(X, texts):
        parts = [csr_matrix(sc.transform(X))]
        if tf is not None:
            parts.append(tf.transform(texts))
        return clf.predict_proba(hstack(parts).tocsr())[:, 1]
    return predict


def fit_gbm(Atr, ytr, Aca, yca, max_iter=500):
    clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=max_iter, max_depth=4,
                                         max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=5.0,
                                         early_stopping=False, random_state=SEED)
    clf.fit(Atr, ytr)
    # choose the number of trees on the *calibration users* (no user overlap with training)
    best_n, best_ll = max_iter, np.inf
    for n, pr in enumerate(clf.staged_predict_proba(Aca), start=1):
        if n % 10 == 0 or n == max_iter:
            ll = log_loss(yca, pr[:, 1])
            if ll < best_ll:
                best_ll, best_n = ll, n
    clf2 = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=best_n, max_depth=4,
                                          max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=5.0,
                                          early_stopping=False, random_state=SEED)
    clf2.fit(Atr, ytr)
    return clf2, best_n


def run(models, out_dir=RESULTS_DIR):
    os.makedirs(out_dir, exist_ok=True)
    long = get_long()
    emb = get_embeddings()
    tables, smeta, pmeta = user_tables(long), scenario_meta(long), participant_meta(long)
    folds = make_folds(long)
    preds = {m: [] for m in models}
    hcols = None
    for fi, test_pids in enumerate(folds):
        t0 = time.time()
        train_all = [p for f in folds if f is not test_pids for p in f]
        fit_pids, cal_pids = split_cal(train_all, SEED + fi)
        priors = PopulationPriors(long[long.pid.isin(fit_pids)])
        Xtr, mtr = build_examples(long, fit_pids, priors, emb, TRAIN_KS, seed=100 + fi, draws_per_k=2,
                                  tables=tables, smeta=smeta, pmeta=pmeta, loo=True)
        Xca, mca = build_examples(long, cal_pids, priors, emb, EVAL_KS, seed=200 + fi, draws_per_k=1,
                                  tables=tables, smeta=smeta, pmeta=pmeta)
        Xte, mte = build_examples(long, test_pids, priors, emb, EVAL_KS, seed=300 + fi, draws_per_k=1,
                                  tables=tables, smeta=smeta, pmeta=pmeta)
        hcols = [c for c in Xtr.columns if c.startswith("h_")]
        nohist = [c for c in Xtr.columns if c not in hcols]
        Ttr, Tca, Tte = (text_of(m, long) for m in (mtr, mca, mte))
        splits = (("cal", Xca, mca, Tca), ("test", Xte, mte, Tte))
        print(f"fold {fi}: train {len(Xtr)} rows, cal {len(Xca)}, test {len(Xte)}  "
              f"[{time.time() - t0:.0f}s features]", flush=True)

        def emit(name, fn):
            for split, X, m, T in splits:
                preds[name].append(m.assign(fold=fi, split=split, p=fn(X, m, T)))

        if "always_yes" in models: emit("always_yes", lambda X, m, T: np.ones(len(X)))
        if "always_no" in models: emit("always_no", lambda X, m, T: np.zeros(len(X)))
        if "pop_cell" in models: emit("pop_cell", lambda X, m, T: X["pop_cell"].to_numpy())
        if "pop_sv" in models: emit("pop_sv", lambda X, m, T: X["pop_sv"].to_numpy())
        if "user_cell" in models: emit("user_cell", lambda X, m, T: X["h_cell"].to_numpy())
        if "user_sim" in models: emit("user_sim", lambda X, m, T: X["h_sim"].to_numpy())

        need_cf = any(m in models for m in ("user_cf", "logreg_cf"))
        if need_cf:
            bw, cf = pick_bandwidth(long, fit_pids, priors, Xca, mca)
            cf_tr, cf_ca, cf_te = cf.predict(Xtr, mtr), cf.predict(Xca, mca), cf.predict(Xte, mte)
            cf_of = {"cal": cf_ca, "test": cf_te}
            print(f"  collaborative filter bw={bw} [{time.time() - t0:.0f}s]", flush=True)
            if "user_cf" in models:
                preds["user_cf"].append(mca.assign(fold=fi, split="cal", p=cf_ca))
                preds["user_cf"].append(mte.assign(fold=fi, split="test", p=cf_te))

        if "logreg" in models:
            f = fit_logreg(Xtr, mtr, Ttr, use_text=True)
            emit("logreg", lambda X, m, T: f(X, T))
            print(f"  logreg done [{time.time() - t0:.0f}s]", flush=True)
        if "logreg_nohist" in models:
            f = fit_logreg(Xtr[nohist], mtr, Ttr, use_text=True)
            emit("logreg_nohist", lambda X, m, T: f(X[nohist], T))
        if "logreg_notext" in models:
            f = fit_logreg(Xtr, mtr, Ttr, use_text=False)
            emit("logreg_notext", lambda X, m, T: f(X, T))
        if "logreg_cf" in models:
            Xtr2 = Xtr.assign(cf=cf_tr, cf_dev=cf_tr - Xtr["pop_sv"])
            f = fit_logreg(Xtr2, mtr, Ttr, use_text=True)
            for split, X, m, T in splits:
                X2 = X.assign(cf=cf_of[split], cf_dev=cf_of[split] - X["pop_sv"])
                preds["logreg_cf"].append(m.assign(fold=fi, split=split, p=f(X2, T)))
            print(f"  logreg_cf done [{time.time() - t0:.0f}s]", flush=True)

        if any(m in models for m in ("gbm", "gbm_nohist", "gbm_notext")):
            uniq = np.stack(list(emb.values()))
            pca = PCA(n_components=24, random_state=SEED).fit(uniq)
            Z = {"train": pca.transform(emb_matrix(mtr, emb)), "cal": pca.transform(emb_matrix(mca, emb)),
                 "test": pca.transform(emb_matrix(mte, emb))}
            def gbm_variant(name, cols, use_emb):
                A = np.hstack([Xtr[cols].to_numpy()] + ([Z["train"]] if use_emb else []))
                B = np.hstack([Xca[cols].to_numpy()] + ([Z["cal"]] if use_emb else []))
                clf, n = fit_gbm(A, mtr.y, B, mca.y)
                for split, X, m, T in splits:
                    M = np.hstack([X[cols].to_numpy()] + ([Z[split]] if use_emb else []))
                    preds[name].append(m.assign(fold=fi, split=split, p=clf.predict_proba(M)[:, 1]))
                print(f"  {name} done ({n} trees) [{time.time() - t0:.0f}s]", flush=True)
            allc = list(Xtr.columns)
            if "gbm" in models: gbm_variant("gbm", allc, True)
            if "gbm_nohist" in models: gbm_variant("gbm_nohist", nohist, True)
            if "gbm_notext" in models: gbm_variant("gbm_notext", allc, False)

    for m, parts in preds.items():
        df = pd.concat(parts, ignore_index=True)
        df.to_csv(os.path.join(out_dir, f"preds_{m}.csv"), index=False)
        te = df[(df.split == "test") & (df.k == "all")]
        acc = ((te.p >= 0.5).astype(int) == te.y).mean()
        print(f"{m:14s} test acc (k=all): {acc:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["always_yes", "always_no", "pop_cell", "pop_sv", "user_cell", "user_sim", "user_cf",
                             "logreg", "logreg_nohist", "logreg_notext", "logreg_cf",
                             "gbm", "gbm_nohist", "gbm_notext"])
    args = ap.parse_args()
    run(args.models)
