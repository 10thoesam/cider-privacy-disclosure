"""Evaluation: predictive performance (RQ1), calibration and selective
classification (RQ2), figures and summary tables.

Reads results/preds_<model>.csv (written by run_models.py / train_transformer.py)
and writes
  results/metrics.csv          one row per (model, k): acc, user-macro acc, F1, FPR, FNR, AUROC, Brier, ECE, NLL
  results/calibration.csv      ECE / Brier / NLL before and after temperature scaling (fit on the cal users)
  results/selective.csv        risk-coverage curves and FP-focused selective metrics
  results/per_variant.csv      accuracy / FP / FN per (g, i) cell for selected models
  results/figures/*.png
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

from data import RESULTS_DIR, VARIANTS

FIG = os.path.join(RESULTS_DIR, "figures")
EPS = 1e-6
SHORT = {
    "always_yes": "Always\nYES", "always_no": "Always NO", "pop_cell": "Pop. prior\n(cell)", "pop_sv": "Pop. prior\n(scen x var)",
    "user_cell": "User hist.\nsame cell", "user_sim": "User hist.\nsimilarity", "user_cf": "Collab.\nfiltering",
    "logreg": "LogReg\n+text", "logreg_nohist": "LogReg\nno history", "logreg_notext": "LogReg\nno text",
    "logreg_cf": "LogReg\n+collab", "gbm_nohist": "GBM\nno history", "gbm_notext": "GBM\nno text", "gbm": "GBM\n+text",
    "transformer": "Distil-\nRoBERTa", "roberta": "RoBERTa\nbase",
}
MODEL_LABELS = {
    "always_yes": "Always YES", "always_no": "Always NO",
    "pop_cell": "Population prior (cell)", "pop_sv": "Population prior (scenario x variant)",
    "user_cell": "User history: same cell", "user_sim": "User history: similarity-weighted",
    "user_cf": "Collaborative filtering (similar users)",
    "logreg": "Logistic regression (TF-IDF + history)",
    "logreg_nohist": "Logistic regression (no history)", "logreg_notext": "Logistic regression (history, no text)",
    "logreg_cf": "Logistic regression + collaborative feature",
    "gbm_notext": "Gradient boosting (no text)", "gbm_nohist": "Gradient boosting (no history)",
    "gbm": "Gradient boosting (MiniLM + history)",
    "transformer": "DistilRoBERTa hybrid (fine-tuned)", "roberta": "RoBERTa-base hybrid (fine-tuned)",
}
# Reference LLM numbers from Guo et al. (2026), Table 1 (accuracy %, history with full context)
LLM_REF = {
    "GPT-5.4 (medium)": {0: 61.87, 4: 71.07, 6: 72.45},
    "Claude Sonnet 4.6": {0: 60.57, 4: 70.91, 6: 71.98},
    "DeepSeek-V3.2": {0: 60.85, 4: 67.32, 6: 68.10},
    "Llama 4 Maverick": {0: 58.70, 4: 66.05, 6: 68.29},
    "Qwen3-8B": {0: 54.91, 4: 61.41, 6: 60.39},
    "Llama 3.1 8B": {0: 54.34, 4: 56.94, 6: 57.77},
}
K_ORDER = ["0", "1", "2", "4", "6", "all"]


# models left out of the report (their prediction files stay in results/)
EXCLUDE = {"gbm", "gbm_nohist", "gbm_notext"}


def load_preds():
    out = {}
    for f in sorted(os.listdir(RESULTS_DIR)):
        if f.startswith("preds_") and f.endswith(".csv"):
            name = f[len("preds_"):-4]
            if name in EXCLUDE:
                continue
            df = pd.read_csv(os.path.join(RESULTS_DIR, f), dtype={"k": str})
            out[name] = df
    return out


def ece(y, p, n_bins=15):
    bins = np.linspace(0, 1, n_bins + 1)
    conf = np.where(p >= 0.5, p, 1 - p)
    pred = (p >= 0.5).astype(int)
    acc = (pred == y).astype(float)
    idx = np.clip(np.digitize(conf, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e


def nll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def basic_metrics(df):
    y = df.y.to_numpy()
    p = np.clip(df.p.to_numpy(), 0, 1)
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    acc = (pred == y).mean()
    user_acc = df.assign(c=(pred == y)).groupby("pid").c.mean().mean()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, EPS)
    try:
        auc = roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5
    except ValueError:
        auc = float("nan")
    return {"n": len(y), "acc": acc, "user_acc": user_acc, "f1": f1, "precision": prec, "recall": rec,
            "fpr": fp / max(fp + tn, 1), "fnr": fn / max(fn + tp, 1), "fp": fp, "fn": fn,
            "auroc": auc, "brier": np.mean((p - y) ** 2), "ece": ece(y, p), "nll": nll(y, p)}


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_temperature(y, p):
    z = logit(p)
    def obj(T):
        q = 1 / (1 + np.exp(-z / T))
        return nll(y, q)
    r = minimize_scalar(obj, bounds=(0.05, 20), method="bounded")
    return float(r.x)


def apply_temperature(p, T):
    return 1 / (1 + np.exp(-logit(p) / T))


def selective_curve(y, p, coverages):
    """Risk (error rate) at each coverage when abstaining on least-confident predictions."""
    conf = np.where(p >= 0.5, p, 1 - p)
    pred = (p >= 0.5).astype(int)
    err = (pred != y).astype(float)
    order = np.argsort(-conf, kind="stable")
    rows = []
    for c in coverages:
        n = max(1, int(round(c * len(y))))
        sel = order[:n]
        rows.append({"coverage": c, "risk": err[sel].mean(), "threshold": conf[order[n - 1]]})
    return pd.DataFrame(rows)


def fp_selective_curve(y, p, coverages):
    """Selective *positive* prediction: keep only the most confident YES predictions.

    coverage = fraction of originally-predicted-YES items we still accept;
    fdr = share of accepted YES predictions that are wrong (true answer NO);
    fp_kept = number of false positives still made; fp_total = at full coverage.
    """
    pred_pos = p >= 0.5
    yp, pp = y[pred_pos], p[pred_pos]
    order = np.argsort(-pp, kind="stable")
    fp_total = int((yp == 0).sum())
    rows = []
    for c in coverages:
        n = max(1, int(round(c * len(yp))))
        sel = order[:n]
        fp_kept = int((yp[sel] == 0).sum())
        rows.append({"coverage": c, "fdr": fp_kept / n, "fp_kept": fp_kept, "fp_total": fp_total,
                     "fp_reduction": 1 - fp_kept / max(fp_total, 1), "yes_recall": (yp[sel] == 1).sum() / max((y == 1).sum(), 1),
                     "threshold": pp[order[n - 1]]})
    return pd.DataFrame(rows)


def main():
    os.makedirs(FIG, exist_ok=True)
    preds = load_preds()
    print("models:", list(preds))

    # ---------------- RQ1: metrics per model / k ----------------
    rows = []
    for m, df in preds.items():
        te = df[df.split == "test"]
        for k, g in te.groupby("k"):
            r = basic_metrics(g)
            r.update({"model": m, "k": k, "k_eff_mean": g.k_eff.mean()})
            rows.append(r)
    metrics = pd.DataFrame(rows)
    metrics["k"] = pd.Categorical(metrics.k, K_ORDER)
    metrics = metrics.sort_values(["model", "k"])
    metrics.to_csv(os.path.join(RESULTS_DIR, "metrics.csv"), index=False)

    # per-fold accuracy for std (k=all)
    fold_rows = []
    for m, df in preds.items():
        te = df[(df.split == "test") & (df.k == "all")]
        for f, g in te.groupby("fold"):
            fold_rows.append({"model": m, "fold": f, "acc": ((g.p >= 0.5).astype(int) == g.y).mean()})
    folds = pd.DataFrame(fold_rows)
    fold_summary = folds.groupby("model").acc.agg(["mean", "std"]).reset_index()
    fold_summary.to_csv(os.path.join(RESULTS_DIR, "fold_accuracy.csv"), index=False)

    # paired per-user comparison (k=all): best model vs no-history GBM and vs user_sim
    if "logreg_notext" in preds and "logreg_nohist" in preds:
        from scipy.stats import wilcoxon
        a = preds["logreg_notext"]; b = preds["logreg_nohist"]
        a = a[(a.split == "test") & (a.k == "all")]; b = b[(b.split == "test") & (b.k == "all")]
        ua = a.assign(c=((a.p >= 0.5).astype(int) == a.y)).groupby("pid").c.mean()
        ub = b.assign(c=((b.p >= 0.5).astype(int) == b.y)).groupby("pid").c.mean()
        stat = wilcoxon(ua, ub)
        with open(os.path.join(RESULTS_DIR, "paired_test_best_vs_nohist.json"), "w") as fh:
            json.dump({"mean_user_acc_best": float(ua.mean()), "mean_user_acc_nohist": float(ub.mean()),
                       "wilcoxon_stat": float(stat.statistic), "p_value": float(stat.pvalue),
                       "users_improved": int((ua > ub).sum()), "users_worse": int((ua < ub).sum())}, fh, indent=2)

    # ---------------- RQ2: calibration ----------------
    cal_rows, rel_data = [], {}
    prob_models = [m for m in preds if m not in ("always_yes", "always_no")]
    for m in prob_models:
        df = preds[m]
        for k in ["0", "6", "all"]:
            te = df[(df.split == "test") & (df.k == k)]
            ca = df[(df.split == "cal") & (df.k == k)]
            if len(te) == 0 or len(ca) == 0:
                continue
            # temperature fitted per fold on that fold's calibration users
            p_ts = np.zeros(len(te))
            Ts = []
            for f in sorted(te.fold.unique()):
                cf = ca[ca.fold == f]
                T = fit_temperature(cf.y.to_numpy(), cf.p.to_numpy())
                Ts.append(T)
                mask = (te.fold == f).to_numpy()
                p_ts[mask] = apply_temperature(te.p.to_numpy()[mask], T)
            y = te.y.to_numpy()
            before = basic_metrics(te)
            after = basic_metrics(te.assign(p=p_ts))
            cal_rows.append({"model": m, "k": k, "T_mean": np.mean(Ts),
                             "ece_before": before["ece"], "ece_after": after["ece"],
                             "brier_before": before["brier"], "brier_after": after["brier"],
                             "nll_before": before["nll"], "nll_after": after["nll"],
                             "acc_before": before["acc"], "acc_after": after["acc"]})
            if k == "all":
                rel_data[m] = (y, te.p.to_numpy(), p_ts)
    calib = pd.DataFrame(cal_rows)
    calib.to_csv(os.path.join(RESULTS_DIR, "calibration.csv"), index=False)

    # ---------------- RQ2: selective classification ----------------
    coverages = np.round(np.arange(0.1, 1.0001, 0.05), 2)
    sel_rows, fp_rows = [], []
    for m in prob_models:
        if m not in rel_data:
            continue
        y, p_raw, p_ts = rel_data[m]
        for label, p in (("raw", p_raw), ("temp_scaled", p_ts)):
            sc = selective_curve(y, p, coverages).assign(model=m, probs=label)
            sel_rows.append(sc)
            fc = fp_selective_curve(y, p, coverages).assign(model=m, probs=label)
            fp_rows.append(fc)
    selective = pd.concat(sel_rows, ignore_index=True)
    selective.to_csv(os.path.join(RESULTS_DIR, "selective.csv"), index=False)
    fpsel = pd.concat(fp_rows, ignore_index=True)
    fpsel.to_csv(os.path.join(RESULTS_DIR, "selective_fp.csv"), index=False)
    # area under risk-coverage curve
    aurc = selective[selective.probs == "temp_scaled"].groupby("model").apply(
        lambda d: np.trapezoid(d.risk, d.coverage) / (d.coverage.max() - d.coverage.min())).rename("aurc").reset_index()
    aurc.to_csv(os.path.join(RESULTS_DIR, "aurc.csv"), index=False)

    # ---------------- per-variant analysis ----------------
    pv = []
    for m in [x for x in ("logreg_notext", "logreg", "logreg_cf", "transformer", "roberta", "gbm", "logreg_nohist", "user_cf", "user_cell") if x in preds]:
        df = preds[m]
        te = df[(df.split == "test") & (df.k == "all")]
        for v, g in te.groupby("variant"):
            r = basic_metrics(g)
            pv.append({"model": m, "variant": v, "acc": r["acc"], "fpr": r["fpr"], "fnr": r["fnr"],
                       "yes_rate": g.y.mean(), "pred_yes_rate": (g.p >= 0.5).mean()})
    pd.DataFrame(pv).to_csv(os.path.join(RESULTS_DIR, "per_variant.csv"), index=False)

    # per-user accuracy distribution (best model)
    sup = [x for x in ("logreg", "logreg_notext", "logreg_cf", "gbm", "gbm_notext", "transformer", "roberta") if x in preds]
    accs = metrics[(metrics.k == "all") & (metrics.model.isin(sup))].set_index("model").acc
    best = accs.idxmax()
    print("best supervised model:", best)
    te = preds[best]; te = te[(te.split == "test") & (te.k == "all")]
    ua = te.assign(c=((te.p >= 0.5).astype(int) == te.y)).groupby(["pid", "Role"] if "Role" in te else "pid").c.mean()
    ua.rename("acc").reset_index().to_csv(os.path.join(RESULTS_DIR, "per_user_acc_best.csv"), index=False)

    make_figures(metrics, calib, selective, fpsel, rel_data, preds, best)
    print(metrics[metrics.k == "all"][["model", "acc", "user_acc", "f1", "fpr", "fnr", "auroc", "ece", "brier"]]
          .sort_values("acc").to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(calib[calib.k == "all"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def make_figures(metrics, calib, selective, fpsel, rel_data, preds, best):
    plt.rcParams.update({"font.size": 11, "figure.dpi": 150})
    colors = {"gbm": "#1f77b4", "transformer": "#d62728", "roberta": "#8c564b", "logreg": "#2ca02c", "user_sim": "#9467bd",
              "logreg_cf": "#ff7f0e", "user_cf": "#17becf", "logreg_nohist": "#aaaaaa", "logreg_notext": "#ff7f0e",
              "user_cell": "#8c564b", "gbm_nohist": "#7f7f7f", "pop_sv": "#bcbd22", "pop_cell": "#17becf",
              "gbm_notext": "#e377c2"}

    # Fig 1: accuracy vs history size, with LLM references
    fig, ax = plt.subplots(figsize=(8, 5.2))
    kpos = {k: j for j, k in enumerate(K_ORDER)}
    for m in ["logreg_notext", "logreg", "transformer", "roberta", "gbm", "user_cf", "user_cell", "user_sim", "logreg_nohist"]:
        d = metrics[metrics.model == m]
        if len(d) == 0:
            continue
        ax.plot([kpos[str(k)] for k in d.k], 100 * d.acc, marker="o", label=MODEL_LABELS[m], color=colors.get(m))
    for name, pts in LLM_REF.items():
        xs = [kpos[str(k)] for k in pts]
        ax.plot(xs, list(pts.values()), linestyle="--", marker="x", alpha=0.55, label=f"{name} (LLM, ICL)")
    ax.set_xticks(range(len(K_ORDER)))
    ax.set_xticklabels(["0 (none)", "1", "2", "4", "6", "all (~9)"])
    ax.set_xlabel("history size k (number of the user's other scenarios)")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Accuracy vs. amount of personal history (test users, 5-fold CV)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_acc_vs_k.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 2: model comparison bar chart at k = all and k = 0
    fig, ax = plt.subplots(figsize=(10, 4.8))
    order = ["always_yes", "pop_cell", "pop_sv", "user_sim", "user_cell", "user_cf", "logreg_nohist",
             "logreg_cf", "logreg", "gbm", "transformer", "roberta", "logreg_notext"]
    order = [m for m in order if m in set(metrics.model)]
    dall = metrics[metrics.k == "all"].set_index("model").loc[order]
    d0 = metrics[metrics.k == "0"].set_index("model").loc[order]
    x = np.arange(len(order))
    ax.bar(x - 0.2, 100 * d0.acc, width=0.4, label="no history (k=0)", color="#bbbbbb")
    ax.bar(x + 0.2, 100 * dall.acc, width=0.4, label="full history (k=all)", color="#1f77b4")
    for xi, v in zip(x + 0.2, dall.acc):
        ax.text(xi, 100 * v + 0.4, f"{100 * v:.1f}", ha="center", fontsize=8)
    ax.axhline(72.45, color="k", ls=":", lw=1); ax.text(0.0, 72.9, "GPT-5.4 with 6 in-context examples (Guo et al., 2026): 72.45", ha="left", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in order], fontsize=8)
    ax.set_ylabel("accuracy (%)"); ax.set_ylim(45, 82); ax.grid(axis="y", alpha=0.3); ax.legend(loc="upper left")
    ax.set_title("Model comparison (test users)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_model_comparison.png")); plt.close(fig)

    # Fig 3: FPR / FNR per model at k=all
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(x - 0.2, 100 * dall.fpr, width=0.4, label="false positive rate", color="#d62728")
    ax.bar(x + 0.2, 100 * dall.fnr, width=0.4, label="false negative rate", color="#1f77b4")
    ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in order], fontsize=8)
    ax.set_ylabel("%"); ax.grid(axis="y", alpha=0.3); ax.legend(); ax.set_title("Error types at full history")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_fpr_fnr.png")); plt.close(fig)

    # Fig 4: reliability diagrams before/after temperature scaling
    show = [m for m in ("logreg_notext", "gbm", "transformer", "roberta") if m in rel_data]
    fig, axes = plt.subplots(1, len(show), figsize=(4 * len(show), 4), squeeze=False)
    bins = np.linspace(0, 1, 11)
    for ax, m in zip(axes[0], show):
        y, p_raw, p_ts = rel_data[m]
        for p, lab, c in ((p_raw, "raw", "#7f7f7f"), (p_ts, "temperature-scaled", "#d62728")):
            idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
            xs, ys = [], []
            for b in range(10):
                mk = idx == b
                if mk.sum() >= 20:
                    xs.append(p[mk].mean()); ys.append(y[mk].mean())
            ax.plot(xs, ys, marker="o", label=f"{lab} (ECE {ece(y, p):.3f})", color=c)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("predicted P(YES)"); ax.set_ylabel("observed YES rate"); ax.set_title(MODEL_LABELS[m].split(" (")[0])
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.suptitle("Reliability diagrams (test users, k = all)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_reliability.png")); plt.close(fig)

    # Fig 5: risk-coverage curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for m in ["logreg_notext", "logreg", "transformer", "roberta", "gbm", "user_cell", "logreg_nohist"]:
        d = selective[(selective.model == m) & (selective.probs == "temp_scaled")]
        if len(d):
            axes[0].plot(100 * d.coverage, 100 * d.risk, marker=".", label=MODEL_LABELS[m], color=colors.get(m))
        d = fpsel[(fpsel.model == m) & (fpsel.probs == "temp_scaled")]
        if len(d):
            axes[1].plot(100 * d.coverage, 100 * d.fdr, marker=".", label=MODEL_LABELS[m], color=colors.get(m))
    axes[0].set_xlabel("coverage (% of predictions kept)"); axes[0].set_ylabel("risk = error rate on kept predictions (%)")
    axes[0].set_title("Risk-coverage (abstain on least confident)"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7.5)
    axes[1].set_xlabel("coverage (% of YES predictions kept)"); axes[1].set_ylabel("false-discovery rate of kept YES (%)")
    axes[1].set_title("Selective positive prediction (reducing false positives)"); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_risk_coverage.png")); plt.close(fig)

    # Fig 6: per-variant heatmaps (accuracy, FPR, FNR) for best model
    pv = pd.read_csv(os.path.join(RESULTS_DIR, "per_variant.csv"), dtype={"variant": str})
    d = pv[pv.model == best].set_index("variant")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, col, cmap in zip(axes, ("acc", "fpr", "fnr"), ("Blues", "Reds", "Reds")):
        M = np.array([[d.loc[f"{g}{i}", col] for i in (1, 2, 3)] for g in (1, 2, 3)])
        im = ax.imshow(100 * M, cmap=cmap, vmin=0, vmax=100 if col == "acc" else 60)
        for a in range(3):
            for b in range(3):
                ax.text(b, a, f"{100 * M[a, b]:.0f}", ha="center", va="center", fontsize=10)
        ax.set_xticks(range(3)); ax.set_xticklabels(["I1 anon.", "I2 partial", "I3 named"])
        ax.set_yticks(range(3)); ax.set_yticklabels(["G1 general", "G2 moderate", "G3 detailed"])
        ax.set_title({"acc": "accuracy %", "fpr": "false positive rate %", "fnr": "false negative rate %"}[col])
    fig.suptitle(f"{MODEL_LABELS[best]}: per-variant results (k = all)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig6_per_variant.png")); plt.close(fig)

    # Fig 7: per-user accuracy histogram, best vs no-history
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for m, c in ((best, colors.get(best)), ("logreg_nohist", "#7f7f7f")):
        if m not in preds:
            continue
        te = preds[m]; te = te[(te.split == "test") & (te.k == "all")]
        ua = te.assign(c=((te.p >= 0.5).astype(int) == te.y)).groupby("pid").c.mean()
        ax.hist(100 * ua, bins=np.arange(20, 101, 5), alpha=0.55, label=f"{MODEL_LABELS[m]} (mean {100 * ua.mean():.1f})", color=c)
    ax.set_xlabel("per-user accuracy (%)"); ax.set_ylabel("number of users"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_title("How personalization is distributed across users")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig7_per_user.png")); plt.close(fig)

    # Fig 8: dataset overview (YES rate per cell)
    long = pd.read_parquet(os.path.join(os.path.dirname(RESULTS_DIR), "cache", "long.parquet"))
    M = np.array([[long[long.variant == f"{g}{i}"].y.mean() for i in (1, 2, 3)] for g in (1, 2, 3)])
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    ax.imshow(100 * M, cmap="Greens", vmin=0, vmax=100)
    for a in range(3):
        for b in range(3):
            ax.text(b, a, f"{100 * M[a, b]:.1f}%", ha="center", va="center")
    ax.set_xticks(range(3)); ax.set_xticklabels(["I1 anon.", "I2 partial", "I3 named"])
    ax.set_yticks(range(3)); ax.set_yticklabels(["G1 general", "G2 moderate", "G3 detailed"])
    ax.set_title("CIDER: share of YES per variant cell")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig8_dataset_yes_rate.png")); plt.close(fig)


if __name__ == "__main__":
    main()
