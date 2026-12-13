"""Analysis A: error analysis by user atypicality.

Question: do the models mostly predict the population norm, and does history
help the users who deviate from that norm?

Definitions
  norm(s, v)        YES-rate of the fold's *non-test* users (train + val users) on
                    that exact scenario s and variant v.  Test users never enter it.
  atypicality(u)    mean |y - norm(s, v)| over all of test user u's annotations
                    (every scenario of u is a test target once, 9 variants each).
  tertiles          test users split into typical / middle / atypical by atypicality.
  accuracy          per-user accuracy from the saved test predictions at k = 0
                    (no history) and k = all (every other scenario of the user).
  norm rule         predict YES iff norm(s, v) >= 0.5; we report how often each
                    model's k = 0 prediction agrees with it.

Outputs
  results/error_user_atypicality.csv          one row per test user
  results/error_user_atypicality_summary.csv  one row per model: tertile means, rho, p
  figures/fig6_atypicality.png                accuracy per tertile, k = 0 vs k = all
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis_utils import FIG_DIR, MODEL_LABEL, acc, available_models, ensure_dirs, fold_splits, load_preds
from data import RESULTS_DIR, get_long

K_SMALL, K_LARGE = "0", "all"
FIG_MODELS = ["pop_sv", "user_cell", "user_cf", "logreg_nohist", "logreg_notext", "logreg", "transformer", "roberta"]


def population_norms(long):
    """DataFrame of every test annotation with the fold's train+val norm attached."""
    rows = []
    for fi, train, val, test in fold_splits(long):
        ref = long[long.pid.isin(train + val)]
        norm = ref.groupby(["scenario_id", "variant"]).y.mean()
        cell = ref.groupby("variant").y.mean()
        te = long[long.pid.isin(test)][["pid", "scenario_id", "variant", "y"]].copy()
        te["norm"] = [norm.get((s, v), cell[v]) for s, v in zip(te.scenario_id, te.variant)]
        te["fold"] = fi
        rows.append(te)
    return pd.concat(rows, ignore_index=True)


def main():
    ensure_dirs()
    long = get_long()
    ann = population_norms(long)
    ann["absdev"] = (ann.y - ann.norm).abs()
    ann["norm_pred"] = (ann.norm >= 0.5).astype(int)
    users = ann.groupby("pid").agg(fold=("fold", "first"), n_targets=("y", "size"),
                                   yes_rate=("y", "mean"), atypicality=("absdev", "mean")).reset_index()
    users["group"] = pd.qcut(users.atypicality, 3, labels=["typical", "middle", "atypical"])
    norm_rule_acc = float((ann.norm_pred == ann.y).mean())
    print(f"{len(users)} test users; atypicality mean {users.atypicality.mean():.3f}, "
          f"tertile edges {np.quantile(users.atypicality, [1/3, 2/3]).round(3).tolist()}")
    print(f"norm rule (YES iff train+val YES-rate >= 0.5) accuracy on test annotations: {norm_rule_acc:.4f}")

    order = ["pop_cell", "pop_sv", "user_cell", "user_sim", "user_cf", "logreg_nohist", "logreg_notext", "logreg",
             "logreg_cf", "transformer", "roberta"]
    avail = set(available_models())
    models = [m for m in order if m in avail] + sorted(avail - set(order) - {"always_yes", "always_no"})
    summary = []
    key = ["pid", "scenario_id", "variant"]
    for m in models:
        te = load_preds(m, "test")
        te = te[(te.draw == 0) & te.k.isin([K_SMALL, K_LARGE])]
        te["pred"] = (te.p >= 0.5).astype(int)
        te["correct"] = (te.pred == te.y).astype(int)
        pu = te.pivot_table(index="pid", columns="k", values="correct", aggfunc="mean")
        users[f"acc_{m}_k0"] = users.pid.map(pu[K_SMALL])
        users[f"acc_{m}_kall"] = users.pid.map(pu[K_LARGE])
        gain = users[f"acc_{m}_kall"] - users[f"acc_{m}_k0"]
        r1, p1 = spearmanr(users.atypicality, users[f"acc_{m}_kall"])
        r2, p2 = spearmanr(users.atypicality, gain) if gain.std() > 0 else (np.nan, np.nan)
        k0 = te[te.k == K_SMALL].merge(ann[key + ["norm_pred"]], on=key)
        agree = float((k0.pred == k0.norm_pred).mean())
        g = users.groupby("group", observed=True)
        row = {"model": m, "label": MODEL_LABEL.get(m, m),
               "acc_k0": users[f"acc_{m}_k0"].mean(), "acc_kall": users[f"acc_{m}_kall"].mean(),
               "norm_rule_agreement_k0": agree,
               "rho_atyp_vs_acc_kall": r1, "p_atyp_vs_acc_kall": p1,
               "rho_atyp_vs_gain": r2, "p_atyp_vs_gain": p2}
        for grp in ("typical", "middle", "atypical"):
            row[f"{grp}_acc_k0"] = g[f"acc_{m}_k0"].mean()[grp]
            row[f"{grp}_acc_kall"] = g[f"acc_{m}_kall"].mean()[grp]
        summary.append(row)
    S = pd.DataFrame(summary)

    users.to_csv(os.path.join(RESULTS_DIR, "error_user_atypicality.csv"), index=False)
    S.to_csv(os.path.join(RESULTS_DIR, "error_user_atypicality_summary.csv"), index=False)

    # ---- readable summary
    pd.set_option("display.width", 200)
    cols = ["label", "typical_acc_k0", "typical_acc_kall", "middle_acc_k0", "middle_acc_kall",
            "atypical_acc_k0", "atypical_acc_kall", "norm_rule_agreement_k0",
            "rho_atyp_vs_acc_kall", "p_atyp_vs_acc_kall", "rho_atyp_vs_gain", "p_atyp_vs_gain"]
    T = S[cols].copy()
    for c in cols[1:8]:
        T[c] = (100 * T[c]).round(1)
    for c in ("rho_atyp_vs_acc_kall", "rho_atyp_vs_gain"):
        T[c] = T[c].round(3)
    for c in ("p_atyp_vs_acc_kall", "p_atyp_vs_gain"):
        T[c] = T[c].map(lambda v: f"{v:.1e}")
    T.columns = ["model", "typ k0", "typ kall", "mid k0", "mid kall", "atyp k0", "atyp kall",
                 "agree norm k0 %", "rho acc", "p acc", "rho gain", "p gain"]
    print("\nPer-user accuracy (%) by atypicality tertile, k = 0 vs k = all; Spearman across test users")
    print(T.to_string(index=False))

    # ---- figure: grouped bars, one panel per model
    fm = [m for m in FIG_MODELS if m in set(S.model)]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.4), sharey=True)
    for ax, m in zip(axes.ravel(), fm):
        r = S[S.model == m].iloc[0]
        x = np.arange(3); w = 0.38
        k0 = [100 * r[f"{g}_acc_k0"] for g in ("typical", "middle", "atypical")]
        ka = [100 * r[f"{g}_acc_kall"] for g in ("typical", "middle", "atypical")]
        ax.bar(x - w / 2, k0, w, color="#9aa5b1", label="k = 0 (no history)")
        ax.bar(x + w / 2, ka, w, color="#1f77b4", label="k = all")
        for xi, (a, b) in enumerate(zip(k0, ka)):
            ax.text(xi - w / 2, a + 0.8, f"{a:.0f}", ha="center", fontsize=8, color="#555")
            ax.text(xi + w / 2, b + 0.8, f"{b:.0f}", ha="center", fontsize=8, color="#1f77b4")
        ax.set_xticks(x); ax.set_xticklabels(["typical", "middle", "atypical"], fontsize=9)
        ax.set_title(MODEL_LABEL.get(m, m), fontsize=10)
        ax.set_ylim(40, 100); ax.grid(axis="y", alpha=0.3)
    for ax in axes.ravel()[len(fm):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("per-user accuracy (%)")
    axes[0, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Accuracy by user atypicality tertile (test users, 5-fold CV): no history vs full history", fontsize=12)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig6_atypicality.png")
    fig.savefig(out, dpi=160); plt.close(fig)
    print(f"\nwrote {os.path.join(RESULTS_DIR, 'error_user_atypicality.csv')}")
    print(f"wrote {os.path.join(RESULTS_DIR, 'error_user_atypicality_summary.csv')}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
