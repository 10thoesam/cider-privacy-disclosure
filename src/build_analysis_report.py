"""Build the supplementary analysis report (Analyses A, B, C) from the CSVs the
analysis scripts wrote.  Reuses the renderers of build_report.py so the output
matches the main paper.  Writes report/analysis_report.{pdf,docx,md}."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from analysis_utils import FIG_DIR, MODEL_LABEL
from analysis_a_atypicality import population_norms
from build_report import OUT, render_docx, render_pdf
from data import RESULTS_DIR, get_long

pct = lambda x, d=1: f"{100 * x:.{d}f}"


def blocks():
    S = pd.read_csv(os.path.join(RESULTS_DIR, "error_user_atypicality_summary.csv"))
    U = pd.read_csv(os.path.join(RESULTS_DIR, "error_user_atypicality.csv"))
    D = pd.read_csv(os.path.join(RESULTS_DIR, "diagnostic_fit.csv"))
    L = pd.read_csv(os.path.join(RESULTS_DIR, "learning_curve.csv"))
    b = []
    H = lambda t: b.append(("h1", t))
    H2 = lambda t: b.append(("h2", t))
    P = lambda t: b.append(("p", t))
    fig = lambda name, cap, w: b.append(("fig", os.path.join(FIG_DIR, name), cap, w))

    b.append(("title", "Supplementary analyses: user atypicality, fit diagnostics and learning curve"))
    b.append(("center", "Supervised Prediction of Individual Privacy Disclosure Preferences"))
    b.append(("center", "Zihao Huang, Tenzin Shrestha, Nipun Jayakumar. CS 6120, Northeastern University, Fall 2026"))

    H("Setup")
    P("All three analyses use the evaluation protocol of the main paper: 5-fold cross-validation over the 169 CIDER "
      "participants, with one fold of users as the test set, 20% of the remaining users as validation users and the "
      "other 80% as training users. The three sets are user-disjoint within every fold and every participant is a test "
      "user exactly once. Each test annotation (user, scenario, variant) is predicted with a history of k of that user's "
      "other scenarios, k in {0, 1, 2, 4, 6, all}. Predictions use a 0.5 threshold on P(YES). Metrics are pooled over "
      "the five folds. Scripts: src/analysis_a_atypicality.py, src/analysis_b_fit_diagnostic.py, "
      "src/analysis_c_learning_curve.py; tables in results/, figures in figures/, printed summaries in logs/.")

    # ------------------------------------------------------------------ A
    H("Analysis A: error analysis by user atypicality")
    H2("Definitions")
    P("Population norm: for each (scenario, variant), the YES-rate of the fold's non-test users (training plus validation "
      "users). Test users never enter the norm. Atypicality of a test user: the mean absolute difference between the "
      "user's labels and the norm over all of that user's annotations. Test users are split into tertiles by "
      "atypicality (typical / middle / atypical). For every model we compute per-user accuracy at k = 0 (no history) "
      "and k = all (every other scenario of the user), the mean per tertile, Spearman correlations across users, and "
      "how often the k = 0 prediction agrees with the norm rule (predict YES iff norm >= 0.5).")
    edges = np.quantile(U.atypicality, [1 / 3, 2 / 3])
    ann = population_norms(get_long())
    norm_acc = ((ann.norm >= 0.5).astype(int) == ann.y).mean()
    P(f"Atypicality has mean {U.atypicality.mean():.3f} across the 169 users with tertile boundaries at "
      f"{edges[0]:.3f} and {edges[1]:.3f}. The norm rule alone is {pct(norm_acc)}% accurate on the test annotations.")
    order = ["pop_sv", "user_cell", "user_cf", "logreg_nohist", "logreg_notext", "logreg", "gbm", "transformer", "roberta"]
    rows = []
    for m in order:
        r = S[S.model == m].iloc[0]
        rows.append([MODEL_LABEL[m],
                     f"{pct(r.typical_acc_k0)} / {pct(r.typical_acc_kall)}",
                     f"{pct(r.middle_acc_k0)} / {pct(r.middle_acc_kall)}",
                     f"{pct(r.atypical_acc_k0)} / {pct(r.atypical_acc_kall)}",
                     pct(r.norm_rule_agreement_k0),
                     f"{r.rho_atyp_vs_acc_kall:.2f} ({r.p_atyp_vs_acc_kall:.0e})",
                     "n/a" if pd.isna(r.rho_atyp_vs_gain) else f"{r.rho_atyp_vs_gain:.2f} ({r.p_atyp_vs_gain:.0e})"])
    b.append(("table", ["Model", "Typical k=0 / all", "Middle k=0 / all", "Atypical k=0 / all", "Agrees with norm at k=0",
                        "rho: atypicality vs acc (k=all)", "rho: atypicality vs gain"], rows,
              "Table A1. Mean per-user accuracy (%) by atypicality tertile without and with history, agreement of the "
              "k = 0 prediction with the population-norm rule (%), and Spearman rho (p) across the 169 test users. "
              "Gain = accuracy at k = all minus at k = 0; undefined for models that ignore history."))
    fig("fig6_atypicality.png", "Figure A1. Per-user accuracy by atypicality tertile, no history (grey) versus full "
        "history (blue), one panel per model.", 6.3)
    best = S[S.model == "logreg_notext"].iloc[0]
    H2("Findings")
    P(f"Without history, every model is essentially the population norm. The k = 0 predictions of the supervised models "
      f"agree with the norm rule on {pct(S[S.model=='logreg_nohist'].iloc[0].norm_rule_agreement_k0)}% to "
      f"{pct(S[S.model=='pop_sv'].iloc[0].norm_rule_agreement_k0)}% of annotations, and accuracy falls from about 75% "
      f"on typical users to about 54% on atypical users for all of them: the atypical third is almost at chance. "
      f"Atypicality is strongly negatively correlated with accuracy for the no-history models (rho = "
      f"{S[S.model=='logreg_nohist'].iloc[0].rho_atyp_vs_acc_kall:.2f}).")
    P(f"History is what rescues atypical users. The best model (logistic regression, no text) gains "
      f"{100*(best.typical_acc_kall-best.typical_acc_k0):.1f} points on the typical tertile but "
      f"{100*(best.atypical_acc_kall-best.atypical_acc_k0):.1f} points on the atypical tertile, and the gain is positively "
      f"correlated with atypicality (rho = {best.rho_atyp_vs_gain:.2f}, p = {best.p_atyp_vs_gain:.0e}) for every "
      f"history-using model. With history the correlation between atypicality and accuracy weakens from "
      f"{S[S.model=='logreg_nohist'].iloc[0].rho_atyp_vs_acc_kall:.2f} to {best.rho_atyp_vs_acc_kall:.2f}; the user's own "
      f"same-cell rate removes it entirely (rho = {S[S.model=='user_cell'].iloc[0].rho_atyp_vs_acc_kall:.2f}, n.s.) "
      f"at the cost of lower accuracy on typical users. Conclusion: the models do predict the norm by default, and "
      f"personal history is the component that serves the users who deviate from it.")

    # ------------------------------------------------------------------ B
    H("Analysis B: train versus validation versus test fit")
    H2("Method")
    P("Every fold's models are refit exactly as in the main pipeline and applied, with the 0.5 threshold, to their own "
      "training rows, the validation users and the test users; accuracy and AUROC are pooled over folds and over all "
      "history sizes (the mixture the models are trained on), so the numbers sit a few points below the k = all "
      "accuracies of the main paper, which are given in the last column. Logistic regression is refit over C in "
      "{0.01, 0.1, 0.3, 1, 10, 100} (0.3 is the value used in the paper) and over four feature subsets: all "
      "(context + history + TF-IDF text), no text, no history (context + text) and history only. Gradient boosting is "
      "refit as-is. The two fine-tuned transformers are read from their saved validation and test predictions; no "
      "training-set predictions were saved and refitting them takes hours, so their train columns are empty.")
    keep = D[((D.model == "logreg") & (D.C.isin([0.01, 0.3, 100.0]))) | (D.model != "logreg")].copy()
    keep = keep[~((keep.model == "logreg") & (keep.features.isin(["no_text", "hist_only"])) & (keep.C != 0.3))]
    keep = keep[~((keep.model == "logreg") & (keep.features == "no_hist") & (keep.C != 0.3))]
    rows = []
    for _, r in keep.iterrows():
        name = {"logreg": "LogReg", "gbm": "GBM", "gbm_notext": "GBM", "transformer": "DistilRoBERTa", "roberta": "RoBERTa-base"}[r.model]
        rows.append([name, r.features.replace("_", " "), "" if pd.isna(r.n_features) else f"{int(r.n_features):,}",
                     "" if pd.isna(r.C) else f"{r.C:g}",
                     "" if pd.isna(r.train_acc) else pct(r.train_acc), pct(r.val_acc), pct(r.test_acc),
                     "" if pd.isna(r.train_auroc) else f"{r.train_auroc:.3f}", f"{r.test_auroc:.3f}",
                     pct(r.test_acc_k_all), "" if pd.isna(r.gap) else f"{100*r.gap:+.1f}"])
    b.append(("table", ["Model", "Features", "n feat.", "C", "Train acc", "Val acc", "Test acc", "Train AUROC", "Test AUROC",
                        "Test acc k=all", "Gap"], rows,
              "Table B1. Accuracy (%) and AUROC on training rows, validation users and test users, pooled over folds and "
              "history sizes; gap = train minus test accuracy in points. The full C grid for every feature set is in "
              "results/diagnostic_fit.csv."))
    lr = D[(D.model == "logreg") & (D.features == "all")].sort_values("C")
    nt = D[(D.model == "logreg") & (D.features == "no_text")]
    H2("Findings")
    P(f"The text model overfits. With all features, training accuracy climbs from {pct(lr.iloc[0].train_acc)}% at C = 0.01 "
      f"to {pct(lr.iloc[-1].train_acc)}% at C = 100 while test accuracy goes from {pct(lr.iloc[0].test_acc)}% to "
      f"{pct(lr.iloc[-1].test_acc)}%: the train-test gap widens from {100*lr.iloc[0].gap:.1f} to {100*lr.iloc[-1].gap:.1f} "
      f"points and the extra capacity is spent memorizing which of the roughly 4,900 n-grams belong to which training "
      f"users. The same pattern holds for the no-history text model, so it is the TF-IDF block, not the history "
      f"features, that overfits.")
    P(f"The no-text model is information-limited, not overfit. Its training accuracy is {pct(nt.train_acc.mean())}% and "
      f"its test accuracy {pct(nt.test_acc.mean())}% at every value of C: the gap is {100*nt.gap.mean():.1f} points and "
      f"weakening the regularization a thousand-fold does not raise the training fit at all. By the stated rule this is "
      f"the underfitting / information-limited case: what the 51 context and history features can express is already "
      f"extracted, and progress would have to come from better features (or more informative history), not from a "
      f"bigger model. Gradient boosting (gap {100*D[D.model=='gbm'].iloc[0].gap:.1f} points) and the transformers "
      f"(validation within a point of test) fall between the two regimes without beating the linear model.")

    # ------------------------------------------------------------------ C
    H("Analysis C: learning curve over the number of training users")
    H2("Method")
    P("Model: logistic regression without text, C = 0.3 fixed. In every fold the training users are subsampled by user "
      "at fractions 0.10, 0.25, 0.50, 0.75 and 1.00 with five random subsets per fraction (seeds 0 to 4); at 1.00 the "
      "five subsets are identical. The whole pipeline is refit on the subset only: population priors (the norms), every "
      "history feature (they shrink toward the priors), the scaler and the classifier. Validation and test users are "
      "unchanged; their features are rebuilt with the subset's priors. Metrics are pooled over the five folds, so each "
      "row covers all 169 test users.")
    A = L.groupby("fraction").agg(n=("n_train_users_per_fold", "mean"), tr=("train_acc", "mean"), trs=("train_acc", "std"),
                                  va=("val_acc", "mean"), te=("test_acc", "mean"), tes=("test_acc", "std"),
                                  au=("test_auroc", "mean"), k0=("test_acc_k0", "mean"), ka=("test_acc_kall", "mean"),
                                  gap=("gap", "mean")).reset_index()
    rows = [[f"{r.fraction:.2f}", f"{r.n:.0f}", f"{pct(r.tr)} ± {pct(r.trs)}", pct(r.va), f"{pct(r.te)} ± {pct(r.tes)}",
             f"{r.au:.3f}", pct(r.k0), pct(r.ka), f"{100*r.gap:.1f}"] for _, r in A.iterrows()]
    b.append(("table", ["Fraction", "Users / fold", "Train acc", "Val acc", "Test acc", "Test AUROC", "Test acc k=0",
                        "Test acc k=all", "Gap"], rows,
              "Table C1. Learning curve of logistic regression (no text) over the number of training users per fold; "
              "mean ± standard deviation over the five user subsets. The 0.10 fraction is 11 users; 1.00 is all 108."))
    fig("fig8_learning_curve.png", "Figure C1. Train and test accuracy against the number of training users per fold, "
        "with ± 1 standard deviation over the five subsets; dashed and dotted lines show test accuracy at k = all and "
        "k = 0.", 5.2)
    l, p_ = A.iloc[-1], A.iloc[-2]
    H2("Findings")
    P(f"Test accuracy rises steeply up to about 50 users per fold and then flattens: {pct(A.iloc[0].te)}% with 11 users, "
      f"{pct(A.iloc[2].te)}% with 54, {pct(p_.te)}% with 81 and {pct(l.te)}% with 108. The last 27 users add "
      f"{100*(l.te-p_.te):.1f} points overall and {100*(l.ka-p_.ka):.1f} at k = all, and the standard deviation over "
      f"subsets shrinks to {pct(p_.tes)} points. The train-test gap closes from {100*A.iloc[0].gap:.1f} points at 11 users to "
      f"{100*l.gap:.1f} at 108, with training accuracy falling toward the test level rather than test rising to meet "
      f"it, which is the signature of a model whose capacity is already matched to the data.")
    P("Interpretation: the curve is still rising at 100%, so more participants would help, but by a point or so per "
      "doubling rather than by the several points that separate the no-history and history models. Data quantity is a "
      "mild bottleneck; the information in the features (Analysis B) and the atypical minority of users (Analysis A) "
      "are the larger ones.")

    H("Deviations from the requested definitions")
    b.append(("bullets", [
        "There is no fixed train/val/test split; the analyses use the paper's 5-fold protocol and pool predictions "
        "across folds, so every test number covers all 169 users.",
        "The population norm uses all non-test users of a fold (training plus validation users); the models' own "
        "prior feature uses training users only, with shrinkage, which is why a no-history model agrees with the norm "
        "rule on 87% rather than 100% of annotations.",
        "Fit metrics are pooled over all history sizes; a test-at-k=all column is included so the paper's numbers are "
        "recoverable.",
        "The C grid includes 0.3, the value actually used, in addition to the five requested values.",
        "At fraction 1.00 the five repeats are identical by construction, so its standard deviation is zero.",
        "The Spearman correlation between atypicality and history gain is undefined for models that ignore history.",
        "Analysis figures are written to figures/ as requested; the paper's figures remain in results/figures/.",
    ]))
    return b


def main():
    os.makedirs(OUT, exist_ok=True)
    B = blocks()
    render_docx(B, os.path.join(OUT, "analysis_report.docx"))
    render_pdf(B, os.path.join(OUT, "analysis_report.pdf"))
    with open(os.path.join(OUT, "analysis_report.md"), "w") as fh:
        for kind, *a in B:
            if kind == "title": fh.write(f"# {a[0]}\n\n")
            elif kind == "center": fh.write(f"*{a[0]}*\n\n")
            elif kind == "h1": fh.write(f"## {a[0]}\n\n")
            elif kind == "h2": fh.write(f"### {a[0]}\n\n")
            elif kind == "p": fh.write(f"{a[0]}\n\n")
            elif kind == "bullets": fh.write("".join(f"- {t}\n" for t in a[0]) + "\n")
            elif kind == "fig": fh.write(f"![{a[1]}](../figures/{os.path.basename(a[0])})\n\n*{a[1]}*\n\n")
            elif kind == "table":
                header, rows, c = a
                fh.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
                for r in rows: fh.write("| " + " | ".join(str(v) for v in r) + " |\n")
                fh.write(f"\n*{c}*\n\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
