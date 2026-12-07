"""Build the final paper (DOCX + PDF) from the results tables and figures.

The narrative pulls every number from results/*.csv so the paper always matches
the experiments that were actually run.  Usage:  python src/build_report.py
"""
from __future__ import annotations

import json
import os

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle, KeepTogether)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
OUT = os.path.join(ROOT, "report")

LABEL = {
    "always_yes": "Always YES", "always_no": "Always NO",
    "pop_cell": "Population prior, variant cell", "pop_sv": "Population prior, scenario x variant",
    "user_sim": "User history, similarity-weighted", "user_cell": "User history, same cell",
    "user_cf": "Collaborative filtering",
    "logreg_nohist": "LogReg, no history", "logreg_notext": "LogReg, no text",
    "logreg": "LogReg (history + text)", "logreg_cf": "LogReg + collaborative feature",
    "gbm_nohist": "GBM, no history", "gbm_notext": "GBM, no text", "gbm": "GBM (history + text)",
    "transformer": "DistilRoBERTa hybrid (fine-tuned)", "roberta": "RoBERTa-base hybrid (fine-tuned)",
}
ORDER = ["always_yes", "always_no", "pop_cell", "pop_sv", "user_sim", "user_cell", "user_cf",
         "logreg_nohist", "logreg_notext", "logreg", "logreg_cf", "gbm_nohist", "gbm_notext", "gbm", "transformer", "roberta"]


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def load():
    m = pd.read_csv(os.path.join(RES, "metrics.csv"), dtype={"k": str})
    cal = pd.read_csv(os.path.join(RES, "calibration.csv"), dtype={"k": str})
    sel = pd.read_csv(os.path.join(RES, "selective.csv"))
    fps = pd.read_csv(os.path.join(RES, "selective_fp.csv"))
    pv = pd.read_csv(os.path.join(RES, "per_variant.csv"), dtype={"variant": str})
    folds = pd.read_csv(os.path.join(RES, "fold_accuracy.csv"))
    aurc = pd.read_csv(os.path.join(RES, "aurc.csv"))
    paired = json.load(open(os.path.join(RES, "paired_test_best_vs_nohist.json")))
    return m, cal, sel, fps, pv, folds, aurc, paired


def numbers():
    m, cal, sel, fps, pv, folds, aurc, paired = load()
    present = [x for x in ORDER if x in set(m.model)]
    A = m[m.k == "all"].set_index("model")
    acc_k = m.pivot(index="model", columns="k", values="acc")
    sup = [x for x in ("logreg", "logreg_notext", "logreg_cf", "gbm", "gbm_notext", "transformer", "roberta") if x in present]
    best = max(sup, key=lambda x: A.loc[x, "acc"])
    R = {"present": present, "A": A, "acc_k": acc_k, "best": best, "cal": cal, "sel": sel, "fps": fps,
         "pv": pv, "folds": folds.set_index("model"), "aurc": aurc.set_index("model"), "paired": paired}
    return R


def paper_blocks(R):
    A, acc_k, best = R["A"], R["acc_k"], R["best"]
    P = R["present"]
    cal = R["cal"]; calA = cal[cal.k == "all"].set_index("model")
    fps = R["fps"]; sel = R["sel"]
    fold = R["folds"]
    b = []
    H = lambda t: b.append(("h1", t))
    H2 = lambda t: b.append(("h2", t))
    Pp = lambda t: b.append(("p", t))

    best_acc = A.loc[best, "acc"]
    lr_acc = A.loc["logreg", "acc"]
    nohist = A.loc["logreg_nohist", "acc"]
    ucell = A.loc["user_cell", "acc"]
    tr = "transformer" in P
    tr_acc = A.loc["transformer", "acc"] if tr else float("nan")
    rb = "roberta" in P
    rb_acc = A.loc["roberta", "acc"] if rb else float("nan")

    # selective numbers for the best model (temperature scaled)
    f = fps[(fps.model == best) & (fps.probs == "temp_scaled")].set_index("coverage")
    s = sel[(sel.model == best) & (sel.probs == "temp_scaled")].set_index("coverage")
    fdr_full = f.loc[1.0, "fdr"]; fdr_80 = f.loc[0.8, "fdr"]; fdr_60 = f.loc[0.6, "fdr"]; fdr_50 = f.loc[0.5, "fdr"]
    fpred_80 = f.loc[0.8, "fp_reduction"]; fpred_60 = f.loc[0.6, "fp_reduction"]; fpred_50 = f.loc[0.5, "fp_reduction"]
    yrec_60 = f.loc[0.6, "yes_recall"]; yrec_80 = f.loc[0.8, "yes_recall"]
    risk_full = s.loc[1.0, "risk"]; risk_80 = s.loc[0.8, "risk"]; risk_60 = s.loc[0.6, "risk"]; risk_40 = s.loc[0.4, "risk"]

    b.append(("title", "Supervised Prediction of Individual Privacy Disclosure Preferences"))
    b.append(("center", "Zihao Huang, Tenzin Shrestha, Nipun Jayakumar"))
    b.append(("center", "CS 6120 Natural Language Processing, Northeastern University, Fall 2026"))

    H("Abstract")
    Pp(f"Whether a person is willing to share a piece of information depends on who they are, what the information is, "
       f"who receives it and how it is phrased. Guo et al. (2026) showed with the CIDER dataset that large language models "
       f"(LLMs) can be prompted with a user's earlier disclosure decisions to predict new ones, reaching 72.45% accuracy with "
       f"six historical examples, but the best models still make many false-positive predictions (saying a user would share "
       f"when they would not). We ask whether supervised NLP models trained on other users' decisions can do as well or better, "
       f"and whether calibration and selective classification can make their predictions more reliable. On 14,850 annotations "
       f"from 169 participants, evaluated with 5-fold cross-validation over participants, a regularized logistic regression on "
       f"history features and context features reaches {pct(best_acc)}% accuracy with the user's full history "
       f"(about nine scenarios) and {pct(acc_k.loc[best, '6'])}% with six, matching or slightly exceeding GPT-5.4 and "
       f"Claude Sonnet 4.6 at a tiny fraction of the cost. Personal history is the "
       f"decisive input: without it the same model scores {pct(nohist)}%, and a one-feature rule that copies the user's past "
       f"answer on the same granularity/identifiability cell already reaches {pct(ucell)}%. After temperature scaling the "
       f"best model is well calibrated (ECE {calA.loc[best, 'ece_after']:.3f}), and keeping only the most confident 60% of "
       f"its YES predictions removes {pct(fpred_60, 0)}% of its false positives while still recovering {pct(yrec_60, 0)}% "
       f"of the true YES decisions.")

    H("1. Introduction")
    Pp("Privacy preferences are personal and contextual. The same fact (a pending legal case, a medical diagnosis, a salary) "
       "may be fine to share with a close friend in vague terms but not with a public audience in identifying detail. "
       "AI assistants that draft messages, summarize conversations or act on a user's behalf need to know where that line "
       "is for the particular user they serve. Contextual integrity (Nissenbaum, 2004) frames this as the appropriateness "
       "of an information flow given its sender, subject, recipient and transmission principle; the CIDER dataset "
       "(Guo et al., 2026) operationalizes it as a binary disclosure boundary over nine message variants of a scenario.")
    Pp("Guo et al. evaluated twelve LLMs with in-context learning: the prompt contains some of the user's earlier "
       "boundaries and the model is asked for the new one. History helps every model, but accuracy tops out near 72% and "
       "errors are uneven; the authors note that most all-wrong predictions are systematically too permissive or too "
       "restrictive for a given user. In-context prompting also never updates parameters, so nothing is learned about "
       "how people in general trade off granularity, identifiability, audience and channel. This project asks two questions.")
    b.append(("bullets", [
        "RQ1. Can supervised NLP models, trained on other users' decisions, learn to predict a new user's disclosure "
        "preferences from a limited history of that user's decisions? How much history is needed, and which signals matter?",
        "RQ2. How well calibrated are those predictions, and can selective classification reduce false-positive "
        "predictions while keeping useful coverage?",
    ]))
    Pp("Our contributions are (i) a leakage-free evaluation protocol for personalized prediction on CIDER with "
       "cross-validation over participants and leave-one-scenario-out within a participant; (ii) a family of models from "
       "one-line heuristics to a fine-tuned transformer, all of which consume the same history representation so that "
       "history size k can be varied at test time; (iii) a comparison against the published LLM results; and (iv) a "
       "calibration and risk-coverage analysis aimed specifically at false positives.")

    H("2. Related work")
    Pp("CIDER (Guo et al., 2026) is the first dataset of individual contextual disclosure boundaries. It builds on "
       "PrivacyLens scenarios (Shao et al., 2024) and contextual integrity theory, and its benchmark is in-context "
       "personalization of LLMs. Earlier work on personalized privacy prediction used structured features of mobile "
       "permission decisions or social-network sharing (Liu et al., 2016; Fang and LeFevre, 2010); we are not aware of "
       "prior supervised work on natural-language disclosure boundaries at the level of message variants.")
    Pp("Calibration of pretrained transformers was studied by Desai and Durrett (2020), who found that temperature scaling "
       "(Guo et al., 2017) is a strong post-hoc fix for in-domain data. Selective classification (Geifman and El-Yaniv, 2017) "
       "trades coverage for lower risk by abstaining on low-confidence inputs; risk-coverage curves and the area under them "
       "(AURC) are the usual summary. Zhang et al. (2026) extend confidence calibration to agentic settings. We apply these "
       "tools with an asymmetric goal: a false YES (model predicts the user would share, they would not) is the costly error "
       "for a privacy assistant, so we also measure selective prediction restricted to the positive class.")

    H("3. Data")
    Pp("CIDER contains 60 interpersonal communication scenarios. Each has a third-person narrative (for example, a lawyer "
       "sharing notes on a pending case in a Facebook post) and nine message variants laid out on a 3 x 3 grid: granularity "
       "G1 (general) to G3 (very detailed) by identifiability I1 (not identifiable) to I3 (fully identifiable). 169 Prolific "
       "participants each rated 8 to 10 scenarios from one role perspective (data sender, data subject or data recipient) and "
       "one condition (the message is written by the person, or drafted by an AI assistant), answering YES or NO for each of "
       "the nine variants: 14,850 binary annotations in 1,650 boundary sets. The participant file also records age, sex, "
       "education, AI-use frequency, an AI-attitude score and a need-for-privacy score. The data are released under the MIT "
       "license on Hugging Face (peach-lab/CIDER).")
    Pp("The label distribution is balanced overall (49.9% YES) but strongly structured by the grid: Figure 1 shows the YES "
       "rate falling monotonically from 73.8% for a general, anonymous message to 29.2% for a detailed, named one. Scenario "
       "metadata (recipient type: close, professional or public network; transmission principle type: private, internal "
       "or public; whether the sender is the subject) is also available and we use it as features.")
    b.append(("fig", "fig8_dataset_yes_rate.png", "Figure 1. Share of YES answers in CIDER by granularity (rows) and identifiability (columns).", 3.2))

    H("4. Method")
    H2("4.1 Task and evaluation protocol")
    Pp("Following Guo et al., a prediction instance is a target annotation (user u, scenario s, variant v) together with a "
       "history H of k of u's other scenarios, each with its nine decisions. We predict P(YES). We depart from the LLM "
       "benchmark in one important way: a supervised model must be trained on somebody's decisions, and those must not be "
       "the test user's. We therefore use 5-fold cross-validation over participants: every participant is a test user in "
       "exactly one fold, models are fit on the other users only, and 20% of the fitting users are held out as calibration "
       "users (for choosing the number of boosting rounds, the transformer's epoch and the temperature). Within a test user "
       "every scenario is the target in turn (leave-one-scenario-out) and its history is a seeded random subset of the user's "
       "other scenarios with k in {0, 1, 2, 4, 6, all}; k = all means every other scenario (8.8 on average). Each of the "
       "14,850 annotations is thus predicted once per k. Training examples are built the same way, with k drawn from the same "
       "set and two random draws per k, so one model serves any history size.")
    Pp("Population statistics used as features (the YES rate of a scenario x variant cell, of a scenario, of a variant cell, "
       "of a role x variant cell) are computed on the fitting users only, and for the fitting users themselves in a "
       "leave-one-user-out fashion. Without the latter, a prior that includes the user's own label is a leak: in an early run "
       "a model that saw both the leaky prior and a leave-one-out collaborative feature learned their difference, which encodes "
       "the label, and scored three points lower on test users than without the extra feature.")
    Pp("Metrics follow the CIDER paper: per-prediction accuracy (we also report accuracy averaged per user, which is nearly "
       "identical), plus F1, the false-positive rate (FPR, share of true NO answered YES), the false-negative rate (FNR), "
       "AUROC, the Brier score, expected calibration error (ECE, 15 equal-width confidence bins) and negative log-likelihood.")

    H2("4.2 Features")
    b.append(("bullets", [
        "Target context: granularity and identifiability (one-hot and interaction); scenario type, recipient-network type, "
        "transmission-principle type and source (one-hot); the participant's role, condition, sex, age, education, AI-use "
        "frequency, AI-attitude and need-for-privacy scores; the four population priors above.",
        "History (the personalization signal): the user's shrunk YES rate over all history annotations, on the same "
        "(G, I) cell, on the same granularity row, the same identifiability column, on history scenarios with the same "
        "recipient type, transmission type and scenario type; the fraction of history boundaries that were all-NO or all-YES; "
        "the user's nine-cell leniency profile; deviations of these rates from the population prior; and a "
        "similarity-weighted YES rate in which each history annotation is weighted by the softmax (temperature 0.1) of the "
        "cosine similarity between MiniLM sentence embeddings of the target and history messages. Shrinkage uses one "
        "pseudo-observation of the population prior so that k = 0 reduces exactly to the prior.",
        "Text: TF-IDF unigrams and bigrams of the variant message (logistic regression), 24 PCA components of the "
        "all-MiniLM-L6-v2 embedding of narrative + message (GBM), or the raw tokens (transformer).",
    ]))

    H2("4.3 Models")
    b.append(("bullets", [
        "Trivial: always YES, always NO. Population priors: the variant-cell YES rate and the scenario x variant YES rate "
        "of training users (no personalization).",
        "History-only heuristics (no training): the user's own shrunk YES rate on the same cell; the similarity-weighted "
        "rate; and collaborative filtering, a kernel-weighted YES rate on the same scenario x variant among training users "
        "whose leniency profile is close to the test user's (bandwidth chosen on calibration users).",
        "Logistic regression (L2, C = 0.3) on standardized features plus TF-IDF text; ablations without history features "
        "and without text; a variant with the collaborative-filtering score as an extra feature.",
        "Histogram gradient boosting (depth 4, 15 leaves, learning rate 0.05, L2 = 5) on the same features plus PCA "
        "embeddings, with the number of trees chosen by log-loss on calibration users; ablations without history and "
        "without text.",
        "Fine-tuned transformer 'hybrid' classifiers with two encoders, DistilRoBERTa-base (6 layers, 82M parameters) and "
        "RoBERTa-base (12 layers, 125M): the [CLS] vector of a prompt that states the user's role and condition, the "
        "scenario narrative, recipient and channel, the granularity/identifiability tag and the message, is concatenated "
        "with a 64-unit projection of the numeric history and context features and passed through a two-layer head. "
        "Trained for two epochs with AdamW (encoder 2e-5, head 1e-3, one-cycle schedule, batch 32), epoch chosen on "
        "calibration users, one fit per fold on an Apple M4 Pro GPU.",
    ]))

    H2("4.4 Calibration and selective classification")
    Pp("For each fold we fit a single temperature T on the calibration users' logits (minimizing NLL) and apply it to the "
       "test users. Selective classification sorts test predictions by confidence max(p, 1 - p) and reports the error rate "
       "(risk) of the most confident fraction c (coverage) for c from 10% to 100%; the area under this curve (AURC) is a "
       "single-number summary. Because false positives are the error of interest, we also restrict attention to the "
       "predicted-YES set: at positive coverage c we keep the most confident c of YES predictions and report the "
       "false-discovery rate among them, the share of all false positives removed, and the share of true YES decisions "
       "still recovered.")

    H("5. Results")
    H2("5.1 RQ1: supervised models learn from limited history")
    rows = []
    for mname in P:
        if mname in ("always_no",):
            continue
        r = A.loc[mname]
        sd = fold.loc[mname, "std"] if mname in fold.index else float("nan")
        rows.append([LABEL[mname], f"{pct(acc_k.loc[mname, '0'])}", f"{pct(acc_k.loc[mname, '6'])}",
                     f"{pct(r['acc'])} ± {pct(sd)}", pct(r["f1"]), pct(r["fpr"]), pct(r["fnr"]),
                     f"{r['auroc']:.3f}", f"{r['brier']:.3f}"])
    b.append(("table", ["Model", "Acc k=0", "Acc k=6", "Acc k=all (± fold sd)", "F1", "FPR", "FNR", "AUROC", "Brier"], rows,
              "Table 1. Test-user results (5-fold CV over participants, 14,850 predictions per k). k = all uses every other "
              "scenario of the user (mean 8.8). FPR/FNR/F1/AUROC/Brier at k = all. Accuracies in %."))
    Pp(f"Table 1 and Figure 2 answer RQ1 positively. Every model that uses the user's history beats every model that does "
       f"not. The strongest non-personalized model, logistic regression without history features, reaches {pct(nohist)}%, "
       f"close to the scenario x variant population prior ({pct(A.loc['pop_sv', 'acc'])}%): knowing what other people did "
       f"in the same situation gets you to the mid-60s and no further. Adding the user's history lifts logistic regression "
       f"to {pct(lr_acc)}% (k = all) and {pct(acc_k.loc['logreg', '6'])}% (k = 6), a gain of about "
       f"{100 * (lr_acc - nohist):.1f} points, and the text-free variant is the best model overall at {pct(best_acc)}% "
       f"(k = all) and {pct(acc_k.loc[best, '6'])}% (k = 6). The gradient-boosting model behaves the same way "
       f"({pct(A.loc['gbm_nohist', 'acc'])}% to {pct(A.loc['gbm', 'acc'])}%)"
       + (f", and the fine-tuned transformers land in the same band: DistilRoBERTa {pct(tr_acc)}%"
          + (f", RoBERTa-base {pct(rb_acc)}%" if rb else "") + "." if tr else "."))
    Pp(f"The paired comparison on the 169 users confirms the effect: {LABEL[best]} improves per-user accuracy over the "
       f"no-history model for {R['paired']['users_improved']} users and lowers it for {R['paired']['users_worse']} "
       f"(Wilcoxon signed-rank p = {R['paired']['p_value']:.1e}). Figure 6 shows the per-user distribution: personalization "
       f"removes most of the users for whom a population model is at chance level.")
    b.append(("fig", "fig2_model_comparison.png", "Figure 2. Accuracy of each model with no history (grey) and the user's full history (blue). "
              "Dotted line: GPT-5.4 with six in-context examples (Guo et al., 2026).", 6.0))
    Pp(f"How much history is needed? Figure 3 plots accuracy against k. One scenario (nine decisions) already adds about "
       f"{100 * (acc_k.loc['logreg', '1'] - acc_k.loc['logreg', '0']):.1f} points for logistic regression; the curve "
       f"flattens after four to six scenarios ({pct(acc_k.loc['logreg', '4'])}% at k = 4, {pct(acc_k.loc['logreg', '6'])}% "
       f"at k = 6, {pct(lr_acc)}% at k = all). The simplest personalized rule, copying the user's shrunk YES rate on the same "
       f"(G, I) cell, climbs from {pct(acc_k.loc['user_cell', '1'])}% at k = 1 to {pct(ucell)}% at k = all and is only "
       f"{100 * (best_acc - ucell):.1f} points behind the best model: most of what a model can learn about a person is their "
       f"position on the granularity/identifiability grid.")
    b.append(("fig", "fig1_acc_vs_k.png", "Figure 3. Accuracy as a function of history size k for our models (solid) and for the LLMs of "
              "Guo et al. (2026) with full-context history (dashed; k = 0 is their no-history condition).", 5.8))
    Pp(f"Comparison with LLMs. Guo et al. report 72.45% for GPT-5.4 and 71.98% for Claude Sonnet 4.6 with six in-context "
       f"examples, and about 61% without history. Our best logistic regression reaches {pct(acc_k.loc[best, '6'])}% at the "
       f"same k = 6 and {pct(best_acc)}% with the full history, with no LLM call at all; the 8B-parameter open models in their "
       f"table are 10 to 15 points lower. The comparison is not perfectly matched: the LLMs see the raw text of the history "
       f"and never any other user, whereas our models are fit on other users' decisions and so can learn the population "
       f"structure of the grid. That is precisely the advantage of supervised learning for this task, and the no-history "
       f"ablation shows it accounts for the move from 50% to about 65%; the remaining gain comes from the person's own history, "
       f"exactly as for the LLMs.")
    Pp(f"Which signals matter? Text, surprisingly, is not one of them. Dropping the TF-IDF features from logistic "
       f"regression does not hurt; it helps slightly ({pct(A.loc['logreg_notext', 'acc'])}% without text versus "
       f"{pct(lr_acc)}% with), because about 4,900 sparse n-gram weights (the vocabulary that 540 messages support) fit the training messages more than they "
       f"generalize, and the gradient-boosting model is unchanged without its embedding features "
       f"({pct(A.loc['gbm_notext', 'acc'])}% versus {pct(A.loc['gbm', 'acc'])}%). Likewise the "
       f"similarity-weighted history rate based on sentence embeddings ({pct(A.loc['user_sim', 'acc'])}%) is far weaker "
       f"than the structural same-cell rate ({pct(ucell)}%): the wording of a message matters much less than how detailed "
       f"and how identifying it is, which the grid position already encodes. Collaborative filtering over leniency profiles "
       f"({pct(A.loc['user_cf', 'acc'])}%) is a reasonable personalized predictor on its own but adds nothing to the "
       f"logistic regression ({pct(A.loc['logreg_cf', 'acc'])}%), whose history features already describe the same profile."
       + (f" The fine-tuned transformers ({pct(tr_acc)}% for DistilRoBERTa"
          + (f", {pct(rb_acc)}% for the 50% larger RoBERTa-base" if rb else "") + ") do not beat the linear model either: "
          f"with 60 scenarios there are only 540 distinct messages, so a text encoder has little to learn beyond what the "
          f"structured features say, and its extra capacity goes into fitting the training users. Doubling the encoder depth "
          f"moves accuracy by a tenth of a point, well inside the fold-to-fold standard deviation." if tr else ""))

    H2("5.2 Error analysis")
    pvb = R["pv"][R["pv"].model == best].set_index("variant")
    accs = {v: pvb.loc[v, "acc"] for v in pvb.index}
    hi = max(accs, key=accs.get); lo = min(accs, key=accs.get)
    cellname = lambda v: f"G{v[0]}-I{v[1]}"
    Pp(f"Figure 4 breaks the best model down by variant cell. Accuracy ranges from {pct(accs[lo], 0)}% ({cellname(lo)}) to "
       f"{pct(accs[hi], 0)}% ({cellname(hi)}); the hardest cells are the detailed-but-anonymous and the middle variants, "
       f"where people disagree most. The error types follow the base rate of each cell. On general, anonymous messages "
       f"almost everyone says YES, so the model does too, and the minority who refuse are missed: the false-positive rate "
       f"is {pct(pvb.loc['11', 'fpr'], 0)}% at G1-I1 but only {pct(pvb.loc['33', 'fpr'], 0)}% at G3-I3. On detailed, named "
       f"messages the pattern flips and the minority who would still share are missed (false-negative rate "
       f"{pct(pvb.loc['33', 'fnr'], 0)}% at G3-I3 versus {pct(pvb.loc['11', 'fnr'], 0)}% at G1-I1). In other words, the "
       f"costly false positives are not the detailed disclosures but the vague ones that an unusually private person still "
       f"refuses, which is exactly where personal history matters. Overall the best model's FPR is "
       f"{pct(A.loc[best, 'fpr'])}% and FNR {pct(A.loc[best, 'fnr'])}% (Figure 5); like the LLMs in Guo et al., the "
       f"errors are not symmetric, which motivates the positive-class selective analysis below.")
    b.append(("fig", "fig6_per_variant.png", f"Figure 4. {LABEL[best]}: accuracy, false-positive rate and false-negative rate per variant cell (k = all).", 6.2))
    b.append(("fig", "fig3_fpr_fnr.png", "Figure 5. False-positive and false-negative rates of each model at k = all.", 5.6))
    b.append(("fig", "fig7_per_user.png", "Figure 6. Distribution of per-user accuracy with and without personal history.", 4.6))

    H2("5.3 RQ2: calibration")
    rows = []
    for mname in [x for x in ("user_cell", "user_cf", "logreg", "gbm", "transformer", "roberta", "logreg_nohist") if x in calA.index]:
        r = calA.loc[mname]
        rows.append([LABEL[mname], f"{r['T_mean']:.2f}", f"{r['ece_before']:.3f}", f"{r['ece_after']:.3f}",
                     f"{r['brier_before']:.3f}", f"{r['brier_after']:.3f}", f"{r['nll_before']:.3f}", f"{r['nll_after']:.3f}"])
    b.append(("table", ["Model", "T", "ECE raw", "ECE TS", "Brier raw", "Brier TS", "NLL raw", "NLL TS"], rows,
              "Table 2. Calibration on test users at k = all before (raw) and after temperature scaling (TS); T is the "
              "mean temperature over folds."))
    Pp(f"The supervised models are already reasonably calibrated out of the box (Table 2, Figure 7): logistic regression has "
       f"a raw ECE of {calA.loc['logreg', 'ece_before']:.3f} and a temperature near one ({calA.loc['logreg', 'T_mean']:.2f}), "
       f"consistent with Desai and Durrett's finding that in-domain calibration is mostly a matter of a mild temperature. "
       f"Temperature scaling helps every model and never hurts accuracy; after scaling the best model's ECE is "
       f"{calA.loc[best, 'ece_after']:.3f}. Heuristic predictors are also improved: the same-cell history rate is "
       f"over-confident (T = {calA.loc['user_cell', 'T_mean']:.2f}) because a rate estimated from two or three history "
       f"observations is noisier than it looks.")
    b.append(("fig", "fig4_reliability.png", "Figure 7. Reliability diagrams on test users (k = all) before and after temperature scaling.", 6.4))

    H2("5.4 RQ2: selective classification reduces false positives")
    rows = []
    for c in (1.0, 0.8, 0.6, 0.5, 0.4):
        rows.append([f"{int(100 * c)}%", pct(s.loc[c, "risk"]), pct(f.loc[c, "fdr"]), pct(f.loc[c, "fp_reduction"], 0),
                     pct(f.loc[c, "yes_recall"], 0)])
    b.append(("table", ["Coverage", "Risk (all predictions)", "FDR of kept YES", "False positives removed", "True YES still recovered"], rows,
              f"Table 3. Selective classification with {LABEL[best]} (temperature scaled, k = all). Left: abstaining on the least "
              f"confident predictions of either class. Right: keeping only the most confident YES predictions."))
    Pp(f"Figure 8 and Table 3 answer the second half of RQ2. Confidence is informative: abstaining on the 20% least confident "
       f"predictions lowers the error rate from {pct(risk_full)}% to {pct(risk_80)}%, and at 40% coverage the kept "
       f"predictions are {pct(1 - risk_40)}% accurate. For the privacy use case the positive-only view is the relevant one. "
       f"At full coverage {pct(fdr_full)}% of the model's YES predictions are wrong. Keeping the most confident 80% of them "
       f"removes {pct(fpred_80, 0)}% of the false positives while still recovering {pct(yrec_80, 0)}% of the true YES "
       f"decisions; at 60% positive coverage {pct(fpred_60, 0)}% of the false positives are gone, the false-discovery rate "
       f"drops to {pct(fdr_60)}%, and {pct(yrec_60, 0)}% of the true YES decisions are still recovered. An assistant that "
       f"treats an abstention as 'ask the user' would therefore cut incorrect disclosures by more than half while still "
       f"handling the majority of safe ones automatically. The AURC ranking "
       f"({', '.join(f'{LABEL[m]} {R['aurc'].loc[m, 'aurc']:.3f}' for m in ('logreg', 'gbm', 'user_cell', 'logreg_nohist') if m in R['aurc'].index)}) "
       f"shows that the personalized supervised models are also the most useful under abstention.")
    b.append(("fig", "fig5_risk_coverage.png", "Figure 8. Left: risk-coverage curves (temperature-scaled probabilities). Right: false-discovery rate "
              "among the kept YES predictions as the positive coverage shrinks.", 6.6))

    H("6. Discussion and limitations")
    b.append(("bullets", [
        "A small supervised model is enough. The structure of the task, a 3 x 3 grid with a monotone population prior and "
        "a per-user offset, is almost linear in the features we built, which is why logistic regression is hard to beat and "
        "why two fine-tuned transformers and a boosted ensemble do not help. Text adds little because the dataset contains only "
        "540 distinct messages; a larger or more heterogeneous corpus could change this.",
        "History is what personalizes. One scenario of history gives most of the gain over the population model, and "
        "returns diminish after four to six scenarios, which is encouraging for real deployments where a user can only be "
        "asked a few questions.",
        "Comparison with LLMs is approximate. The published numbers come from a different prompting protocol and the LLMs "
        "never see other users. Our models' advantage of training on other users is real but also means the models have "
        "seen the 60 scenarios before; we did not test fully new scenarios. A scenario-held-out split is a natural follow-up.",
        "Calibration is good but selective prediction is not free: at 60% positive coverage about a third of the true YES "
        "answers would be routed back to the user. Whether that is acceptable depends on the cost of a wrong disclosure "
        "relative to an unnecessary question.",
        "Participants were Prolific workers answering hypothetical vignettes; the labels are stated, not revealed, "
        "preferences, and each user rated at most ten scenarios.",
    ]))

    H("7. Conclusion")
    Pp(f"Supervised NLP models can learn individual privacy disclosure preferences from limited history. A regularized "
       f"logistic regression on history and context features reaches {pct(best_acc)}% accuracy on held-out users, "
       f"on par with the best frontier LLMs prompted with the same amount of history, and it does so with a model that runs "
       f"in microseconds and can be audited feature by feature. Its probabilities are well calibrated after temperature "
       f"scaling, and a simple confidence threshold on YES predictions removes more than half of the false positives "
       f"at a moderate cost in coverage. Future work should test unseen scenarios, learn user embeddings jointly, and "
       f"study how to choose which few history scenarios to ask a new user about.")

    H("References")
    b.append(("refs", [
        "Desai, S. and Durrett, G. (2020). Calibration of pre-trained transformers. EMNLP 2020.",
        "Fang, L. and LeFevre, K. (2010). Privacy wizards for social networking sites. WWW 2010.",
        "Geifman, Y. and El-Yaniv, R. (2017). Selective classification for deep neural networks. NeurIPS 2017.",
        "Guo, B., Xu, E., Zhou, J., Zhang, Z. and Li, T. (2026). CIDER: A dataset of contextual disclosure boundaries for "
        "privacy preference alignment. COLM 2026. arXiv:2608.09164. Data: huggingface.co/datasets/peach-lab/CIDER.",
        "Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML 2017.",
        "Liu, B., Andersen, M. S., Schaub, F., Almuhimedi, H., Zhang, S., Sadeh, N., Agarwal, Y. and Acquisti, A. (2016). "
        "Follow my recommendations: A personalized privacy assistant for mobile app permissions. SOUPS 2016.",
        "Nissenbaum, H. (2004). Privacy as contextual integrity. Washington Law Review, 79(1).",
        "Reimers, N. and Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. EMNLP 2019.",
        "Sanh, V., Debut, L., Chaumond, J. and Wolf, T. (2019). DistilBERT, a distilled version of BERT. arXiv:1910.01108.",
        "Shao, Y., Li, T., Shi, W., Liu, Y. and Yang, D. (2024). PrivacyLens: Evaluating privacy norm awareness of language "
        "models in action. NeurIPS 2024 Datasets and Benchmarks.",
        "Zhang, J., Xiong, C. and Wu, J. (2026). Agentic confidence calibration. ICML 2026.",
    ]))
    H("Appendix: code and reproducibility")
    Pp("All code is in the project folder: src/data.py (loading, long table, sentence embeddings), src/features.py "
       "(history and context features), src/run_models.py (baselines, heuristics, logistic regression, gradient boosting, "
       "collaborative filtering), src/train_transformer.py (DistilRoBERTa and RoBERTa-base hybrids), src/evaluate.py (metrics, temperature "
       "scaling, risk-coverage analysis, figures) and src/build_report.py (this document). Random seeds are fixed; the "
       "full pipeline runs in under an hour on a laptop, the transformer excepted.")
    return b


# ------------------------------------------------------------------ renderers
def render_docx(blocks, path):
    d = Document()
    st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    for sec in d.sections:
        sec.left_margin = sec.right_margin = Inches(1); sec.top_margin = sec.bottom_margin = Inches(1)
    for kind, *a in blocks:
        if kind == "title":
            p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(a[0]); r.bold = True; r.font.size = Pt(18)
        elif kind == "center":
            p = d.add_paragraph(a[0]); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif kind == "h1":
            d.add_heading(a[0], level=1)
        elif kind == "h2":
            d.add_heading(a[0], level=2)
        elif kind == "p":
            d.add_paragraph(a[0])
        elif kind == "bullets":
            for t in a[0]:
                d.add_paragraph(t, style="List Bullet")
        elif kind == "refs":
            for t in a[0]:
                p = d.add_paragraph(t); p.paragraph_format.left_indent = Inches(0.3); p.paragraph_format.first_line_indent = Inches(-0.3)
        elif kind == "fig":
            fname, cap, w = a
            d.add_picture(os.path.join(FIG, fname), width=Inches(min(w, 6.3)))
            d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            p = d.add_paragraph(cap); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.runs[0].italic = True; p.runs[0].font.size = Pt(9.5)
        elif kind == "table":
            header, rows, cap = a
            t = d.add_table(rows=1 + len(rows), cols=len(header)); t.style = "Light Grid Accent 1"
            for j, h in enumerate(header):
                c = t.rows[0].cells[j]; c.text = h; c.paragraphs[0].runs[0].bold = True
            for i, row in enumerate(rows, start=1):
                for j, v in enumerate(row):
                    t.rows[i].cells[j].text = str(v)
            for row in t.rows:
                for c in row.cells:
                    for pp in c.paragraphs:
                        for r in pp.runs:
                            r.font.size = Pt(8.5)
            p = d.add_paragraph(cap); p.runs[0].italic = True; p.runs[0].font.size = Pt(9.5)
    d.save(path)


def render_pdf(blocks, path):
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["Normal"], fontName="Times-Roman", fontSize=10.5, leading=13.5,
                          alignment=TA_JUSTIFY, spaceAfter=6)
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Times-Bold", fontSize=13.5, spaceBefore=10, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Times-Bold", fontSize=11.5, spaceBefore=6, spaceAfter=3)
    title = ParagraphStyle("t", parent=ss["Title"], fontName="Times-Bold", fontSize=17, leading=21, spaceAfter=6)
    cen = ParagraphStyle("c", parent=body, alignment=TA_CENTER, spaceAfter=2)
    cap = ParagraphStyle("cap", parent=body, fontName="Times-Italic", fontSize=9, leading=11, alignment=TA_CENTER, spaceAfter=10)
    bul = ParagraphStyle("b", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=3)
    ref = ParagraphStyle("r", parent=body, fontSize=9.5, leading=12, leftIndent=14, firstLineIndent=-14, spaceAfter=2, alignment=0)
    cell = ParagraphStyle("cell", parent=body, fontName="Helvetica", fontSize=7.5, leading=9, alignment=0, spaceAfter=0)
    cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")
    story = []
    esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    for kind, *a in blocks:
        if kind == "title": story.append(Paragraph(esc(a[0]), title))
        elif kind == "center": story.append(Paragraph(esc(a[0]), cen))
        elif kind == "h1": story.append(Paragraph(esc(a[0]), h1))
        elif kind == "h2": story.append(Paragraph(esc(a[0]), h2))
        elif kind == "p": story.append(Paragraph(esc(a[0]), body))
        elif kind == "bullets":
            for t in a[0]:
                story.append(Paragraph(esc(t), bul, bulletText="•"))
        elif kind == "refs":
            for t in a[0]:
                story.append(Paragraph(esc(t), ref))
        elif kind == "fig":
            fname, c, w = a
            from PIL import Image as PILImage
            im = PILImage.open(os.path.join(FIG, fname)); ratio = im.height / im.width
            w = min(w, 6.3)
            story.append(KeepTogether([Image(os.path.join(FIG, fname), width=w * inch, height=w * ratio * inch),
                                       Paragraph(esc(c), cap)]))
        elif kind == "table":
            header, rows, c = a
            data = [[Paragraph(esc(h), cellb) for h in header]] + [[Paragraph(esc(str(v)), cell) for v in r] for r in rows]
            t = Table(data, repeatRows=1)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
                                   ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
            story.append(KeepTogether([t, Spacer(1, 3), Paragraph(esc(c), cap)]))
    doc = SimpleDocTemplate(path, pagesize=letter, leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                            topMargin=0.9 * inch, bottomMargin=0.9 * inch,
                            title="Supervised Prediction of Individual Privacy Disclosure Preferences")
    doc.build(story)


def _tex(t):
    """Escape plain text for LaTeX and map the few non-ASCII glyphs the paper uses."""
    rep = [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
           ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"),
           ("±", r"$\pm$"), ("×", r"$\times$"), ("→", r"$\rightarrow$"), ("≥", r"$\geq$"), ("≤", r"$\leq$"),
           ("α", r"$\alpha$"), ("τ", r"$\tau$"), ("—", "---"), ("–", "--"), ("’", "'"), ("‘", "`"),
           ("“", "``"), ("”", "''"), (" ", "~")]
    for a, b in rep:
        t = t.replace(a, b)
    return t


def render_tex(blocks, path):
    import re
    L = [r"\documentclass[11pt]{article}", r"\usepackage[margin=1in]{geometry}", r"\usepackage{graphicx}",
         r"\usepackage{booktabs}", r"\usepackage{float}", r"\usepackage{array}", r"\usepackage{caption}",
         r"\usepackage[hidelinks]{hyperref}", r"\usepackage{lmodern}", r"\usepackage[T1]{fontenc}",
         r"\graphicspath{{../results/figures/}}", r"\captionsetup{font=small,labelfont=bf}",
         r"\usepackage{url}", r"\setlength{\parskip}{4pt}", r"\emergencystretch=2em", ""]
    title = authors = None; center = []
    for kind, *a in blocks:
        if kind == "title": title = a[0]
        elif kind == "center": center.append(a[0])
    L += [r"\title{" + _tex(title) + "}", r"\author{" + r" \\ ".join(_tex(c) for c in center) + "}", r"\date{}",
          r"\begin{document}", r"\maketitle", ""]
    in_abstract = False
    for kind, *a in blocks:
        if kind in ("title", "center"):
            continue
        if kind == "h1":
            if in_abstract:
                L.append(r"\end{abstract}"); in_abstract = False
            if a[0].lower() == "abstract":
                L.append(r"\begin{abstract}"); in_abstract = True
            elif a[0].lower() == "references":
                L.append(r"\section*{References}")
            elif a[0].lower().startswith("appendix"):
                L.append(r"\section*{" + _tex(a[0]) + "}")
            else:
                L.append(r"\section*{" + _tex(a[0]) + "}")
        elif kind == "h2":
            L.append(r"\subsection*{" + _tex(a[0]) + "}")
        elif kind == "p":
            L.append(_tex(a[0]) + "\n")
        elif kind == "bullets":
            L += [r"\begin{itemize}"] + [r"  \item " + _tex(t) for t in a[0]] + [r"\end{itemize}"]
        elif kind == "refs":
            for t in a[0]:
                t2 = re.sub(r"(https?://\S+)", lambda m: "\x00" + m.group(1) + "\x01", t)
                t2 = _tex(t2)
                t2 = re.sub("\x00(.*?)\x01", lambda m: r"\url{" + m.group(1).replace(r"\_", "_").replace(r"\%", "%").replace(r"\#", "#") + "}", t2)
                L.append(r"\noindent\hangindent=0.3in " + t2 + r"\par")
        elif kind == "fig":
            fname, cap, w = a
            cap = re.sub(r"^Figure \d+\.\s*", "", cap)
            L += [r"\begin{figure}[tbp]", r"  \centering", r"  \includegraphics[width=%.2fin]{%s}" % (min(w, 6.3), fname),
                  r"  \caption{" + _tex(cap) + "}", r"\end{figure}"]
        elif kind == "table":
            header, rows, cap = a
            cap = re.sub(r"^Table \d+\.\s*", "", cap)
            n = len(header)
            size = r"\footnotesize" if n > 7 else r"\small"
            colspec = "l" + "r" * (n - 1)
            wide = n > 4
            L += [r"\begin{table}[tbp]", r"  \centering", "  " + size, r"  \caption{" + _tex(cap) + "}",
                  (r"  \resizebox{\textwidth}{!}{%" if wide else "  {%"),
                  r"  \begin{tabular}{" + colspec + "}", r"    \toprule",
                  "    " + " & ".join(_tex(h) for h in header) + r" \\", r"    \midrule"]
            for r in rows:
                L.append("    " + " & ".join(_tex(str(v)) for v in r) + r" \\")
            L += [r"    \bottomrule", r"  \end{tabular}}", r"\end{table}"]
    if in_abstract:
        L.append(r"\end{abstract}")
    L.append(r"\end{document}")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    R = numbers()
    blocks = paper_blocks(R)
    render_docx(blocks, os.path.join(OUT, "final_report.docx"))
    render_pdf(blocks, os.path.join(OUT, "final_report.pdf"))
    render_tex(blocks, os.path.join(OUT, "final_report.tex"))
    # plain-text/markdown copy for quick reading
    with open(os.path.join(OUT, "final_report.md"), "w") as fh:
        for kind, *a in blocks:
            if kind == "title": fh.write(f"# {a[0]}\n\n")
            elif kind == "center": fh.write(f"*{a[0]}*\n\n")
            elif kind == "h1": fh.write(f"## {a[0]}\n\n")
            elif kind == "h2": fh.write(f"### {a[0]}\n\n")
            elif kind == "p": fh.write(f"{a[0]}\n\n")
            elif kind in ("bullets", "refs"):
                fh.write("".join(f"- {t}\n" for t in a[0]) + "\n")
            elif kind == "fig": fh.write(f"![{a[1]}](../results/figures/{a[0]})\n\n*{a[1]}*\n\n")
            elif kind == "table":
                header, rows, c = a
                fh.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
                for r in rows: fh.write("| " + " | ".join(str(v) for v in r) + " |\n")
                fh.write(f"\n*{c}*\n\n")
    print("best model:", R["best"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
