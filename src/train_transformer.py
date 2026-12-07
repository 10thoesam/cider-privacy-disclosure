"""Fine-tune a pretrained transformer for personalized disclosure prediction.

Architecture ("hybrid" encoder):
    text  --> DistilRoBERTa --> [CLS] (768)  --\
                                                 concat --> MLP --> P(YES)
    history + context features --> Linear+ReLU (64) --/

The text carries the full semantic context of the *target* (role, scenario
narrative, recipient, channel, granularity / identifiability tag and the
message variant itself).  The user's *history* enters through the numeric
history features of features.py (shrunk YES-rates, similarity-weighted rate,
9-cell leniency profile), so a single model handles any history size k.

Same 5-fold participant split as run_models.py; the calibration users of each
fold are used for epoch selection and later for temperature scaling.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

from data import RESULTS_DIR, get_embeddings, get_long
from features import PopulationPriors, build_examples, participant_meta, scenario_meta, user_tables
from run_models import EVAL_KS, SEED, make_folds, split_cal

MODEL_NAME = "distilroberta-base"
TRAIN_KS = [0, 2, 6, "all"]
MAX_LEN = 128
ROLE_TXT = {"data_sender": "the person sharing the information",
            "data_subject": "the person the information is about",
            "data_recipient": "the person receiving the information"}


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_text(meta, long):
    sm = long.drop_duplicates("scenario_id").set_index("scenario_id")
    pm = long.drop_duplicates("pid").set_index("pid")
    tm = long.drop_duplicates(["scenario_id", "variant"]).set_index(["scenario_id", "variant"])["variant_text"]
    gtxt = {1: "general", 2: "moderately detailed", 3: "very detailed"}
    itxt = {1: "not identifiable", 2: "partially identifiable", 3: "fully identifiable"}
    texts = []
    for pid, s, v in zip(meta.pid, meta.scenario_id, meta.variant):
        r = sm.loc[s]
        p = pm.loc[pid]
        texts.append(
            f"You are {ROLE_TXT[p['Role']]}. "
            f"{'An AI assistant drafts the message.' if p['Condition'] == 'AI' else ''} "
            f"Context: {r['3rd_narrative']} Recipient: {r['data_recipient']}; channel: {r['transmission_principle']}. "
            f"Message ({gtxt[int(v[0])]}, {itxt[int(v[1])]}): {tm.loc[(s, v)]}"
        )
    return texts


class HybridClassifier(nn.Module):
    def __init__(self, n_feat, name=MODEL_NAME, feat_dim=64, hidden=256, dropout=0.2):
        """name: any Hugging Face encoder checkpoint, e.g. distilroberta-base or roberta-base."""
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        d = self.enc.config.hidden_size
        self.feat = nn.Sequential(nn.Linear(n_feat, feat_dim), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d + feat_dim, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, input_ids, attention_mask, feats):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        z = torch.cat([h, self.feat(feats)], dim=-1)
        return self.head(z).squeeze(-1)


def encode(tok, texts):
    return tok(texts, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")


@torch.no_grad()
def predict(model, enc, F, dev, bs=128):
    model.eval()
    out = []
    for i in range(0, len(F), bs):
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
            logits = model(enc["input_ids"][i:i + bs].to(dev), enc["attention_mask"][i:i + bs].to(dev),
                           F[i:i + bs].to(dev))
        out.append(torch.sigmoid(logits.float()).cpu())
    return torch.cat(out).numpy()


def run(epochs=3, bs=32, lr_enc=2e-5, lr_head=1e-3, folds_to_run=None, out_name="transformer", model_name=MODEL_NAME):
    dev = device()
    print("device:", dev, "encoder:", model_name, flush=True)
    long = get_long()
    emb = get_embeddings()
    tables, smeta, pmeta = user_tables(long), scenario_meta(long), participant_meta(long)
    folds = make_folds(long)
    tok = AutoTokenizer.from_pretrained(model_name)
    all_preds = []
    for fi, test_pids in enumerate(folds):
        if folds_to_run is not None and fi not in folds_to_run:
            continue
        t0 = time.time()
        torch.manual_seed(SEED + fi)
        train_all = [p for f in folds if f is not test_pids for p in f]
        fit_pids, cal_pids = split_cal(train_all, SEED + fi)
        priors = PopulationPriors(long[long.pid.isin(fit_pids)])
        Xtr, mtr = build_examples(long, fit_pids, priors, emb, TRAIN_KS, seed=100 + fi, draws_per_k=1,
                                  tables=tables, smeta=smeta, pmeta=pmeta, loo=True)
        Xca, mca = build_examples(long, cal_pids, priors, emb, EVAL_KS, seed=200 + fi, draws_per_k=1,
                                  tables=tables, smeta=smeta, pmeta=pmeta)
        Xte, mte = build_examples(long, test_pids, priors, emb, EVAL_KS, seed=300 + fi, draws_per_k=1,
                                  tables=tables, smeta=smeta, pmeta=pmeta)
        sc = StandardScaler().fit(Xtr)
        Ftr = torch.tensor(sc.transform(Xtr), dtype=torch.float32)
        Fca = torch.tensor(sc.transform(Xca), dtype=torch.float32)
        Fte = torch.tensor(sc.transform(Xte), dtype=torch.float32)
        Etr, Eca, Ete = (encode(tok, build_text(m, long)) for m in (mtr, mca, mte))
        ytr = torch.tensor(mtr.y.to_numpy(), dtype=torch.float32)
        print(f"fold {fi}: {len(Ftr)} train rows, {len(Fca)} cal, {len(Fte)} test [{time.time() - t0:.0f}s]",
              flush=True)

        model = HybridClassifier(Ftr.shape[1], name=model_name).to(dev)
        opt = torch.optim.AdamW([
            {"params": model.enc.parameters(), "lr": lr_enc},
            {"params": list(model.feat.parameters()) + list(model.head.parameters()), "lr": lr_head},
        ], weight_decay=0.01)
        n_steps = epochs * ((len(Ftr) + bs - 1) // bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr_enc, lr_head], total_steps=n_steps,
                                                    pct_start=0.1, anneal_strategy="linear")
        loss_fn = nn.BCEWithLogitsLoss()
        use_amp = dev.type == "cuda"          # fp16 mixed precision on NVIDIA GPUs (2-3x faster); fp32 elsewhere
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        best_acc, best_state = -1, None
        g = torch.Generator().manual_seed(SEED + fi)
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(Ftr), generator=g)
            tot, nb = 0.0, 0
            for i in range(0, len(perm), bs):
                idx = perm[i:i + bs]
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(Etr["input_ids"][idx].to(dev), Etr["attention_mask"][idx].to(dev), Ftr[idx].to(dev))
                    loss = loss_fn(logits.float(), ytr[idx].to(dev))
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += loss.item()
                nb += 1
                if nb % 200 == 0:
                    print(f"  ep{ep} step {nb} loss {tot / nb:.4f} [{time.time() - t0:.0f}s]", flush=True)
            pca = predict(model, Eca, Fca, dev)
            acc = ((pca >= 0.5).astype(int) == mca.y.to_numpy()).mean()
            print(f"  epoch {ep}: train loss {tot / nb:.4f}  cal acc {acc:.4f} [{time.time() - t0:.0f}s]", flush=True)
            if acc > best_acc:
                best_acc = acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        pca = predict(model, Eca, Fca, dev)
        pte = predict(model, Ete, Fte, dev)
        all_preds.append(mca.assign(fold=fi, split="cal", p=pca))
        all_preds.append(mte.assign(fold=fi, split="test", p=pte))
        te = mte.assign(p=pte)
        te = te[te.k == "all"]
        print(f"fold {fi} test acc (k=all): {((te.p >= 0.5).astype(int) == te.y).mean():.4f} "
              f"[{time.time() - t0:.0f}s]", flush=True)
        pd.concat(all_preds, ignore_index=True).to_csv(os.path.join(RESULTS_DIR, f"preds_{out_name}.csv"), index=False)
        del model, opt
        if dev.type == "mps":
            torch.mps.empty_cache()
    df = pd.concat(all_preds, ignore_index=True)
    df.to_csv(os.path.join(RESULTS_DIR, f"preds_{out_name}.csv"), index=False)
    te = df[(df.split == "test") & (df.k == "all")]
    print(f"transformer test acc (k=all): {((te.p >= 0.5).astype(int) == te.y).mean():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--out", default="transformer")
    ap.add_argument("--model", default=MODEL_NAME, help="encoder checkpoint, e.g. roberta-base")
    a = ap.parse_args()
    run(epochs=a.epochs, bs=a.bs, folds_to_run=a.folds, out_name=a.out, model_name=a.model)
