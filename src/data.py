"""Data loading and preprocessing for the CIDER privacy-disclosure dataset.

CIDER (Guo et al., 2026) ships two JSONL files:
  * data/scenarios.jsonl    - 60 scenarios, each with 9 disclosure variants
                              (variant_{g}{i}: g = granularity 1..3, i = identifiability 1..3)
  * data/user_ratings.jsonl - 169 participants, each rating up to 10 scenarios x 9 variants
                              (s{k}_var{gi}_rating: 1.0 = YES (willing to disclose), 2.0 = NO)

This module turns the wide ratings file into one long table with one row per
binary annotation (14,850 rows) and attaches scenario/participant metadata.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")
CACHE_DIR = os.path.join(ROOT, "cache")

VARIANTS = [f"{g}{i}" for g in (1, 2, 3) for i in (1, 2, 3)]  # "11" .. "33"
PARTICIPANT_META = [
    "Participant_ID", "Role", "Condition", "Age", "Sex", "education_level",
    "AI_use", "AI_attitude", "Need_for_Privacy",
]
SCENARIO_META = [
    "scenario_id", "scenario_type", "data_recipient_type", "transmission_principle_type",
    "source", "data_type", "data_sender", "data_subject", "data_recipient",
    "transmission_principle", "3rd_narrative",
]


def load_raw():
    scenarios = pd.read_json(os.path.join(DATA_DIR, "scenarios.jsonl"), lines=True)
    ratings = pd.read_json(os.path.join(DATA_DIR, "user_ratings.jsonl"), lines=True)
    return scenarios, ratings


def build_long_table() -> pd.DataFrame:
    """One row per (participant, scenario, variant) annotation.

    Columns added:
      pid, scenario_id, slot, variant ("11".."33"), g (1-3), i (1-3),
      y (1 = YES / willing to disclose, 0 = NO), variant_text, plus metadata.
    """
    scenarios, ratings = load_raw()
    rows = []
    for _, r in ratings.iterrows():
        for k in range(10):
            sid = r.get(f"s{k}_id")
            if not isinstance(sid, str) or sid == "":
                continue
            for v in VARIANTS:
                val = r.get(f"s{k}_var{v}_rating")
                if pd.isna(val):
                    continue
                rows.append({
                    "pid": r["Participant_ID"],
                    "slot": k,
                    "scenario_id": sid,
                    "variant": v,
                    "g": int(v[0]),
                    "i": int(v[1]),
                    "y": 1 if float(val) == 1.0 else 0,
                })
    long = pd.DataFrame(rows)
    # participant metadata
    pmeta = ratings[PARTICIPANT_META].rename(columns={"Participant_ID": "pid"})
    long = long.merge(pmeta, on="pid", how="left")
    # scenario metadata + variant text
    smeta = scenarios[SCENARIO_META].copy()
    long = long.merge(smeta, on="scenario_id", how="left")
    text_map = {}
    for _, s in scenarios.iterrows():
        for v in VARIANTS:
            text_map[(s["scenario_id"], v)] = s[f"variant_{v}_cleaned"]
    long["variant_text"] = [text_map[(s, v)] for s, v in zip(long["scenario_id"], long["variant"])]
    long["uid"] = long["pid"].str.replace("P", "").astype(int)
    long = long.sort_values(["uid", "slot", "variant"]).reset_index(drop=True)
    return long


@lru_cache(maxsize=1)
def get_long() -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, "long.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    long = build_long_table()
    try:
        long.to_parquet(path)
    except Exception:
        long.to_pickle(path.replace(".parquet", ".pkl"))
    return long


def variant_texts() -> pd.DataFrame:
    """540 rows: (scenario_id, variant, text) for embedding."""
    scenarios, _ = load_raw()
    rows = []
    for _, s in scenarios.iterrows():
        for v in VARIANTS:
            rows.append({"scenario_id": s["scenario_id"], "variant": v,
                         "text": s[f"variant_{v}_cleaned"], "narrative": s["3rd_narrative"]})
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def get_embeddings() -> dict:
    """Sentence-transformer (all-MiniLM-L6-v2) embeddings of each variant text.

    Returns dict (scenario_id, variant) -> unit-norm np.ndarray[384].
    Cached on disk so the model is only run once.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, "variant_emb.npz")
    vt = variant_texts()
    keys = [f"{s}|{v}" for s, v in zip(vt["scenario_id"], vt["variant"])]
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        emb = z["emb"]
        keys = list(z["keys"])
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        texts = [f"{n} Message: {t}" for n, t in zip(vt["narrative"], vt["text"])]
        emb = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
        np.savez(path, emb=emb, keys=np.array(keys))
    out = {}
    for k, e in zip(keys, emb):
        s, v = k.split("|")
        out[(s, v)] = e
    return out


if __name__ == "__main__":
    long = get_long()
    print(long.shape)
    print("YES rate:", long.y.mean().round(4))
    print(long.groupby("variant").y.mean().round(3))
    print(long.groupby("pid").scenario_id.nunique().value_counts())
    emb = get_embeddings()
    print("embeddings:", len(emb), next(iter(emb.values())).shape)
