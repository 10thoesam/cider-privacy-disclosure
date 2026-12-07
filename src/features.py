"""Feature construction for personalized disclosure prediction.

Every example is a *target* annotation (user u, scenario s, variant v) together
with a *history* H: a subset of the user's other scenarios, each with its nine
YES/NO decisions.  Features fall in three groups:

  1. target-context features: granularity/identifiability of the variant,
     scenario metadata (recipient type, transmission principle, ...),
     the participant's role / condition / questionnaire scores, and
     population priors estimated on *training users only*;
  2. history features: shrunk YES-rates of the user over H, overall, on the
     same (g, i) cell, same granularity, same identifiability, same recipient
     type, similarity-weighted by sentence-embedding cosine, plus the user's
     9-cell "leniency profile";
  3. text: either a TF-IDF vector or a MiniLM sentence embedding of the
     variant text (handled by the caller; here we just return the text).

History size k is a first-class variable so we can study RQ1 (learning from
*limited* history) by varying k in {0, 1, 2, 4, 6, all}.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import VARIANTS

CAT_COLS = {
    "scenario_type": ["self", "others"],
    "data_recipient_type": ["close_network", "professional_or_role_based_network", "public_network"],
    "transmission_principle_type": ["private", "internal", "public"],
    "source": ["crowdsourcing", "literature", "regulation"],
    "Role": ["data_sender", "data_subject", "data_recipient"],
    "Condition": ["Human", "AI"],
    "Sex": ["Male", "Female"],
}
SHRINK_A = 1.0     # pseudo-count toward prior for history rates
POP_SHRINK = 2.0   # pseudo-count for population (scenario, variant) priors
SIM_TAU = 0.1      # softmax temperature on cosine similarity


def shrunk_rate(y, prior, a=SHRINK_A):
    y = np.asarray(y, dtype=float)
    return (y.sum() + a * prior) / (len(y) + a)


class PopulationPriors:
    """YES-rate priors estimated on the training users only (no leakage)."""

    def __init__(self, train_long: pd.DataFrame):
        self.p_global = train_long.y.mean()
        self.p_cell = train_long.groupby("variant").y.mean().to_dict()
        g = train_long.groupby(["scenario_id", "variant"]).y.agg(["sum", "count"])
        self.sv_sum = {k: (r["sum"], r["count"]) for k, r in g.iterrows()}
        self.p_sv = {k: (a + POP_SHRINK * self.p_cell[k[1]]) / (n + POP_SHRINK) for k, (a, n) in self.sv_sum.items()}
        gs = train_long.groupby("scenario_id").y.agg(["sum", "count"])
        self.s_sum = {s: (r["sum"], r["count"]) for s, r in gs.iterrows()}
        self.p_s = {s: (a + POP_SHRINK * self.p_global) / (n + POP_SHRINK) for s, (a, n) in self.s_sum.items()}
        # role-specific cell prior
        gr = train_long.groupby(["Role", "variant"]).y.mean()
        self.p_role_cell = gr.to_dict()

    def sv(self, s, v, y_own=None):
        """(scenario, variant) prior; pass y_own to exclude the user's own label (leave-one-out,
        used for *training* users so the feature has the same meaning as at test time)."""
        if (s, v) not in self.sv_sum:
            return self.p_cell[v]
        a, n = self.sv_sum[(s, v)]
        if y_own is not None:
            a, n = a - y_own, n - 1
        return (a + POP_SHRINK * self.p_cell[v]) / (n + POP_SHRINK)

    def s(self, s, y_own_sum=None, n_own=0):
        if s not in self.s_sum:
            return self.p_global
        a, n = self.s_sum[s]
        if y_own_sum is not None:
            a, n = a - y_own_sum, n - n_own
        return (a + POP_SHRINK * self.p_global) / (n + POP_SHRINK)


def user_tables(long: pd.DataFrame):
    """pid -> {scenario_id: np.array of 9 labels ordered by VARIANTS}"""
    tables = {}
    for (pid, sid), grp in long.groupby(["pid", "scenario_id"]):
        vec = grp.set_index("variant").loc[VARIANTS, "y"].to_numpy()
        tables.setdefault(pid, {})[sid] = vec
    return tables


def scenario_meta(long: pd.DataFrame):
    cols = ["scenario_type", "data_recipient_type", "transmission_principle_type", "source"]
    return long.drop_duplicates("scenario_id").set_index("scenario_id")[cols].to_dict("index")


def participant_meta(long: pd.DataFrame):
    cols = ["Role", "Condition", "Age", "Sex", "education_level", "AI_use", "AI_attitude", "Need_for_Privacy"]
    return long.drop_duplicates("pid").set_index("pid")[cols].to_dict("index")


def choose_history(all_hist, k, rng):
    """Pick k of the user's other scenarios (k='all' -> every one)."""
    if k == "all" or k >= len(all_hist):
        return list(all_hist)
    if k == 0:
        return []
    idx = rng.choice(len(all_hist), size=k, replace=False)
    return [all_hist[j] for j in sorted(idx)]


def build_examples(long, pids, priors: PopulationPriors, emb, ks, seed, draws_per_k=1,
                   tables=None, smeta=None, pmeta=None, loo=False):
    """Create feature rows for every (user in pids, target scenario, k, draw).

    loo=True: the users are part of the set the priors were estimated on, so population
    priors are computed leave-one-user-out (their own labels removed).
    Returns (X: DataFrame of numeric features, meta: DataFrame with ids/labels/text).
    """
    tables = tables or user_tables(long)
    smeta = smeta or scenario_meta(long)
    pmeta = pmeta or participant_meta(long)
    rng = np.random.default_rng(seed)
    feat_rows, meta_rows = [], []
    E = {}  # cache of embedding matrices per scenario (9 x d)
    for sid in long.scenario_id.unique():
        E[sid] = np.stack([emb[(sid, v)] for v in VARIANTS])

    for pid in pids:
        scen = tables[pid]
        sids = sorted(scen)
        pm = pmeta[pid]
        for t in sids:
            others = [s for s in sids if s != t]
            Et = E[t]
            for k in ks:
                kk = k if k == "all" else min(k, len(others))
                n_draws = draws_per_k if kk not in (0, len(others)) else 1
                for d in range(n_draws):
                    H = choose_history(others, kk, rng)
                    f_hist = history_features(t, H, scen, smeta, Et, E, priors, pm)
                    for j, v in enumerate(VARIANTS):
                        f = dict(f_hist[j])
                        own = (int(scen[t][j]), int(scen[t].sum())) if loo else None
                        f.update(target_features(t, v, pm, smeta, priors, own))
                        feat_rows.append(f)
                        meta_rows.append({
                            "pid": pid, "scenario_id": t, "variant": v, "k": k,
                            "k_eff": len(H), "draw": d, "y": int(scen[t][j]),
                        })
    X = pd.DataFrame(feat_rows).fillna(0.0)
    meta = pd.DataFrame(meta_rows)
    return X, meta


def target_features(t, v, pm, smeta, priors, own=None):
    g, i = int(v[0]), int(v[1])
    if own is None:
        pop_sv, pop_s = priors.sv(t, v), priors.s(t)
    else:
        pop_sv, pop_s = priors.sv(t, v, y_own=own[0]), priors.s(t, y_own_sum=own[1], n_own=9)
    f = {"g": g, "i": i, "g_x_i": g * i,
         "g2": float(g == 2), "g3": float(g == 3), "i2": float(i == 2), "i3": float(i == 3),
         "pop_cell": priors.p_cell[v], "pop_sv": pop_sv, "pop_s": pop_s,
         "pop_role_cell": priors.p_role_cell.get((pm["Role"], v), priors.p_cell[v]),
         "age": float(pm["Age"]) / 100.0, "edu": float(pm["education_level"]),
         "ai_use": float(pm["AI_use"]), "ai_att": float(pm["AI_attitude"]),
         "nfp": float(pm["Need_for_Privacy"])}
    sm = smeta[t]
    for col, levels in CAT_COLS.items():
        val = pm[col] if col in pm else sm[col]
        for lv in levels[1:]:
            f[f"{col}={lv}"] = float(val == lv)
    return f


def history_features(t, H, scen, smeta, Et, E, priors, pm):
    """Return a list of 9 dicts (one per target variant) of history features."""
    n = len(H)
    out = []
    if n == 0:
        for j, v in enumerate(VARIANTS):
            p0 = priors.p_cell[v]
            f = {"h_n": 0.0, "h_has": 0.0, "h_all": priors.p_global, "h_cell": p0, "h_g": p0,
                 "h_i": p0, "h_sim": p0, "h_rtype": p0, "h_tptype": p0, "h_stype": p0,
                 "h_all_dev": 0.0, "h_cell_dev": 0.0, "h_sim_dev": 0.0,
                 "h_allno": 0.0, "h_allyes": 0.0}
            for u in VARIANTS:
                f[f"h_prof_{u}"] = priors.p_cell[u]
            out.append(f)
        return out

    Y = np.stack([scen[s] for s in H])             # n x 9
    EH = np.concatenate([E[s] for s in H], axis=0)  # 9n x d
    yflat = Y.reshape(-1)
    sims = EH @ Et.T                                # 9n x 9
    W = np.exp((sims - sims.max(axis=0)) / SIM_TAU)
    W = W / W.sum(axis=0, keepdims=True)
    sim_rate = (W * yflat[:, None]).sum(axis=0)    # 9
    all_rate = shrunk_rate(yflat, priors.p_global, a=SHRINK_A * 3)
    sm_t = smeta[t]
    same_r = np.array([smeta[s]["data_recipient_type"] == sm_t["data_recipient_type"] for s in H])
    same_tp = np.array([smeta[s]["transmission_principle_type"] == sm_t["transmission_principle_type"] for s in H])
    same_st = np.array([smeta[s]["scenario_type"] == sm_t["scenario_type"] for s in H])
    allno = float((Y.sum(axis=1) == 0).mean())
    allyes = float((Y.sum(axis=1) == 9).mean())
    prof = {f"h_prof_{u}": shrunk_rate(Y[:, jj], priors.p_cell[u]) for jj, u in enumerate(VARIANTS)}
    for j, v in enumerate(VARIANTS):
        g, i = int(v[0]), int(v[1])
        p0 = priors.p_cell[v]
        cell = shrunk_rate(Y[:, j], p0)
        gmask = np.array([int(u[0]) == g for u in VARIANTS])
        imask = np.array([int(u[1]) == i for u in VARIANTS])
        f = {"h_n": float(n), "h_has": 1.0, "h_all": all_rate, "h_cell": cell,
             "h_g": shrunk_rate(Y[:, gmask].reshape(-1), p0, a=2.0),
             "h_i": shrunk_rate(Y[:, imask].reshape(-1), p0, a=2.0),
             "h_sim": float(sim_rate[j]),
             "h_rtype": shrunk_rate(Y[same_r, j], p0) if same_r.any() else cell,
             "h_tptype": shrunk_rate(Y[same_tp, j], p0) if same_tp.any() else cell,
             "h_stype": shrunk_rate(Y[same_st, j], p0) if same_st.any() else cell,
             "h_all_dev": all_rate - priors.p_global, "h_cell_dev": cell - p0,
             "h_sim_dev": float(sim_rate[j]) - p0,
             "h_allno": allno, "h_allyes": allyes}
        f.update(prof)
        out.append(f)
    return out
