"""Pick the fewest prototypical sentences that bring every label to 50 human positives.

Purposive, not a probability sample: the set anchors the codebook (definition + anchor examples,
Mayring 2000/2014) and serves as an exemplar pool (Timoneda 2026: >= 50 human examples per class).
It cannot estimate corpus precision/recall or correct prevalence (spectrum and partial-verification bias;
no known inclusion probabilities): see 04_documents/typical_gold_plan.md.

Existing gold (counted before selecting):
  - legacy_gold139.csv consensus: the 123 quota sentences; of the 16 suspect / v9.1 sentences only the cells
    where the user's REVIEW re-code agrees with the old consensus;
  - the user's own GOLD3 codes so far (ids 20001-20022).
  L1 is counted only on sentences with a non-empty L2 (the user's convention and the prereg's main L1 basis).

Candidates: frozen snapshot waves 0-30 (never 31+), model L2 non-empty, not in the GOLD3 batch-1 sample
(kept untouched for a later probability-sample evaluation).
Typicality (pilot on legacy gold: L1 high confidence .97 accurate, no secondary L1 1.00, single L2 code .94 precise):
  tier 1  L1 confidence high, no secondary L1, exactly one L2 code
  tier 2  L1 confidence high, no secondary L1, two L2 codes
  tier 3  high confidence with a secondary L1, or medium confidence without one; at most three L2 codes
  tier 4  medium confidence with a secondary L1; at most three L2 codes
Diversity: one sentence per document; dup_n_docs == 1; target sentence 20-150 characters;
no outlet supplies more than 35% of the sentences chosen for any one label.
Integer program (scipy milp / HiGHS): fewest sentences whose expected human positives bring every label to 50,
a tier-k sentence costing 1 + 0.5 (k - 1), so less typical sentences enter only where they save sentences
or where typical ones run out (L1-05 has 8 tier-1/2 candidates).

Usage:
  python select_typical.py --coded path/to/app_export.csv [--round 1] [--out DIR]
A later round passes the export that contains round-1 codes; their positives are counted and
the sentences already shown are excluded.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

import sample_gold3 as sg

L1, L2, LABELS = sg.L1, sg.L2, sg.LABELS
TARGET = 50
SEED = 20261220
P_L1 = {True: 0.90, False: 0.70}   # high confidence + no secondary L1 (pilot .97 / 1.00) vs otherwise (pilot .72 / .69)
P_L2 = {1: 0.85, 2: 0.70, 3: 0.70}   # per code, by number of predicted L2 codes (pilot: .94 / .72 / .71)
P_L2_LOW = {"L2-03": 0.60}  # pilot precision .42 overall
OUTLET_CAP = 0.35
OUTLETS = ["cna", "ct", "ltn", "tvbs", "udn"]
TIER_COST = 0.5      # a tier-k sentence costs 1 + 0.5 (k - 1): fewest sentences first, typical ones preferred
LEN_MIN, LEN_MAX = 20, 150
OUT_DEFAULT = sg.ROOT / "01_data" / "06_validation_sets" / "07_typical"
FIRST_ID = {1: 30001, 2: 31001, 3: 32001}


def lset(x) -> set:
    return {t for t in str(x).split("|") if t in L2}


def existing_counts(export: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    leg = pd.read_csv(sg.LEGACY, dtype=str, keep_default_na=False)
    rev = export[export.party == "REVIEW"].set_index("id")
    rows = []
    for r in leg.itertuples():
        g2 = lset(r.L2)
        if r.count_in_quota == "True":
            rows += [("legacy", l) for l in g2] + ([("legacy", r.L1)] if g2 and r.L1 in L1 else [])
        else:
            a = rev.loc[str(int(float(r.review_app_id)))]
            a2 = lset(a.your_L2)
            rows += [("legacy16_agree", l) for l in g2 & a2]
            if g2 and a2 and r.L1 == a.your_L1:
                rows.append(("legacy16_agree", r.L1))
    own = export[export.party.isin(["GOLD3", "TYPICAL"]) & export.your_L1.ne("")]
    for r in own.itertuples():
        a2 = lset(r.your_L2)
        rows += [(f"own_{r.party}", l) for l in a2] + ([(f"own_{r.party}", r.your_L1)] if a2 else [])
    t = pd.DataFrame(rows, columns=["source", "label"]).value_counts().unstack(0, fill_value=0).reindex(LABELS, fill_value=0)
    t["total"] = t.sum(axis=1)
    return t.total.to_dict(), t


def candidates(exclude: set) -> pd.DataFrame:
    sg.check_snapshot()
    f = sg.prepare(pd.read_parquet(sg.SNAP / "labels_main.parquet"))
    design = pd.read_csv(sg.OUT / "GOLD3_DESIGN_do_not_show.csv", usecols=["item_id"])
    c = f[f.coded & ~f.item_id.isin(set(design.item_id) | exclude)].copy()
    c["L2set"] = [frozenset(l for l in L2 if row[l]) for _, row in c[L2].iterrows()]
    c["nL2"] = c.L2set.map(len)
    c["nosec"] = c.L1_secondary.fillna("").str.strip().eq("")
    c["strict"] = (c.L1_confidence == "high") & c.nosec
    c = c[(c.L1_confidence.isin(["high", "medium"])) & c.nL2.le(3) & c.dup_n_docs.eq(1)]
    texts = sg.load_texts(set(c.item_id))
    c = c.merge(texts, on="item_id")
    n = c.sentence.str.len()
    c = c[n.between(LEN_MIN, LEN_MAX)].copy()
    hs = (c.L1_confidence == "high") & ~c.nosec
    mn = (c.L1_confidence == "medium") & c.nosec
    c["tier"] = np.select([c.strict & c.nL2.eq(1), c.strict & c.nL2.eq(2), hs | mn], [1, 2, 3], 4)
    return c.reset_index(drop=True)


def contrib(c: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """A: predicted-label indicators; M: expected human positives each sentence adds, per label."""
    p1 = np.array([P_L1[bool(x)] for x in c.strict])
    p2 = np.array([P_L2[k] for k in c.nL2])
    A1 = np.stack([(c.L1_label == l).to_numpy() for l in L1], 1).astype(float)
    A2 = np.stack([c.L2set.map(lambda s, l=l: l in s).to_numpy() for l in L2], 1).astype(float)
    M = np.hstack([A1 * p1[:, None], A2 * np.stack([np.minimum(p2, P_L2_LOW.get(l, 1.0)) for l in L2], 1)])
    return np.hstack([A1, A2]), M


def solve(c: pd.DataFrame, need: dict) -> pd.DataFrame:
    """Fewest sentences (typical ones cheaper) whose expected human positives cover every label's need,
    one sentence per document, no outlet above OUTLET_CAP of a needed label's sentences (+3 slack)."""
    A, M = contrib(c)
    n = len(c)
    R = np.array([float(need[l]) for l in LABELS])
    rows, lo, hi = [], [], []
    for j in np.flatnonzero(R > 0):                       # coverage
        rows.append(M[:, j]); lo.append(R[j]); hi.append(np.inf)
        for o in OUTLETS:                                 # outlet balance
            rows.append(A[:, j] * ((c.outlet.to_numpy() == o) - OUTLET_CAP)); lo.append(-np.inf); hi.append(3.0)
    cons = [LinearConstraint(sparse.csr_matrix(np.vstack(rows)), lo, hi)]
    d = pd.factorize(c.doc_id)[0]                          # one per document
    multi = np.flatnonzero(np.bincount(d) > 1)
    if len(multi):
        keep = np.isin(d, multi)
        rmap = {k: r for r, k in enumerate(multi)}
        D = sparse.csr_matrix((np.ones(keep.sum()), ([rmap[k] for k in d[keep]], np.flatnonzero(keep))), shape=(len(multi), n))
        cons.append(LinearConstraint(D, -np.inf, 1.0))
    cost = 1.0 + TIER_COST * (c.tier.to_numpy() - 1)
    res = milp(cost, constraints=cons, integrality=np.ones(n), bounds=Bounds(0, 1),
               options={"time_limit": 300, "mip_rel_gap": 0.01})
    assert res.x is not None, f"no solution: {res.message}"
    pick = np.flatnonzero(res.x > 0.5)
    s = c.iloc[pick].copy()
    s["expected_contrib"] = [", ".join(f"{LABELS[j]}:{M[i, j]:.2f}" for j in range(len(LABELS)) if M[i, j] > 0) for i in pick]
    s.attrs["status"] = res.message
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coded", required=True, help="app export CSV with the user's codes")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    export = pd.read_csv(a.coded, dtype=str, keep_default_na=False)
    have, table = existing_counts(export)
    need = {l: max(0, TARGET - have[l]) for l in LABELS}
    shown = set()                                         # sentences put to coders in earlier rounds
    for r in range(1, a.round):
        shown |= set(pd.read_csv(out / f"TYPICAL_round{r}_key_do_not_show.csv").item_id)
    if a.round > 1:
        coded_typ = export[(export.party == "TYPICAL") & export.your_L1.ne("")]
        assert len(coded_typ), "a later round needs the export that holds the earlier rounds' codes"
    rng = np.random.default_rng(SEED + a.round)
    c = candidates(shown)
    s = solve(c, need)
    _, M = contrib(s)
    residual = dict(zip(LABELS, np.round(np.array([need[l] for l in LABELS]) - M.sum(0), 2)))
    perm = rng.permutation(len(s))
    s = s.iloc[perm].reset_index(drop=True)
    s.insert(0, "id", range(FIRST_ID[a.round], FIRST_ID[a.round] + len(s)))
    s["pred_L2"] = s.L2set.map(lambda x: "|".join(sorted(x)))
    key = s[["id", "item_id", "doc_id", "outlet", "wave", "tier", "L1_label", "pred_L2", "expected_contrib"]]
    key.to_csv(out / f"TYPICAL_round{a.round}_key_do_not_show.csv", index=False)
    app = pd.DataFrame({"id": s.id, "candidate": "—", "party": "TYPICAL", "source_type": "—", "date": "—",
                        "sentence": [sg.app_text(x, y, z) for x, y, z in zip(s.prev, s.sentence, s["next"])],
                        "L1_label_v2": "", "L2_labels": ""})
    app.to_csv(out / f"TYPICAL_round{a.round}_app.csv", index=False)
    exp = {l: round(float(sum(float(e.split(":")[1]) for row in s.expected_contrib for e in row.split(", ")
                                if e.split(":")[0] == l)), 1) for l in LABELS}
    summ = pd.DataFrame({"existing": have, "need": need, "expected_from_round": exp,
                         "picked_with_pred": {l: int((s.L1_label == l).sum()) if l in L1 else int(s.L2set.map(lambda x, l=l: l in x).sum()) for l in LABELS},
                         "residual_expected": residual})
    info = {"round": a.round, "n_sentences": len(s), "solver": s.attrs.get("status", ""), "tier_counts": s.tier.value_counts().to_dict(),
            "outlets": s.outlet.value_counts().to_dict(), "candidates": len(c), "seed": SEED + a.round,
            "existing_by_source": table.drop(columns="total").to_dict()}
    (out / f"TYPICAL_round{a.round}_summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=int))
    summ.to_csv(out / f"TYPICAL_round{a.round}_summary.csv")
    print(summ.to_string()); print(json.dumps({k: v for k, v in info.items() if k != "existing_by_source"}, ensure_ascii=False, default=int))


if __name__ == "__main__":
    main()
