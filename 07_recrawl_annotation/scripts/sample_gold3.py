"""Draw the first gold3 batch (04_documents/prereg_gold3.md, section 2) from the frozen wave 0-30 snapshot.

Reads only output/snapshot_20261110_w0-30/ (checked against its SHA256SUMS), the wave 0-30 input
texts, and the legacy gold file. Never reads waves 31+.

    python3 scripts/sample_gold3.py --selftest   # allocation and draw on synthetic data
    python3 scripts/sample_gold3.py              # real draw

Outputs (01_data/06_validation_sets/06_gold3/):
    GOLD3_DESIGN_do_not_show.csv        one row per sampled sentence: stratum, cell N/n, pi_union, pi_2, pi_total, weight
    GOLD3_batch1_key_do_not_show.csv    presentation_id -> item_id, is_repeat
    GOLD3_batch1_coding.csv             what coders see: presentation_id, prev, sentence, next
    GOLD3_batch1_app.csv                same rows in the annotation-app batch format (party = GOLD3)
    gold3_design_summary.json / .md     quotas, strata, acceptance checks, sha256 of every output
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ANN = ROOT / "07_recrawl_annotation"
SNAP = ANN / "output" / "snapshot_20261110_w0-30"
INPUT = ANN / "input"
OUT = ROOT / "01_data" / "06_validation_sets" / "06_gold3"
LEGACY = OUT / "legacy_gold139.csv"

SEED = 20261122
TARGET = 50            # human positives per label, new part + legacy part
FLOOR = 12             # minimum per label stratum
CELL_MIN = 2           # minimum per non-empty stratum x outlet cell
EMPTY_N = {"EMPTY_ENRICH": 130, "EMPTY_REST": 90}
N_REPEAT = 40
REPEAT_GAP = 100       # the two appearances of a repeated sentence are at least this far apart
CAP = 1000
FIRST_ID = 20001
LOW_PRECISION = {"L2-03", "L1-02", "L1-07"}
L1 = [f"L1-0{i}" for i in range(1, 8)]
L2 = [f"L2-0{i}" for i in range(1, 9)]
LABELS = L1 + L2
MAX_WAVE = 30


def quota_for(gap: int, label: str) -> int:
    return 2 * gap if label in LOW_PRECISION else -(-gap * 7 // 5)


def rarity_order(coded: pd.DataFrame) -> list:
    counts = {l: int(coded[l].sum()) for l in LABELS}
    return sorted(LABELS, key=lambda l: (counts[l], l))


def assign_strata(frame: pd.DataFrame, order: list) -> pd.Series:
    """Coded sentence -> its rarest label; empty sentence -> EMPTY_ENRICH / EMPTY_REST."""
    M = frame[order].to_numpy(dtype=bool)
    first = np.where(M.any(axis=1), M.argmax(axis=1), -1)
    stratum = np.array([order[i] if i >= 0 else "" for i in first], dtype=object)
    coded_frag = set(frame.loc[frame.coded, "fragment_id"])
    enrich = frame.names.ne("") | frame.fragment_id.isin(coded_frag)
    stratum[~frame.coded.to_numpy()] = np.where(enrich[~frame.coded], "EMPTY_ENRICH", "EMPTY_REST")
    return pd.Series(stratum, index=frame.index)


def stratum_sizes(frame, order, quotas):
    """Prereg 2.3 rules 1-3: rarest label first, n_l = max(FLOOR, ceil(quota - expected from rarer strata)), <= N_l."""
    n, log = {}, []
    for l in order:
        members = frame[frame.stratum == l]
        expected = sum(n[h] * frame.loc[frame.stratum == h, l].mean() for h in n if n[h] > 0)
        if len(members) == 0:
            log.append(dict(label=l, N=0, quota=quotas[l], expected_from_rarer=round(expected, 2), n=0))
            continue
        need = max(FLOOR, math.ceil(round(quotas[l] - expected, 9)))
        n[l] = min(need, len(members))
        log.append(dict(label=l, N=len(members), quota=quotas[l], expected_from_rarer=round(expected, 2), n=n[l]))
    for s, k in EMPTY_N.items():
        n[s] = min(k, int((frame.stratum == s).sum()))
    return n, log


def allocate(n: int, sizes: dict) -> dict:
    """Rule 4: equal split across outlets, capacity-capped, shortfall redistributed; >= CELL_MIN per non-empty cell."""
    alloc = {c: 0 for c in sizes}
    remaining = min(n, sum(sizes.values()))
    while remaining > 0:
        active = sorted([c for c in sizes if alloc[c] < sizes[c]], key=lambda c: (-(sizes[c] - alloc[c]), c))
        if not active:
            break
        base, extra = divmod(remaining, len(active))
        for i, c in enumerate(active):
            give = min(base + (1 if i < extra else 0), sizes[c] - alloc[c])
            alloc[c] += give
            remaining -= give
    for c, N in sizes.items():
        if N > 0:
            alloc[c] = max(alloc[c], min(CELL_MIN, N))
    return alloc


def draw(frame, n_by_stratum, rng):
    rows, cells = [], []
    for s in sorted(n_by_stratum, key=lambda s: (s.startswith("EMPTY"), s)):
        sub = frame[frame.stratum == s]
        sizes = sub.groupby("outlet").size().to_dict()
        alloc = allocate(n_by_stratum[s], sizes)
        for outlet in sorted(alloc):
            cell = sub[sub.outlet == outlet].sort_values("item_id")
            N, k = len(cell), alloc[outlet]
            cells.append(dict(stratum=s, outlet=outlet, N=N, n=k))
            if k == 0:
                continue
            pick = cell.iloc[np.sort(rng.choice(N, size=k, replace=False))].copy()
            pick["cell_N"], pick["cell_n"] = N, k
            rows.append(pick)
    return pd.concat(rows), pd.DataFrame(cells)


def presentation_order(item_ids: list, rng):
    """Shuffle; add N_REPEAT second appearances at least REPEAT_GAP positions away from the first."""
    order = list(rng.permutation(sorted(item_ids)))
    reps = sorted(rng.choice(sorted(item_ids), size=N_REPEAT, replace=False))
    pos = {it: i for i, it in enumerate(order)}
    keyed = [(float(i), it, False) for i, it in enumerate(order)]
    L = len(order)
    for it in reps:
        p = pos[it]
        lo, hi = (p + REPEAT_GAP, L) if p + REPEAT_GAP < L else (0, p - REPEAT_GAP + 1)
        assert lo < hi, "sample too small for the repeat gap"
        keyed.append((float(rng.integers(lo, hi)) + 0.5, it, True))
    keyed.sort(key=lambda t: t[0])
    seq = pd.DataFrame([(it, rep) for _, it, rep in keyed], columns=["item_id", "copy"])
    seq["presentation_id"] = range(FIRST_ID, FIRST_ID + len(seq))
    # the later appearance is the repeat (excluded from model evaluation)
    seq["is_repeat"] = seq.duplicated("item_id", keep="first")
    return seq[["presentation_id", "item_id", "is_repeat"]], reps


def legacy_counts():
    g = pd.read_csv(LEGACY, dtype=str, keep_default_na=False)
    g = g[g.count_in_quota == "True"]
    l2 = g.L2.map(lambda x: set(x.split("|")) if x else set())
    return {l: int((g.L1 == l).sum()) if l.startswith("L1") else int(l2.map(lambda s: l in s).sum()) for l in LABELS}, len(g)


def prepare(lab: pd.DataFrame) -> pd.DataFrame:
    f = lab[lab.wave_complete & ~lab.prompt_overlap].copy()
    assert f.wave.max() <= MAX_WAVE and (f.status == "ok").all()
    for l in L2:
        f[l] = f[l].astype(bool)
    f["coded"] = f[L2].any(axis=1)
    for l in L1:
        f[l] = f.coded & f.L1_label.eq(l)
    assert (f.loc[f.coded, L1].sum(axis=1) == 1).all(), "coded sentence without exactly one L1"
    f["names"] = f.names.fillna("")
    return f


def run_design(frame, old_counts, rng):
    coded = frame[frame.coded]
    order = rarity_order(coded)
    gaps = {l: max(0, TARGET - old_counts[l]) for l in LABELS}
    quotas = {l: quota_for(gaps[l], l) for l in LABELS}
    frame["stratum"] = assign_strata(frame, order)
    n, log = stratum_sizes(frame, order, quotas)
    sample, cells = draw(frame, n, rng)
    return order, gaps, quotas, n, log, sample, cells


# ---------------------------------------------------------------- self-test
def selftest():
    rng = np.random.default_rng(1)
    N = 60000
    prev = {l: p for l, p in zip(LABELS, np.linspace(0.004, 0.12, len(LABELS)))}
    df = pd.DataFrame({"item_id": [f"s{i:06d}" for i in range(N)],
                       "fragment_id": [f"f{i // 6:05d}" for i in range(N)],
                       "outlet": rng.choice(["a", "b", "c", "d", "e"], N, p=[.4, .3, .2, .09, .01]),
                       "wave": rng.integers(0, 31, N), "wave_complete": True, "prompt_overlap": False,
                       "status": "ok", "names": np.where(rng.random(N) < .4, "X", "")})
    for l in L2:
        df[l] = rng.random(N) < prev[l]
    coded = df[L2].any(axis=1)
    df["L1_label"] = np.where(coded, rng.choice(L1, N, p=np.array([prev[l] for l in L1]) / sum(prev[l] for l in L1)), "")
    old = {l: int(x) for l, x in zip(LABELS, rng.integers(0, 45, len(LABELS)))}
    results = []
    for _ in range(2):
        frame = prepare(df)
        order, gaps, quotas, n, log, sample, cells = run_design(frame, old, np.random.default_rng(SEED))
        results.append(sample.item_id.tolist())
    assert results[0] == results[1], "not deterministic"
    assert (cells.n <= cells.N).all()
    assert ((cells.N == 0) | (cells.n >= np.minimum(CELL_MIN, cells.N))).all()
    assert sample.item_id.is_unique
    # sum of N/n over the sample reproduces each stratum size exactly
    chk = sample.assign(w=sample.cell_N / sample.cell_n).groupby("stratum").w.sum().round(6)
    assert (chk == frame.groupby("stratum").size().reindex(chk.index)).all()
    for row in log:
        if row["N"]:
            assert min(FLOOR, row["N"]) <= row["n"] <= row["N"]
    # expected predicted positives meet each quota unless a stratum was exhausted
    exp = {l: sum(n[h] * frame.loc[frame.stratum == h, l].mean() for h in n if not h.startswith("EMPTY") and n[h])
           for l in LABELS}
    for l in LABELS:
        own = frame.stratum == l
        if own.any() and n.get(l, 0) < own.sum():
            assert exp[l] >= quotas[l] - 1e-6 or n[l] == FLOOR, (l, exp[l], quotas[l])
    seq, reps = presentation_order(sample.item_id.tolist(), np.random.default_rng(SEED))
    assert len(seq) == len(sample) + N_REPEAT and seq.is_repeat.sum() == N_REPEAT
    gap = seq.groupby("item_id").presentation_id.agg(lambda s: s.max() - s.min())
    assert (gap[gap > 0] >= REPEAT_GAP).all()
    # allocation edge cases
    assert allocate(10, {"a": 100, "b": 1, "c": 0}) == {"a": 9, "b": 1, "c": 0}
    assert allocate(3, {"a": 5, "b": 5, "c": 5, "d": 5}) == {"a": 2, "b": 2, "c": 2, "d": 2}
    assert allocate(50, {"a": 3, "b": 4}) == {"a": 3, "b": 4}
    print(f"selftest ok: synthetic frame {len(frame)}, sample {len(sample)}, strata {len(n)}")


# ---------------------------------------------------------------- real run
def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_snapshot():
    for line in (SNAP / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert sha(SNAP / name) == digest, f"snapshot file changed: {name}"


def load_texts(item_ids: set) -> pd.DataFrame:
    files = [INPUT / "pilot_sample.jsonl"]
    for d in ["full", "ext", "ext2", "ext3"]:
        files += [p for p in (INPUT / d).glob("wave_*.jsonl")
                  if p.stem.split("_")[1].isdigit() and len(p.stem.split("_")) == 2 and int(p.stem.split("_")[1]) <= MAX_WAVE]
    recs = {}
    for p in files:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["item_id"] in item_ids:
                    recs[r["item_id"]] = (r.get("prev", ""), r["sentence"], r.get("next", ""))
    missing = item_ids - set(recs)
    assert not missing, f"{len(missing)} sampled items without text"
    return pd.DataFrame([(k, *v) for k, v in recs.items()], columns=["item_id", "prev", "sentence", "next"])


def app_text(prev, sent, nxt):
    parts = []
    if prev:
        parts.append(f"【前文（僅供語境）】{prev}")
    parts.append(f"【本句（請標註）】{sent}")
    if nxt:
        parts.append(f"【後文（僅供語境）】{nxt}")
    return "\n".join(parts)


def main():
    check_snapshot()
    lab = pd.read_parquet(SNAP / "labels_main.parquet")
    frame = prepare(lab)
    old, n_legacy = legacy_counts()
    rng = np.random.default_rng(SEED)
    order, gaps, quotas, n, log, sample, cells = run_design(frame, old, rng)
    total = int(sum(n.values()))
    assert total <= CAP, f"total {total} > {CAP}: stop and ask the user (prereg 2.3 rule 6)"

    frags = pd.read_csv(SNAP / "design_fragments.csv", usecols=["fragment_id", "pi_union"])
    sample = sample.merge(frags, on="fragment_id", how="left", validate="many_to_one")
    assert sample.pi_union.notna().all()
    sample["pi_2"] = sample.cell_n / sample.cell_N
    sample["pi_total"] = sample.pi_union * sample.pi_2
    sample["weight"] = 1 / sample.pi_total

    seq, reps = presentation_order(sample.item_id.tolist(), rng)
    texts = load_texts(set(sample.item_id))

    OUT.mkdir(parents=True, exist_ok=True)
    design = sample[["item_id", "fragment_id", "doc_id", "wave", "outlet", "stratum", "cell_N", "cell_n",
                     "pi_union", "pi_2", "pi_total", "weight"]].sort_values("item_id")
    first_pid = seq[~seq.is_repeat].set_index("item_id").presentation_id
    design.insert(1, "presentation_id", design.item_id.map(first_pid))
    design["repeat_presentation_id"] = design.item_id.map(seq[seq.is_repeat].set_index("item_id").presentation_id).astype("Int64")
    outputs = {}
    p = OUT / "GOLD3_DESIGN_do_not_show.csv"; design.to_csv(p, index=False); outputs[p.name] = p
    p = OUT / "GOLD3_batch1_key_do_not_show.csv"; seq.to_csv(p, index=False); outputs[p.name] = p
    coding = seq[["presentation_id", "item_id"]].merge(texts, on="item_id").sort_values("presentation_id")
    p = OUT / "GOLD3_batch1_coding.csv"
    coding[["presentation_id", "prev", "sentence", "next"]].to_csv(p, index=False); outputs[p.name] = p
    app = pd.DataFrame({"id": coding.presentation_id, "candidate": "—", "party": "GOLD3", "source_type": "—", "date": "—",
                        "sentence": [app_text(a, b, c) for a, b, c in zip(coding.prev, coding.sentence, coding.next)],
                        "L1_label_v2": "", "L2_labels": ""})
    p = OUT / "GOLD3_batch1_app.csv"; app.to_csv(p, index=False); outputs[p.name] = p

    # acceptance checks (prereg 3.8) and summary
    realised = {l: int(sample[l].sum()) for l in LABELS}
    expected = {l: round(sum(n[h] * frame.loc[frame.stratum == h, l].mean() for h in n if not h.startswith("EMPTY") and n[h]), 1)
                for l in LABELS}
    strata_N = frame.groupby("stratum").size()
    ht = sample.assign(w=sample.cell_N / sample.cell_n).groupby("stratum").w.sum().round(6)
    frame_pi = frame.merge(frags, on="fragment_id", how="left")
    est_corpus = float(sample.weight.sum())
    frame_corpus = float((1 / frame_pi.pi_union).sum())
    # exact design SE of the estimate: stratified SRS of y = 1/pi_union within stratum x outlet cells
    frame_pi["y"] = 1 / frame_pi.pi_union
    var = 0.0
    for c in cells.itertuples():
        if c.n and c.n < c.N:
            S2 = frame_pi.loc[(frame_pi.stratum == c.stratum) & (frame_pi.outlet == c.outlet), "y"].var(ddof=1)
            var += c.N ** 2 * (1 - c.n / c.N) * S2 / c.n
    se_corpus = math.sqrt(var)
    summary = dict(
        built="2026-12-17", seed=SEED, snapshot=str(SNAP.relative_to(ROOT)), frame_sentences=len(frame),
        legacy_sentences_counted=n_legacy, legacy_positives=old, gaps=gaps, quotas=quotas, rarity_order=order,
        strata=[dict(**r, n_final=int(cells[cells.stratum == r["label"]].n.sum())) for r in log]
               + [dict(label=s, N=int(strata_N.get(s, 0)), n=EMPTY_N[s], n_final=int(cells[cells.stratum == s].n.sum()))
                  for s in EMPTY_N],
        total_new_sentences=len(sample), repeats=N_REPEAT, coding_rows=len(seq),
        expected_predicted_positives=expected, realised_predicted_positives=realised,
        check_strata_reproduced=bool((ht == strata_N.reindex(ht.index)).all()),
        check_weighted_corpus_sentences=dict(sample_estimate=round(est_corpus), frame_value=round(frame_corpus),
                                             design_se=round(se_corpus), z=round((est_corpus - frame_corpus) / se_corpus, 2)),
        cells=cells.to_dict("records"),
        sha256={k: sha(v) for k, v in outputs.items()},
    )
    (OUT / "gold3_design_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=int))
    lab_tab = pd.DataFrame(dict(legacy=old, gap=gaps, quota=quotas, expected=expected, realised=realised)).loc[order]
    cw = summary["check_weighted_corpus_sentences"]
    md = [f"# gold3 第一批抽样记录（{summary['built']}）", "",
          f"- 抽样框：`{summary['snapshot']}`，完整波次 0–30、剔除 prompt_overlap，共 {len(frame):,} 句；种子 {SEED}。",
          f"- 旧金标准计入配额的句数：{n_legacy}（`legacy_gold139.csv`，count_in_quota = True）。",
          f"- 新抽句数：{len(sample)}；加 {N_REPEAT} 句重复，编码序列共 {len(seq)} 条（编号 {FIRST_ID}–{FIRST_ID + len(seq) - 1}）。",
          f"- 验收：各层 ΣN/n 复原层大小 = {summary['check_strata_reproduced']}；"
          f"设计加权的语料句数估计 {cw['sample_estimate']:,}，抽样框值 {cw['frame_value']:,}，设计标准误 {cw['design_se']:,}，z = {cw['z']}。",
          "", "## 各标签（预测正例；旧金标准为人工正例）", "",
          "| 标签 | 旧金标准 | 还缺 | 配额 | 期望 | 实抽 |", "|---|---|---|---|---|---|"]
    md += [f"| {l} | {r.legacy} | {r.gap} | {r.quota} | {r.expected} | {r.realised} |" for l, r in lab_tab.iterrows()]
    md += ["", "## 各层", "", "| 层 | N | 配额 | 更稀有各层带来的期望 | n |", "|---|---|---|---|---|"]
    md += [f"| {r['label']} | {r['N']:,} | {r.get('quota', '')} | {r.get('expected_from_rarer', '')} | {r['n_final']} |"
           for r in summary["strata"]]
    md += ["", "## 文件 sha256", ""] + [f"- `{k}`：{v}" for k, v in summary["sha256"].items()]
    (OUT / "gold3_design_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["frame_sentences", "total_new_sentences", "coding_rows",
                                              "check_strata_reproduced", "check_weighted_corpus_sentences"]},
                     ensure_ascii=False))
    print(pd.DataFrame(dict(legacy=old, gap=gaps, quota=quotas, expected=expected, realised=realised)).loc[order].to_string())
    print(pd.DataFrame(summary["strata"]).to_string(index=False))
    for k, v in summary["sha256"].items():
        print(k, v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else main()
