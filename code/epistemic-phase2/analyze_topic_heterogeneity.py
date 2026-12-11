import ast
import csv
import json
import math
import random
import time
from collections import Counter, defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

t0 = time.time()
random.seed(42)
np.random.seed(42)

# 1. Load topic labels
topics = {}
with open("research/community_notes/english_notes_topics.csv", "r", encoding="utf-8", errors="replace") as f:
    for row in csv.DictReader(f):
        topics[row["noteId"]] = row["label1"]

# 2. Load English notes metadata (<=2023-07-05)
notes_meta = {}
with open("research/community_notes/notes_with_lang.csv", "r", encoding="utf-8", errors="replace") as f:
    for row in csv.DictReader(f):
        d = row.get("date", "")
        if d and d > "2023-07-05":
            continue
        if row.get("language", "") != "en":
            continue
        nid = row["noteId"]
        aid = row["noteAuthorParticipantId", ] if False else row.get("noteAuthorParticipantId", "")
        urls = row.get("extracted_urls", "")
        has_url = bool(urls and urls not in ("[]", "", "nan", "None"))
        notes_meta[nid] = (aid, d, has_url, topics.get(nid, "Unlabeled"))

print(f"Loaded {len(notes_meta):,} English notes in {time.time()-t0:.1f}s")

def load_ratings(months):
    rows = []
    for m in months:
        path = f"research/community_notes/ratings_2023_h1/ratings_{m}_2023.csv"
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                nid = row["noteId"]
                if nid not in notes_meta:
                    continue
                lvl = row.get("helpfulnessLevel", "")
                if not lvl:
                    if row.get("helpful") == "1":
                        lvl = "HELPFUL"
                    elif row.get("notHelpful") == "1":
                        lvl = "NOT_HELPFUL"
                if lvl == "HELPFUL":
                    val = 1
                elif lvl == "NOT_HELPFUL":
                    val = -1
                else:
                    continue
                rows.append((m, nid, row["raterParticipantId"], val))
    return rows

q1_ratings = load_ratings([1, 2, 3])
q2_ratings = load_ratings([4, 5, 6])

# 3. Double-centered residual Q1 SVD
rater_cnt = Counter(r for _, _, r, _ in q1_ratings)
note_cnt = Counter(n for _, n, _, _ in q1_ratings)
valid_raters = {r: i for i, r in enumerate(r for r, c in rater_cnt.items() if c >= 10)}
valid_notes = {n: j for j, n in enumerate(n for n, c in note_cnt.items() if c >= 5)}

note_sum, note_n = defaultdict(float), defaultdict(int)
rater_sum, rater_n = defaultdict(float), defaultdict(int)
q1_filtered = []
for _, n, r, v in q1_ratings:
    if r in valid_raters and n in valid_notes:
        q1_filtered.append((valid_raters[r], valid_notes[n], float(v)))
        note_sum[n] += v
        note_n[n] += 1
        rater_sum[r] += v
        rater_n[r] += 1

note_mean = {valid_notes[n]: note_sum[n] / note_n[n] if note_n[n] else 0.0 for n in valid_notes}
rater_mean = {valid_raters[r]: rater_sum[r] / rater_n[r] if rater_n[r] else 0.0 for r in valid_raters}
global_mean = sum(v for _, _, v in q1_filtered) / len(q1_filtered)

r_idx, n_idx, res_vals = [], [], []
for ri, ni, v in q1_filtered:
    r_idx.append(ri)
    n_idx.append(ni)
    res_vals.append(v - (note_mean[ni] + rater_mean[ri] - global_mean))

M_res = csr_matrix((res_vals, (r_idx, n_idx)), shape=(len(valid_raters), len(valid_notes)))
u, s, vt = svds(M_res, k=1)
raw_p = u[:, 0]
raw_p = (raw_p - np.mean(raw_p)) / (np.std(raw_p) + 1e-12)
rater_pol = {r: float(math.tanh(raw_p[i] / 1.5)) for r, i in valid_raters.items()}

author_q1_pols = defaultdict(list)
for _, nid, r, v in q1_ratings:
    if v == 1 and r in rater_pol:
        author_q1_pols[notes_meta[nid][0]].append(rater_pol[r])
author_base_pol = {a: float(np.mean(ps)) for a, ps in author_q1_pols.items() if len(ps) >= 10}

q2_note_ratings = defaultdict(list)
for m, nid, r, v in q2_ratings:
    if r in rater_pol:
        q2_note_ratings[nid].append((m, r, v))

# 4. Split-half Q2 evaluation with topic labels
records = []
for nid, rlist in q2_note_ratings.items():
    aid, d, has_url, topic = notes_meta[nid]
    if aid not in author_base_pol or len(rlist) < 12:
        continue
    base_p = author_base_pol[aid]
    if abs(base_p) < 0.15:
        continue
    shuffled = list(rlist)
    random.shuffle(shuffled)
    mid = len(shuffled) // 2
    half_a, half_b = shuffled[:mid], shuffled[mid:]
    ha_helpful = [rater_pol[r] for _, r, v in half_a if v == 1]
    if len(ha_helpful) < 3:
        continue
    note_p_a = float(np.mean(ha_helpful))
    shift_a = abs(note_p_a - base_p)
    cross_a = (note_p_a * base_p) < 0

    ing_h = ing_nh = out_h = out_nh = 0
    for _, r, v in half_b:
        pr = rater_pol[r]
        if abs(pr) >= 0.2:
            if pr * base_p > 0:
                if v == 1: ing_h += 1
                else: ing_nh += 1
            else:
                if v == 1: out_h += 1
                else: out_nh += 1
    if ing_h + ing_nh < 2 or out_h + out_nh < 2:
        continue
    records.append({
        "topic": topic, "has_url": has_url,
        "shift": shift_a, "cross": cross_a,
        "ing_nh": ing_nh / (ing_h + ing_nh),
        "out_h": out_h / (out_h + out_nh),
        "bridging": (ing_h / (ing_h + ing_nh) >= 0.5) and (out_h / (out_h + out_nh) >= 0.5),
    })

print(f"Total split-half Q2 records: {len(records):,}")
top_topics = Counter(x["topic"] for x in records).most_common(10)
print("Top topics in Q2 sample:", top_topics)

# Group into macro-domains for sufficient N in Cross-camp x URL cells
def macro_topic(t):
    if t in ("Politics & governance", "Elections & voting", "War & conflict"):
        return "Politics & Conflict"
    if t in ("Health & medicine", "Science & research", "Climate & environment"):
        return "Health, Science & Climate"
    if t in ("Content accuracy", "Media & journalism", "Scams & fraud"):
        return "Media & Fact Accuracy"
    return "Other (Culture/Tech/Sports/Misc)"

results = {}
for mcat in ["Politics & Conflict", "Health, Science & Climate", "Media & Fact Accuracy", "Other (Culture/Tech/Sports/Misc)"]:
    sub_m = [x for x in records if macro_topic(x["topic"]) == mcat]
    aligned = [x for x in sub_m if x["shift"] < 0.15]
    cross = [x for x in sub_m if x["cross"]]
    print(f"\n=== {mcat} (total={len(sub_m)}, aligned={len(aligned)}, cross={len(cross)}) ===")
    cat_res = {"total": len(sub_m)}
    for gname, g in [("Aligned", aligned), ("Cross-camp", cross)]:
        u0 = [x for x in g if not x["has_url"]]
        u1 = [x for x in g if x["has_url"]]
        nh_all = float(np.mean([x["ing_nh"] for x in g])) * 100
        oh_all = float(np.mean([x["out_h"] for x in g])) * 100
        br_all = float(np.mean([x["bridging"] for x in g])) * 100
        nh0 = float(np.mean([x["ing_nh"] for x in u0])) * 100 if u0 else None
        nh1 = float(np.mean([x["ing_nh"] for x in u1])) * 100 if u1 else None
        br0 = float(np.mean([x["bridging"] for x in u0])) * 100 if u0 else None
        br1 = float(np.mean([x["bridging"] for x in u1])) * 100 if u1 else None
        cat_res[gname] = {
            "n": len(g),
            "ingroup_NH": round(nh_all, 1),
            "outgroup_H": round(oh_all, 1),
            "bridging": round(br_all, 1),
            "n_no_url": len(u0), "n_url": len(u1),
            "ingroup_NH_no_url": round(nh0, 1) if nh0 is not None else None,
            "ingroup_NH_url": round(nh1, 1) if nh1 is not None else None,
            "bridging_no_url": round(br0, 1) if br0 is not None else None,
            "bridging_url": round(br1, 1) if br1 is not None else None,
        }
        d_nh = f"{nh1-nh0:+.1f}pp" if (nh0 is not None and nh1 is not None) else "n/a"
        d_br = f"{br1-br0:+.1f}pp" if (br0 is not None and br1 is not None) else "n/a"
        print(f"  {gname:10s} (n={len(g):4d}): NH={nh_all:5.1f}% outH={oh_all:5.1f}% br={br_all:5.1f}% | noURL({len(u0):3d})->URL({len(u1):3d}): dNH={d_nh}, dBr={d_br}")
    results[mcat] = cat_res

with open("research/community_notes/h1_2023_topic_heterogeneity.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print(f"\nDone in {time.time()-t0:.1f}s")
