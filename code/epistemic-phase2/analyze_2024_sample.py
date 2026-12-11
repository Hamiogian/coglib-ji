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

# 2. Load English notes metadata (2023-12-01 .. 2024-03-05)
notes_meta = {}
with open("research/community_notes/notes_with_lang.csv", "r", encoding="utf-8", errors="replace") as f:
    for row in csv.DictReader(f):
        d = row.get("date", "")
        if not d or d < "2023-12-01" or d > "2024-03-05":
            continue
        if row.get("language", "") != "en":
            continue
        nid = row["noteId"]
        aid = row.get("noteAuthorParticipantId", "")
        urls = row.get("extracted_urls", "")
        has_url = bool(urls and urls not in ("[]", "", "nan", "None"))
        notes_meta[nid] = (aid, d, has_url, topics.get(nid, "Unlabeled"))

print(f"Loaded {len(notes_meta):,} English notes (2023-12..2024-03) in {time.time()-t0:.1f}s")

def load_month(path):
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            nid = row.get("noteId")
            r = row.get("raterParticipantId")
            if not nid or not r or nid not in notes_meta:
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
            rows.append((nid, r, val))
    return rows

jan_ratings = load_month("research/community_notes/ratings_2024_sample/ratings_1_2024.csv")
feb_ratings = load_month("research/community_notes/ratings_2024_sample/ratings_2_2024.csv")
print(f"Loaded Jan 2024={len(jan_ratings):,}, Feb 2024={len(feb_ratings):,} binary English ratings ({time.time()-t0:.1f}s)")

# 3. Double-centered residual SVD on Jan 2024
rater_cnt = Counter(r for _, r, _ in jan_ratings)
note_cnt = Counter(n for n, _, _ in jan_ratings)
valid_raters = {r: i for i, r in enumerate(r for r, c in rater_cnt.items() if c >= 10)}
valid_notes = {n: j for j, n in enumerate(n for n, c in note_cnt.items() if c >= 5)}

note_sum, note_n = defaultdict(float), defaultdict(int)
rater_sum, rater_n = defaultdict(float), defaultdict(int)
jan_filtered = []
for n, r, v in jan_ratings:
    if r in valid_raters and n in valid_notes:
        jan_filtered.append((valid_raters[r], valid_notes[n], float(v)))
        note_sum[n] += v
        note_n[n] += 1
        rater_sum[r] += v
        rater_n[r] += 1

note_mean = {valid_notes[n]: note_sum[n] / note_n[n] if note_n[n] else 0.0 for n in valid_notes}
rater_mean = {valid_raters[r]: rater_sum[r] / rater_n[r] if rater_n[r] else 0.0 for r in valid_raters}
global_mean = sum(v for _, _, v in jan_filtered) / len(jan_filtered)

r_idx, n_idx, res_vals = [], [], []
for ri, ni, v in jan_filtered:
    r_idx.append(ri)
    n_idx.append(ni)
    res_vals.append(v - (note_mean[ni] + rater_mean[ri] - global_mean))

M_res = csr_matrix((res_vals, (r_idx, n_idx)), shape=(len(valid_raters), len(valid_notes)))
u, s, vt = svds(M_res, k=1)
print(f"Residual Jan 2024 SVD: {M_res.shape[0]:,} raters x {M_res.shape[1]:,} notes | SV1={s[0]:.2f}")

raw_p = u[:, 0]
raw_p = (raw_p - np.mean(raw_p)) / (np.std(raw_p) + 1e-12)
rater_pol = {r: float(math.tanh(raw_p[i] / 1.5)) for r, i in valid_raters.items()}

author_jan_pols = defaultdict(list)
for nid, r, v in jan_ratings:
    if v == 1 and r in rater_pol:
        author_jan_pols[notes_meta[nid][0]].append(rater_pol[r])
author_base_pol = {a: float(np.mean(ps)) for a, ps in author_jan_pols.items() if len(ps) >= 10}
print(f"Authors with Jan 2024 baseline (>=10 helpful ratings): {len(author_base_pol):,}")

feb_note_ratings = defaultdict(list)
for nid, r, v in feb_ratings:
    if r in rater_pol:
        feb_note_ratings[nid].append((r, v))

# 4. Split-half out-of-sample evaluation on Feb 2024
records = []
for nid, rlist in feb_note_ratings.items():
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
    ha_helpful = [rater_pol[r] for r, v in half_a if v == 1]
    if len(ha_helpful) < 3:
        continue
    note_p_a = float(np.mean(ha_helpful))
    shift_a = abs(note_p_a - base_p)
    cross_a = (note_p_a * base_p) < 0

    ing_h = ing_nh = out_h = out_nh = 0
    for r, v in half_b:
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

print(f"\n=== 2024 FEB SPLIT-HALF OUT-OF-SAMPLE (N={len(records):,}) ===")
buckets = [
    ("Aligned (|shift| < 0.15)", lambda x: x["shift"] < 0.15),
    ("Moderate (0.15..0.35)", lambda x: 0.15 <= x["shift"] < 0.35),
    ("Abrupt (|shift| >= 0.35)", lambda x: x["shift"] >= 0.35),
    ("Cross-camp (sign flip)", lambda x: x["cross"]),
]
res_main = {}
for label, pred in buckets:
    sub = [x for x in records if pred(x)]
    res = {
        "n": len(sub),
        "ingroup_NH": round(float(np.mean([x["ing_nh"] for x in sub])) * 100, 1),
        "outgroup_H": round(float(np.mean([x["out_h"] for x in sub])) * 100, 1),
        "bridging": round(float(np.mean([x["bridging"] for x in sub])) * 100, 1),
    }
    res_main[label] = res
    print(f"{label:28s} | n={res['n']:5d} | in_group_NH={res['ingroup_NH']:5.1f}% | out_group_H={res['outgroup_H']:5.1f}% | bridging={res['bridging']:5.1f}%")

print("\n=== 2024 FEB URL INTERACTION ===")
res_url = {}
for label, pred in buckets:
    u0 = [x for x in records if pred(x) and not x["has_url"]]
    u1 = [x for x in records if pred(x) and x["has_url"]]
    if len(u0) < 10 or len(u1) < 10:
        continue
    nh0, nh1 = float(np.mean([x["ing_nh"] for x in u0])) * 100, float(np.mean([x["ing_nh"] for x in u1])) * 100
    br0, br1 = float(np.mean([x["bridging"] for x in u0])) * 100, float(np.mean([x["bridging"] for x in u1])) * 100
    res_url[label] = {
        "n_no_url": len(u0), "n_url": len(u1),
        "ingroup_NH_no_url": round(nh0, 1), "ingroup_NH_url": round(nh1, 1), "delta_NH_pp": round(nh1 - nh0, 1),
        "bridging_no_url": round(br0, 1), "bridging_url": round(br1, 1), "delta_bridging_pp": round(br1 - br0, 1),
    }
    print(f"{label:28s} | noURL({len(u0):4d}) NH={nh0:5.1f}% br={br0:5.1f}% | URL({len(u1):4d}) NH={nh1:5.1f}% br={br1:5.1f}% | dNH={nh1-nh0:+5.1f}pp dBr={br1-br0:+5.1f}pp")

def macro_topic(t):
    if t in ("Politics & governance", "Elections & voting", "War & conflict"):
        return "Politics & Conflict"
    if t in ("Health & medicine", "Science & research", "Climate & environment"):
        return "Health, Science & Climate"
    if t in ("Content accuracy", "Media & journalism", "Scams & fraud"):
        return "Media & Fact Accuracy"
    return "Other"

res_topics = {}
print("\n=== 2024 FEB TOPIC HETEROGENEITY ===")
for mcat in ["Politics & Conflict", "Health, Science & Climate", "Media & Fact Accuracy", "Other"]:
    sub_m = [x for x in records if macro_topic(x["topic"]) == mcat]
    al = [x for x in sub_m if x["shift"] < 0.15]
    cr = [x for x in sub_m if x["cross"]]
    res_topics[mcat] = {
        "total": len(sub_m),
        "aligned_n": len(al), "aligned_NH": round(float(np.mean([x["ing_nh"] for x in al])) * 100, 1) if al else None,
        "aligned_br": round(float(np.mean([x["bridging"] for x in al])) * 100, 1) if al else None,
        "cross_n": len(cr), "cross_NH": round(float(np.mean([x["ing_nh"] for x in cr])) * 100, 1) if cr else None,
        "cross_br": round(float(np.mean([x["bridging"] for x in cr])) * 100, 1) if cr else None,
    }
    print(f"{mcat:26s} | n={len(sub_m):4d} | Aligned({len(al):4d}) NH={res_topics[mcat]['aligned_NH']}% br={res_topics[mcat]['aligned_br']}% | Cross({len(cr):3d}) NH={res_topics[mcat]['cross_NH']}% br={res_topics[mcat]['cross_br']}%")

out = {
    "jan_2024_ratings": len(jan_ratings),
    "feb_2024_ratings": len(feb_ratings),
    "svd_shape": [M_res.shape[0], M_res.shape[1]],
    "svd1": round(float(s[0]), 2),
    "main_split_half": res_main,
    "url_interaction": res_url,
    "topics": res_topics,
}
with open("research/community_notes/jan_feb_2024_results.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"\nDone in {time.time()-t0:.1f}s")
