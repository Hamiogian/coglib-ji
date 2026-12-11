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

# 1. Load notes metadata (through 2023-07-05)
notes_meta = {}
with open("research/community_notes/notes_with_lang.csv", "r", encoding="utf-8", errors="replace") as f:
    for row in csv.DictReader(f):
        d = row.get("date", "")
        if d and d > "2023-07-05":
            continue
        if row.get("language", "") != "en":
            continue
        nid = row["noteId"]
        aid = row.get("noteAuthorParticipantId", "")
        urls = row.get("extracted_urls", "")
        has_url = bool(urls and urls not in ("[]", "", "nan", "None"))
        ns = row.get("news_source", "")
        doms = []
        if ns and ns not in ("[]", "", "nan", "None"):
            try:
                parsed = ast.literal_eval(ns)
                if isinstance(parsed, list):
                    doms = [str(x).lower() for x in parsed[:3]]
            except Exception:
                pass
        notes_meta[nid] = (aid, d, has_url, doms)

print(f"Loaded {len(notes_meta):,} English notes (<=2023-07-05) in {time.time()-t0:.1f}s")

# 2. Load Q1 & Q2 binary English ratings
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
print(f"Loaded Q1={len(q1_ratings):,}, Q2={len(q2_ratings):,} binary English ratings ({time.time()-t0:.1f}s)")

# 3. Build DOUBLE-CENTERED RESIDUAL Q1 sparse matrix to isolate polarization from note quality
rater_cnt = Counter(r for _, _, r, _ in q1_ratings)
note_cnt = Counter(n for _, n, _, _ in q1_ratings)
valid_raters = {r: i for i, r in enumerate(r for r, c in rater_cnt.items() if c >= 10)}
valid_notes = {n: j for j, n in enumerate(n for n, c in note_cnt.items() if c >= 5)}
idx_to_note = {j: n for n, j in valid_notes.items()}

note_sum = defaultdict(float)
note_n = defaultdict(int)
rater_sum = defaultdict(float)
rater_n = defaultdict(int)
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
    res = v - (note_mean[ni] + rater_mean[ri] - global_mean)
    r_idx.append(ri)
    n_idx.append(ni)
    res_vals.append(res)

M_res = csr_matrix((res_vals, (r_idx, n_idx)), shape=(len(valid_raters), len(valid_notes)))
u, s, vt = svds(M_res, k=2)
order = np.argsort(s)[::-1]
s, u, vt = s[order], u[:, order], vt[order, :]
print(f"Residual Q1 SVD: {M_res.shape[0]:,} raters x {M_res.shape[1]:,} notes | top SVs: {s[0]:.2f}, {s[1]:.2f}")

dom_scores = defaultdict(list)
for j, score in enumerate(vt[0, :]):
    nid = idx_to_note[j]
    for dom in notes_meta[nid][3]:
        dom_scores[dom].append(score)
dom_means = [(float(np.mean(vs)), len(vs), dom) for dom, vs in dom_scores.items() if len(vs) >= 30]
dom_means.sort()
print("Residual SV1 most negative domains:", [(d, round(m, 4), c) for m, c, d in dom_means[:8]])
print("Residual SV1 most positive domains:", [(d, round(m, 4), c) for m, c, d in dom_means[-8:]])

# Standardize rater polarity from Residual SV1
raw_p = u[:, 0]
raw_p = (raw_p - np.mean(raw_p)) / (np.std(raw_p) + 1e-12)
rater_pol = {r: float(math.tanh(raw_p[i] / 1.5)) for r, i in valid_raters.items()}

# Compute Q1 Domain Polarity (strictly from Q1 ratings)
dom_q1_pols = defaultdict(list)
for _, nid, r, v in q1_ratings:
    if v == 1 and r in rater_pol:
        for dom in notes_meta[nid][3]:
            dom_q1_pols[dom].append(rater_pol[r])
dom_q1_polarity = {d: float(np.mean(ps)) for d, ps in dom_q1_pols.items() if len(ps) >= 30}
print(f"Calibrated Q1 domain polarities (>=30 helpful ratings): {len(dom_q1_polarity):,}")

# Compute Author Q1 baseline polarity
author_q1_pols = defaultdict(list)
for _, nid, r, v in q1_ratings:
    if v == 1 and r in rater_pol:
        author_q1_pols[notes_meta[nid][0]].append(rater_pol[r])
author_base_pol = {a: float(np.mean(ps)) for a, ps in author_q1_pols.items() if len(ps) >= 10}
print(f"Authors with Q1 baseline (>=10 helpful ratings): {len(author_base_pol):,}")

q2_note_ratings = defaultdict(list)
for m, nid, r, v in q2_ratings:
    if r in rater_pol:
        q2_note_ratings[nid].append((m, r, v))

# === NON-CIRCULAR TEST A: External Domain Polarity Shift (ZERO rater overlap!) ===
dom_records = []
for nid, rlist in q2_note_ratings.items():
    aid, d, has_url, doms = notes_meta[nid]
    if aid not in author_base_pol or not doms:
        continue
    base_p = author_base_pol[aid]
    if abs(base_p) < 0.15:
        continue
    d_pols = [dom_q1_polarity[dom] for dom in doms if dom in dom_q1_polarity]
    if not d_pols:
        continue
    dom_p = float(np.mean(d_pols))
    dom_shift = abs(dom_p - base_p)
    dom_cross = (dom_p * base_p) < 0 and abs(dom_p) >= 0.10

    ing_h = ing_nh = out_h = out_nh = 0
    for _, r, v in rlist:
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
    dom_records.append({
        "dom_shift": dom_shift, "dom_cross": dom_cross,
        "ing_nh": ing_nh / (ing_h + ing_nh),
        "out_h": out_h / (out_h + out_nh),
        "bridging": (ing_h / (ing_h + ing_nh) >= 0.5) and (out_h / (out_h + out_nh) >= 0.5),
    })

print(f"\n=== NON-CIRCULAR TEST A: Q1 Cited-Domain Polarity Shift -> Q2 Reception (N={len(dom_records):,}) ===")
test_a_res = {}
for label, pred in [
    ("Domain Aligned (|dom_shift| < 0.15)", lambda x: x["dom_shift"] < 0.15),
    ("Domain Moderate (0.15..0.35)", lambda x: 0.15 <= x["dom_shift"] < 0.35),
    ("Domain Abrupt (|dom_shift| >= 0.35)", lambda x: x["dom_shift"] >= 0.35),
    ("Domain Cross-camp (opposite sign, |dom_p|>=0.10)", lambda x: x["dom_cross"]),
]:
    sub = [x for x in dom_records if pred(x)]
    if not sub:
        continue
    res = {
        "n": len(sub),
        "ingroup_NH": round(float(np.mean([x["ing_nh"] for x in sub])) * 100, 1),
        "outgroup_H": round(float(np.mean([x["out_h"] for x in sub])) * 100, 1),
        "bridging": round(float(np.mean([x["bridging"] for x in sub])) * 100, 1),
    }
    test_a_res[label] = res
    print(f"{label:48s} | n={res['n']:5d} | in_group_NH={res['ingroup_NH']:5.1f}% | out_group_H={res['outgroup_H']:5.1f}% | bridging={res['bridging']:5.1f}%")

# === NON-CIRCULAR TEST B: Split-Half Disjoint-Rater Validation + URL Interaction ===
split_records = []
for nid, rlist in q2_note_ratings.items():
    aid, d, has_url, doms = notes_meta[nid]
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
    split_records.append({
        "aid": aid, "month": rlist[0][0], "has_url": has_url,
        "shift": shift_a, "cross": cross_a,
        "ing_nh": ing_nh / (ing_h + ing_nh),
        "out_h": out_h / (out_h + out_nh),
        "bridging": (ing_h / (ing_h + ing_nh) >= 0.5) and (out_h / (out_h + out_nh) >= 0.5),
    })

print(f"\n=== NON-CIRCULAR TEST B: Split-Half Disjoint-Rater Reception (N={len(split_records):,}) ===")
test_b_res = {}
buckets = [
    ("Aligned (|shift| < 0.15)", lambda x: x["shift"] < 0.15),
    ("Moderate (0.15..0.35)", lambda x: 0.15 <= x["shift"] < 0.35),
    ("Abrupt (|shift| >= 0.35)", lambda x: x["shift"] >= 0.35),
    ("Cross-camp (sign flip)", lambda x: x["cross"]),
]
for label, pred in buckets:
    sub = [x for x in split_records if pred(x)]
    res = {
        "n": len(sub),
        "ingroup_NH": round(float(np.mean([x["ing_nh"] for x in sub])) * 100, 1),
        "outgroup_H": round(float(np.mean([x["out_h"] for x in sub])) * 100, 1),
        "bridging": round(float(np.mean([x["bridging"] for x in sub])) * 100, 1),
    }
    test_b_res[label] = res
    print(f"{label:28s} | n={res['n']:5d} | in_group_NH={res['ingroup_NH']:5.1f}% | out_group_H={res['outgroup_H']:5.1f}% | bridging={res['bridging']:5.1f}%")

print("\n=== TEST B2: URL Citation Effect (Main Effect vs Shift-Specific Interaction) ===")
test_b2_res = {}
for label, pred in buckets:
    u0 = [x for x in split_records if pred(x) and not x["has_url"]]
    u1 = [x for x in split_records if pred(x) and x["has_url"]]
    if len(u0) < 10 or len(u1) < 10:
        continue
    nh0, nh1 = float(np.mean([x["ing_nh"] for x in u0])) * 100, float(np.mean([x["ing_nh"] for x in u1])) * 100
    br0, br1 = float(np.mean([x["bridging"] for x in u0])) * 100, float(np.mean([x["bridging"] for x in u1])) * 100
    test_b2_res[label] = {
        "n_no_url": len(u0), "n_url": len(u1),
        "ingroup_NH_no_url": round(nh0, 1), "ingroup_NH_url": round(nh1, 1), "delta_NH_pp": round(nh1 - nh0, 1),
        "bridging_no_url": round(br0, 1), "bridging_url": round(br1, 1), "delta_bridging_pp": round(br1 - br0, 1),
    }
    print(f"{label:28s} | noURL({len(u0):4d}) NH={nh0:5.1f}% br={br0:5.1f}% | URL({len(u1):4d}) NH={nh1:5.1f}% br={br1:5.1f}% | dNH={nh1-nh0:+5.1f}pp dBr={br1-br0:+5.1f}pp")

# === NON-CIRCULAR TEST C: Author-Level Spillover / Rewiring Check ===
apr_by_author = defaultdict(list)
mj_aligned_by_author = defaultdict(list)
for x in split_records:
    if x["month"] == 4:
        apr_by_author[x["aid"]].append(x["shift"])
    elif x["month"] in (5, 6) and x["shift"] < 0.15:
        mj_aligned_by_author[x["aid"]].append(x["ing_nh"])

grp_abrupt_apr = [float(np.mean(mj_aligned_by_author[a])) for a, sh in apr_by_author.items() if max(sh) >= 0.35 and a in mj_aligned_by_author]
grp_aligned_apr = [float(np.mean(mj_aligned_by_author[a])) for a, sh in apr_by_author.items() if max(sh) < 0.15 and a in mj_aligned_by_author]
test_c_res = {
    "n_abrupt_apr_authors": len(grp_abrupt_apr),
    "n_aligned_apr_authors": len(grp_aligned_apr),
    "mj_aligned_ingroup_NH_after_abrupt_apr": round(float(np.mean(grp_abrupt_apr)) * 100, 1) if grp_abrupt_apr else None,
    "mj_aligned_ingroup_NH_after_aligned_apr": round(float(np.mean(grp_aligned_apr)) * 100, 1) if grp_aligned_apr else None,
}
print(f"\n=== TEST C: Anonymity & Author-Level Rewiring Spillover (April Shift -> May-Jun ALIGNED notes) ===")
print(f"After April Aligned (n={test_c_res['n_aligned_apr_authors']}): May-Jun aligned-note in_group_NH = {test_c_res['mj_aligned_ingroup_NH_after_aligned_apr']}%")
print(f"After April Abrupt  (n={test_c_res['n_abrupt_apr_authors']}): May-Jun aligned-note in_group_NH = {test_c_res['mj_aligned_ingroup_NH_after_abrupt_apr']}%")

out = {
    "svd_top2": [round(float(s[0]), 2), round(float(s[1]), 2)],
    "svd1_neg_domains": [(d, round(m, 4), c) for m, c, d in dom_means[:6]],
    "svd1_pos_domains": [(d, round(m, 4), c) for m, c, d in dom_means[-6:]],
    "test_a_domain_shift": test_a_res,
    "test_b_split_half": test_b_res,
    "test_b2_url_interaction": test_b2_res,
    "test_c_anonymity_spillover": test_c_res,
}
with open("research/community_notes/h1_2023_clean_results.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"\nDone in {time.time()-t0:.1f}s")
