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

def load_month(path):
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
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
raw_p = u[:, 0]
raw_p = (raw_p - np.mean(raw_p)) / (np.std(raw_p) + 1e-12)
rater_pol = {r: float(math.tanh(raw_p[i] / 1.5)) for r, i in valid_raters.items()}

# Out-of-sample Jan 2024 domain polarity (only domains with >= 30 helpful ratings in Jan)
dom_jan_pols = defaultdict(list)
for nid, r, v in jan_ratings:
    if v == 1 and r in rater_pol:
        for dom in notes_meta[nid][3]:
            dom_jan_pols[dom].append(rater_pol[r])
dom_jan_pol = {d: float(np.mean(ps)) for d, ps in dom_jan_pols.items() if len(ps) >= 30}
print(f"Jan 2024 calibrated domains (>=30 helpful ratings): {len(dom_jan_pol):,}")

# Inspect example low-polarization vs high-polarization domains
dom_sorted = sorted((abs(p), p, d, len(dom_jan_pols[d])) for d, p in dom_jan_pol.items() if len(dom_jan_pols[d]) >= 200)
print("Most neutral high-volume domains:", [(d, round(p, 3), n) for _, p, d, n in dom_sorted[:10]])
print("Most polarized high-volume domains:", [(d, round(p, 3), n) for _, p, d, n in dom_sorted[-10:]])

author_jan_pols = defaultdict(list)
for nid, r, v in jan_ratings:
    if v == 1 and r in rater_pol:
        author_jan_pols[notes_meta[nid][0]].append(rater_pol[r])
author_base_pol = {a: float(np.mean(ps)) for a, ps in author_jan_pols.items() if len(ps) >= 10}

feb_note_ratings = defaultdict(list)
for nid, r, v in feb_ratings:
    if r in rater_pol:
        feb_note_ratings[nid].append((r, v))

records = []
for nid, rlist in feb_note_ratings.items():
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

    d_pols = [abs(dom_jan_pol[dom]) for dom in doms if dom in dom_jan_pol]
    if not has_url:
        src_tier = "No URL"
    elif not d_pols:
        src_tier = "Unrated/Long-tail URL"
    else:
        ext = float(np.mean(d_pols))
        if ext < 0.12:
            src_tier = "Neutral URL (|dom_pol|<0.12)"
        elif ext < 0.25:
            src_tier = "Moderate URL (0.12..0.25)"
        else:
            src_tier = "Polarized URL (|dom_pol|>=0.25)"

    records.append({
        "shift": shift_a, "cross": cross_a, "src_tier": src_tier,
        "ing_nh": ing_nh / (ing_h + ing_nh),
        "out_h": out_h / (out_h + out_nh),
        "bridging": (ing_h / (ing_h + ing_nh) >= 0.5) and (out_h / (out_h + out_nh) >= 0.5),
    })

tiers = ["No URL", "Neutral URL (|dom_pol|<0.12)", "Moderate URL (0.12..0.25)", "Polarized URL (|dom_pol|>=0.25)", "Unrated/Long-tail URL"]
out = {}
for gname, pred in [("Aligned (|shift|<0.15)", lambda x: x["shift"] < 0.15), ("Cross-camp (sign flip)", lambda x: x["cross"])]:
    print(f"\n=== 2024 FEB {gname} by Jan-Calibrated Source Neutrality ===")
    out[gname] = {}
    for t in tiers:
        sub = [x for x in records if pred(x) and x["src_tier"] == t]
        if not sub:
            continue
        res = {
            "n": len(sub),
            "ingroup_NH": round(float(np.mean([x["ing_nh"] for x in sub])) * 100, 1),
            "outgroup_H": round(float(np.mean([x["out_h"] for x in sub])) * 100, 1),
            "bridging": round(float(np.mean([x["bridging"] for x in sub])) * 100, 1),
        }
        out[gname][t] = res
        print(f"  {t:32s} | n={res['n']:4d} | in_group_NH={res['ingroup_NH']:5.1f}% | out_group_H={res['outgroup_H']:5.1f}% | bridging={res['bridging']:5.1f}%")

with open("research/community_notes/jan_feb_2024_source_neutrality.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"\nDone in {time.time()-t0:.1f}s")
