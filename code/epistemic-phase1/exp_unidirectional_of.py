#!/usr/bin/env python3
"""
Experiment 4: Testing Unidirectional Threshold-Gated OF (BA disabled)
across BOTH Scenario A (Pure Social Echo Chambers) and Scenario B (Noisy Truth Grounding).
"""

from __future__ import annotations

import json
import random
import statistics
import time
from typing import Dict, List, Set, Tuple

from baseline_brod import (
    V_OF_B,
    V_VAL,
    belief_distance,
    merge_beliefs,
    op_ba,
    op_of,
    scc_tarjan,
)
from exp_truth_grounding import sample_evidence


def run_unified(
    mode: str,
    eps: float,
    delta: int,
    seed: int,
    tau: float = 0.25,
    p_obs: float = 0.0,
    noise_prob: float = 0.15,
    n_agents: int = 100,
    n_edges: int = 400,
    t_max: int = 1500,
    p_active: float = 0.5,
    p_rewire: float = 0.5,
    mu: float = 0.5,
    alpha: float = 0.5,
    theta: float = 0.5,
) -> dict:
    rng = random.Random(seed)
    m_star = rng.randrange(8)
    v_star = V_VAL[m_star]

    adj: List[Set[int]] = [set() for _ in range(n_agents)]
    edge_count = 0
    for a in range(n_agents):
        b = rng.choice([x for x in range(n_agents) if x != a])
        adj[a].add(b)
        edge_count += 1
    while edge_count < n_edges:
        a = rng.randrange(n_agents)
        b = rng.randrange(n_agents)
        if a != b and b not in adj[a]:
            adj[a].add(b)
            edge_count += 1

    opinions = [rng.random() for _ in range(n_agents)]
    beliefs = [rng.randint(1, 255) for _ in range(n_agents)]
    for a in range(n_agents):
        for _ in range(50):
            o_prev, b_prev = opinions[a], beliefs[a]
            opinions[a] = op_of(opinions[a], beliefs[a], alpha)
            beliefs[a] = op_ba(opinions[a], beliefs[a], rng)
            if beliefs[a] == b_prev and abs(opinions[a] - o_prev) <= 1e-5:
                break

    prev_mo: Dict[Tuple[int, ...], float] = {}
    prev_mb: Dict[Tuple[int, ...], int] = {}
    reinforce_o: Dict[Tuple[int, ...], bool] = {}
    reinforce_b: Dict[Tuple[int, ...], bool] = {}

    def update_measures() -> List[Tuple[int, ...]]:
        nonlocal prev_mo, prev_mb, reinforce_o, reinforce_b
        sccs = scc_tarjan(adj)
        new_mo: Dict[Tuple[int, ...], float] = {}
        new_mb: Dict[Tuple[int, ...], int] = {}
        new_ro: Dict[Tuple[int, ...], bool] = {}
        new_rb: Dict[Tuple[int, ...], bool] = {}
        for comp in sccs:
            if len(comp) == 1:
                mo, mb = 0.0, 0
            else:
                os_c = [opinions[i] for i in comp]
                mo = max(os_c) - min(os_c)
                bs_c = [beliefs[i] for i in comp]
                mb = max(
                    belief_distance(bs_c[i], bs_c[j])
                    for i in range(len(bs_c))
                    for j in range(i + 1, len(bs_c))
                )
            new_mo[comp] = mo
            new_mb[comp] = mb
            if comp in prev_mo:
                new_ro[comp] = reinforce_o[comp] and (prev_mo[comp] >= mo)
                new_rb[comp] = reinforce_b[comp] and (prev_mb[comp] >= mb)
            else:
                new_ro[comp] = True
                new_rb[comp] = True
        prev_mo, prev_mb, reinforce_o, reinforce_b = new_mo, new_mb, new_ro, new_rb
        return sccs

    sccs = update_measures()

    for _t in range(1, t_max + 1):
        active = [a for a in range(n_agents) if rng.random() < p_active]
        concordant: Dict[int, List[int]] = {}
        for a in active:
            concordant[a] = [
                ap
                for ap in adj[a]
                if abs(opinions[a] - opinions[ap]) <= eps and belief_distance(beliefs[a], beliefs[ap]) <= delta
            ]

        next_o = list(opinions)
        next_b = list(beliefs)

        for a in active:
            ca = concordant[a]
            oa, ba = opinions[a], beliefs[a]
            got_ev = False
            ev_conflict = False
            ev_mask = 0

            if p_obs > 0.0 and rng.random() < p_obs:
                got_ev = True
                ev_mask = sample_evidence(m_star, rng, noise_prob=noise_prob)
                ev_conflict = (ba & ev_mask) == 0

            if mode == "both":
                if ca:
                    oa = mu * oa + (1.0 - mu) * (sum(opinions[ap] for ap in ca) / len(ca))
                    ba = merge_beliefs([ba] + [beliefs[ap] for ap in ca])
                if got_ev:
                    ba = merge_beliefs([ba, ev_mask])
            elif mode == "coherence":
                if ca:
                    oa = mu * oa + (1.0 - mu) * (sum(opinions[ap] for ap in ca) / len(ca))
                ba = op_ba(oa, ba, rng)
                if ca:
                    ba = merge_beliefs([ba] + [beliefs[ap] for ap in ca])
                if got_ev:
                    ba = merge_beliefs([ba, ev_mask])
                oa = op_of(oa, ba, alpha)
            elif mode == "lazy_of_only":
                # BA completely disabled! Surface OD + BR run normally; OF triggers only when |O - v(B)| > tau
                if ca:
                    oa = mu * oa + (1.0 - mu) * (sum(opinions[ap] for ap in ca) / len(ca))
                    ba = merge_beliefs([ba] + [beliefs[ap] for ap in ca])
                if got_ev:
                    ba = merge_beliefs([ba, ev_mask])
                if abs(oa - V_OF_B[ba]) > tau:
                    oa = op_of(oa, ba, alpha)
            elif mode == "ev_of_only":
                # BA completely disabled; OF triggers when |O - v(B)| > tau OR external evidence conflicts
                if ca:
                    oa = mu * oa + (1.0 - mu) * (sum(opinions[ap] for ap in ca) / len(ca))
                    ba = merge_beliefs([ba] + [beliefs[ap] for ap in ca])
                if got_ev:
                    ba = merge_beliefs([ba, ev_mask])
                if ev_conflict or abs(oa - V_OF_B[ba]) > tau:
                    oa = op_of(oa, ba, alpha)
            else:
                raise ValueError(mode)

            next_o[a] = oa
            next_b[a] = ba

        opinions = next_o
        beliefs = next_b

        for a in active:
            if rng.random() < p_rewire:
                ca_set = set(concordant[a])
                ua = [ap for ap in adj[a] if ap not in ca_set]
                if ua:
                    fa = [ap for ap in range(n_agents) if ap != a and ap not in adj[a]]
                    if fa:
                        adj[a].remove(rng.choice(ua))
                        adj[a].add(rng.choice(fa))

        sccs = update_measures()

    eo, eo_ag, eb, eb_ag = 0, 0, 0, 0
    for comp in sccs:
        c_set = set(comp)
        total_out = sum(len(adj[i]) for i in comp)
        ext_out = sum(1 for i in comp for j in adj[i] if j not in c_set)
        lt = ext_out / total_out if total_out > 0 else 1.0
        if lt <= theta:
            if prev_mo[comp] <= 1e-5 and reinforce_o[comp]:
                eo += 1
                eo_ag += len(comp)
            if prev_mb[comp] == 0 and reinforce_b[comp]:
                eb += 1
                eb_ag += len(comp)

    return {
        "eo": eo,
        "eo_frac": eo_ag / n_agents,
        "eb": eb,
        "eb_frac": eb_ag / n_agents,
        "tension": statistics.mean(abs(opinions[i] - V_OF_B[beliefs[i]]) for i in range(n_agents)),
        "truth_contain": sum(1 for b in beliefs if (b >> m_star) & 1) / n_agents,
        "truth_prec": statistics.mean((1.0 / b.bit_count()) if ((b >> m_star) & 1) else 0.0 for b in beliefs),
        "op_err": statistics.mean(abs(o - v_star) for o in opinions),
    }


def main() -> None:
    t0 = time.time()
    configs = [
        ("both", 0.0),
        ("coherence", 0.0),
        ("lazy_of_only", 0.15),
        ("lazy_of_only", 0.25),
        ("lazy_of_only", 0.40),
        ("ev_of_only", 0.25),
    ]
    grid = [(0.15, 2), (0.20, 2), (0.30, 3)]
    seeds = list(range(8))

    print("=== Scenario A: Pure Social Echo Chambers (p_obs=0.0, T=1500) ===")
    res_a = {}
    for mode, tau in configs:
        label = f"{mode}({tau})" if "only" in mode else mode
        rows = [run_unified(mode, eps, delta, seed=s, tau=tau, p_obs=0.0, t_max=1500) for eps, delta in grid for s in seeds]
        agg = {
            "eo": statistics.mean(r["eo"] for r in rows),
            "eo_frac": statistics.mean(r["eo_frac"] for r in rows),
            "eb": statistics.mean(r["eb"] for r in rows),
            "eb_frac": statistics.mean(r["eb_frac"] for r in rows),
            "tension": statistics.mean(r["tension"] for r in rows),
        }
        res_a[label] = agg
        print(
            f"{label:22s} | eo={agg['eo']:.2f} ({100*agg['eo_frac']:4.1f}%) "
            f"| eb={agg['eb']:.2f} ({100*agg['eb_frac']:4.1f}%) | tens={agg['tension']:.3f}"
        )

    print("\n=== Scenario B: Noisy External Evidence (p_obs=0.05, noise=0.15, T=1500) ===")
    res_b = {}
    for mode, tau in configs:
        label = f"{mode}({tau})" if "only" in mode else mode
        rows = [run_unified(mode, eps, delta, seed=s, tau=tau, p_obs=0.05, t_max=1500) for eps, delta in grid for s in seeds]
        agg = {
            "truth_contain": statistics.mean(r["truth_contain"] for r in rows),
            "truth_prec": statistics.mean(r["truth_prec"] for r in rows),
            "op_err": statistics.mean(r["op_err"] for r in rows),
            "tension": statistics.mean(r["tension"] for r in rows),
        }
        res_b[label] = agg
        print(
            f"{label:22s} | truth_in={100*agg['truth_contain']:5.1f}% | prec={agg['truth_prec']:.3f} "
            f"| op_err={agg['op_err']:.3f} | tens={agg['tension']:.3f}"
        )

    with open("research/epistemic/exp_unidirectional_results.json", "w") as f:
        json.dump({"scenario_a": res_a, "scenario_b": res_b}, f, indent=2)
    print(f"\nElapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
