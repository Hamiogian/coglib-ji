#!/usr/bin/env python3
"""
Controlled experiments comparing Kataoka et al. (2026) baselines (`both`, `coherence`)
against `lazy_coherence(tau)` (on-demand belief alignment only when |O - v(B)| > tau)
plus post-stabilization perturbation resilience tests.
"""

from __future__ import annotations

import json
import random
import statistics
import time
from typing import Dict, List, Set, Tuple

from baseline_brod import (
    V_OF_B,
    belief_distance,
    merge_beliefs,
    op_ba,
    op_of,
    scc_tarjan,
)


def run_sim(
    mode: str,
    eps: float,
    delta: int,
    seed: int,
    tau: float = 0.2,
    n_agents: int = 100,
    n_edges: int = 400,
    t_max: int = 2000,
    perturb_at: int | None = None,
    perturb_frac: float = 0.1,
    p_active: float = 0.5,
    p_rewire: float = 0.5,
    mu: float = 0.5,
    alpha: float = 0.5,
    theta: float = 0.5,
) -> dict:
    rng = random.Random(seed)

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

    ba_triggers = 0
    ba_opportunities = 0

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

    def count_ecs(sccs: List[Tuple[int, ...]]) -> dict:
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
        distinct_b = len(set(beliefs))
        mean_tension = statistics.mean(abs(opinions[i] - V_OF_B[beliefs[i]]) for i in range(n_agents))
        return {
            "n_comp": len(sccs),
            "eo": eo,
            "eo_frac": eo_ag / n_agents,
            "eb": eb,
            "eb_frac": eb_ag / n_agents,
            "distinct_b": distinct_b,
            "mean_tension": mean_tension,
        }

    sccs = update_measures()
    pre_perturb = None

    for t in range(1, t_max + 1):
        if perturb_at is not None and t == perturb_at:
            pre_perturb = count_ecs(sccs)
            k = max(1, int(n_agents * perturb_frac))
            for a in rng.sample(range(n_agents), k):
                opinions[a] = rng.random()
                beliefs[a] = rng.randint(1, 255)
            sccs = update_measures()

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
            if mode == "both":
                if ca:
                    oa = mu * oa + (1.0 - mu) * (sum(opinions[ap] for ap in ca) / len(ca))
                    ba = merge_beliefs([ba] + [beliefs[ap] for ap in ca])
            elif mode == "coherence":
                if ca:
                    oa = mu * oa + (1.0 - mu) * (sum(opinions[ap] for ap in ca) / len(ca))
                ba_new = op_ba(oa, ba, rng)
                ba_opportunities += 1
                if ba_new != ba:
                    ba_triggers += 1
                ba = ba_new
                if ca:
                    ba = merge_beliefs([ba] + [beliefs[ap] for ap in ca])
                oa = op_of(oa, ba, alpha)
            elif mode == "lazy_coherence":
                if ca:
                    oa = mu * oa + (1.0 - mu) * (sum(opinions[ap] for ap in ca) / len(ca))
                ba_opportunities += 1
                # Only trigger costly Belief Alignment when opinion-belief tension exceeds threshold tau
                if abs(oa - V_OF_B[ba]) > tau:
                    ba_new = op_ba(oa, ba, rng)
                    if ba_new != ba:
                        ba_triggers += 1
                    ba = ba_new
                if ca:
                    ba = merge_beliefs([ba] + [beliefs[ap] for ap in ca])
                # Opinion formation only pulls when tension exceeds tau (or always? test pure lazy BA first: keep OF)
                oa = op_of(oa, ba, alpha)
            elif mode == "lazy_both":
                # Both BA and OF are gated by cognitive dissonance threshold tau
                if ca:
                    oa = mu * oa + (1.0 - mu) * (sum(opinions[ap] for ap in ca) / len(ca))
                ba_opportunities += 1
                if abs(oa - V_OF_B[ba]) > tau:
                    ba_new = op_ba(oa, ba, rng)
                    if ba_new != ba:
                        ba_triggers += 1
                    ba = ba_new
                    if ca:
                        ba = merge_beliefs([ba] + [beliefs[ap] for ap in ca])
                    oa = op_of(oa, ba, alpha)
                else:
                    if ca:
                        ba = merge_beliefs([ba] + [beliefs[ap] for ap in ca])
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

    final = count_ecs(sccs)
    final["ba_rate"] = ba_triggers / ba_opportunities if ba_opportunities else 0.0
    if pre_perturb is not None:
        final["pre_eo"] = pre_perturb["eo"]
        final["pre_eb"] = pre_perturb["eb"]
    return final


def main() -> None:
    t0 = time.time()
    configs = [
        ("both", 0.0),
        ("coherence", 0.0),
        ("lazy_coherence", 0.15),
        ("lazy_coherence", 0.30),
        ("lazy_both", 0.15),
        ("lazy_both", 0.30),
    ]
    grid = [(0.15, 2), (0.20, 2), (0.30, 3), (0.40, 4)]
    seeds = list(range(10))

    print("=== Experiment 1: Echo Chamber Phase Comparison (10 seeds x 4 (eps,delta) points, T=2000) ===")
    summary = {}
    for mode, tau in configs:
        label = f"{mode}(tau={tau})" if "lazy" in mode else mode
        all_rows = []
        for eps, delta in grid:
            for s in seeds:
                all_rows.append(run_sim(mode, eps, delta, seed=s, tau=tau, t_max=2000))
        res = {
            "eo": statistics.mean(r["eo"] for r in all_rows),
            "eo_frac": statistics.mean(r["eo_frac"] for r in all_rows),
            "eb": statistics.mean(r["eb"] for r in all_rows),
            "eb_frac": statistics.mean(r["eb_frac"] for r in all_rows),
            "distinct_b": statistics.mean(r["distinct_b"] for r in all_rows),
            "tension": statistics.mean(r["mean_tension"] for r in all_rows),
            "ba_rate": statistics.mean(r["ba_rate"] for r in all_rows),
        }
        summary[label] = res
        print(
            f"{label:26s} | eo={res['eo']:.2f} ({100*res['eo_frac']:4.1f}%) "
            f"| eb={res['eb']:.2f} ({100*res['eb_frac']:4.1f}%) "
            f"| divB={res['distinct_b']:4.1f} | tens={res['tension']:.3f} | BA%={100*res['ba_rate']:4.1f}%"
        )

    print("\n=== Experiment 2: Perturbation Resilience (eps=0.2, delta=2, perturb 10% agents at t=1500, end t=2500) ===")
    pert_summary = {}
    for mode, tau in [("both", 0.0), ("coherence", 0.0), ("lazy_coherence", 0.25), ("lazy_both", 0.25)]:
        label = f"{mode}(tau={tau})" if "lazy" in mode else mode
        rows = [
            run_sim(mode, 0.20, 2, seed=s, tau=tau, t_max=2500, perturb_at=1500, perturb_frac=0.10)
            for s in range(10)
        ]
        res = {
            "pre_eo": statistics.mean(r["pre_eo"] for r in rows),
            "post_eo": statistics.mean(r["eo"] for r in rows),
            "pre_eb": statistics.mean(r["pre_eb"] for r in rows),
            "post_eb": statistics.mean(r["eb"] for r in rows),
            "post_eb_frac": statistics.mean(r["eb_frac"] for r in rows),
        }
        pert_summary[label] = res
        print(
            f"{label:26s} | eo: {res['pre_eo']:.2f}->{res['post_eo']:.2f} "
            f"| eb: {res['pre_eb']:.2f}->{res['post_eb']:.2f} ({100*res['post_eb_frac']:4.1f}%)"
        )

    with open("research/epistemic/exp_lazy_ba_results.json", "w") as f:
        json.dump({"exp1": summary, "exp2": pert_summary}, f, indent=2)
    print(f"\nSaved results. Total elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
