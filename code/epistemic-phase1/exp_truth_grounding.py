#!/usr/bin/env python3
"""
Experiment 3: Introducing an Objective Ground-Truth World + Noisy External Evidence Stream.
Tests whether moderate opinion-belief tension (`lazy_both`) helps or hurts truth convergence
compared to `both` and `coherence`.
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


def sample_evidence(m_star: int, rng: random.Random, noise_prob: float = 0.15) -> int:
    """
    Generate a partial proposition/observation mask from the world:
    With prob (1 - noise_prob), m_star is inside a half-space / 2-atom observation (2 to 4 worlds);
    with prob noise_prob, a noisy observation excluding m_star.
    """
    if rng.random() < noise_prob:
        # Noisy misleading 4-world observation (one literal flipped)
        bit = rng.randrange(3)
        want = 1 - ((m_star >> bit) & 1)
    else:
        # Veridical partial observation: fix 1 or 2 literals matching m_star
        bits = rng.sample([0, 1, 2], rng.choice([1, 2]))
        mask = 0
        for m in range(8):
            if all(((m >> b) & 1) == ((m_star >> b) & 1) for b in bits):
                mask |= 1 << m
        return mask

    mask = 0
    for m in range(8):
        if ((m >> bit) & 1) == want:
            mask |= 1 << m
    return mask


def run_truth_sim(
    mode: str,
    eps: float,
    delta: int,
    seed: int,
    p_obs: float = 0.05,
    noise_prob: float = 0.15,
    tau: float = 0.25,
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

    for t in range(1, t_max + 1):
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

            # External evidence arrival
            if rng.random() < p_obs:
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
            elif mode == "lazy_both":
                if ca:
                    oa = mu * oa + (1.0 - mu) * (sum(opinions[ap] for ap in ca) / len(ca))
                if ca:
                    ba = merge_beliefs([ba] + [beliefs[ap] for ap in ca])
                if got_ev:
                    ba = merge_beliefs([ba, ev_mask])
                if abs(oa - V_OF_B[ba]) > tau:
                    ba = op_ba(oa, ba, rng)
                    oa = op_of(oa, ba, alpha)
            elif mode == "challenge_gated":
                # Surface OD runs freely; logic sync (BA/OF) triggers on tension > tau OR direct evidence conflict
                if ca:
                    oa = mu * oa + (1.0 - mu) * (sum(opinions[ap] for ap in ca) / len(ca))
                if ca:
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

    eb_true = 0
    eb_false = 0
    eo_count = 0
    for comp in sccs:
        c_set = set(comp)
        total_out = sum(len(adj[i]) for i in comp)
        ext_out = sum(1 for i in comp for j in adj[i] if j not in c_set)
        lt = ext_out / total_out if total_out > 0 else 1.0
        if lt <= theta:
            if prev_mo[comp] <= 1e-5 and reinforce_o[comp]:
                eo_count += 1
            if prev_mb[comp] == 0 and reinforce_b[comp]:
                b_rep = beliefs[comp[0]]
                if (b_rep >> m_star) & 1:
                    eb_true += 1
                else:
                    eb_false += 1

    contains_truth = sum(1 for b in beliefs if (b >> m_star) & 1) / n_agents
    truth_precision = statistics.mean(
        (1.0 / b.bit_count()) if ((b >> m_star) & 1) else 0.0 for b in beliefs
    )
    op_err = statistics.mean(abs(o - v_star) for o in opinions)

    return {
        "truth_contain": contains_truth,
        "truth_prec": truth_precision,
        "op_err": op_err,
        "eo": eo_count,
        "eb_true": eb_true,
        "eb_false": eb_false,
    }


def main() -> None:
    t0 = time.time()
    modes = ["both", "coherence", "lazy_both", "challenge_gated"]
    grid = [(0.15, 2), (0.20, 2), (0.30, 3)]
    seeds = list(range(8))

    print("=== Experiment 3: Truth Grounding Under Noisy External Evidence (p_obs=0.05, noise=0.15, T=1500) ===")
    summary = {}
    for mode in modes:
        rows = []
        for eps, delta in grid:
            for s in seeds:
                rows.append(run_truth_sim(mode, eps, delta, seed=s, t_max=1500))
        res = {
            "truth_contain": statistics.mean(r["truth_contain"] for r in rows),
            "truth_prec": statistics.mean(r["truth_prec"] for r in rows),
            "op_err": statistics.mean(r["op_err"] for r in rows),
            "eo": statistics.mean(r["eo"] for r in rows),
            "eb_true": statistics.mean(r["eb_true"] for r in rows),
            "eb_false": statistics.mean(r["eb_false"] for r in rows),
        }
        summary[mode] = res
        print(
            f"{mode:16s} | truth_in={100*res['truth_contain']:5.1f}% | prec={res['truth_prec']:.3f} "
            f"| op_err={res['op_err']:.3f} | eo={res['eo']:.2f} | eb_T={res['eb_true']:.2f} | eb_F={res['eb_false']:.2f}"
        )

    with open("research/epistemic/exp_truth_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
