#!/usr/bin/env python3
"""
Bitmask exact simulator for Kataoka, Euzenat & Hasebe (2026, arXiv:2611.25879):
Coherent belief and opinion propagation in social networks.
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from typing import Dict, List, Set, Tuple

# Interpretations m in 0..7 represent (p, q, r) in {0,1}^3:
# m=0: 000 (fff) -> V=0/7, ..., m=7: 111 (ttt) -> V=7/7
V_VAL = [m / 7.0 for m in range(8)]
PHI_P_MASK = 0b11110000  # m in {4,5,6,7} where p=1

# Precompute Hamming distance between interpretations
DH = [[(m1 ^ m2).bit_count() for m2 in range(8)] for m1 in range(8)]

# Precompute min_{m' in B} d_H(m, m') for B in 1..255, m in 0..7
MIN_DH: List[List[int]] = [[0] * 8 for _ in range(256)]
for b in range(1, 256):
    members = [mp for mp in range(8) if (b >> mp) & 1]
    for m in range(8):
        MIN_DH[b][m] = min(DH[m][mp] for mp in members)


def revise_single(b: int, phi_mask: int) -> int:
    """R(B, phi): minimize distance to B among interpretations satisfying phi."""
    candidates = [m for m in range(8) if (phi_mask >> m) & 1]
    scores = [MIN_DH[b][m] for m in candidates]
    best = min(scores)
    res = 0
    for m, sc in zip(candidates, scores):
        if sc == best:
            res |= 1 << m
    return res


def merge_beliefs(beliefs: List[int]) -> int:
    """BRG operator R(B_0, B_1, ..., B_n) from Eq. (3)."""
    if len(beliefs) == 1:
        return beliefs[0]
    best = 10**9
    res = 0
    for m in range(8):
        sc = sum(MIN_DH[b][m] for b in beliefs)
        if sc < best:
            best = sc
            res = 1 << m
        elif sc == best:
            res |= 1 << m
    return res


# Precompute v(B) for all B in 1..255 (Eq. 6)
V_OF_B: List[float] = [0.0] * 256
for b in range(1, 256):
    rev = revise_single(b, PHI_P_MASK)
    ms = [m for m in range(8) if (rev >> m) & 1]
    V_OF_B[b] = sum(V_VAL[m] for m in ms) / len(ms)

# Group all B in 1..255 by distinct V_OF_B values for fast BA
DISTINCT_V: Dict[float, List[int]] = {}
for b in range(1, 256):
    DISTINCT_V.setdefault(round(V_OF_B[b], 12), []).append(b)
V_KEYS = sorted(DISTINCT_V.keys())


def belief_distance(b1: int, b2: int) -> int:
    """d_B(B1, B2) = |M(B1) symdiff M(B2)|."""
    return (b1 ^ b2).bit_count()


def op_ba(o_val: float, b_val: int, rng: random.Random) -> int:
    """BA(<O, B>) from Eq. (8): pick B in LP(O) minimizing d_B(B, B_a)."""
    min_do = min(abs(o_val - vk) for vk in V_KEYS)
    lp_o: List[int] = []
    for vk in V_KEYS:
        if abs(abs(o_val - vk) - min_do) <= 1e-12:
            lp_o.extend(DISTINCT_V[vk])
    best_db = min(belief_distance(cand, b_val) for cand in lp_o)
    ties = [cand for cand in lp_o if belief_distance(cand, b_val) == best_db]
    return rng.choice(ties)


def op_of(o_val: float, b_val: int, alpha: float = 0.5) -> float:
    """OF(<O, B>) from Eq. (7)."""
    return alpha * o_val + (1.0 - alpha) * V_OF_B[b_val]


def scc_tarjan(adj: List[Set[int]]) -> List[Tuple[int, ...]]:
    """Return strongly connected components as sorted tuples."""
    n = len(adj)
    index = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    stack: List[int] = []
    sccs: List[Tuple[int, ...]] = []

    def strongconnect(v: int) -> None:
        nonlocal index
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack[v] = True
        for w in adj[v]:
            if indices[w] == -1:
                strongconnect(w)
                if lowlink[w] < lowlink[v]:
                    lowlink[v] = lowlink[w]
            elif on_stack[w]:
                if indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
        if lowlink[v] == indices[v]:
            comp = []
            while True:
                w = stack.pop()
                on_stack[w] = False
                comp.append(w)
                if w == v:
                    break
            sccs.append(tuple(sorted(comp)))

    for v in range(n):
        if indices[v] == -1:
            strongconnect(v)
    return sccs


def run_paper_unit_tests() -> None:
    """Verify exact numeric examples from Section 2 & Section 4 of arXiv:2611.25879."""
    # p->q: ~(p & ~q) -> forbidden {4,5} -> allowed {0,1,2,3,6,7}
    b_alice = 0b11001111
    # p->~r: ~(p & r) -> forbidden {5,7} -> allowed {0,1,2,3,4,6}
    b_bob = 0b01011111
    merged = merge_beliefs([b_alice, b_bob])
    # p -> (q & ~r): forbidden {4,5,7} -> allowed {0,1,2,3,6}
    assert merged == 0b01001111, f"Expected 0b01001111, got {bin(merged)}"
    # v(p -> (q & ~r)) = 6/7
    assert abs(V_OF_B[merged] - 6.0 / 7.0) < 1e-12
    # OF(1.0, merged, alpha=0.5) = 13/14
    assert abs(op_of(1.0, merged, 0.5) - 13.0 / 14.0) < 1e-12
    # BA(0.8, p->q) -> p&r->q (forbidden {5} = 0b11011111), d_B = 1
    rng = random.Random(42)
    aligned = op_ba(0.8, b_alice, rng)
    assert aligned == 0b11011111, f"Expected 0b11011111, got {bin(aligned)}"
    assert belief_distance(aligned, b_alice) == 1
    print("[UNIT TEST] All paper numeric examples passed.")


def simulate_one(
    protocol: str,
    eps: float,
    delta: int,
    seed: int,
    n_agents: int = 100,
    n_edges: int = 400,
    t_max: int = 5000,
    p_active: float = 0.5,
    p_rewire: float = 0.5,
    mu: float = 0.5,
    alpha: float = 0.5,
    theta: float = 0.5,
) -> dict:
    rng = random.Random(seed)

    # Build initial random directed graph with >=1 out-neighbor per agent
    adj: List[Set[int]] = [set() for _ in range(n_agents)]
    edge_count = 0
    for a in range(n_agents):
        others = [x for x in range(n_agents) if x != a]
        b = rng.choice(others)
        adj[a].add(b)
        edge_count += 1
    while edge_count < n_edges:
        a = rng.randrange(n_agents)
        b = rng.randrange(n_agents)
        if a != b and b not in adj[a]:
            adj[a].add(b)
            edge_count += 1

    # Random initial beliefs and opinions, stabilized under BA o OF
    opinions = [rng.random() for _ in range(n_agents)]
    beliefs = [rng.randint(1, 255) for _ in range(n_agents)]
    for a in range(n_agents):
        for _ in range(50):
            o_prev, b_prev = opinions[a], beliefs[a]
            opinions[a] = op_of(opinions[a], beliefs[a], alpha)
            beliefs[a] = op_ba(opinions[a], beliefs[a], rng)
            if beliefs[a] == b_prev and abs(opinions[a] - o_prev) <= 1e-5:
                break

    # Track component reinforcement over lifespan [t_C, t]
    prev_mo: Dict[Tuple[int, ...], float] = {}
    prev_mb: Dict[Tuple[int, ...], int] = {}
    reinforce_o: Dict[Tuple[int, ...], bool] = {}
    reinforce_b: Dict[Tuple[int, ...], bool] = {}

    last_stable_o = list(opinions)
    last_stable_b = list(beliefs)
    stable_window_ok = True

    def update_measures(t_step: int) -> List[Tuple[int, ...]]:
        nonlocal prev_mo, prev_mb, reinforce_o, reinforce_b
        sccs = scc_tarjan(adj)
        new_mo: Dict[Tuple[int, ...], float] = {}
        new_mb: Dict[Tuple[int, ...], int] = {}
        new_ro: Dict[Tuple[int, ...], bool] = {}
        new_rb: Dict[Tuple[int, ...], bool] = {}
        for comp in sccs:
            if len(comp) == 1:
                mo = 0.0
                mb = 0
            else:
                os_c = [opinions[i] for i in comp]
                mo = max(os_c) - min(os_c)
                bs_c = [beliefs[i] for i in comp]
                mb = max(belief_distance(bs_c[i], bs_c[j]) for i in range(len(bs_c)) for j in range(i + 1, len(bs_c)))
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

    update_measures(0)

    for t in range(1, t_max + 1):
        active = [a for a in range(n_agents) if rng.random() < p_active]
        # Compute concordant neighbors synchronously from current state
        concordant: Dict[int, List[int]] = {}
        for a in active:
            ca = [
                ap
                for ap in adj[a]
                if abs(opinions[a] - opinions[ap]) <= eps and belief_distance(beliefs[a], beliefs[ap]) <= delta
            ]
            concordant[a] = ca

        next_o = list(opinions)
        next_b = list(beliefs)

        for a in active:
            ca = concordant[a]
            oa, ba = opinions[a], beliefs[a]
            if protocol == "odonly":
                if ca:
                    oa = mu * oa + (1.0 - mu) * (sum(opinions[ap] for ap in ca) / len(ca))
            elif protocol == "bronly":
                if ca:
                    ba = merge_beliefs([ba] + [beliefs[ap] for ap in ca])
            elif protocol == "both":
                if ca:
                    oa = mu * oa + (1.0 - mu) * (sum(opinions[ap] for ap in ca) / len(ca))
                    ba = merge_beliefs([ba] + [beliefs[ap] for ap in ca])
            elif protocol == "coherence":
                if ca:
                    oa = mu * oa + (1.0 - mu) * (sum(opinions[ap] for ap in ca) / len(ca))
                ba = op_ba(oa, ba, rng)
                if ca:
                    ba = merge_beliefs([ba] + [beliefs[ap] for ap in ca])
                oa = op_of(oa, ba, alpha)
            else:
                raise ValueError(f"Unknown protocol: {protocol}")

            next_o[a] = oa
            next_b[a] = ba

        opinions = next_o
        beliefs = next_b

        # Rewiring (using concordant computed before state update, per Section 4.3)
        for a in active:
            if rng.random() < p_rewire:
                ca_set = set(concordant[a])
                ua = [ap for ap in adj[a] if ap not in ca_set]
                if ua:
                    fa = [ap for ap in range(n_agents) if ap != a and ap not in adj[a]]
                    if fa:
                        drop = rng.choice(ua)
                        add = rng.choice(fa)
                        adj[a].remove(drop)
                        adj[a].add(add)

        sccs = update_measures(t)

        if t == t_max - 500:
            last_stable_o = list(opinions)
            last_stable_b = list(beliefs)
        elif t > t_max - 500:
            if any(beliefs[i] != last_stable_b[i] or abs(opinions[i] - last_stable_o[i]) > 1e-5 for i in range(n_agents)):
                stable_window_ok = False

    # Final echo chamber counts
    eo_count = 0
    eo_agents = 0
    eb_count = 0
    eb_agents = 0
    singletons = 0

    for comp in sccs:
        if len(comp) == 1:
            singletons += 1
        c_set = set(comp)
        total_out = sum(len(adj[i]) for i in comp)
        ext_out = sum(1 for i in comp for j in adj[i] if j not in c_set)
        lt = ext_out / total_out if total_out > 0 else 1.0
        if lt <= theta:
            if prev_mo[comp] <= 1e-5 and reinforce_o[comp]:
                eo_count += 1
                eo_agents += len(comp)
            if prev_mb[comp] == 0 and reinforce_b[comp]:
                eb_count += 1
                eb_agents += len(comp)

    return {
        "n_comp": len(sccs),
        "singletons": singletons,
        "eo": eo_count,
        "eo_frac": eo_agents / n_agents,
        "eb": eb_count,
        "eb_frac": eb_agents / n_agents,
        "stabilized": stable_window_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--eps", type=float, default=0.2)
    parser.add_argument("--delta", type=int, default=2)
    parser.add_argument("--tmax", type=int, default=2000)
    args = parser.parse_args()

    run_paper_unit_tests()
    if args.test_only:
        return

    t0 = time.time()
    for proto in ("odonly", "bronly", "both", "coherence"):
        eps = args.eps if proto != "bronly" else 1.0
        delta = args.delta if proto != "odonly" else 8
        rows = [simulate_one(proto, eps, delta, seed=s, t_max=args.tmax) for s in range(args.seeds)]
        print(
            f"{proto:10s} | comp={statistics.mean(r['n_comp'] for r in rows):.2f} "
            f"| eo={statistics.mean(r['eo'] for r in rows):.2f} ({100*statistics.mean(r['eo_frac'] for r in rows):.1f}%) "
            f"| eb={statistics.mean(r['eb'] for r in rows):.2f} ({100*statistics.mean(r['eb_frac'] for r in rows):.1f}%) "
            f"| stab={sum(r['stabilized'] for r in rows)}/{len(rows)}"
        )
    print(f"Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
