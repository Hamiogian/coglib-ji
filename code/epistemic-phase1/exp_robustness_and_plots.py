#!/usr/bin/env python3
"""
Experiment 5: Robustness across noise levels (0.05, 0.30) and rewiring ablation (p_rewire=0.0 vs 0.5)
to directly test the "premature signaling -> neighbor unfollow" causal mechanism, plus summary plots.
"""

from __future__ import annotations

import json
import os
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from exp_unidirectional_of import run_unified


def run_ablation() -> dict:
    t0 = time.time()
    modes = [
        ("both", 0.0),
        ("coherence", 0.0),
        ("lazy_of_only", 0.15),
        ("ev_of_only", 0.25),
    ]
    grid = [(0.20, 2), (0.30, 3)]
    seeds = list(range(6))

    results = {}
    scenarios = [
        ("low_noise_rewire", 0.05, 0.5),
        ("high_noise_rewire", 0.30, 0.5),
        ("static_net_noise15", 0.15, 0.0),
    ]

    for sc_name, noise, prewire in scenarios:
        print(f"=== {sc_name} (noise={noise}, p_rewire={prewire}, T=1500) ===")
        sc_res = {}
        for mode, tau in modes:
            label = f"{mode}({tau})" if "only" in mode else mode
            rows = [
                run_unified(
                    mode,
                    eps,
                    delta,
                    seed=s,
                    tau=tau,
                    p_obs=0.05,
                    noise_prob=noise,
                    p_rewire=prewire,
                    t_max=1500,
                )
                for eps, delta in grid
                for s in seeds
            ]
            agg = {
                "truth_contain": statistics.mean(r["truth_contain"] for r in rows),
                "truth_prec": statistics.mean(r["truth_prec"] for r in rows),
                "op_err": statistics.mean(r["op_err"] for r in rows),
            }
            sc_res[label] = agg
            print(
                f"{label:20s} | truth_in={100*agg['truth_contain']:5.1f}% "
                f"| prec={agg['truth_prec']:.3f} | op_err={agg['op_err']:.3f}"
            )
        results[sc_name] = sc_res

    with open("research/epistemic/exp_robustness_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Ablation elapsed: {time.time() - t0:.2f}s")
    return results


def make_plots(rob_results: dict) -> None:
    os.makedirs("research/epistemic/figures", exist_ok=True)
    with open("research/epistemic/exp_lazy_ba_results.json") as f:
        exp1 = json.load(f)["exp1"]
    with open("research/epistemic/exp_truth_results.json") as f:
        exp3 = json.load(f)
    with open("research/epistemic/exp_unidirectional_results.json") as f:
        exp4 = json.load(f)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: Pure Social Echo Chambers vs Truth Grounding Trade-off
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=160)

    labels_a = ["both", "coherence", "lazy_both(0.3)", "lazy_of_only(0.15)"]
    eb_vals = [
        exp1["both"]["eb"],
        exp1["coherence"]["eb"],
        exp1["lazy_both(tau=0.3)"]["eb"],
        exp4["scenario_a"]["lazy_of_only(0.15)"]["eb"],
    ]
    eo_fracs = [
        100 * exp1["both"]["eo_frac"],
        100 * exp1["coherence"]["eo_frac"],
        100 * exp1["lazy_both(tau=0.3)"]["eo_frac"],
        100 * exp4["scenario_a"]["lazy_of_only(0.15)"]["eo_frac"],
    ]
    x = range(len(labels_a))
    ax1.bar([i - 0.18 for i in x], eb_vals, width=0.36, color="#3b6ea5", label="Belief ECs (count)")
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.bar([i + 0.18 for i in x], eo_fracs, width=0.36, color="#e07b54", alpha=0.85, label="Opinion EC Cover (%)")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(["both", "coherence", "lazy_both\n(tau=0.3)", "lazy_of_only\n(tau=0.15)"])
    ax1.set_ylabel("Mean Belief Echo Chambers")
    ax1_r.set_ylabel("Opinion EC Coverage (%)")
    ax1.set_title("A. Pure Social Network (No Ground Truth)")

    labels_b = ["both", "coherence", "lazy_both\n(tau=0.25)", "ev_of_only\n(tau=0.25)", "lazy_of_only\n(tau=0.15)"]
    truth_vals = [
        100 * exp3["both"]["truth_contain"],
        100 * exp3["coherence"]["truth_contain"],
        100 * exp3["lazy_both"]["truth_contain"],
        100 * exp4["scenario_b"]["ev_of_only(0.25)"]["truth_contain"],
        100 * exp4["scenario_b"]["lazy_of_only(0.15)"]["truth_contain"],
    ]
    colors_b = ["#4a7c59", "#6c757d", "#c94c4c", "#d98c3f", "#2b6cb0"]
    bars = ax2.bar(range(len(labels_b)), truth_vals, color=colors_b, width=0.55)
    ax2.set_xticks(range(len(labels_b)))
    ax2.set_xticklabels(labels_b)
    ax2.set_ylabel("Agents Holding Ground Truth (%)")
    ax2.set_ylim(0, 40)
    ax2.set_title("B. Noisy External Evidence (p_obs=0.05, noise=0.15)")
    for b, val in zip(bars, truth_vals):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig("research/epistemic/figures/fig1_mechanism_overview.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Rewiring Ablation & Noise Robustness
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=160)
    sc_keys = ["low_noise_rewire", "high_noise_rewire", "static_net_noise15"]
    sc_names = ["Low Noise (0.05)\n+ Rewiring", "High Noise (0.30)\n+ Rewiring", "Mid Noise (0.15)\n+ Static Net (No Rewire)"]
    m_keys = ["both", "coherence", "lazy_of_only(0.15)", "ev_of_only(0.25)"]
    m_colors = ["#4a7c59", "#6c757d", "#2b6cb0", "#d98c3f"]
    width = 0.19
    for idx, (mk, col) in enumerate(zip(m_keys, m_colors)):
        vals = [100 * rob_results[sk][mk]["truth_contain"] for sk in sc_keys]
        xs = [i + (idx - 1.5) * width for i in range(len(sc_keys))]
        ax.bar(xs, vals, width=width, color=col, label=mk)
    ax.set_xticks(range(len(sc_keys)))
    ax.set_xticklabels(sc_names)
    ax.set_ylabel("Agents Holding Ground Truth (%)")
    ax.set_title("Noise Robustness & Static-Network Rewiring Ablation")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig("research/epistemic/figures/fig2_ablation_robustness.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved figures to research/epistemic/figures/")


if __name__ == "__main__":
    rob = run_ablation()
    make_plots(rob)
