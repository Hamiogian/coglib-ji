# EPISTEMIC Phase 1 — Cold Experiment Lab Log (Synthetic ABM)

Baseline reference: Kataoka, S., Euzenat, J., & Hasebe, K. (2026). *Coherent belief and opinion propagation produces more echo chambers: corrected version* (INRIA Research Report 9635 / AAMAS 2026, `arXiv:2611.25879`, local copy in `papers/2611.25879.pdf` & `papers/2611.25879.txt`).

## Environment & Model Parameters
- Propositional space: `P = {p, q, r}`, topic `phi = p`, 255 non-empty consistent FDNF belief formulas represented as 8-bit integer bitmasks (`1..255`).
- Network defaults: `|A| = 100` agents, `|N^0| = 400` edges, `p_active = p_rewire = 0.5`, `mu = alpha = theta = 0.5`, Table 1 cultural values `V(m) = m/7` for `m in 0..7`.
- Paper Table 3 benchmarks: `S2 (both)` `eoT = 2.59 (85.7%)`, `ebT = 2.41 (67.0%)`; `S3 (coherence)` `eoT = 1.97 (19.3%)`, `ebT = 2.85 (69.5%)`.

## Exp 0 — Baseline Implementation & Smoke Test (`baseline_brod.py`)
- Exact 8-bit bitmask operators (`OD`, `BR`, `BA`, `OF`) + Tarjan SCC echo-chamber metrics.
- Paper unit tests passed: `merge_beliefs = 0b01001111`, `v = 6/7`, `OF = 13/14`, `BA = 0b11011111`.
- Smoke test (`3 seeds, eps=0.2, delta=2, T=1000`, elapsed `5.67s`):
  - `both`: `eo = 3.00 (79.0%)`, `eb = 3.33 (76.7%)`
  - `coherence`: `eo = 2.67 (17.3%)`, `eb = 4.33 (86.0%)`

## Exp 1 & 2 — Lazy/Gated Alignment & Perturbation Resilience (`exp_lazy_ba.py`, `exp_lazy_ba_results.json`)
- **Exp 1 Main Grid (`240 runs = 10 seeds x 4 (eps,delta) x T=2000`)**:
  - `both`: `eo = 2.80 (88.0%)`, `eb = 2.80 (78.2%)`, `divB = 6.2`, `tens = 0.072`, `BA = 0.0%`
  - `coherence`: `eo = 1.90 (14.4%)`, `eb = 2.92 (83.1%)`, `divB = 6.3`, `tens = 0.000`, `BA = 0.2%`
  - `lazy_coherence(tau=0.15/0.30)`: `eo = 1.88/1.82 (13.3%/13.1%)`, `eb = 2.95/2.83 (80.2%/80.8%)`, `tens = 0.000`, `BA = 0.0%`
  - `lazy_both(tau=0.15/0.30)`: `eo = 2.80/2.60 (88.7%/88.9%)`, `eb = 2.77/2.45 (79.8%/69.0%)`, `tens = 0.070/0.076`, `BA = 0.0%`
- **Exp 2 Perturbation (`40 runs, eps=0.2, delta=2, 10% agents perturbed at t=1500, end t=2500, 10 seeds`)**:
  - `both`: `eb 3.60 -> 3.10 (57.6%)`
  - `coherence`: `eb 4.20 -> 3.60 (65.6%)`
  - `lazy_coherence(0.25)`: `eb 3.90 -> 4.60 (79.0%)`
  - `lazy_both(0.25)`: `eb 4.10 -> 3.40 (70.7%)`

## Exp 3 — External Ground-Truth Evidence Stream (`exp_truth_grounding.py`, `exp_truth_results.json`)
- Setup: ground-truth world `m*`, `p_obs = 0.05`, `noise = 0.15`, `T = 1500`, `96 runs (8 seeds x 3 grid x 4 protocols)`.
- Results:
  - `both`: `truth_in = 31.6%`, `prec = 0.305`
  - `coherence`: `truth_in = 30.2%`, `prec = 0.290`
  - `lazy_both(0.25)`: `truth_in = 16.6%`, `prec = 0.149` (BA overwrites newly acquired truth-aligned beliefs to match stale social opinion)
  - `challenge_gated(0.25)`: `truth_in = 20.8%`, `prec = 0.198`

## Exp 4 — Disabling BA: Unidirectional OF-Only (`exp_unidirectional_of.py`, `exp_unidirectional_results.json`)
- Setup: `288 runs (8 seeds x 3 grid x T=1500)` across Scenario A (pure social, `p_obs = 0.0`) and Scenario B (`p_obs = 0.05, noise = 0.15`).
- Scenario A (`p_obs = 0.0`):
  - `both`: `eo = 2.96 (82.9%)`, `eb = 3.04 (75.9%)`
  - `coherence`: `eo = 2.33 (14.1%)`, `eb = 3.58 (84.7%)`
  - `lazy_of_only(0.15)`: `eo = 3.21 (78.9%)`, `eb = 3.50 (83.8%)`
  - `lazy_of_only(0.25)`: `eo = 3.46 (83.6%)`, `eb = 3.62 (84.0%)`
- Scenario B (`p_obs = 0.05, noise = 0.15`):
  - `both`: `31.6% (prec = 0.305)`
  - `coherence`: `30.2% (prec = 0.290)`
  - `lazy_of_only(0.15)`: `31.6% (prec = 0.305)`
  - `lazy_of_only(0.25)`: `26.0% (prec = 0.247)`
  - `lazy_of_only(0.40)`: `26.5% (prec = 0.253)`
  - `ev_of_only(0.25)`: `20.8% (prec = 0.198)`

## Exp 5 — Noise Robustness & Static-Network Rewiring Ablation (`exp_robustness_and_plots.py`, `exp_robustness_results.json`)
- Elapsed: `116.27s`, `T = 1500`, generated `figures/fig1_mechanism_overview.png` and `figures/fig2_ablation_robustness.png`.
- `low_noise_rewire (noise=0.05, p_rewire=0.5)`: `both 27.3% (0.267)`, `coherence 37.7% (0.366)`, `lazy_of_only(0.15) 34.9% (0.344)`, `ev_of_only(0.25) 34.6% (0.341)`.
- `high_noise_rewire (noise=0.30, p_rewire=0.5)`: `both 20.6% (0.187)`, `coherence 27.1% (0.265)`, `lazy_of_only(0.15) 35.1% (0.339)`, `ev_of_only(0.25) 26.8% (0.256)`.
- `static_net_noise15 (noise=0.15, p_rewire=0.0)`: `both 20.3% (0.186)`, `coherence 34.9% (0.344)`, `lazy_of_only(0.15) 35.4% (0.343)`, `ev_of_only(0.25) 28.1% (0.263)` (+7.3pp recovery vs dynamic rewiring).

## Deliverables
- Static reproducible HTML report: `artifacts/file_generation/ttl=63d/output/epistemic-dynamics-report.html`.
- Next phase (Phase 2): Empirical validation on X Community Notes (`https://zenodo.org/records/20591253`).
