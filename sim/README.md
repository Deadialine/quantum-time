# sim/: producers and result artifacts

All code behind the manuscript `../PAPER.md` lives here. Every producer is
deterministic, writes its outputs to `results/`, and exits non-zero if any of
its internal checks fail. The committed files in `results/` are the artifacts
the paper's numbers and figures are read from; nothing is silently
recomputed.

Reproduce everything with:

```
python3 reproduce.py --mode check   # ~1 min, validates all artifacts, no recompute
python3 reproduce.py --mode quick   # ~25 min, fast producers, byte-compare
python3 reproduce.py --mode full    # ~3 h, whole chain, byte-compare
```

See `../ENVIRONMENT.md` for the runtime record and `../RELEASE.md` for
conventions, tolerances and seeds.

## Core pipeline

- `core.py`: Fock-space unitary core (clock qubit + harmonic motion),
  Ramsey sequences, visibility validation against the analytic formula.
- `master.py`: Lindblad master equation for clock ⊗ motion with heating,
  clock decay and (optionally) cooling channels; the shared integrator with
  the physicality guard used by every noisy producer.
- `witness.py`: the population-filter (erasure) witness and its
  postselected imbalance statistic Z+.
- `noise.py`: noise-budget scans (heating, erasure infidelity, laser phase
  noise, readout infidelity).
- `dissipative.py`: early clock-decay study; superseded by `master.py`
  (kept for the record; its P6 conclusion was withdrawn).
- `run_all.py`: orchestrator for the original T1–T5 tasks; writes
  `results/summary.json` and `README_tasks.md`.

## Certification and response

- `robust_null.py`: calibration-robust certification: joint nuisance null
  over (Γ, δ, ε_m) with exact endpoints, worst-case readout-corner
  alternative, exact finite-count binomial test (α = 0.00135 one-sided,
  power ≥ 0.90). Classifies the 108-cell scan; gates G1–G8.
- `analytic_response.py`: exact (basis-converged) noisy response and the
  optimized feasibility boundary S_max(γ_h); gates G1–G8. ~25 min.
- `closed_response.py`: closed-form per-operating-point response (power-law
  coherence, closed-form populations) verified against the full
  density-matrix path; gates G1–G7.
- `boundary_refine.py`: refined heating-boundary scan on the harmonised
  grid (step 0.0025 s⁻¹ over [0.02, 0.05]); brackets the feasible edge to
  [0.02, 0.0225] s⁻¹. ~6 min.
- `mc_certification_check.py`: Monte-Carlo cross-check of the exact
  binomial certification test (fixed seed 20261218); gates M1–M2.
- `bc_zero_check.py`: robust certificate re-evaluated with the calibration
  band zeroed (dG = 0) on all 72 NIST rows; gates G1–G5.
- `cooling_model.py`: explicit damping-plus-diffusion cooling model
  (standard-thermal convention); gates K1–K5. ~22 min.
- `resource_model.py`: cycle-time and shot-count accounting for certified
  cells, two calibration regimes; gates R1–R4.
- `m2_exclusion.py`: exact restricted classical null (Fock-diagonal
  branch-independent mixtures): Z_cl = e^(−Γt) − 1 exactly; gates G1–G6.

## Hardware scans

- `two_mode_participation.py`: mass-weighted eigenvector shares for the
  Coulomb-coupled two-ion axial modes (f_COM = 0.5370, f_STR = 0.4630),
  calibrated to the measured Chen et al. frequencies.
- `nist_joint_scan_corrected.py`: the corrected 108-cell joint scan
  (participation-corrected, RK4 stability guard, truncation diagnostics);
  ~55 min. `nist_joint_scan.py` is the superseded 192-cell f = 1 scan.
- `cutoff_check.py`: Fock-cutoff sufficiency close-out (N-convergence at
  the feasible cells plus a stressed-cell re-integration); gates G1–G5.
- `nist_trap_check.py`, `two_mode_check.py`: earlier trap-frequency and
  two-mode feasibility studies.
- `threshold_calib.py`, `threshold_rescan.py`: combined calibration plus
  shot-noise criteria and the master-equation heating boundary.

## Supporting modules

- `classical.py`, `classical_bench.py`: classical random proper-time
  history models and dark-port benchmarks.
- `zeng_protocol.py`, `zeng_bench.py`: Ramsey recombination construction
  and the noisy classical null for the population filter.
- `protocol_equiv.py`: scalar-witness equivalence checks between the
  master-equation and Ramsey-instrument formulations.
- `readout_error.py`: asymmetric readout error model (common-mode result).
- `phase_noise_scan.py`: erasure-phase / laser-phase budget under the
  valid-POVM measurement model.
- `acquisition.py`, `acquisition_map.py`: acquisition-time feasibility maps.
- `audit.py`, `bound_recheck.py`, `verify_eq1_fix.py`: audit thresholds,
  operator-norm bounds, and the leading-order vs full-evolution cross-check.
- `p4_revealing.py`: branch-revealing vs erasing postselection contrast.

## Figures

- `fig_manuscript.py`: the four manuscript figures
  (`results/fig_instrument.png`, `fig_heating_boundary.png`,
  `fig_cooling_tradeoff.png`, `fig_nist_resources.png`) from the committed
  artifacts only.
- `protocol_figure.py`, `acquisition_figure.py`, `fig_joint_feasible.py`,
  `fig_phase_noise.py`: earlier figures; kept for provenance, not
  referenced by the manuscript.

## Conventions

- Units: seconds, rates in s⁻¹, trap frequencies in MHz (ordinary).
- One statistical convention everywhere: one-sided α = 0.00135, certified
  power ≥ 0.90, shot budget N ≤ 1e9.
- Fock cutoff from `analytic_response.spread_bound` with a 4σ guard band; cells with
  γ_h n₀ t above the declared coherence budget are counted infeasible.
- BLAS is pinned to one thread before numpy is imported in every producer;
  reruns are bit-identical under that pinning.
