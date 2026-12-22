# SPEC: numerical conventions for the producers in this directory

This file states the rules every producer obeys. It is the contract
`reproduce.py` enforces indirectly: a producer that violates these rules
fails its own gates and exits non-zero.

## Platform and units

- 27Al+ clock transition, 267 nm (ω_c/2π = 1121 THz), mass 27 u.
- Trap: harmonic motional mode; 20 MHz reference, and the measured NIST
  axial modes 2.7 / 4.8 MHz (Chen et al., PRL 118, 053002 (2017)).
- Units: seconds; rates in s⁻¹; phases in rad; trap frequencies quoted in
  MHz (ordinary frequency, not angular).

## State space and truncation

- Hilbert space: clock (2) ⊗ Fock motion, cutoff N_a from
  `analytic_response.spread_bound(n0, γ_h, t, nsig=4)`, with a five-level guard band
  (n_intended ≥ N − 5) recorded per row as `truncation_limited`.
- Truncated cells are never read as exact; cutoff sufficiency is closed out
  by `cutoff_check.py` (N-convergence at the feasible cells plus a
  stressed-cell re-integration).

## Noise model

- Heating: symmetrized channel γ_h (D[a] + D[a†]) (net d⟨n⟩/dt = γ_h).
- Clock decay: Γ D[σ₋].
- Cooling (cooling_model.py only): standard thermal convention, down
  γ_c(n̄+1)·D[a], up γ_c·n̄·D[a†]. No effective-γ_h substitution is ever
  allowed: heating channels are never reduced.
- Coherence budget: cells with γ_h n₀ t > 15 are outside the declared
  domain and counted infeasible.

## Statistical convention (single, predeclared)

- One-sided test level α = 0.00135 (the "3σ" shorthand), certified
  detection power ≥ 0.90, shot budget N ≤ 1e9.
- Exact finite-count binomial for N ≤ 5e3; certified by a central-binomial
  window above that.
- Declared nuisance box: Γ = 0.0485 s⁻¹, |δG| ≤ 5e-4 s⁻¹, |δ| ≤ 1e-3,
  ε_m ≤ 5e-3, calibration half-width b_cal = 5e-4 s⁻¹ (illustrative).

## Determinism

- BLAS threads pinned to 1 before numpy import in every producer
  (OPENBLAS/OMP/MKL/NUMEXPR). Do not remove the pins.
- No stochastic producer except `mc_certification_check.py`, which uses the
  fixed seed SEED = 20261218 with a fixed call order.
- Reruns are bit-identical under the pinning; `reproduce.py` verifies this
  by byte-comparison of regenerated artifacts.

## Gating

- Every producer with a `__main__` exits non-zero if any of its internal
  checks fail. A gate is never converted into a skip.
- Tolerances are the ones justified in each producer's docstring; no
  tolerance is changed to retain a previous verdict.
- `reproduce.py` modifies nothing and fails (exit 2) on any missing or
  malformed required input.

## Artifacts

- Producers write `results/<name>.{json,csv}` and figures
  `results/fig_*.png` (matplotlib, Agg backend).
- The committed `results/` files are the artifacts the manuscript reads;
  `reproduce.py --mode check` validates their schema, row counts and gate
  flags against the manifest, and re-derives the paper's quoted values from
  them.

## Dependencies

- Python standard library + numpy + scipy + matplotlib (Agg). No other
  dependencies; no network access is required by any producer.
