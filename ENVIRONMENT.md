# Environment requirements for independent reproduction

## Source revision

Every number in `PAPER.md` regenerates from the committed producers in
`sim/` and the committed artifacts in `sim/results/`. The version of record
is the git revision tagged as the release freeze; `sim/reproduce.py`
records the source hashes it validates at run time.

## Runtime

Tested on WSL2 (Ubuntu) with:

- Python 3.14.4 (CPython)
- numpy 2.5.4
- scipy 1.18.1
- matplotlib 3.11.2 (Agg backend; figures are written to sim/results/)
- BLAS: scipy-openblas 0.3.34.106.0 (USE64BITINT DYNAMIC_ARCH NO_AFFINITY,
  MAX_THREADS=64)

The code uses only the standard library + numpy/scipy/matplotlib. No other
dependencies, no compiled extensions beyond the BLAS wheel, and no network
access is required by any producer.

NOTE: every producer pins BLAS to a single thread via
`os.environ["OPENBLAS_NUM_THREADS"]="1"` (and the MKL/OMP equivalents)
BEFORE `import numpy`, so results are deterministic and thread-count
independent. Do not remove these pins.

## Install

    pip install numpy scipy matplotlib

## Determinism

- All scans use deterministic quadrature (Hermite-Gauss nodes) or fixed
  grids.
- The only stochastic producer is `mc_certification_check.py`, which uses
  the fixed seed `SEED = 20261218`; identical call order reproduces it.
- Reruns are bit-identical on the same BLAS pinning.
- Each producer module has a gated `__main__` that exits non-zero if any
  of its internal checks fail.

## Reproduce

Single entry point:

    cd sim
    python3 reproduce.py --mode check    # ~1 min, validates everything, no recompute
    python3 reproduce.py --mode quick    # ~25 min, fast central producers into a fresh dir
    python3 reproduce.py --mode full     # ~3 h, whole documented chain into a fresh dir

`check` validates the environment block, the schema/row-count/gate-flag
manifest of every persisted artifact the paper depends on, and the four
manuscript figures against their source tables, and byte-regenerates the
figures in a temporary copy. Missing or malformed required inputs fail with
exit code 2; a gate is never silently turned into a skip.

Individual producers (each gated, each writes its own results/*):

    python3 run_all.py                # original T1-T5 tasks (~20 min)
    python3 two_mode_participation.py # ~1 min (eigenvector shares f_COM/f_STR)
    python3 nist_joint_scan_corrected.py  # ~55 min (108 cells, participation-corrected)
    python3 cutoff_check.py           # ~8 min (Fock-cutoff close-out; run AFTER the corrected scan)
    python3 robust_null.py            # calibration-robust certification (gates G1-G8)
    python3 analytic_response.py      # exact noisy response + S_max(gh) boundary (gates G1-G8; ~25 min)
    python3 closed_response.py        # closed-form per-point response (gates G1-G7; <1 min)
    python3 boundary_refine.py        # refined heating bracket (anchor + convergence gates; ~6 min)
    python3 cooling_model.py          # explicit damping+diffusion cooling (gates K1-K5; ~22 min)
    python3 mc_certification_check.py # Monte-Carlo cross-check of the binomial test (gates M1-M2)
    python3 bc_zero_check.py          # calibration-band-zeroed re-evaluation (gates G1-G5)
    python3 resource_model.py         # cycle-time / shot-count accounting (gates R1-R4)
    python3 m2_exclusion.py           # exact restricted-null theorem (gates G1-G6)
    python3 fig_manuscript.py         # the four manuscript figures (<1 min)

`nist_joint_scan.py` is an optional, superseded producer (192-cell f=1
scan, replaced by `nist_joint_scan_corrected.py`); `reproduce.py` reports
it as NOT RUN.

Runtime budget for `full`: run_all ~20 min, nist_joint_scan_corrected ~55
min, analytic_response ~25 min, cooling_model ~22 min, boundary_refine ~6
min, cutoff_check ~8 min, remainder < 5 min each; total ~3 h.

## Numerical-validation history

Two guards were added after an independent audit of the first pipeline;
they are part of the committed code:

- `master.integrate_master` enforces a POST-ATTEMPT physicality test
  (finiteness AND |trace−1| < 1e-6 AND min eigenvalue > −1e-9) with dt
  halving (up to 16 attempts, then RuntimeError). An earlier trace-only
  guard accepted unphysical states at γ_h ≳ 1 s⁻¹, producing spurious
  "feasible" verdicts. The integration endpoint is recomputed as
  dt_eff = t/nsteps. The committed 20 MHz anchor reproduces to dev = 0.0
  under the corrected guard.
- The fixed N=60 Fock cutoff is blind to heating-stressed cells: the
  truncated state at γ_h = 10 s⁻¹, t = 10 s is physically valid yet grossly
  wrong (⟨n⟩_trunc = 29.47 vs ⟨n⟩_intended = 125). Producers therefore
  record `n_intended`/`truncation_limited` per row and gate cutoff
  sufficiency (five-level guard band n_intended ≥ N − 5);
  `cutoff_check.py` closes the question with N-convergence at the feasible
  cells (spread 0 at N=60/90/120) and a re-integration of the stressed
  cell. No truncation-limited row is feasible anywhere on the grid.
- The 25Mg mass used in `two_mode_participation.py` was corrected from a
  transcription error (24.9526295 → 24.98583692 u, AME): f_COM 0.5376 →
  0.5370, f_STR 0.4624 → 0.4630. All dependent artifacts were regenerated.
- Every `sim/*.py` module with a `__main__` exits non-zero when any of its
  pre-trust/structural checks fail (numeric gates where a criterion exists,
  and a recursive finiteness gate `core.structural_ok` for descriptive
  probes).

## Known environment quirks

- Some numpy builds reject `np.diag(..., dtype=...)`; use
  `np.array([...], dtype=complex)` instead.
- `master.noisy_witness` / `noisy_witness_phase` return dicts, not tuples.
- Long scans (>60 s) should be backgrounded; poll a sentinel string in the
  log.
