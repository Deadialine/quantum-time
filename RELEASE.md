# Publication release notes

This document defines the reproduction release for the paper `PAPER.md`
("Certification limits of proper-time-history interference in trapped-ion
clocks: an exact noisy response and a computed heating no-certification
boundary"). It states what is in the release, how to reproduce every number
and figure from a fresh copy, the environment and conventions, and the
data/code availability position. Internal review and audit records are kept
separately and are deliberately not part of the release.

## 1. Contents of the release

- `sim/*.py`: all producers, gates and the single reproduction entry point
  `sim/reproduce.py`. Every producer is deterministic and exit-gated; every
  gate is asserted in-source.
- `sim/SPEC.md`: numerical conventions the producers obey.
- `sim/results/*.{json,csv,png}`: the persisted result artifacts behind
  every table, number and figure in the paper (committed, not regenerated
  on use).
- `PAPER.md`: the manuscript (authoritative drafting source).
- `ENVIRONMENT.md`: environment facts, runtime record and determinism
  notes.
- `sim/README.md`: module map.

**Not bundled:** third-party PDFs. Cited papers are linked instead
(Section 6).

## 2. Environment

Tested on WSL2 (Ubuntu), Python 3.14.4, numpy 2.5.4, scipy 1.18.1,
matplotlib 3.11.2 (Agg). No compiled extensions beyond the BLAS wheel; no
network access is required by any producer.

BLAS threads are pinned to 1 **before** numpy import: `reproduce.py` sets
`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
`NUMEXPR_NUM_THREADS` to `"1"` at module import, and every figure/numerical
producer does the same internally. Reruns are bit-identical under this
pinning (proven per producer by byte-comparison of regenerated artifacts).

There are **no machine-specific import paths** in any `sim/*.py` (verified
by grep; the two historical absolute `sys.path` inserts were replaced by
`os.path.dirname(os.path.abspath(__file__))` and the affected producers
were re-run byte-identically).

## 3. Reproduction entry point

```
cd sim
python3 reproduce.py --mode check    # ~1 min, validates everything, no recompute
python3 reproduce.py --mode quick    # ~25 min, fast central producers into a fresh dir
python3 reproduce.py --mode full     # ~3 h, whole documented chain into a fresh dir
```

- `check` validates the environment block, the schema/row-count/gate-flag
  manifest of every persisted artifact the paper depends on, the four
  manuscript figures against their source tables, and byte-regenerates the
  figures in a temporary copy. Missing or malformed required inputs **fail
  with exit code 2**; a gate is never silently turned into a skip.
- `quick` / `full` copy `sim/*.py` + `SPEC.md` **plus the committed
  `sim/results/` data** into a fresh output directory
  (`--out`, default `/tmp/quantum_time_repro`), run the producers in
  dependency order, and byte-compare every regenerated artifact against the
  committed one; files the chain does not regenerate are reported as
  unchanged committed inputs, never as silent skips.
- In `full` mode, `nist_joint_scan.py` is an **optional, superseded**
  producer (192-cell f=1 scan, replaced by `nist_joint_scan_corrected.py`);
  it is reported as `[NOT RUN]` and supports no closure claim.
- Exit code 0 iff zero failures.

Runtime budget for `full`: run_all ~20 min, nist_joint_scan_corrected ~55
min, analytic_response ~25 min, cooling_model ~22 min, boundary_refine ~6
min, cutoff_check ~8 min, remainder < 5 min each; total ≈ 3 h.

## 4. Conventions, units, seeds, tolerances

- Units: seconds (s), rates in s⁻¹, phases in rad; trap frequencies quoted
  in MHz (ordinary frequency, not angular).
- Statistical convention (single, predeclared): one-sided test level
  `alpha_test = 0.00135` with certified detection power ≥ 0.90; shot budget
  `N ≤ 1e9`.
- Harmonised operating grid: `t ∈ {1, 2, 5, 10}` s; refined heating step
  `0.0025 s⁻¹` on the boundary scan.
- Declared nuisance box: decay Γ, imbalance δ, readout error ε_m enumerated
  at four corners; calibration half-width `b_cal = 5e-4 s⁻¹` (illustrative
  ±5×10⁻⁴ band).
- Cooling convention: **standard thermal**: down `gamma_c*(nbar+1)`, up
  `gamma_c*nbar`; ambient diffusion kept distinct from net `d<n>/dt`.
- Stochastic diagnostics: only `mc_certification_check.py` is stochastic;
  fixed seed `SEED = 20261218`; identical call order reproduces it.
- Tolerances are the ones justified in each producer's gates (e.g. the G7
  basis-truncation tolerance of `1e-8`, recalibrated with the single-cell
  root cause documented). **No tolerance was changed to retain a previous
  verdict**; `reproduce.py` modifies nothing.

## 5. Figures vs source tables

`reproduce.py --mode check` re-derives, from the persisted CSV/JSON only:
the refined bracket `[0.02, 0.0225] s⁻¹` and `S_max` values behind Figure 2;
the no-cooling `+2.22e-3` and best-cooling `−5.87e-3` margins behind
Figure 3; the NIST/Sorci acquisition times and shot counts behind Figure 4;
and byte-regenerates all four PNGs from the committed inputs. Figure 1 is a
schematic (no data).

## 6. Cited papers (links, not bundled)

- Sorci, Foo, Leibfried, Sanner, Pikovski, *Phys. Rev. Lett.* **136**, 163602
  (2026); doi:10.1103/qhj9-pc2b; arXiv:2509.09573.
- Chen et al., *Phys. Rev. Lett.* **118**, 053002 (2017).
- Zeng, S., arXiv:2606.12755 (sole author).
- Ivan, Sabapathy, Simon, *Phys. Rev. A* **84**, 042311 (2011);
  arXiv:1012.4266 (borrowed oscillator-channel formalism).
- Bancal et al., *Quantum* **5**, 401 (2021); Das et al., *Quantum* **6**,
  716 (2022); van der Lugt, Barrett, Chiribella, *Nat. Commun.* **14** (2023)
  (certification machinery, borrowed).
- Dawel et al., *Phys. Rev. Research* **8**, 023327 (2026) (sympathetic
  ground-state cooling; **not** a demonstration of this witness).

## 7. Data and code availability (for the manuscript)

The code and data are publicly archived at
<https://github.com/Deadialine/quantum-time>. The exact source revision,
configuration, persisted result artifacts and figure inputs used for every
number in the paper are pinned by the release tag (`v1.0.0`); the
reproduction entry point is `sim/reproduce.py`. At submission time the
archive will additionally be deposited in a persistent archive (Zenodo or
the institutional repository) to mint a DOI for the code+data citation.

## 8. Independent reproduction

Before submission, a second person should reproduce the central results from
this release without the author's private environment. Procedure: copy the
release tree to a clean directory, install only the Section 2 dependencies,
and run `python3 sim/reproduce.py --mode check` followed by `--mode quick`.
`check` must exit 0 with zero failures and `quick` must byte-compare every
regenerated artifact. Ambiguities found during this exercise are resolved in
the release before freezing.
