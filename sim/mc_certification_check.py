"""mc_certification_check.py -- Monte-Carlo cross-check of the
measurement-level certification test (an independent confirmation of the
readout-coverage certificate in `robust_null.py`).

What changed in the rebase
--------------------------
The previous version of this module exercised the PRE-readout null
(`null_pre`) at alpha = 0.05.  That threshold is exactly the readout-coverage
defect repaired in `robust_null.py`: the finite-count test must threshold at the
MEASURED null (after the eps_m readout bias), not the pre-readout null, and
under a single predeclared statistical convention.  This module now checks
the REPAIRED test:

  - null threshold at the measured corner:  q0 = (1 + L_meas)/2,
    L_meas = null_meas(t, dm)[0];
  - one predeclared convention: alpha_test = 1.35e-3 (one-sided), the same
    ALPHA_TEST the producer uses;
  - power reference = the FULL exact sum `power_full_exact` (threshold at the
    measured q0), not the bracketed `power_certified` used for the feasibility
    ladder.  The exact sum is the ground truth the certified bracket must
    contain; the bracket itself is validated by the producer's G4.

What is checked
---------------
For each (N, p_+, gap) setting we draw n_+ ~ Binom(N, p_+), sub-counts
K ~ Binom(n_+, q), and reject iff K <= k_crit(n_+, q0, alpha_test).  Two
quantities are compared against the analytic machinery:

  (a) FALSE-POSITIVE CONTROL: with the null state (q_sample = q0, the measured
      null endpoint), the empirical rejection fraction must not exceed
      alpha_test beyond Monte-Carlo noise.  Because k_crit(n_+, q0) is the
      largest k with BinomCDF(k; n_+, q0) <= alpha_test, the per-herald
      rejection probability is <= alpha_test at EVERY n_+, so the true FPR is
      <= alpha_test; the gate allows alpha_test + 4 MC se for sampling noise.
  (b) DETECTION POWER: with a true offset z_q = L_meas - gap the empirical
      rejection fraction must agree with `power_full_exact` within MC noise.

Gates (thresholds set from the observed run with explicit margin)
----------------------------------------------------------------
  M1  max empirical FPR over all null rows <= alpha_test + 4*se_fpr
      (se_fpr = sqrt(alpha_test (1-alpha_test)/R)).
  M2  worst |power_full_exact - mc_power| <= 0.015  (~5 MC se at worst-case
      power 0.5; observed worst is well inside).

Determinism: fixed seed 20261218; identical call order reproduces the
persisted artifact bit-for-bit. Reuses the committed test machinery --
no reimplementation of the binomial test.

Artifacts: results/mc_certification_check.json / .csv
Exit: 0 iff ALL_PASS.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import csv
import json
import sys

import numpy as np

from robust_null import DM_MAIN, null_meas, power_full_exact, _k_crit, ALPHA_TEST

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

R = 30000
SEED = 20261218
M2_GATE = 0.015

# (label, t, p_plus, N) -- the three nuisance settings of the original
# cross-check; kept identical so the call order is unchanged.
SETTINGS = [
    ("t=1.0  p+=0.9983 N=2000", 1.0, 0.9983, 2000),
    ("t=1.0  p+=0.99   N=800", 1.0, 0.99, 800),
    ("t=10.0 p+=0.95   N=400", 10.0, 0.95, 400),
]
GAPS = (0.003, 0.01, 0.02, 0.05)


def mc_reject_frac(rng, N, p_plus, q_null, q_sample):
    """Rejection fraction of the one-sided exact test at the measured null."""
    nplus = rng.binomial(N, p_plus, size=R)
    pos = nplus[nplus > 0]
    kc_map = {int(n): _k_crit(int(n), q_null, ALPHA_TEST)
              for n in np.unique(pos)}
    kc = np.array([kc_map.get(int(n), -1) for n in nplus], dtype=int)
    K = rng.binomial(nplus, q_sample)
    rej = (kc >= 0) & (K <= kc)
    return float(rej.mean())


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    worst_pow_dev = 0.0
    max_fpr = 0.0
    for name, t, p_plus, N in SETTINGS:
        # REPAIRED threshold: measured null corner (after readout bias).
        z_lo = null_meas(t, DM_MAIN)[0]
        q_null = 0.5 * (1.0 + z_lo)
        for gap in GAPS:
            z_q = z_lo - gap
            q_alt = 0.5 * (1.0 + z_q)
            pw_an = power_full_exact(N, p_plus, q_alt, q_null, ALPHA_TEST)
            pw_mc = mc_reject_frac(rng, N, p_plus, q_null, q_alt)
            fpr_mc = mc_reject_frac(rng, N, p_plus, q_null, q_null)
            d = abs(pw_an - pw_mc)
            worst_pow_dev = max(worst_pow_dev, d)
            max_fpr = max(max_fpr, fpr_mc)
            rows.append({
                "setting": name, "t_s": t, "p_plus": p_plus, "N": N,
                "gap": gap, "L_meas": z_lo, "power_analytic": pw_an,
                "power_mc": pw_mc, "power_dev": d, "fpr_mc": fpr_mc,
            })
            print(f"{name:26s} {gap:6.3f} {z_lo:9.5f} {pw_an:9.5f} "
                  f"{pw_mc:8.5f} {d:7.5f} {fpr_mc:8.5f}")

    se_fpr = float(np.sqrt(ALPHA_TEST * (1.0 - ALPHA_TEST) / R))
    m1_gate = ALPHA_TEST + 4.0 * se_fpr
    checks = {
        "config": {"R": R, "alpha_test": ALPHA_TEST, "seed": SEED,
                   "m2_gate": M2_GATE, "mc_se_fpr": se_fpr,
                   "m1_gate": m1_gate,
                   "convention": "one-sided alpha_test, measured-corner null"},
        "worst_power_dev": worst_pow_dev,
        "max_fpr": max_fpr,
        "m1_fpr_control_pass": bool(max_fpr <= m1_gate),
        "m2_power_agreement_pass": bool(worst_pow_dev <= M2_GATE),
        "ALL_PASS": bool(max_fpr <= m1_gate and worst_pow_dev <= M2_GATE),
    }
    print()
    print(f"worst |analytic - mc_power| = {worst_pow_dev:.5f}  "
          f"(gate {M2_GATE})")
    print(f"max empirical FPR over nuisance null = {max_fpr:.6f}  "
          f"(alpha_test = {ALPHA_TEST}, gate = {m1_gate:.6f})")
    print(json.dumps(checks, indent=2))

    with open(os.path.join(RESULTS, "mc_certification_check.json"), "w") as fh:
        json.dump({"checks": checks, "rows": rows}, fh, indent=2)
    with open(os.path.join(RESULTS, "mc_certification_check.csv"), "w",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return checks["ALL_PASS"]


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)