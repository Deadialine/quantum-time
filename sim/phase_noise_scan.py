"""Erasure-phase-error scan under the reviewer's measurement-model constraints.

Committed producer for results/phase_noise_scan.json + .csv.

Model (master.noisy_witness_phase, four reviewer constraints):
  - erasure-phase error delta ~ N(0, sigma_delta^2): the erasure basis is
    |E_pm(delta)> = (|0> +/- e^{i delta}|n0>)/sqrt(2), a VALID POVM
    {E_+, E_-, I - E_+ - E_-}, applied POST-EVOLUTION (constraint 1+4);
  - Ramsey laser phase noise phi ~ N(0, sigma_phi^2): clock rotation
    exp(i phi |e><e|) at the sequence midpoint (constraint 2).  STRUCTURAL
    FINDING (master.run_phase_checks 3b): in this instrument the rotation
    commutes with the block-diagonal dynamics and drops out of the diagonal
    clock readout, so sigma_phi is UNOBSERVABLE -- the exp(-sigma_phi^2/2)
    proxy of noise.py / audit.py is a misapplied factor for this instrument.
    A single evidence row is persisted (sigma_phi=0.5, ratio must be 1).
  - unnormalized joint probabilities are averaged over the noise quadratures
    BEFORE conditioning (constraint 3).

Scan: sigma_delta grid at the nominal point (n0=10, t=1 s, 20 MHz,
gamma_h=0, Gamma=0 -- the same idealization as audit.py's analytic thresholds,
so the comparison is apples-to-apples).  Criterion: the combined
calibration+statistics condition reduces, at Gamma known exactly, to
sep > 3 sigma_stat with sigma_stat = 3/sqrt(N p_+), N_max = 1e8, i.e.
sep >= S_crit(p_+) = sqrt(9/(N_max p_+)).  The classical null is exactly 0
(Gamma=0), so sep = |Z_+|.

Comparison: audit.py's analytic proxy thresholds eta_er* = 0.17897 and
sigma_phi* = 1.855 rad are related by eta_er = exp(-sigma^2/2):
    sigma_delta*_proxy = sqrt(-2 ln(0.17897)) = 1.855 rad.
The master-equation sigma_delta* is reported against that proxy.

PRE-TRUST checks:
  1. sigma_delta = 0 row reproduces the 12-digit anchor
     Z_plus = -1.6777489807e-3 (dev < 1e-12).
  2. probability conservation (total = 1) on every row.
  3. sigma_phi = 0.5 evidence row has ratio exactly 1 (structural finding).
  4. ALL_PASS gates the exit code.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import csv
import json

import numpy as np

import core
import master

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

N0 = 10
T_ACQ = 1.0
TRAP_MHZ = 20.0
N_MAX = 1.0e8
ANCHOR_Z = -1.6777489807e-3
ETA_ER_STAR_PROXY = 0.17897          # audit.py analytic
SIGMA_DELTA_PROXY = float(np.sqrt(-2.0 * np.log(ETA_ER_STAR_PROXY)))  # 1.855


def scan(n0=N0, t=T_ACQ, trap_mhz=TRAP_MHZ, sigmas=None, N=60, dt=0.02,
         verbose=True):
    plat = core.AL
    w = core.trap_w(trap_mhz)
    if sigmas is None:
        sigmas = np.round(np.arange(0.0, 2.51, 0.1), 3)
    rows = []
    for sd in sigmas:
        r = master.noisy_witness_phase(n0, t, plat, w, gamma_h=0.0, Gamma=0.0,
                                       sigma_delta=float(sd), sigma_phi=0.0,
                                       N=N, dt=dt)
        Z = r["Z_plus"]
        pq = r["p_plus"]
        sep = abs(Z)                      # classical null is exactly 0
        s_crit = np.sqrt(9.0 / (N_MAX * pq))
        n_req = 9.0 / (sep * sep * pq) if sep > 0 else float("inf")
        rows.append(dict(sigma_delta=float(sd), Z_plus=Z, p_plus=pq,
                         sep=sep, S_crit=s_crit, N_req=n_req,
                         total=r["total"],
                         feasible=bool(n_req <= N_MAX)))
        if verbose:
            print("  sigma_delta=%.2f  Z_+=%.6e  p_+=%.6f  sep/S_crit=%.3f  "
                  "N_req=%.3e  feasible=%s"
                  % (sd, Z, pq, sep / s_crit, n_req,
                     rows[-1]["feasible"]))
    return rows


def crossing_sigma(rows):
    """Interpolated sigma_delta where sep crosses S_crit (largest feasible)."""
    feas = [r for r in rows if r["feasible"]]
    if not feas:
        return None
    s_max = max(r["sigma_delta"] for r in feas)
    # interpolate between the last feasible and the first infeasible row
    idx = [i for i, r in enumerate(rows) if r["sigma_delta"] == s_max][0]
    if idx + 1 >= len(rows):
        return s_max
    r0, r1 = rows[idx], rows[idx + 1]
    f0 = r0["sep"] - r0["S_crit"]
    f1 = r1["sep"] - r1["S_crit"]
    if f0 <= 0 <= f1 or f1 <= 0 <= f0:
        frac = f0 / (f0 - f1)
        return float(r0["sigma_delta"] + frac * (r1["sigma_delta"]
                                                 - r0["sigma_delta"]))
    return s_max


def run(verbose=True):
    checks = {}
    if verbose:
        print("Erasure-phase-error scan (n0=%d, t=%.1f, %.1f MHz, "
              "gamma_h=0, Gamma=0):" % (N0, T_ACQ, TRAP_MHZ))
    rows = scan(verbose=verbose)

    # sigma_phi evidence row (structural finding)
    plat = core.AL
    w = core.trap_w(TRAP_MHZ)
    r0 = master.noisy_witness_phase(N0, T_ACQ, plat, w, N=60, dt=0.02)
    rphi = master.noisy_witness_phase(N0, T_ACQ, plat, w, sigma_phi=0.5,
                                      N=60, dt=0.02)
    phi_ratio = rphi["Z_plus"] / r0["Z_plus"]
    checks["phi_evidence_ratio"] = float(phi_ratio)
    checks["pass_phi_unobservable"] = bool(abs(phi_ratio - 1.0) < 1e-12)

    # PRE-TRUST (1): anchor
    checks["anchor_Z"] = rows[0]["Z_plus"]
    checks["anchor_dev"] = abs(rows[0]["Z_plus"] - ANCHOR_Z)
    checks["pass_anchor"] = bool(checks["anchor_dev"] < 1e-12)

    # PRE-TRUST (2): probability conservation on every row
    checks["max_total_dev"] = float(max(abs(r["total"] - 1.0) for r in rows))
    checks["pass_total"] = bool(checks["max_total_dev"] < 1e-9)

    s_star = crossing_sigma(rows)
    checks["sigma_delta_star_grid"] = s_star
    checks["sigma_delta_star_proxy"] = SIGMA_DELTA_PROXY
    checks["pass_anchor"] = checks["pass_anchor"] and checks["pass_total"]
    checks["ALL_PASS"] = bool(checks["pass_anchor"]
                              and checks["pass_phi_unobservable"])

    if verbose:
        print()
        print("sigma_delta* (master, interpolated) = %.4f rad"
              % (s_star if s_star is not None else float("nan")))
        print("sigma_delta*_proxy (audit.py eta_er*=%.5f via "
              "eta=exp(-s^2/2))  = %.4f rad"
              % (ETA_ER_STAR_PROXY, SIGMA_DELTA_PROXY))
        print("PRE-TRUST anchor dev = %.3e [%s]"
              % (checks["anchor_dev"], "PASS" if checks["pass_anchor"]
                 else "FAIL"))
        print("PRE-TRUST max |total-1| = %.3e [%s]"
              % (checks["max_total_dev"], "PASS" if checks["pass_total"]
                 else "FAIL"))
        print("PRE-TRUST phi=0.5 ratio = %.12f [STRUCTURAL, %s]"
              % (phi_ratio, "PASS" if checks["pass_phi_unobservable"]
                 else "FAIL"))
        print()
        print("ALL_PASS:", checks["ALL_PASS"])

    payload = dict(checks=checks,
                   config=dict(n0=N0, t=T_ACQ, trap_mhz=TRAP_MHZ, N_max=N_MAX,
                               gamma_h=0.0, Gamma=0.0),
                   proxy=dict(eta_er_star=ETA_ER_STAR_PROXY,
                              sigma_delta_star_proxy=SIGMA_DELTA_PROXY,
                              note="audit.py analytic proxy maps "
                                   "eta_er = exp(-sigma^2/2); master-equation "
                                   "scan replaces the multiplicative proxy "
                                   "with the valid phase-error POVM of "
                                   "master.noisy_witness_phase."),
                   rows=rows,
                   phi_evidence=dict(sigma_phi=0.5, ratio=phi_ratio,
                                     structural=True))
    with open(os.path.join(RESULTS, "phase_noise_scan.json"), "w") as fj:
        json.dump(payload, fj, indent=1)
    with open(os.path.join(RESULTS, "phase_noise_scan.csv"), "w",
              newline="") as fc:
        wr = csv.DictWriter(fc, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    return checks


if __name__ == "__main__":
    checks = run(verbose=True)
    raise SystemExit(0 if checks["ALL_PASS"] else 1)