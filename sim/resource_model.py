"""Resource model for proper-time-history certification (rebuilt on the
measurement-level certificate of robust_null.py).

Completes the cost accounting begun in robust_null.py.  For every cell that
the repaired certificate certifies (feas_cert) it reports the full
experimental time budget:

    T_cycle   = t + T_prep + T_read + T_reset          (one trial)
    T_meas    = N_req * T_cycle                        (acquisition phase)
    T_cal     = M * T_cycle                           (Gamma / null calibration)
    T_cert    = T_meas + T_cal                        (total certification)

N_req is the certified shot count `n_req_cert` produced by robust_null's
certify_cell (the first rung of the predeclared N ladder whose certified
lower-bound power reaches the target).  This module does NOT recompute N_req
for the table -- it consumes the producer's value -- but gate R1 does
recompute it via certify_cell as an integration cross-check.

Two calibration regimes are bracketed rather than over-claimed:

  (i)  declared band   T_cal = 0            the robust-null main table declares
       a Gamma band dG = 5e-4 s^-1 and an imbalance bound dm = 1e-3 up front, so
       no dedicated calibration run is counted.  This is the optimistic bound.
  (ii) self-calibrated T_cal = T_meas       M = N_req: the clock decay rate Gamma
       and the classical null are measured at the operating point with a number of
       runs comparable to the acquisition itself (a conservative 1:1 upper bound).

So T_cert lies between N_req*T_cycle and 2*N_req*T_cycle.

Rebase note.  The previous version carried two alpha conventions side by side
(alpha = 0.05 and alpha = 0.00135) and read the pre-repair schema
(feas_robust / z_lo_pre / robust_sep / delta_tol).  Only ONE main
statistical convention is declared, so this module collapses to the single
predeclared alpha_test = 1.35e-3 (one-sided, power 0.90) used by the repaired
producer, and reads the repaired schema (feas_cert / n_req_cert / T_total_s /
gap_worst).

Coexistence.  Every certifiable cell sits at heating rate gh = 0, i.e.
the ideal-heating limit.  Chen et al. (PRL 118, 053002) measure electric-field-
noise heating of ~10 quanta/s (COM) and ~1 quanta/s (STR) and a Raman-scattering
floor < 1e-4 quanta/us/mode (~0.1 quanta/s); gh = 0 is therefore an idealisation
that requires heating suppression (sympathetic cooling of the logic ion, or a
cryogenic trap) below the measured floor.  The signal also requires the motional
coherence budget gh*n0*t to stay of order unity (analytic_response measures the
(0,n0) coherence decaying as exp(-kappa*gh*n0*t), kappa in [0.83, 1.27]), so
large n0 and long t are only jointly compatible at small gh.  The certifiable
coexistence set is thus {gh -> 0} x {n0*t bounded}; heating suppression below
the measured floor (a stiff or cryogenic trap, or sympathetic cooling used as
preparation) is the practical route, because certification is infeasible at any
gh above the critical value reported by analytic_response.  Caveat: in-hold
active cooling does NOT extend the certifiable window (sim/cooling_model.py;
PAPER.md sec. 5) - it preserves it at gh = 0.02 and degrades it at the 0.045
bracket edge - so cooling helps only as preparation, not during the hold.

Hardware measurements are NOT a prerequisite: the model consumes only the
persisted robust_null.json (and, when present and passing, analytic_response.json
for the critical heating rate).

Gates (exit code 1 on any failure):
  R1  integration cross-check: for every feas_cert cell, (a) recomputing N_req
      via certify_cell reproduces the stored n_req_cert, and (b) the recomputed
      T_meas = n_req_cert * T_cycle reproduces the stored T_total_s; the cell
      count matches the producer's n_feas_cert.
  R2  dead-time fraction (T_prep+T_read+T_reset)/T_cycle < 1% for every cell.
  R3  every certifiable cell has gh = 0 (ideal-heating requirement),
      and the coherence budget gh*n0*t is reported for each.
  R4  (conditional) if analytic_response.json is present with ALL_PASS, its
      gh_crit is bracketed by the robust scan's gh grid
      (robust_max_gh <= gh_crit <= next_robust_gh). The two analyses use
      different gh grids (analytic GH_GRID includes 0.02; the robust_null
      scan uses [0.0, 0.05, 1.0, 10.0]) and the analytic optimises (n0, t),
      so numerical equality of the two heating boundaries is not expected.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"     # must precede numpy import
import json
import math
import csv

from robust_null import (certify_cell, T_PREP, T_READ, T_RESET,
                         POWER, G0, DM_MAIN, EM, ALPHA_TEST)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
ROBUST_JSON = os.path.join(RESULTS, "robust_null.json")
ANALYTIC_JSON = os.path.join(RESULTS, "analytic_response.json")

# Chen et al. PRL 118, 053002 measured heating scales (quanta/s), for the
# coexistence annotation only -- not used in any certification arithmetic.
CHEN_HEATING = {"NIST-COM-2.7MHz": 10.0, "NIST-STR-4.8MHz": 1.0,
                "Sorci-ref-20MHz": 0.05}
RAMAN_FLOOR = 0.1          # quanta/s, Raman-scattering heating ceiling


def cell_resources(gh, n0, t, pq, n_req):
    """Full time budget + coherence annotation for one certified operating point."""
    t_cycle = t + T_PREP + T_READ + T_RESET
    out = {
        "gh": gh, "n0": n0, "t": t, "pq": pq,
        "t_cycle_s": t_cycle,
        "deadtime_frac": (T_PREP + T_READ + T_RESET) / t_cycle,
        "coherence_budget": gh * n0 * t,
        "n_req": n_req,
    }
    if n_req is None:
        out["T_meas_s"] = None
        out["T_cert_declared_s"] = None
        out["T_cert_selfcal_s"] = None
    else:
        t_meas = n_req * t_cycle
        out["T_meas_s"] = t_meas
        out["T_cert_declared_s"] = t_meas          # M = 0 (declared band)
        out["T_cert_selfcal_s"] = 2.0 * t_meas     # M = N_req (self-calibrated)
    return out


def main():
    robust = json.load(open(ROBUST_JSON))
    cfg = robust["config"]
    rows = robust["rows"]
    checks = {}

    feas = [r for r in rows if r["feas_cert"]]
    cells = []
    for r in feas:
        c = cell_resources(r["gh"], r["n0"], r["t"], r["pq"], r["n_req_cert"])
        c["mode"] = r["mode"]
        c["gap_worst"] = r["gap_worst"]
        c["chen_measured_gh"] = CHEN_HEATING.get(r["mode"])
        cells.append(c)

    # ---- R1: integration cross-check against robust_null ---------------------
    # (a) recomputing N_req via certify_cell reproduces the stored n_req_cert;
    # (b) T_meas = n_req_cert * T_cycle reproduces the stored T_total_s.
    r1_nreq_mismatch = 0
    r1_tdev = 0.0
    for r in feas:
        cert = certify_cell(r["pq"], r["z_q"], r["t"])
        if cert["n_req_cert"] != r["n_req_cert"]:
            r1_nreq_mismatch += 1
        t_cycle = r["t"] + T_PREP + T_READ + T_RESET
        t_meas = r["n_req_cert"] * t_cycle
        r1_tdev = max(r1_tdev, abs(t_meas - r["T_total_s"])
                      / max(1.0, abs(r["T_total_s"])))
    checks["r1_crosscheck_n"] = len(feas)
    checks["r1_nreq_mismatch"] = r1_nreq_mismatch
    checks["r1_t_total_max_rel_dev"] = r1_tdev
    checks["r1_pass"] = (len(feas) > 0 and r1_nreq_mismatch == 0
                         and r1_tdev < 1e-9
                         and len(feas) == robust["checks"]["n_feas_cert"])

    # ---- R2: dead-time fraction ----------------------------------------------
    max_dead = max(c["deadtime_frac"] for c in cells)
    checks["r2_max_deadtime_frac"] = max_dead
    checks["r2_pass"] = max_dead < 0.01

    # ---- R3: ideal-heating requirement --------------------------------------
    feas_gh = sorted(set(c["gh"] for c in cells))
    checks["r3_feas_gh_set"] = feas_gh
    checks["r3_all_ideal"] = (feas_gh == [0.0])
    checks["r3_max_coherence_budget"] = max(c["coherence_budget"]
                                            for c in cells)
    checks["r3_pass"] = checks["r3_all_ideal"]

    # ---- cheapest certifiable cell ------------------------------------------
    certifiable = [c for c in cells if c["T_cert_declared_s"] is not None]
    if certifiable:
        best = min(certifiable, key=lambda c: c["T_cert_declared_s"])
        checks["r_cheapest_mode"] = best["mode"]
        checks["r_cheapest_n0"] = best["n0"]
        checks["r_cheapest_t"] = best["t"]
        checks["r_cheapest_n_req"] = best["n_req"]
        checks["r_cheapest_T_cert_declared_s"] = best["T_cert_declared_s"]
        checks["r_cheapest_T_cert_selfcal_s"] = best["T_cert_selfcal_s"]

    # ---- R4: gh_crit consistency with analytic_response (conditional) --------
    checks["r4_analytic_used"] = False
    if os.path.exists(ANALYTIC_JSON):
        try:
            an = json.load(open(ANALYTIC_JSON))
        except Exception:
            an = None
        if an and an.get("checks", {}).get("ALL_PASS"):
            gh_crit = an["checks"].get("g5_gh_crit")
            robust_max_gh = max(feas_gh) if feas_gh else None
            # The analytic scan uses a FINER gh grid (GH_GRID includes 0.02)
            # than the robust_null scan (gh grid [0.0, 0.05, 1.0, 10.0]) and
            # optimises (n0, t) per gh, so the two heating boundaries are NOT
            # expected to be numerically equal. The meaningful consistency
            # requirement is that the analytic boundary is bracketed by the
            # robust scan's grid: robust_max_gh <= gh_crit <= next_robust_gh,
            # where next_robust_gh is the lowest robust-scan gh above
            # robust_max_gh. Reaching or exceeding next_robust_gh would
            # contradict the robust scan's infeasibility at that grid point.
            all_gh = sorted(set(r["gh"] for r in rows))
            above = [g for g in all_gh
                     if robust_max_gh is not None and g > robust_max_gh]
            next_robust_gh = min(above) if above else None
            checks["r4_analytic_used"] = True
            checks["r4_gh_crit_analytic"] = gh_crit
            checks["r4_gh_crit_robust"] = robust_max_gh
            checks["r4_next_robust_gh"] = next_robust_gh
            if gh_crit is None or robust_max_gh is None:
                checks["r4_pass"] = False
            elif next_robust_gh is None:
                checks["r4_pass"] = (gh_crit >= robust_max_gh)
            else:
                checks["r4_pass"] = (robust_max_gh <= gh_crit
                                     <= next_robust_gh)
        else:
            checks["r4_pass"] = True     # analytic not ready -> not a failure
    else:
        checks["r4_pass"] = True         # analytic not run -> not a failure

    checks["ALL_PASS"] = all(v for k, v in checks.items()
                             if k.endswith("_pass"))

    payload = {
        "config": {"G0": G0, "dm_main": DM_MAIN, "em": EM,
                   "alpha_test": ALPHA_TEST, "power": POWER,
                   "t_prep": T_PREP, "t_read": T_READ, "t_reset": T_RESET,
                   "chen_heating": CHEN_HEATING, "raman_floor": RAMAN_FLOOR},
        "checks": checks,
        "cells": cells,
    }
    with open(os.path.join(RESULTS, "resource_model.json"), "w") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
    fieldnames = ["mode", "gh", "n0", "t", "pq", "gap_worst",
                  "t_cycle_s", "deadtime_frac", "coherence_budget",
                  "chen_measured_gh", "n_req", "T_meas_s",
                  "T_cert_declared_s", "T_cert_selfcal_s"]
    with open(os.path.join(RESULTS, "resource_model.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(cells)

    print(json.dumps({k: v for k, v in checks.items()
                      if not isinstance(v, (list, dict))}, indent=1))
    print("\nResource table (alpha_test=%.5f, declared vs self-calibrated):"
          % ALPHA_TEST)
    for c in sorted(cells, key=lambda c: c["mode"]):
        print("  %-18s gh=%-4s n0=%-3s t=%-5s N=%-8s "
              "T_decl=%-10s T_selfcal=%-10s budget=%s" %
              (c["mode"], c["gh"], c["n0"], c["t"],
               c["n_req"],
               ("%.4g" % c["T_cert_declared_s"]
                if c["T_cert_declared_s"] is not None else "None"),
               ("%.4g" % c["T_cert_selfcal_s"]
                if c["T_cert_selfcal_s"] is not None else "None"),
               c["coherence_budget"]))
    return checks["ALL_PASS"]


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)