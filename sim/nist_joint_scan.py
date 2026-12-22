"""Joint (trap frequency, n0, t, gamma_h) feasibility scan -- quantitative
close-out.

Committed producer for results/nist_joint_scan.json + .csv.

Question: at the REAL NIST 27Al+ secular frequencies (2.7/4.8 MHz axial,
7.5 MHz transverse -- reviewer-supplied, Chen et al. full text not in hand),
does ANY (n0, t) operating point survive BOTH binding constraints at once?

  (a) shot-noise + calibration budget: combined condition
      resid = sep - cal_halfwidth(G, dG, t) > 3 sigma_stat(N_max=1e8)
      (threshold_calib.threshold_scan machinery, committed criterion);
  (b) heating: the |0>-|n0> motional coherence decays at rate gamma_h * n0
      under gamma_h (D[a] + D[a^dag]), so long-interrogation / high-n0
      points -- the only ones with enough theta at soft traps -- are killed
      by heating even at gamma_h as low as 0.05 s^-1.

The two_mode_check headroom search (gamma_h = 0) found feasible points at
NIST frequencies ONLY at large n0 * t (e.g. 4.8 MHz n0=50 t=10 s -> 0.04
days), but its Part-3 heating follow-up showed every such point infeasible
at gamma_h >= 0.05 (sep collapsed to ~1e-10, consistent with exp(-gamma_h
n0 t) = exp(-25)).  This scan maps the joint feasible set on a grid.

Grid: trap 2.7/4.8/7.5 MHz (+ 20 MHz reference), n0 in {10, 23, 50},
t in {1, 2, 5, 10} s, gamma_h in {0.02, 0.05, 0.10, 0.22} s^-1.
G = 0.0485, dG = 5e-4, N_max = 1e8 (committed constants).

PRE-TRUST checks:
  1. reference nominal (20 MHz, n0=10, t=1): gamma_h=0.14 combined_ok=True,
     gamma_h=0.16 combined_ok=False (reproduces the committed boundary);
  2. every persisted row's combined_ok equals (resid > sig3) recomputed;
  3. ALL_PASS gates the exit code.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import csv
import json

import numpy as np

import threshold_calib as tc

RESULTS = tc.RESULTS
FREQS = (2.7, 4.8, 7.5, 20.0)
N0S = (10, 23, 50)
TS = (1.0, 2.0, 5.0, 10.0)
GHS = (0.02, 0.05, 0.10, 0.22)


def run(verbose=True):
    checks = {}
    rows = []
    for f in FREQS:
        for n0 in N0S:
            for t in TS:
                res = tc.threshold_scan(trap_mhz=f, n0=n0, t=t,
                                        gh_grid=list(GHS), verbose=False)
                for r in res["rows"]:
                    rows.append(dict(
                        trap_mhz=f, n0=n0, t=t, gh=r["gh"], sep=r["sep"],
                        pq=r["pq"], cal_hw=res["cal_halfw"], resid=r["resid"],
                        sig3=r["sig3"], n3_comb=r["n3_comb"],
                        combined_ok=bool(r["combined_ok"]),
                        coherence_factor=float(np.exp(-r["gh"] * n0 * t))))
                if verbose:
                    feas = [r["gh"] for r in res["rows"] if r["combined_ok"]]
                    print("  %5.1f MHz n0=%2d t=%4.1f: feasible gh %s"
                          % (f, n0, t, feas if feas else "NONE"))

    # PRE-TRUST (1): reference boundary
    ref = tc.threshold_scan(trap_mhz=20.0, n0=10, t=1.0,
                            gh_grid=[0.14, 0.16], verbose=False)
    rmap = {r["gh"]: r["combined_ok"] for r in ref["rows"]}
    checks["ref_gh014_ok"] = bool(rmap.get(0.14, False))
    checks["ref_gh016_ok"] = bool(rmap.get(0.16, True))
    checks["ref_gh016_expected_infeasible"] = bool(rmap.get(0.16, True) is False
                                                   or rmap.get(0.16) == False)
    checks["pass_ref"] = bool(checks["ref_gh014_ok"]
                              and checks["ref_gh016_expected_infeasible"])

    # PRE-TRUST (2): internal consistency of persisted rows
    bad = 0
    for r in rows:
        expect = bool(r["resid"] > r["sig3"])
        if expect != r["combined_ok"]:
            bad += 1
    checks["rows_inconsistent"] = bad
    checks["pass_consistency"] = bool(bad == 0)

    # summary: best feasible T per (freq, gh)
    summary = {}
    for f in FREQS:
        for g in GHS:
            cand = [r for r in rows if r["trap_mhz"] == f and r["gh"] == g
                    and r["combined_ok"]]
            if cand:
                best = min(cand, key=lambda r: r["n3_comb"] * r["t"])
                summary["%.1f_%.2f" % (f, g)] = dict(
                    n0=best["n0"], t=best["t"],
                    T_days=best["n3_comb"] * best["t"] / 86400.0,
                    sep=best["sep"], resid=best["resid"])
            else:
                summary["%.1f_%.2f" % (f, g)] = None
    checks["nist_feasible_any"] = bool(any(
        summary["%.1f_%.2f" % (f, g)] is not None
        for f in (2.7, 4.8, 7.5) for g in GHS))

    checks["ALL_PASS"] = bool(checks["pass_ref"] and checks["pass_consistency"])

    if verbose:
        print()
        print("Best feasible point per (trap, gamma_h)  [T = N_req * t]:")
        for k, v in summary.items():
            if v is None:
                print("  %s: NONE" % k)
            else:
                print("  %s: n0=%d t=%.1f  T=%.3e days  sep=%.3e"
                      % (k, v["n0"], v["t"], v["T_days"], v["sep"]))
        print()
        print("PRE-TRUST ref boundary: gh=0.14 ok=%s, gh=0.16 ok=%s [%s]"
              % (checks["ref_gh014_ok"], checks["ref_gh016_ok"],
                 "PASS" if checks["pass_ref"] else "FAIL"))
        print("PRE-TRUST row consistency: %d inconsistent [%s]"
              % (bad, "PASS" if checks["pass_consistency"] else "FAIL"))
        print("NOTE (not a gate): any NIST-frequency feasible point: %s"
              % checks["nist_feasible_any"])
        print()
        print("ALL_PASS:", checks["ALL_PASS"])

    payload = dict(checks=checks,
                   config=dict(freqs=list(FREQS), n0s=list(N0S), ts=list(TS),
                               ghs=list(GHS), G=tc.G_DECAY, dG=tc.D_G,
                               N_max=tc.N_MAX),
                   summary=summary, rows=rows)
    with open(os.path.join(RESULTS, "nist_joint_scan.json"), "w") as fj:
        json.dump(payload, fj, indent=1)
    with open(os.path.join(RESULTS, "nist_joint_scan.csv"), "w",
              newline="") as fc:
        wr = csv.DictWriter(fc, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    return checks


if __name__ == "__main__":
    checks = run(verbose=True)
    raise SystemExit(0 if checks["ALL_PASS"] else 1)