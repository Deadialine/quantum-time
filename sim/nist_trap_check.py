"""NIST trap-frequency feasibility check (Defect 3 correction).

The manuscript's §7.9 originally claimed a "documented NIST 20 MHz trap" as the
operating point, citing Chen et al., PRL 118, 053002 (2017).  That claim is
unsupported: Chen et al. report axial secular frequencies 2.7/4.8 MHz and
transverse 5-7.5 MHz (electric-field heating ~10 and ~1 quanta/s for the
COM/stretch modes), NOT a 20 MHz low-heating trap.  (Provenance note: the
local file text/1802.09235.txt is Zhou/Margalit/Rohrlich/Japha/Folman,
"Quantum complementarity of clocks in the context of general relativity" - an
atom-interferometry paper - NOT Chen et al.; Chen et al. was never downloaded
into the corpus.  The Chen et al. numbers here are those reported by the
reviewer audit and must be re-verified against the published paper.)

This module computes, for the REAL NIST secular frequencies and for the
manuscript's claimed 20 MHz reference:
  * theta = eps_m(w) * wc * n0 * t / 4          (proper-time phase)
  * S     = |<Z>_+| = sin^2(theta)/(cos^2(theta)+1)   (zero-noise separation)
  * N_3sigma = 9/(S^2 p_+),  p_+ = (1+cos^2 theta)/2  (shot-noise trial forecast)
  * b_cal(t) = exp(-G t) * sinh(dG t)           (calibration half-width of the
              classical decay null W_cl = exp(-G t) - 1 under Gamma +- dG)
  * S - b_cal at the nominal operating point, and the first interrogation time
    t_star (grid search) at which the signal S(t) overtakes the calibration
    half-width b_cal(t).

A frequency is certifiable only if S exceeds b_cal (combined calibration+shot-
noise condition of §7.8 Issue 3) within the heating-limited acquisition budget.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import csv
import json
import numpy as np

import core
import threshold_calib as tc

RESULTS = tc.RESULTS

# Real NIST Al+ clock secular frequencies (Chen et al. PRL 118 053002, per the
# reviewer audit): axial 2.7/4.8 MHz, transverse 5-7.5 MHz.  20 MHz is the
# manuscript's (unsupported) claimed reference operating point.
NIST_MHZ = (2.7, 4.8, 7.5)
REF_MHZ = (20.0,)
G = tc.G_DECAY          # 0.0485 s^-1 clock decay
DG = tc.D_G             # 5e-4 s^-1 calibration half-width
N0 = tc.N0              # 10
T_NOM = tc.T_ACQ        # 1.0 s nominal interrogation
NMAX = tc.N_MAX         # 1e8 trial budget


def _theta(f_mhz, n0, t):
    w = core.trap_w(f_mhz)
    return core.AL.eps_m(w) * core.AL.wc * n0 * t / 4.0


def _S(theta):
    c2 = np.cos(theta) ** 2
    return float((1.0 - c2) / (1.0 + c2))   # |<Z>_+| = sin^2/(cos^2+1)


def _bcal(t):
    return tc.cal_halfwidth(G, DG, t)


def t_star(f_mhz, n0=N0, t_max=60.0, dt=0.05):
    """First interrogation time at which S(t) >= b_cal(t) (zero heating)."""
    ts = np.arange(1.0, t_max + dt, dt)
    for t in ts:
        if _S(_theta(f_mhz, n0, t)) >= _bcal(t):
            return float(t)
    return None


def nist_feasibility():
    plat = core.AL
    rows = []
    for f in NIST_MHZ + REF_MHZ:
        w = core.trap_w(f)
        theta = _theta(f, N0, T_NOM)
        S = _S(theta)
        p_plus = 0.5 * (1.0 + np.cos(theta) ** 2)
        n3 = 9.0 / (S * S * p_plus) if S > 0 else float("inf")
        bcal = _bcal(T_NOM)
        rows.append({
            "trap_mhz": f,
            "is_nist": f in NIST_MHZ,
            "eps_m": float(plat.eps_m(w)),
            "theta": float(theta),
            "S": S,
            "p_plus": float(p_plus),
            "N3sigma": float(n3),
            "feasible_shot_noise": bool(n3 <= NMAX),
            "b_cal": float(bcal),
            "S_minus_bcal": S - bcal,
            "signal_exceeds_calibration": bool(S >= bcal),
            "t_star_s": t_star(f),
        })
    return rows


def run(verbose=True):
    os.makedirs(RESULTS, exist_ok=True)
    rows = nist_feasibility()

    # PRE-TRUST: the 20 MHz reference row must reproduce the documented anchor
    # theta = 0.05791049097558423 and S = 1.6777489807e-3 (12-digit anchor).
    ref = [r for r in rows if r["trap_mhz"] == 20.0][0]
    checks = {
        "theta_20MHz": ref["theta"],
        "theta_20MHz_expected": 0.05791049097558423,
        "theta_dev": abs(ref["theta"] - 0.05791049097558423),
        "S_20MHz": ref["S"],
        "S_20MHz_expected": 1.6777489807e-3,
        "S_dev": abs(ref["S"] - 1.6777489807e-3),
        "pass_theta": bool(abs(ref["theta"] - 0.05791049097558423) < 1e-12),
        "pass_S": bool(abs(ref["S"] - 1.6777489807e-3) < 1e-12),
    }
    # PRE-TRUST: every REAL NIST frequency must FAIL the combined condition at
    # the nominal operating point (S < b_cal AND N3sigma > NMAX).
    checks["all_nist_infeasible"] = bool(
        all((not r["signal_exceeds_calibration"]) and (not r["feasible_shot_noise"])
            for r in rows if r["is_nist"]))
    checks["pass_nist_infeasible"] = checks["all_nist_infeasible"]
    checks["ALL_PASS"] = bool(checks["pass_theta"] and checks["pass_S"]
                              and checks["pass_nist_infeasible"])

    out = {
        "nist_mhz": list(NIST_MHZ),
        "ref_mhz": list(REF_MHZ),
        "G": G, "dG": DG, "n0": N0, "t_nominal": T_NOM, "Nmax": NMAX,
        "rows": rows,
        "checks": checks,
    }
    jp = os.path.join(RESULTS, "nist_trap_check.json")
    with open(jp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    cp = os.path.join(RESULTS, "nist_trap_check.csv")
    cols = ["trap_mhz", "is_nist", "eps_m", "theta", "S", "p_plus", "N3sigma",
            "feasible_shot_noise", "b_cal", "S_minus_bcal",
            "signal_exceeds_calibration", "t_star_s"]
    with open(cp, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r[k] for k in cols})

    if verbose:
        print("PRE-TRUST theta_20MHz dev = %.3e [%s]"
              % (checks["theta_dev"], "PASS" if checks["pass_theta"] else "FAIL"))
        print("PRE-TRUST S_20MHz dev     = %.3e [%s]"
              % (checks["S_dev"], "PASS" if checks["pass_S"] else "FAIL"))
        print("PRE-TRUST all NIST infeasible at nominal = %s [%s]"
              % (checks["all_nist_infeasible"],
                 "PASS" if checks["pass_nist_infeasible"] else "FAIL"))
        print("")
        print("%-9s %-8s %-11s %-11s %-11s %-9s %-11s %s"
              % ("MHz", "NIST?", "theta", "S", "N3sigma", "S-b_cal", "t_star(s)",
                 "feasible"))
        for r in rows:
            print("%-9.1f %-8s %-11.5f %-11.4e %-11.3e %-+9.2e %-11s %s"
                  % (r["trap_mhz"], "yes" if r["is_nist"] else "no(ref)",
                     r["theta"], r["S"], r["N3sigma"], r["S_minus_bcal"],
                     ("%.2f" % r["t_star_s"]) if r["t_star_s"] else "none",
                     r["feasible_shot_noise"]))
        print("")
        print("ALL_PASS: %s" % checks["ALL_PASS"])
        print("wrote %s and %s" % (jp, cp))
    return out


if __name__ == "__main__":
    out = run(verbose=True)
    raise SystemExit(0 if out["checks"]["ALL_PASS"] else 1)