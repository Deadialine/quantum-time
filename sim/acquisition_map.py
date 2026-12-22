"""
acquisition_map.py — Step 4: acquisition-time feasibility map ("certification
per hour of experiment").

WHY THIS MODULE EXISTS
----------------------
`acquisition.py` (§7.3) and `threshold_calib.py` (§7.8) report the *trial*
budget N_3sigma = 9/(sep^2 p_+).  The reviewer's Step-4 question is the
*wall-clock* one: how long does the certification experiment actually take,
and which operating point reaches it fastest?  This module converts the trial
budget into experiment time,

        T_3sigma = N_3sigma * t_trial,

where t_trial is the per-trial proper-time accumulation time.  T is a LOWER
BOUND: it counts evolution time only and ignores per-trial preparation,
readout and reset (dead time), which in a real trap add a roughly constant
factor per trial.

Two maps are produced:

  (1) ZERO-NOISE n0/t map (analytic, Zeng Eq.16).  The idealized trade-off:
      the proper-time phase theta = eps_m(w) wc n0 t / 4 grows with both the
      motional quantum number n0 and the accumulation time t, so the bright-
      port separation sep = |<Z>_+| grows and N_3sigma falls.  This map is an
      IDEALIZATION — it ignores heating/decay, which in hardware cap the usable
      t (the certificate only survives while the motion stays coherent) and
      cap n0 (large Fock superpositions are hard to prepare).

  (2) HEATING map at the nominal point (n0=10, t=1 s), reusing
      `threshold_calib.threshold_scan`: the calibration-aware separation
      sep(gamma_h) and the COMBINED certification condition: the separation
      beyond the calibration band, resid = sep - cal_halfw, must exceed 3 sigma
      at N_max trials.  The certification trial count is N_req = 9/(resid^2 p_+)
      and T = N_req * t here (the separate gates are superseded; see §7.8).

DETECTABILITY FORECAST, NOT A HARDWARE PLAN
-------------------------------------------
The classical null is taken as EXACT (N_c -> infinity), so the estimator
variance Var(Shat) = (1-W_q^2)/(N_q p_q) + (1-W_c^2)/(N_c p_c) collapses to
(1-W_q^2)/(N_q p_q); with |W_q| << 1 this is the N_3sigma above.  A finite
classical reference, dead time, and hardware systematics would all inflate the
required time.  Every number is a detectability FORECAST (model-dependent),
not a hardware-certified acquisition plan — consistent with §5 ("no
certification is claimed against a hardware calibration yet").

PRE-TRUST: the n0=10, t=1 s zero-noise point must reproduce the 12-digit
anchor separation 1.6777489807e-3 and the derived N_3sigma.  Exits non-zero
on failure.
"""
import os
# Pin BLAS BEFORE numpy import (OpenBLAS reads these at init).
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import csv
import json
import numpy as np

import core
import threshold_calib

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

DAY = 86400.0
YEAR = 365.25 * DAY

# 12-digit anchor (younger history |n0=10>, t=1 s, 20 MHz, zero noise)
ANCHOR_SEP = 1.6777489807e-3
ANCHOR_P = 0.9983250611462509


def zero_noise_point(n0, t, trap_mhz=20.0):
    """Analytic bright-port feasibility point at zero noise (Zeng Eq.16)."""
    plat = core.AL
    w = core.trap_w(trap_mhz)
    theta = plat.eps_m(w) * plat.wc * n0 * t / 4.0
    cos2 = np.cos(theta) ** 2
    S = float(abs((cos2 - 1.0) / (cos2 + 1.0)))          # |<Z>_+|
    p = float(0.5 * (1.0 + cos2))                        # postselection p_+
    n3 = 9.0 / (S * S * p) if S > 0 else float("inf")
    T = n3 * t
    return {
        "n0": int(n0), "t": float(t), "trap_mhz": float(trap_mhz),
        "theta": float(theta), "sep": S, "p": p,
        "N3sigma": float(n3), "T_seconds": float(T),
        "T_days": float(T / DAY), "T_years": float(T / YEAR),
        "feasible_zero_noise": bool(n3 <= threshold_calib.N_MAX),
    }


def zero_noise_time_map(n0_list, t_list, trap_mhz=20.0):
    return [zero_noise_point(n0, t, trap_mhz)
            for n0 in n0_list for t in t_list]


def heating_time_map(n0=10, t=1.0, trap_mhz=20.0, gh_grid=None):
    """Calibration-aware heating map at the nominal point; adds T = N_3sigma*t
    to each row of threshold_calib.threshold_scan."""
    scan = threshold_calib.threshold_scan(trap_mhz=trap_mhz, n0=n0, t=t,
                                          gh_grid=gh_grid, verbose=False)
    rows = []
    for r in scan["rows"]:
        # COMBINED certification condition (a reviewer correction): the trial
        # count needed to clear the calibration band by 3 sigma is
        # N_req = 9/(resid^2 p_+), resid = sep - cal_halfw.  T = N_req * t.
        # (The separate gates cal_ok AND shot_ok are the WRONG criterion and
        # are superseded; N3sep retains the old shot-noise-only count for ref.)
        n3 = r["n3_comb"]
        T = n3 * t if np.isfinite(n3) else float("inf")
        rows.append({
            "n0": int(n0), "t": float(t), "gh": r["gh"], "sep": r["sep"],
            "pq": r["pq"], "resid": r["resid"], "sig3": r["sig3"],
            "N3sigma": float(n3) if np.isfinite(n3) else None,
            "N3sep": float(r["n3"]) if np.isfinite(r["n3"]) else None,
            "T_seconds": float(T) if np.isfinite(T) else None,
            "T_days": float(T / DAY) if np.isfinite(T) else None,
            "T_years": float(T / YEAR) if np.isfinite(T) else None,
            "combined_ok": bool(r["combined_ok"]),
            "feasible": bool(r["combined_ok"]),
        })
    return {
        "rows": rows, "gh_star": scan["gh_star"],
        "cal_halfw": scan["cal_halfw"], "G": scan["G"], "dG": scan["dG"],
        "Nmax": scan["Nmax"], "trap_mhz": trap_mhz,
    }


def _best_feasible(zmap):
    """The zero-noise operating point with the smallest T among feasible ones."""
    feas = [r for r in zmap if r["feasible_zero_noise"]]
    if not feas:
        return None
    return min(feas, key=lambda r: r["T_seconds"])


def run(n0_list=(2, 5, 10, 23, 50), t_list=(0.5, 1.0, 2.0, 5.0),
        trap_mhz=20.0, verbose=True):
    os.makedirs(RESULTS, exist_ok=True)
    zmap = zero_noise_time_map(n0_list, t_list, trap_mhz)
    hmap = heating_time_map(n0=10, t=1.0, trap_mhz=trap_mhz)

    # ---- PRE-TRUST: anchor at n0=10, t=1 ----
    anchor = [r for r in zmap if r["n0"] == 10 and abs(r["t"] - 1.0) < 1e-12][0]
    n3_expected = 9.0 / (ANCHOR_SEP ** 2 * ANCHOR_P)
    checks = {
        "anchor_sep": anchor["sep"],
        "anchor_sep_expected": ANCHOR_SEP,
        "anchor_sep_dev": abs(anchor["sep"] - ANCHOR_SEP),
        "pass_anchor_sep": bool(abs(anchor["sep"] - ANCHOR_SEP) < 1e-9),
        "anchor_N3": anchor["N3sigma"],
        "anchor_N3_expected": n3_expected,
        "anchor_N3_rel_dev": abs(anchor["N3sigma"] - n3_expected) / n3_expected,
        "pass_anchor_N3": bool(abs(anchor["N3sigma"] - n3_expected) / n3_expected < 1e-6),
        "gh_star": hmap["gh_star"],
        "gh_star_expected": 0.14,
        "pass_gh_star": bool(abs(hmap["gh_star"] - 0.14) < 1e-9),
        "best_feasible_zero_noise": _best_feasible(zmap),
    }
    ALL_PASS = bool(checks["pass_anchor_sep"] and checks["pass_anchor_N3"]
                    and checks["pass_gh_star"])
    checks["ALL_PASS"] = ALL_PASS

    # ---- persist ----
    with open(os.path.join(RESULTS, "acquisition_map.json"), "w") as f:
        json.dump({
            "zero_noise_map": zmap,
            "heating_map": hmap,
            "checks": {k: v for k, v in checks.items()
                       if k != "best_feasible_zero_noise"},
            "best_feasible_zero_noise": checks["best_feasible_zero_noise"],
        }, f, indent=1)
    with open(os.path.join(RESULTS, "acquisition_map.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(zmap[0].keys()))
        wr.writeheader()
        wr.writerows(zmap)
    # Heating map as CSV (reviewer reproducibility rule: every persisted result
    # ships as BOTH CSV and JSON; the heating map was previously JSON-only).
    # Infeasible rows carry None for N3sigma/N3sep/T_*, which csv writes as
    # empty fields (the null representation).
    with open(os.path.join(RESULTS, "acquisition_heating_map.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(hmap["rows"][0].keys()))
        wr.writeheader()
        wr.writerows(hmap["rows"])

    if verbose:
        print("PRE-TRUST acquisition_map (Step 4 feasibility):")
        print(f"  anchor sep(n0=10,t=1) = {anchor['sep']:.10e}  "
              f"(expected {ANCHOR_SEP:.10e}, dev {checks['anchor_sep_dev']:.2e}) "
              f"[{'PASS' if checks['pass_anchor_sep'] else 'FAIL'}]")
        print(f"  anchor N_3sigma       = {anchor['N3sigma']:.4e}  "
              f"(expected {n3_expected:.4e}, rel.dev "
              f"{checks['anchor_N3_rel_dev']:.2e}) "
              f"[{'PASS' if checks['pass_anchor_N3'] else 'FAIL'}]")
        print(f"  gh_star (heating map) = {hmap['gh_star']}  "
              f"(combined expected 0.14) [{'PASS' if checks['pass_gh_star'] else 'FAIL'}]")
        print()
        print("  ZERO-NOISE n0/t map (idealized; T = N_3sigma * t):")
        print("    n0     t(s)    theta     sep         N_3sigma     T(days)     T(yr)  feasible")
        for r in zmap:
            print(f"    {r['n0']:<4d}  {r['t']:<5.1f}  {r['theta']:<8.4f}  "
                  f"{r['sep']:.3e}  {r['N3sigma']:.3e}  {r['T_days']:<10.3g}  "
                  f"{r['T_years']:<7.3g}  {r['feasible_zero_noise']}")
        bf = checks["best_feasible_zero_noise"]
        if bf:
            print(f"  best feasible zero-noise point: n0={bf['n0']}, t={bf['t']}s, "
                  f"T={bf['T_days']:.3g} days")
        print()
        print("  HEATING map at n0=10, t=1 s (COMBINED certification condition):")
        print("    gh      sep         resid       N_req        T(days)     T(yr)   feasible")
        for r in hmap["rows"]:
            td = r["T_days"] if r["T_days"] is not None else float("inf")
            ty = r["T_years"] if r["T_years"] is not None else float("inf")
            n3s = r["N3sigma"] if r["N3sigma"] is not None else float("inf")
            print(f"    {r['gh']:.3f}  {r['sep']:.3e}  {r['resid']:.3e}  "
                  f"{n3s:.3e}  {td:<10.3g}  {ty:<7.3g}  {r['feasible']}")
        print(f"  ALL_PASS = {ALL_PASS}")
    return checks


if __name__ == "__main__":
    c = run()
    raise SystemExit(0 if c["ALL_PASS"] else 1)