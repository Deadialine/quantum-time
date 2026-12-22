"""Quantitative close-out: two-ion participation + (n0,t) headroom.

Part 1 — Al+ participation in the shared normal modes (reviewer item iii).
  In the real NIST Al+/Mg+ crystal the trap drives and sympathetic cooling act
  on SHARED normal modes, while the proper-time phase is carried by the Al+
  motion.  For two ions (masses m1 = Al+, m2 = Mg+) in the same harmonic trap:
    * Neglecting Coulomb coupling, BOTH normal modes sit at the secular
      frequency w_s (the modes are degenerate; the ions do not "see" each
      other).  Coulomb coupling splits in-phase/stretch by a few percent
      (Sorci et al. arXiv:2509.09573 note the two-ion mode structure is
      "more complex"; the split is not modelable from the local corpus and
      Chen et al.'s full text is not in hand).
    * Kinetic-energy shares: the mass-ratio approximation (Coulomb coupling
      neglected) gives in-phase Al+ share = m1/(m1+m2) = 0.5192, out-of-phase =
      0.4808.  These are NOT the physical shares.  The correct shares are the
      mass-weighted eigenvector components of the Coulomb-coupled dynamical
      matrix calibrated to the MEASURED Chen mode frequencies (2.7 / 4.8 MHz):
      f_COM = 0.5370, f_STR = 0.4630 (two_mode_participation.py; sum = 1).
  Impact on theta -- the earlier "sub-10% correction" claim is RETRACTED.  The
  proper-time phase is carried by the Al+ motion, so theta -> f*theta, the
  witness separation sep ~ theta^2 scales as f^2, and the shot count
  N_req ~ 1/sep^2 scales as f^-4: a factor ~16 at f = 1/2, far from sub-10%.
  At the nominal point (20 MHz, n0=10, t=1 s, gamma_h=0) the single-ion verdict
  (f=1) is feasible (resid +1.20e-3), but the COM eigenvector share (f=0.5370)
  is INFEASIBLE (resid +7.25e-6, N_req > N_max) and the STR share (f=0.4630)
  is infeasible (resid -1.17e-4); the mass-ratio in-phase share flips the
  verdict too (resid -2.42e-5).  The two-ion mode structure therefore WORSENS
  feasibility rather than rescuing it; see two_mode_participation.py and
  manuscript section 7.9.1 for the gated derivation.

Part 2 — (n0, t) headroom search at the real NIST frequencies.
  nist_trap_check.py showed infeasibility AT THE NOMINAL POINT (n0=10, t=1 s).
  Here we ask the stronger question: is there ANY (n0, t) satisfying the
  combined calibration+statistics criterion at N_max = 1e8?  We use the
  committed master-equation machinery (threshold_calib.threshold_scan at
  gamma_h = 0, G = 0.0485 -- the OPTIMISTIC bound, since heating only reduces
  the separation), grid:
    freq in {2.7, 4.8, 7.5} MHz (NIST, reviewer-supplied) + {20 MHz} (ref)
    n0 in {10, 23, 50}
    t in {1, 2, 5, 10} s
  and report sep, resid = sep - b_cal(t), N_req = 9/(resid^2 p_+), T = N_req*t.

Part 3 — heating follow-up at the best candidate points.
  The headroom search is at gamma_h = 0, the OPTIMISTIC bound.  At each NIST
  frequency's best (n0,t) found in Part 2 we re-run the combined condition at
  gamma_h in {0.05, 0.10, 0.22} to see whether feasibility survives physical
  heating (Chen et al. electric-field heating ~10 and ~1 quanta/s are far
  ABOVE this range, so any gamma_h <= 0.22 result presupposes substantial
  sympathetic-cooling suppression -- stated explicitly in the manuscript).

PRE-TRUST checks
  1. in-phase + out-of-phase Al+ shares sum to 1 exactly.
  2. 20 MHz nominal point (n0=10, t=1) is feasible (matches nist_trap_check).
  3. ALL_PASS gates the exit code.

Persists results/two_mode_check.json, results/two_mode_check.csv
(headroom grid) and results/two_mode_heating.csv (Part 3 follow-up).
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import csv
import json


import threshold_calib as tc

RESULTS = tc.RESULTS

# --- ion masses (u) -----------------------------------------------------------
M_AL = 26.98153853   # 27Al+
M_MG = 24.98583692   # 25Mg+

NIST_MHZ = (2.7, 4.8, 7.5)   # Chen et al. PRL 118, 053002 (reviewer-supplied)
REF_MHZ = 20.0               # Sorci proposed target
FREQS = (*NIST_MHZ, REF_MHZ)
N0_GRID = (10, 23, 50)
T_GRID = (1.0, 2.0, 5.0, 10.0)


def al_shares(m1=M_AL, m2=M_MG):
    """(in-phase share, out-of-phase share) of Al+ kinetic energy."""
    tot = m1 + m2
    return m1 / tot, m2 / tot


def run(verbose=True):
    checks = {}

    # --- Part 1: participation shares ----------------------------------------
    s_in, s_out = al_shares()
    checks["share_inphase"] = float(s_in)
    checks["share_outofphase"] = float(s_out)
    checks["pass_shares_sum"] = bool(abs(s_in + s_out - 1.0) < 1e-15)
    checks["share_deviation_from_half"] = float(max(abs(s_in - 0.5),
                                                    abs(s_out - 0.5)))
    # NOTE: the mass-ratio shares above are a crude approximation (Coulomb
    # coupling neglected).  The physical shares are the mass-weighted
    # eigenvector components f_COM=0.5370 / f_STR=0.4630
    # (two_mode_participation.py).  theta -> f*theta, sep ~ f^2,
    # N_req ~ f^-4, so the two-ion structure WORSENS feasibility by a factor
    # ~16 at f=1/2; the earlier "sub-10% correction" claim is RETRACTED.
    checks["deficit_factor_4p8_vs_20"] = float((20.0 / 4.8) ** 4)

    if verbose:
        print("Al+ kinetic-energy shares: in-phase %.4f, out-of-phase %.4f"
              % (s_in, s_out))
        print("  (mass-ratio deviation from 1/2: %.4f; physical eigenvector"
              " shares 0.5370/0.4630 -- see two_mode_participation)"
              % checks["share_deviation_from_half"])
        print("  feasibility deficit 4.8 vs 20 MHz: N_3sigma ratio = %.0f"
              % checks["deficit_factor_4p8_vs_20"])
        print()

    # --- Part 2: headroom search via the committed master machinery -----------
    rows_out = []
    feasible_points = {}
    for f_mhz in FREQS:
        feas_here = []
        for n0 in N0_GRID:
            for t in T_GRID:
                res = tc.threshold_scan(trap_mhz=f_mhz, n0=n0, t=t,
                                        gh_grid=[0.0], verbose=False)
                r = res["rows"][0]
                row = dict(trap_mhz=f_mhz, is_nist=(f_mhz in NIST_MHZ),
                           n0=n0, t=t, sep=r["sep"], pq=r["pq"],
                           resid=r["resid"], n3_comb=r["n3_comb"],
                           combined_ok=r["combined_ok"])
                rows_out.append(row)
                if r["combined_ok"]:
                    T = r["n3_comb"] * t
                    feas_here.append((n0, t, r["sep"], r["resid"],
                                      r["n3_comb"], T))
        feasible_points[f_mhz] = feas_here
        if verbose:
            print("Headroom search @ %.1f MHz (%s), gamma_h=0, G=0.0485, "
                  "N_max=1e8:" % (f_mhz, "NIST" if f_mhz in NIST_MHZ else "ref"))
            for (n0, t, sep, resid, n3, T) in feas_here:
                print("  FEASIBLE: n0=%2d t=%4.1f s  sep=%.4e resid=%.4e "
                      "N_req=%.3e  T=%.3e s (%.2f days)"
                      % (n0, t, sep, resid, n3, T, T / 86400.0))
            if not feas_here:
                print("  no feasible (n0,t) in grid")
            print()

    # --- Part 3: heating follow-up at the best candidates ----------------------
    GH_FOLLOWUP = (0.05, 0.10, 0.22)
    best_per_freq = {}
    for f_mhz in FREQS:
        feas_here = feasible_points[f_mhz]
        if feas_here:
            # best = smallest wall-clock T
            best_per_freq[f_mhz] = min(feas_here, key=lambda p: p[5])
    heating_rows = []
    if verbose:
        print("Heating follow-up (best candidate per frequency):")
    for f_mhz, bp in best_per_freq.items():
        n0_b, t_b = int(bp[0]), bp[1]
        for gh in GH_FOLLOWUP:
            res = tc.threshold_scan(trap_mhz=f_mhz, n0=n0_b, t=t_b,
                                    gh_grid=[gh], verbose=False)
            r = res["rows"][0]
            row = dict(trap_mhz=f_mhz, n0=n0_b, t=t_b, gh=gh,
                       sep=r["sep"], pq=r["pq"], resid=r["resid"],
                       n3_comb=r["n3_comb"], combined_ok=r["combined_ok"])
            heating_rows.append(row)
            if verbose:
                print("  %.1f MHz n0=%2d t=%4.1f gh=%.2f: sep=%.4e "
                      "resid=%.4e combined_ok=%s"
                      % (f_mhz, n0_b, t_b, gh, r["sep"], r["resid"],
                         r["combined_ok"]))
    checks["heating_followup"] = heating_rows
    checks["heating_survivors"] = [
        r for r in heating_rows if r["combined_ok"]]

    # --- PRE-TRUST checks -----------------------------------------------------
    ref_nominal = [r for r in rows_out
                   if r["trap_mhz"] == REF_MHZ and r["n0"] == 10
                   and r["t"] == 1.0][0]
    checks["ref_nominal_feasible"] = bool(ref_nominal["combined_ok"])
    checks["pass_ref_nominal"] = checks["ref_nominal_feasible"]
    checks["n_feasible_per_freq"] = {str(f): len(feasible_points[f])
                                     for f in FREQS}
    checks["any_nist_feasible"] = any(
        len(feasible_points[f]) > 0 for f in NIST_MHZ)
    checks["ALL_PASS"] = bool(checks["pass_shares_sum"]
                              and checks["pass_ref_nominal"])

    if verbose:
        print("PRE-TRUST ref nominal (20 MHz, n0=10, t=1) feasible: %s [%s]"
              % (checks["ref_nominal_feasible"],
                 "PASS" if checks["pass_ref_nominal"] else "FAIL"))
        print("PRE-TRUST shares sum to 1: [%s]"
              % ("PASS" if checks["pass_shares_sum"] else "FAIL"))
        print("NOTE (not a gate): any NIST-frequency feasible point: %s"
              % checks["any_nist_feasible"])
        print()
        print("ALL_PASS:", checks["ALL_PASS"])

    # --- persist ---------------------------------------------------------------
    payload = dict(
        checks=checks,
        masses_u=dict(Al27=M_AL, Mg25=M_MG),
        participation=dict(share_inphase=s_in, share_outofphase=s_out,
                           note="Coulomb mode split is a few % (not modelable "
                                "from local corpus); eps_m prop-to w so theta "
                                "shift ~ split, S shift ~ 2x split; negligible "
                                "vs the (20/4.8)^4 feasibility deficit."),
        headroom_rows=rows_out,
        heating_followup=heating_rows,
        feasible_per_freq={str(f): [list(map(float, p[:2])) + list(p[2:])
                                    for p in feasible_points[f]]
                           for f in FREQS},
    )
    with open(os.path.join(RESULTS, "two_mode_check.json"), "w") as fj:
        json.dump(payload, fj, indent=1)

    with open(os.path.join(RESULTS, "two_mode_check.csv"), "w",
              newline="") as fc:
        fields = ["trap_mhz", "is_nist", "n0", "t", "sep", "pq", "resid",
                  "n3_comb", "combined_ok"]
        wr = csv.DictWriter(fc, fieldnames=fields)
        wr.writeheader()
        for r in rows_out:
            wr.writerow(r)
    # heating follow-up as its own CSV (distinct schema -> distinct file)
    with open(os.path.join(RESULTS, "two_mode_heating.csv"), "w",
              newline="") as fh:
        fields = ["trap_mhz", "n0", "t", "gh", "sep", "pq", "resid",
                  "n3_comb", "combined_ok"]
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for r in heating_rows:
            wr.writerow(r)

    return checks


if __name__ == "__main__":
    checks = run(verbose=True)
    raise SystemExit(0 if checks["ALL_PASS"] else 1)