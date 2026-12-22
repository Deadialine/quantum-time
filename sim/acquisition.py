"""
acquisition.py — Reviewer correction #5: bright / dark / combined-port
acquisition-time comparison under identical hardware assumptions, INCLUDING
the dark-port false-heralding analysis.

Figure of merit: the number of experimental trials N needed for a 3-sigma
detection of the proper-time signature,

        N_3sigma = 9 / (S^2 * p),

where S is the witness signal (postselected clock imbalance) and p is the
herald/success probability of the port being used.  A port is "better" when
N_3sigma is smaller (less experimental time for the same evidence).  The
practical hardware ceiling is N_max = 1e8 trials.

Two readout ports of the erasure measurement {|E_+>, |E_->}:

  BRIGHT port (z = +): motion recombines into |E_+> = (|0>+|n0>)/sqrt2.
      Signal  S_bright = <Z>_+ = (cos^2 theta - 1)/(cos^2 theta + 1)  (tiny,
              ~ -theta^2/2), success prob p_+ ~ 1.  This is Zeng's Theorem-1
              witness; robust, no false heralding.

  DARK port (z = -): motion fails to recombine, leaking into |E_->.
      In the quantum model this leakage is *caused by* the proper-time phase
      (the e-block phase e^{i beta (2n+1}) de-phases |0> vs |n0>), so the dark
      herald RATE p_- = sin^2(theta)/2 is itself the proper-time signature,
      and the heralded clock state is a clean |e>  =>  <Z>_-> = +1 (full
      imbalance).  Classical mixture: p_- = 1/2 with <Z>_-> = 0.

FALSE HERALDING (the dark port's real challenge): heating gamma_h and clock
decay Gamma also push the motional state out of {|0>,|n0>} and into |E_->
*without* any proper-time phase.  Setting the proper-time coupling beta = 0
while keeping gamma_h, Gamma gives the pure false-herald floor.  When the
false-herald rate approaches the proper-time herald rate sin^2(theta)/2, the
dark port no longer certifies proper time -- it certifies "the ion got hot".

Verdict rule (no premature claims):
  - dark port is FASTER (smaller N_3sigma) only while false heralding << the
    proper-time herald rate;
  - once false heralding dominates, report that the dark port FAILS to
    certify and the bright port (or combined) is the only valid strategy.
"""
from __future__ import annotations
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import csv, json
import numpy as np
import core
import master

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
N_MAX = 1.0e8          # practical hardware trial ceiling


def _no_proper_time_platform(plat):
    """A platform clone with eps_m = eps_c = 0: heating/decay still act, but
    there is NO proper-time (clock-motion) coupling.  Used to measure the pure
    false-herald floor of the dark port."""
    class _NoPT:
        name = "NoPT"
        mass_u = plat.mass_u
        wc_hz = plat.wc_hz
        wc = plat.wc
        def eps_c(self): return 0.0
        def eps_m(self, w): return 0.0
    return _NoPT()


def _dark_port(rho, n0, N):
    """Return (p_minus, <Z>_-, p_plus, <Z>_+) from a final density matrix."""
    jo = master.joint_outcomes(rho, n0, N)
    pe_p, pg_p = jo[("e", "+")], jo[("g", "+")]
    pe_m, pg_m = jo[("e", "-")], jo[("g", "-")]
    p_plus = pe_p + pg_p
    p_minus = pe_m + pg_m
    Z_plus = (pe_p - pg_p) / p_plus if p_plus > 0 else 0.0
    Z_minus = (pe_m - pg_m) / p_minus if p_minus > 0 else 0.0
    return float(p_minus), float(Z_minus), float(p_plus), float(Z_plus)


def _n3sigma(S, p):
    if S == 0 or p == 0:
        return float("inf")
    return 9.0 / (S * S * p)


def acquisition_point(n0, t, plat, w, gamma_h=0.0, Gamma=0.0, N=60, dt=0.02):
    """One acquisition-budget point: bright & dark N_3sigma + false-herald floor."""
    nopt = _no_proper_time_platform(plat)
    # quantum (proper-time coupling ON)
    q = master.noisy_witness(n0, t, plat, w, gamma_h=gamma_h, Gamma=Gamma,
                             N=N, dt=dt, return_rho=True)
    p_minus, Z_minus, p_plus, Z_plus = _dark_port(q["rho_final"], n0, N)
    # false-herald floor (proper-time coupling OFF, same noise)
    f = master.noisy_witness(n0, t, nopt, w, gamma_h=gamma_h, Gamma=Gamma,
                             N=N, dt=dt, return_rho=True)
    p_false, Z_false, _, _ = _dark_port(f["rho_final"], n0, N)
    return {
        "gamma_h": gamma_h, "Gamma": Gamma,
        "bright_S": abs(Z_plus), "bright_p": p_plus,
        "bright_N3sigma": _n3sigma(abs(Z_plus), p_plus),
        "dark_S": abs(Z_minus), "dark_p": p_minus,
        "dark_N3sigma": _n3sigma(abs(Z_minus), p_minus),
        "false_herald_p": p_false, "false_herald_Z": Z_false,
        # dark port certifies proper time only if its herald rate exceeds the
        # false-herald floor by a wide margin:
        "dark_signal_over_false": (p_minus / p_false) if p_false > 0 else float("inf"),
        "trace_q": float(np.real(np.trace(q["rho_final"]))),
        "trace_f": float(np.real(np.trace(f["rho_final"]))),
    }


def run(results_dir=RESULTS, n0=10, t=1.0, w=None, plat=None, verbose=True):
    import warnings
    warnings.filterwarnings("ignore")
    plat = plat or core.AL
    w = w or core.trap_w(20.0)
    rows = []
    for gamma_h, Gamma in [(0.0, 0.0), (0.01, 0.0), (0.05, 0.0),
                           (0.0, 0.0485), (0.01, 0.0485), (0.05, 0.0485),
                           (0.1721, 0.0485)]:
        rows.append(acquisition_point(n0, t, plat, w, gamma_h=gamma_h,
                                      Gamma=Gamma))
    # pre-trust checks
    checks = {
        "all_traces_unit": all(abs(r["trace_q"] - 1) < 1e-8 and
                               abs(r["trace_f"] - 1) < 1e-8 for r in rows),
        "zero_noise_bright_S": rows[0]["bright_S"],
        "zero_noise_dark_p": rows[0]["dark_p"],
        "zero_noise_false_herald": rows[0]["false_herald_p"],
    }
    if verbose:
        print("[acquisition] PRE-TRUST: traces unit = %s" % checks["all_traces_unit"])
        print("  zero-noise bright |<Z>_+| = %.3e (expect ~1.68e-3)"
              % checks["zero_noise_bright_S"])
        print("  zero-noise dark p_- = %.3e (expect ~sin^2(theta)/2 = 1.67e-3)"
              % checks["zero_noise_dark_p"])
        print("  zero-noise false-herald p_- = %.3e (expect 0)"
              % checks["zero_noise_false_herald"])
        print()
        hdr = ("gamma_h", "Gamma", "bright_S", "bright_p", "bright_N3s",
               "dark_S", "dark_p", "dark_N3s", "false_p", "dark/false")
        print("  %-8s %-7s %-10s %-8s %-10s %-8s %-10s %-10s %-10s %-9s" % hdr)
        for r in rows:
            print("  %-8.4f %-7.4f %-10.3e %-8.4f %-10.3e %-8.3f %-10.3e "
                  "%-10.3e %-10.3e %-9.2f"
                  % (r["gamma_h"], r["Gamma"], r["bright_S"], r["bright_p"],
                     r["bright_N3sigma"], r["dark_S"], r["dark_p"],
                     r["dark_N3sigma"], r["false_herald_p"],
                     r["dark_signal_over_false"]))
    # persist
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
        with open(os.path.join(results_dir, "acquisition.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        with open(os.path.join(results_dir, "acquisition.json"), "w") as f:
            json.dump({"rows": rows, "checks": checks}, f, indent=2)
    return rows, checks


if __name__ == "__main__":
    rows, checks = run()
    raise SystemExit(0 if checks["all_traces_unit"] else 1)