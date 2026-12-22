"""Asymmetric clock-readout error — correction #4 (the "real threat" check).

The reviewer's concern: "symmetric readout errors attenuate contrast, but
*asymmetric* readout errors can CREATE the tested imbalance."  This module
tests that claim against the full Lindblad master evolution.

MODEL.  The clock readout measures m in {e,g}.  Asymmetric readout error:
    P(measure e | true e) = 1 - eps_e        P(measure g | true e) = eps_e
    P(measure e | true g) = eps_g            P(measure g | true g) = 1 - eps_g
This is a classical stochastic channel applied to the clock outcome AFTER the
erasure (motion) measurement and the master-equation evolution; it is a property
of the apparatus, so it is IDENTICAL for the quantum coherent-history model and
the classical mixture benchmark.

ANALYTIC RESULT (verified numerically below).  For any model with pre-readout
postselected imbalance W and bright-port success probability p_+,
    p(e,+) = p_+ (1+W)/2,   p(g,+) = p_+ (1-W)/2
and the readout channel gives a measured imbalance
    W_meas = (1 - eps_e - eps_g) * W  -  (eps_e - eps_g).
So the readout error has two effects:
  * symmetric part (eps_e+eps_g): ATTENUATES W by (1 - eps_e - eps_g);
  * antisymmetric part D = eps_e - eps_g: adds a FAKE imbalance -D.
Crucially the fake imbalance -D is added to W_quantum AND W_classical alike, so
it CANCELS in the separation:
    sep_meas = (1 - eps_e - eps_g) * (W_q - W_c).
=> Asymmetric readout error is COMMON-MODE: it cannot forge the certificate.
   It can only shrink it (via the symmetric attenuation).  A single-shot
   measurement without the classical benchmark would be fooled by D ~ |W_signal|,
   but the certification IS the classical benchmark.
"""
from __future__ import annotations
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import master, core

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def apply_readout_error(jo, eps_e, eps_g):
    """Apply asymmetric clock-readout error to joint-outcome dict `jo`.
    Returns (W_measured, p_measured_bright) for the bright (+) port."""
    pe = jo[("e", "+")]
    pg = jo[("g", "+")]
    meas_e = pe * (1.0 - eps_e) + pg * eps_g      # measured 'e' among bright
    meas_g = pe * eps_e + pg * (1.0 - eps_g)      # measured 'g' among bright
    denom = meas_e + meas_g
    W = (meas_e - meas_g) / denom if denom > 0 else 0.0
    return float(W), float(denom)


def run(results_dir=RESULTS, n0=10, t=1.0, plat=None, w=None,
        gamma_h=0.05, Gamma=0.0485, N=60, dt=0.02, verbose=True):
    """Scan readout asymmetry; verify cancellation and quantify attenuation."""
    plat = plat or core.AL
    w = w or core.trap_w(20.0)
    q = master.noisy_witness(n0, t, plat, w, gamma_h=gamma_h, Gamma=Gamma,
                             N=N, dt=dt, return_rho=True)
    c = master.noisy_witness(n0, t, plat, w, gamma_h=gamma_h, Gamma=Gamma,
                             N=N, dt=dt, classical=True, return_rho=True)
    sep0 = q["Z_plus"] - c["Z_plus"]

    # (eps_e, eps_g) grid: symmetric, asymmetric, and signal-matched asymmetry
    theta = plat.eps_m(w) * plat.wc * n0 * t / 4.0
    sig = abs(np.cos(theta) ** 2 - 1) / (np.cos(theta) ** 2 + 1)  # |W_signal|
    grid = [(0.0, 0.0), (0.05, 0.05), (0.10, 0.0), (0.0, 0.10),
            (0.20, 0.0), (sig, 0.0), (0.0, sig)]
    rows = []
    for ee, eg in grid:
        Wq, _ = apply_readout_error(q, ee, eg)
        Wc, _ = apply_readout_error(c, ee, eg)
        sep = Wq - Wc
        pred = (1.0 - ee - eg) * sep0          # analytic prediction
        rows.append({"eps_e": ee, "eps_g": eg, "sum": ee + eg,
                     "asym": ee - eg, "W_q": Wq, "W_c": Wc, "sep": sep,
                     "sep_pred": pred, "sep_dev": abs(sep - pred)})
    if verbose:
        print("Readout-error robustness (gamma_h=%.3f, Gamma=%.4f, n0=%d, t=%.1f)"
              % (gamma_h, Gamma, n0, t))
        print("  no-readout separation = %.6e" % sep0)
        print("  eps_e   eps_g   sum    asym     W_q        W_c        sep        pred       |dev|")
        for r in rows:
            print("  %.4f  %.4f  %.4f  %+.4f  %.6e  %.6e  %.6e  %.6e  %.2e"
                  % (r["eps_e"], r["eps_g"], r["sum"], r["asym"], r["W_q"],
                     r["W_c"], r["sep"], r["sep_pred"], r["sep_dev"]))
        max_dev = max(r["sep_dev"] for r in rows)
        print("\n  PRE-TRUST: max |sep_meas - analytic (1-eps_e-eps_g)*sep0| = %.2e"
              % max_dev)
        print("  => asymmetric readout error CANCELS in the separation (common-mode).")
        print("  => fake single-shot imbalance = -(eps_e-eps_g); signal-matched asym")
        print("     eps_e-eps_g = %.2e would fool a SINGLE measurement but NOT the" % sig)
        print("     quantum-vs-classical certificate.")

    # persist
    import csv, json
    with open(os.path.join(results_dir, "readout_error.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    summary = {"gamma_h": gamma_h, "Gamma": Gamma, "n0": n0, "t": t,
               "sep_no_readout": sep0, "signal_magnitude": sig,
               "max_sep_deviation": max_dev, "rows": rows}
    with open(os.path.join(results_dir, "readout_error.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return rows, summary


if __name__ == "__main__":
    rows, summary = run()
    raise SystemExit(0 if summary["max_sep_deviation"] < 1e-12 else 1)
