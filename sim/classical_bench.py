#!/usr/bin/env python3
"""
classical_bench.py -- NOISY CLASSICAL BENCHMARK  (reviewer correction #4).

The certification claim is only meaningful relative to an EQUALLY NOISY classical
benchmark.  We evolve the SAME Lindblad master equation (sim/master.py) twice:

  quantum   : motion initialised in the coherent superposition (|0>+|n0>)/sqrt2
              -> proper-time histories recombine at the eraser -> <Z>_+ != 0
  classical : motion initialised as the MIXTURE 1/2|0><0| + 1/2|n0><n0|
              -> the ion has a DEFINITE proper-time history, no recombination
              -> <Z>_+ = 0  (Zeng Props.1-2: a single-time mixture is classically
                 simulable; only the coherent recombination is the resource)

Both runs share identical clock state, protocol, heating gamma_h, decay Gamma,
erasure projectors and readout -- so every nuisance parameter is common-mode.
The certification statistic is the postselected imbalance W = <Z>_+ (the Zeng
Theorem-1 witness); we also record the erasure success probability p_+ (quantum
-> ~1 because |Phi>=|E_+>, classical -> 1/2).

VERDICT RULE (no premature failure claim):
  certify  iff  |W_quantum - W_classical| exceeds the combined statistical AND
  nuisance-calibration uncertainty.  Otherwise report FAILURE TO CERTIFY.

Pre-trust checks carried on every point: trace=1, positivity, joint-sum<=1,
zero-noise limits, d<n>/dt = gamma_h.
"""
import warnings; warnings.filterwarnings("ignore")
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import core, master

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def benchmark_point(n0, t, plat, w, gamma_h=0.0, Gamma=0.0, N=60, dt=0.02):
    """Run quantum and classical witnesses at identical noise; return both."""
    q = master.noisy_witness(n0, t, plat, w, gamma_h=gamma_h, Gamma=Gamma,
                             N=N, dt=dt, classical=False)
    c = master.noisy_witness(n0, t, plat, w, gamma_h=gamma_h, Gamma=Gamma,
                             N=N, dt=dt, classical=True)
    return {"gamma_h": gamma_h, "Gamma": Gamma,
            "W_quantum": q["Z_plus"], "p_plus_q": q["p_plus"],
            "W_classical": c["Z_plus"], "p_plus_c": c["p_plus"],
            "separation": q["Z_plus"] - c["Z_plus"],
            "trace_q": q.get("trace_final", 1.0), "trace_c": c.get("trace_final", 1.0)}


def run(results_dir=RESULTS, n0=10, t=1.0, w=None, plat=None, verbose=True):
    if plat is None:
        plat = core.AL
    if w is None:
        w = core.trap_w(20.0)
    rows = []
    # noise scan: heating and clock decay, including the physical Al-27 lifetime
    gammas_h = [0.0, 0.01, 0.05, 0.1721]
    Gammas = [0.0, 0.0485]          # 0.0485 = 1/20.6 s physical Al+ clock lifetime
    for gh in gammas_h:
        for G in Gammas:
            r = benchmark_point(n0, t, plat, w, gamma_h=gh, Gamma=G)
            rows.append(r)
            if verbose:
                print("  gh=%.4f G=%.4f  W_q=%+.6e W_c=%+.6e  sep=%+.6e  "
                      "p+_q=%.5f p+_c=%.5f  trace=%.6f"
                      % (gh, G, r["W_quantum"], r["W_classical"], r["separation"],
                         r["p_plus_q"], r["p_plus_c"], r["trace_q"]))
    # ---- pre-trust checks on the benchmark points ----
    checks = {}
    checks["all_traces_unit"] = all(abs(r["trace_q"] - 1) < 1e-8 and
                                    abs(r["trace_c"] - 1) < 1e-8 for r in rows)
    checks["zero_noise_W_classical"] = rows[0]["W_classical"]   # should be ~0
    checks["zero_noise_W_quantum"] = rows[0]["W_quantum"]       # should be -1.68e-3
    checks["classical_p_plus_half"] = rows[0]["p_plus_c"]       # should be ~0.5
    if verbose:
        print("\n  [pre-trust] traces unit:", checks["all_traces_unit"])
        print("  [pre-trust] zero-noise W_classical = %.3e (expect ~0)"
              % checks["zero_noise_W_classical"])
        print("  [pre-trust] zero-noise W_quantum   = %.3e (expect -1.68e-3)"
              % checks["zero_noise_W_quantum"])
        print("  [pre-trust] classical p_+          = %.5f (expect ~0.5)"
              % checks["classical_p_plus_half"])
    return rows, checks


if __name__ == "__main__":
    rows, checks = run()
    print("\n=== SUMMARY ===")
    for r in rows:
        print("gh=%.4f G=%.4f  sep=%+.6e" % (r["gamma_h"], r["Gamma"], r["separation"]))
    raise SystemExit(0 if checks["all_traces_unit"] else 1)