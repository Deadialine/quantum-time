"""
dissipative.py — T5: dissipative extension & the certification horizon (P6).

Amplitude damping on the clock (|e> -> |g> at rate Gamma; the MOTION superposition
is untouched by clock damping, so motional coherence stays intact). During the
controlled evolution the e-block propagator becomes

    |e>|n> -> e^{-Gamma t/2} e^{+i beta(2n+1)} |e>|n>,

so the erasure-recombined amplitude is damped:
    phi+_damped = e^{-Gamma t/2} * phi+_clean,   |phi+_damped| = e^{-Gamma t/2} |cos theta|.

Exact postselected imbalance under damping:
    <Z>+(Gamma,t) = (e^{-Gamma t} cos^2(theta) - 1) / (e^{-Gamma t} cos^2(theta) + 1)
    p+(Gamma,t)   = (1 + e^{-Gamma t} cos^2(theta)) / 2

Leading-order expansion (small theta, small Gamma t):
    <Z>+ ~ -theta^2/2  -  Gamma t / 2
         =  [witness: quadratic in t]  +  [damping bias: LINEAR in t]

KEY confound: the damping bias is the SAME SIGN as the witness (both push <Z>+
negative), so a negative <Z>+ alone does NOT certify nonclassical histories —
it can be pure clock decay. Certification therefore requires either
  (a) a TIME SCAN separating the linear (damping) from quadratic (witness) term,
      or (b) independent calibration of Gamma.
Feasible window (witness term > damping bias AND coherence survives):
    theta^2/2 > Gamma t / 2   AND   Gamma t <~ 1
    =>  t > Gamma / theta_1^2   and   t <~ 1/Gamma,   theta_1 = eps_m wc n0 / 4
    which has a solution ONLY IF  Gamma < theta_1 = eps_m wc n0 / 4.

For Al-27 (n0=10): theta_1 = 0.058 /s  =>  certification needs clock coherence
time >~ 17 s and Gamma < 0.06 /s. Biological decoherence rates (10^0 - 10^12 /s)
are FAR beyond this horizon => the certified witness is dead in biology; only
warm, ultra-short-time, non-certifying (classically simulable) signals could exist.
"""
from __future__ import annotations
import os, csv, json
import numpy as np
import core


def damped_imbalance(theta, Gamma, t):
    """Exact postselected imbalance & success prob under clock amplitude damping."""
    x = np.exp(-Gamma * t) * np.cos(theta) ** 2
    Z = (x - 1.0) / (x + 1.0)
    p = (1.0 + x) / 2.0
    return Z, p


def run_t5(results_dir="results", verbose=True):
    os.makedirs(results_dir, exist_ok=True)
    plat = core.AL
    w = core.trap_w(20.0)
    out = {}

    # theta_1 = eps_m wc n0 / 4 (per second) for each platform / n0
    for name, pl in [("Al27", plat), ("B10", core.B10)]:
        for n0 in [10, 23]:
            th1 = pl.eps_m(w) * pl.wc * n0 / 4.0
            out[f"theta1_{name}_n0_{n0}"] = {"theta_1_per_s": th1,
                                             "max_coherence_time_s": 1.0 / th1 if th1 > 0 else np.inf}

    # leading-order check: <Z>+ ~ -theta^2/2 - Gamma t/2
    th = 0.0579  # n0=10, t=1s
    for G, t in [(0.0, 1.0), (0.01, 1.0), (0.05, 1.0), (0.0, 0.5), (0.02, 0.5)]:
        Z, p = damped_imbalance(th, G, t)
        approx = -th ** 2 / 2.0 - G * t / 2.0
        out.setdefault("leading_order_check", []).append(
            {"Gamma": G, "t": t, "Z_exact": float(Z), "Z_approx": approx, "err": float(abs(Z - approx))})

    # feasible window scan: for each Gamma, is there a t with (witness>bias) and (G t < 1)?
    # witness term = theta^2/2 = (theta_1 t)^2/2 ; bias = Gamma t/2
    # window: t in (Gamma/theta_1^2 , 1/Gamma); nonempty iff Gamma < theta_1
    win_rows = []
    th1_10 = plat.eps_m(w) * plat.wc * 10 / 4.0
    for G in np.logspace(-3, -0.5, 20):
        t_lo = G / th1_10 ** 2
        t_hi = 1.0 / G
        nonempty = t_lo < t_hi
        # best t (maximize witness-minus-bias net signal at fixed coherence) -> t* = 2/Gamma (from d/dt)
        t_star = min(2.0 / G, t_hi) if nonempty else np.nan
        if nonempty:
            Zs, ps = damped_imbalance(th1_10 * t_star, G, t_star)
            net = abs(Zs)
        else:
            Zs, ps, net = np.nan, np.nan, 0.0
        win_rows.append({"Gamma": G, "theta_1": th1_10, "t_lo": t_lo, "t_hi": t_hi,
                         "window_nonempty": bool(nonempty), "t_star": t_star,
                         "Z_at_tstar": float(Zs) if nonempty else None,
                         "net_signal": float(net) if nonempty else 0.0,
                         "N_3sigma": float(9.0 / (net ** 2 * ps)) if nonempty and net > 0 else np.inf})
    out["window_scan_Al_n0_10"] = win_rows
    out["gamma_max_Al_n0_10"] = th1_10  # window exists only for Gamma < theta_1

    # the binding horizon: Gamma < eps_m wc n0 / 4
    out["certification_horizon"] = {
        "condition": "Gamma < theta_1 = eps_m wc n0 / 4  (and a time-scan / Gamma-calibration to remove the linear damping bias)",
        "Al27_n0_10_gamma_max_per_s": th1_10,
        "Al27_n0_10_min_coherence_s": 1.0 / th1_10,
        "biological_gamma_range_per_s": [1e0, 1e12],
        "biological_verdict": "FAR beyond horizon -> certified witness impossible in biological systems",
    }

    if verbose:
        print("[T5] Dissipative certification horizon:")
        print(f"   Al-27 n0=10: theta_1 = {th1_10:.4f} /s  =>  need clock coherence > {1.0/th1_10:.1f} s and Gamma < {th1_10:.3f} /s")
        print(f"   B-10  n0=10: theta_1 = {out['theta1_B10_n0_10']['theta_1_per_s']:.4f} /s")
        lo = out["leading_order_check"]
        print(f"   leading-order check (max err over sampled pts): {max(r['err'] for r in lo):.2e}")
        ne = [r for r in win_rows if r["window_nonempty"]]
        if ne:
            print(f"   feasible window exists for Gamma < {max(r['Gamma'] for r in ne):.3f} /s "
                  f"({len(ne)}/{len(win_rows)} scanned points nonempty)")
        print("   => P6 (corrected): horizon is Gamma < eps_m wc n0/4 (NOT 'omega t < 1/Gamma');")
        print("      damping bias (-Gamma t/2) is degenerate with the witness and must be removed by")
        print("      a time-scan or Gamma-calibration. Biological systems are far beyond the horizon.")

    with open(os.path.join(results_dir, "t5_window.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(win_rows[0].keys()))
        wr.writeheader(); wr.writerows(win_rows)
    with open(os.path.join(results_dir, "t5_summary.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    return out


if __name__ == "__main__":
    out = run_t5()
    lo = max(r["err"] for r in out["leading_order_check"])
    raise SystemExit(0 if lo < 1e-4 else 1)
