"""
threshold_rescan.py — Reviewer correction #6: recalculate the heating threshold
gamma_h* from the FULL Lindblad master equation, not the analytic e^{-gamma n0 t}
proxy used in noise.py/audit.py.

Definition of the threshold: the heating rate gamma_h at which the bright-port
certification becomes infeasible within the hardware trial ceiling N_max = 1e8,
i.e. the gamma_h where the 3-sigma acquisition count

        N_3sigma(gamma_h) = 9 / ( S(gamma_h)^2 * p_plus(gamma_h) )

crosses N_max.  Here S is the QUANTUM-CLASSICAL SEPARATION of the postselected
imbalance (the common-mode decay bias cancels), and p_plus is the bright-port
success probability from the master evolution.  This is the honest, master-
equation-based threshold; it replaces the scan-censored / analytic-proxy value.

We also report, for context, the analytic-proxy threshold gamma_h_analytic =
-log(S_crit/S0)/(n0 t) so the two can be compared directly.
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
N_MAX = 1.0e8


def separation_and_p(n0, t, plat, w, gamma_h, Gamma=0.0, N=60, dt=0.02):
    """Return (separation, p_plus_q) at heating gamma_h (and decay Gamma)."""
    q = master.noisy_witness(n0, t, plat, w, gamma_h=gamma_h, Gamma=Gamma,
                             N=N, dt=dt)
    c = master.noisy_witness(n0, t, plat, w, gamma_h=gamma_h, Gamma=Gamma,
                             N=N, dt=dt, classical=True)
    sep = q["Z_plus"] - c["Z_plus"]
    return float(sep), float(q["p_plus"])


def n3sigma(sep, p):
    if sep == 0 or p == 0:
        return float("inf")
    return 9.0 / (sep * sep * p)


def run(results_dir=RESULTS, n0=10, t=1.0, w=None, plat=None,
        gammas=None, Gamma=0.0, N=60, dt=0.02, verbose=True):
    import warnings
    warnings.filterwarnings("ignore")
    plat = plat or core.AL
    w = w or core.trap_w(20.0)
    if gammas is None:
        gammas = np.arange(0.0, 0.61, 0.02)
    rows = []
    for gh in gammas:
        sep, p = separation_and_p(n0, t, plat, w, gh, Gamma=Gamma, N=N, dt=dt)
        rows.append({"gamma_h": float(gh), "separation": sep, "p_plus": p,
                     "N_3sigma": n3sigma(sep, p),
                     "feasible": bool(n3sigma(sep, p) <= N_MAX)})
    # find crossing (first gamma where N_3sigma > N_MAX)
    gamma_star = None
    for i in range(1, len(rows)):
        if rows[i]["N_3sigma"] > N_MAX and rows[i - 1]["N_3sigma"] <= N_MAX:
            # linear interpolation in gamma_h on log(N_3sigma)
            g0, g1 = rows[i - 1]["gamma_h"], rows[i]["gamma_h"]
            l0 = np.log(rows[i - 1]["N_3sigma"])
            l1 = np.log(rows[i]["N_3sigma"])
            frac = (np.log(N_MAX) - l0) / (l1 - l0)
            gamma_star = g0 + frac * (g1 - g0)
            break
    if gamma_star is None and rows[-1]["N_3sigma"] <= N_MAX:
        gamma_star = float("inf")   # never crosses within the scanned range
    # analytic-proxy threshold for comparison
    S0 = abs(rows[0]["separation"])
    p0 = rows[0]["p_plus"]
    S_crit = np.sqrt(9.0 / (N_MAX * p0))
    ratio = S_crit / S0
    gamma_analytic = -np.log(ratio) / (n0 * t) if ratio < 1 else float("inf")

    out = {"gamma_star_master": gamma_star, "gamma_analytic_proxy": gamma_analytic,
           "S0": S0, "S_crit": S_crit, "N_max": N_MAX, "rows": rows}
    if verbose:
        print("[threshold_rescan] gamma_h* (master eq, N_3sigma crosses N_max=1e8):")
        print("  gamma_h* = %.4f /s   (analytic-proxy e^{-g n0 t} = %.4f /s)"
              % (gamma_star, gamma_analytic))
        print("  S0 = %.3e, S_crit = %.3e, ratio = %.3f"
              % (S0, S_crit, S_crit / S0))
        print()
        print("  gamma_h  separation     p_plus     N_3sigma     feasible")
        for r in rows:
            if r["gamma_h"] % 0.04 < 1e-9 or abs(r["gamma_h"] - gamma_star) < 0.02:
                print("  %-8.3f %-12.3e %-10.4f %-12.3e %s"
                      % (r["gamma_h"], r["separation"], r["p_plus"],
                         r["N_3sigma"], r["feasible"]))
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
        with open(os.path.join(results_dir, "threshold_rescan.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader(); wr.writerows(rows)
        with open(os.path.join(results_dir, "threshold_rescan.json"), "w") as f:
            json.dump({k: v for k, v in out.items() if k != "rows"}, f, indent=2)
    return out


if __name__ == "__main__":
    out = run()
    raise SystemExit(0 if core.structural_ok(out) else 1)