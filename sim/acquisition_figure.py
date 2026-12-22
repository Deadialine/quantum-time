"""Step-4 acquisition-time feasibility figure (manuscript §7.10).

Reads ONLY the persisted results/acquisition_map.json (committed producer:
acquisition_map.py) and renders the wall-clock acquisition-time map:

  panel (a) — calibration-aware heating map: T = N_req * t_trial vs gamma_h at
              n0=10, t=1 s, 20 MHz, Gamma=0.0485, where N_req = 9/(resid^2 p_+)
              is the COMBINED-condition trial budget (resid = sep - cal_halfw must
              exceed 3 sigma at N_max); marks the certification boundary gamma_h*
              = 0.14 s^-1. Realistic detectability forecast.
  panel (b) — IDEALIZED zero-noise n0 x t map (T vs t for each n0), shown for
              context only: the fast large-n0/large-t points are unreachable once
              heating is present (§7.10).

Reproducibility: every plotted number is read from acquisition_map.json; nothing is
re-integrated here. BLAS is pinned to one thread before numpy import.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
OUT = os.path.join(RESULTS, "fig_acquisition.png")

# values persisted by acquisition_map.py (sanity anchors for this reader)
GH_STAR = 0.14
T0_DAYS = 75.87554512927895                    # gamma_h = 0 operating point (combined)
BEST_FEASIBLE_DAYS = 0.001089939619076548      # n0=50, t=5 s (idealization)


def load_map(path=None):
    p = path or os.path.join(RESULTS, "acquisition_map.json")
    with open(p) as f:
        return json.load(f)


def panel_heating(ax, hm):
    rows = hm["rows"]
    gh = np.array([r["gh"] for r in rows])
    # T_days is None where resid <= 0 (deeply infeasible); plot as NaN (gap).
    T = np.array([r["T_days"] if r["T_days"] is not None else np.nan
                  for r in rows], dtype=float)
    feas = np.array([bool(r["feasible"]) for r in rows])
    ax.plot(gh[feas], T[feas], "o-", color="#2c5f9e", lw=1.5, ms=5,
            label="feasible (combined condition)")
    if (~feas).any():
        ax.plot(gh[~feas], T[~feas], "x", color="#888888", ms=6,
                label="infeasible (combined condition fails)")
    ax.axvline(hm["gh_star"], color="#b04a4a", ls=":", lw=1.5,
               label="boundary $\\gamma_h^*=0.14$ s$^{-1}$")
    ax.plot([0.0], [T0_DAYS], "s", color="#c8933a", ms=8, zorder=5,
            label="operating point ($\\gamma_h$=0)")
    ax.annotate("76 d", xy=(0.0, T0_DAYS), xytext=(0.02, T0_DAYS * 3.0),
                fontsize=8, color="#7a5a1f")
    ax.set_yscale("log")
    ax.set_xlabel("heating rate $\\gamma_h$ (s$^{-1}$)")
    ax.set_ylabel("acquisition time $T$ (days)")
    ax.set_title("(a) Calibration-aware heating map\n"
                 "$n_0$=10, $t$=1 s, 20 MHz, $\\Gamma$=0.0485 s$^{-1}$")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, alpha=0.3)


def panel_zero_noise(ax, zmap):
    n0s = sorted(set(r["n0"] for r in zmap))
    for n0 in n0s:
        pts = sorted([r for r in zmap if r["n0"] == n0], key=lambda r: r["t"])
        ax.plot([r["t"] for r in pts], [r["T_days"] for r in pts], "o-",
                ms=4, label="$n_0$=%d" % n0)
    ax.set_yscale("log")
    ax.set_xlabel("proper-time evolution $t$ (s)")
    ax.set_ylabel("acquisition time $T$ (days)")
    ax.set_title("(b) IDEALIZED zero-noise map\n"
                 "context only — fast points unreachable under heating")
    ax.legend(fontsize=7.5)
    ax.grid(True, alpha=0.3)


def run(save=True, verbose=True):
    d = load_map()
    hm = d["heating_map"]
    zmap = d["zero_noise_map"]
    checks = {
        "gh_star": abs(hm["gh_star"] - GH_STAR) < 1e-9,
        "T0_days": abs(hm["rows"][0]["T_days"] - T0_DAYS) < 1e-6,
        "best_feasible_days": abs(d["best_feasible_zero_noise"]["T_days"]
                                  - BEST_FEASIBLE_DAYS) < 1e-9,
        "heating_rows": len(hm["rows"]) == 21,
        "zero_noise_rows": len(zmap) == 20,
    }
    ALL_PASS = all(checks.values())
    if verbose:
        for k, v in checks.items():
            print("CHECK %-20s %s" % (k, "PASS" if v else "FAIL"))
        print("ALL_PASS =", ALL_PASS)
    if save:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
        panel_heating(ax1, hm)
        panel_zero_noise(ax2, zmap)
        fig.tight_layout()
        fig.savefig(OUT, dpi=150)
        if verbose:
            print("saved", OUT, os.path.getsize(OUT), "bytes")
    return {"ALL_PASS": ALL_PASS, "checks": checks}


if __name__ == "__main__":
    c = run()
    raise SystemExit(0 if c["ALL_PASS"] else 1)