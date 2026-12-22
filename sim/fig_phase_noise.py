"""
fig_phase_noise.py -- Figure 4 (section 7.11): the erasure-phase-error scan
(results/phase_noise_scan.json, producer phase_noise_scan.py).

Reads ONLY the persisted artifact; hard-coded anchors + row-count assertions guard
against a stale or wrong-shaped file.

Panel (a): the certificate separation sep(sigma_delta) (valid-POVM imperfect
erasure, post-evolution averaging) against the 3-sigma detection threshold
S_crit(sigma_delta); the crossing defines the budget sigma_delta*.
Panel (b): the required trial count N_req(sigma_delta) = 9/(sep^2 p_+) against
the N_MAX = 1e8 acquisition budget; the feasible region (N_req <= N_MAX) is
shaded and the grid threshold sigma_delta* = 2.0032 rad is marked, together
with the conservative analytic proxy 1.855 rad.

Anchors (from the committed artifact): 26 rows, sigma_delta in [0, 2.5] step 0.1,
21 feasible rows (sigma_delta <= 2.0), sigma_delta*_grid = 2.003184751508849,
proxy = 1.8550132532964934, zero-noise anchor dev = 3.148739949332402e-15,
max probability-conservation dev = 5.551115123125783e-16.

Deterministic; writes results/fig_phase_noise.png only.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SRC = os.path.join(RESULTS, "phase_noise_scan.json")
OUT = os.path.join(RESULTS, "fig_phase_noise.png")

N_ROWS_EXPECTED = 26
N_FEASIBLE_EXPECTED = 21
SD_STAR_GRID = 2.003184751508849
SD_STAR_PROXY = 1.8550132532964934
ANCHOR_DEV_MAX = 1e-12          # gate: zero-noise anchor reproduction
TOTAL_DEV_MAX = 1e-12           # gate: probability conservation
N_MAX_BUDGET = 1.0e8


def load():
    with open(SRC) as f:
        d = json.load(f)
    rows = d["rows"]
    assert len(rows) == N_ROWS_EXPECTED, \
        "expected %d rows, got %d" % (N_ROWS_EXPECTED, len(rows))
    n_fe = sum(1 for r in rows if r["feasible"])
    assert n_fe == N_FEASIBLE_EXPECTED, \
        "expected %d feasible rows, got %d" % (N_FEASIBLE_EXPECTED, n_fe)
    chk = d["checks"]
    assert chk["pass_anchor"] and chk["anchor_dev"] < ANCHOR_DEV_MAX, \
        "anchor pre-trust failed: %s" % chk
    assert chk["pass_total"] and chk["max_total_dev"] < TOTAL_DEV_MAX, \
        "probability conservation failed: %s" % chk
    assert abs(chk["sigma_delta_star_grid"] - SD_STAR_GRID) < 1e-9, \
        "sigma_delta*_grid moved: %s" % chk["sigma_delta_star_grid"]
    assert abs(chk["sigma_delta_star_proxy"] - SD_STAR_PROXY) < 1e-9, \
        "proxy moved: %s" % chk["sigma_delta_star_proxy"]
    return rows, chk


def main():
    rows, chk = load()
    sd = np.array([r["sigma_delta"] for r in rows])
    sep = np.array([r["sep"] for r in rows])
    scrit = np.array([r["S_crit"] for r in rows])
    nreq = np.array([r["N_req"] for r in rows])
    feas = np.array([bool(r["feasible"]) for r in rows])
    assert np.all(np.diff(sd) > 0), "sigma_delta not strictly increasing"
    assert abs(sd[0]) < 1e-12 and abs(sd[-1] - 2.5) < 1e-9, "scan range moved"

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # --- panel (a): sep vs S_crit ---
    axa.plot(sd, sep, "o-", color="#1f77b4", ms=4, lw=1.4,
             label="sep $=|\\langle Z\\rangle_+ - W_{cl}|$")
    axa.plot(sd, scrit, "--", color="#d62728", lw=1.4,
             label="$S_{crit}=3\\sigma_{stat}(N_{max})$")
    axa.axvline(SD_STAR_GRID, color="k", lw=1.0, ls=":")
    axa.axvline(SD_STAR_PROXY, color="gray", lw=1.0, ls="--")
    axa.text(SD_STAR_GRID, 0.96, "$\\sigma_\\delta^*=2.003$ rad (grid)",
             transform=axa.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    axa.text(SD_STAR_PROXY, 0.04, "proxy 1.855 rad",
             transform=axa.get_xaxis_transform(), ha="center", va="bottom",
             fontsize=7.5, color="gray")
    axa.set_xlabel("$\\sigma_\\delta$ (erasure-phase error, rad)", fontsize=9)
    axa.set_ylabel("witness separation", fontsize=9)
    axa.set_title("(a) separation vs detection threshold", fontsize=10)
    axa.legend(fontsize=8, loc="center right")
    axa.grid(alpha=0.3)

    # --- panel (b): N_req vs budget ---
    axb.semilogy(sd, nreq, "s-", color="#2ca02c", ms=4, lw=1.4, label="$N_{req}$")
    axb.axhline(N_MAX_BUDGET, color="#d62728", lw=1.4, ls="--",
                label="$N_{max}=10^8$ budget")
    axb.fill_between(sd, N_MAX_BUDGET * 0.999, 1e12, color="#d62728", alpha=0.06)
    axb.axvline(SD_STAR_GRID, color="k", lw=1.0, ls=":")
    axb.axvspan(0, SD_STAR_GRID, color="#2ca02c", alpha=0.07)
    axb.annotate("feasible region\n(21 rows, $\\sigma_\\delta\\leq 2.0$)",
                 xy=(1.0, 3e7), fontsize=8, color="#2ca02c")
    axb.annotate("$\\sigma_\\delta^*=2.003$ rad", xy=(SD_STAR_GRID, 3e8),
                 xytext=(SD_STAR_GRID - 0.9, 3e9), fontsize=8,
                 arrowprops=dict(arrowstyle="->", lw=0.8))
    axb.set_xlabel("$\\sigma_\\delta$ (erasure-phase error, rad)", fontsize=9)
    axb.set_ylabel("required trials $N_{req}$", fontsize=9)
    axb.set_ylim(1e5, 1e12)
    axb.set_title("(b) acquisition budget", fontsize=10)
    axb.legend(fontsize=8, loc="lower left")
    axb.grid(alpha=0.3, which="both")

    fig.suptitle("Section 7.11 erasure-phase-error budget (valid-POVM imperfect erasure, "
                 "post-evolution averaging): $\\sigma_\\delta^*=2.00$ rad", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT, dpi=200)
    plt.close(fig)
    print("wrote %s (rows=%d, feasible=%d, sd*=%.4f rad)"
          % (OUT, len(rows), N_FEASIBLE_EXPECTED, SD_STAR_GRID))
    return {"out": OUT, "rows": len(rows), "feasible": N_FEASIBLE_EXPECTED,
            "sd_star_grid": SD_STAR_GRID}


if __name__ == "__main__":
    import core
    out = main()
    raise SystemExit(0 if core.structural_ok(out) else 1)