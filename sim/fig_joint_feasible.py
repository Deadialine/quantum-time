"""
fig_joint_feasible.py -- Figure 3 (section 7.9.1): the joint feasibility set of the
108-cell corrected NIST/Sorci scan (results/nist_joint_scan_corrected.csv).

Reads ONLY the persisted artifact; hard-coded anchors + row-count assertions guard
against reading a stale or wrong-shaped file. One panel per mode; rows are the 12
(n0, t) cells, columns are the three scanned heating regimes (gamma_h = 0 optimistic,
0.05 window, and the mode-specific measured rate from Chen et al. PRL 118, 053002 (the Sorci-reference
rate is ASSUMED, not measured; its measured column therefore duplicates the window column):
2.7 MHz COM -> 10 /s, 4.8 MHz STR -> 1 /s, Sorci-ref 20 MHz -> 0.05 /s).

Cell color = log10(margin), margin = resid / sig3 with resid = sep - cal_hw and
sig3 = 3*sqrt(1/(N_MAX*pq)); a cell is feasible iff margin >= 1 (the combined
condition S - b_cal > 3 sigma_stat re-expressed as a shot-count budget). Cells with
resid <= 0 (signal below the calibration floor) are rendered neutral gray and are
never feasible. Feasible cells (margin >= 1) carry a black star marker.

Deterministic; writes results/fig_joint_feasible.png only.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SRC = os.path.join(RESULTS, "nist_joint_scan_corrected.csv")
OUT = os.path.join(RESULTS, "fig_joint_feasible.png")

N_ROWS_EXPECTED = 108
N_FEASIBLE_EXPECTED = 27
MODE_ORDER = ["NIST-COM-2.7MHz", "NIST-STR-4.8MHz", "Sorci-ref-20MHz"]
# regime -> gamma_h as scanned (the 'measured' rate differs per mode)
MEASURED_GH = {"NIST-COM-2.7MHz": 10.0, "NIST-STR-4.8MHz": 1.0,
               "Sorci-ref-20MHz": 0.05}
N0S = [10, 23, 50]
TS = [1.0, 2.0, 5.0, 10.0]


def load_rows():
    with open(SRC, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == N_ROWS_EXPECTED, \
        "expected %d rows, got %d (stale or wrong artifact?)" % (N_ROWS_EXPECTED, len(rows))
    n_fe = sum(1 for r in rows if r["combined_ok"] == "True")
    assert n_fe == N_FEASIBLE_EXPECTED, \
        "expected %d feasible rows, got %d" % (N_FEASIBLE_EXPECTED, n_fe)
    modes = sorted(set(r["mode"] for r in rows))
    assert modes == sorted(MODE_ORDER), "unexpected mode set: %s" % modes
    return rows


def cell_margin(r):
    """margin = resid/sig3; resid<=0 or non-finite -> None (infeasible/gray)."""
    resid = float(r["resid"])
    sig3 = float(r["sig3"])
    if not (resid > 0.0) or not np.isfinite(sig3) or sig3 <= 0.0:
        return None
    return resid / sig3


def main():
    rows = load_rows()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 6.2), sharey=True)
    vmax = 4.0  # clip log10(margin) color scale at 1e4
    for ax, mode in zip(axes, MODE_ORDER):
        gh_meas = MEASURED_GH[mode]
        cols = [("optimistic_gh0", 0.0), ("window_gh0.05", 0.05),
                ("measured", gh_meas)]
        # index rows by (regime, n0, t)
        idx = {(r["regime"], int(r["n0"]), float(r["t"])): r for r in rows
               if r["mode"] == mode}
        assert len(idx) == 36, "mode %s: expected 36 rows, got %d" % (mode, len(idx))
        M = np.full((len(N0S) * len(TS), len(cols)), np.nan)
        feas = np.zeros(M.shape, dtype=bool)
        for i, n0 in enumerate(N0S):
            for j, t in enumerate(TS):
                row_i = i * len(TS) + j
                for c, (reg, gh) in enumerate(cols):
                    r = idx.get((reg, n0, t))
                    if r is None:
                        continue
                    m = cell_margin(r)
                    if m is not None:
                        M[row_i, c] = min(np.log10(m), vmax)
                        feas[row_i, c] = bool(r["combined_ok"] == "True")
        cmap = plt.get_cmap("RdYlGn")
        cmap.set_bad(color="#d9d9d9")  # resid<=0 / unscanned -> neutral gray
        masked = np.ma.masked_invalid(M)
        im = ax.imshow(masked, cmap=cmap, vmin=-2.0, vmax=vmax, aspect="auto")
        # feasible markers
        fi, ci = np.where(feas)
        if fi.size:
            ax.scatter(ci, fi, marker="*", s=90, color="black", zorder=5,
                       label="feasible (%d)" % fi.size)
            ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
        ax.set_xticks(range(len(cols)))
        meas_lab = ("$\\gamma_h=%g$\nmeasured (assumed)" % gh_meas
                    if abs(gh_meas - 0.05) < 1e-12
                    else "$\\gamma_h=%g$\nmeasured" % gh_meas)
        ax.set_xticklabels(["$\\gamma_h=0$\noptimistic", "$\\gamma_h=0.05$\nwindow",
                            meas_lab], fontsize=8)
        ax.set_title(mode, fontsize=10)
        if mode == MODE_ORDER[0]:
            ax.set_yticks(range(len(N0S) * len(TS)))
            ax.set_yticklabels(["$n_0=%d$, $t=%g$ s" % (n0, t)
                                for n0 in N0S for t in TS], fontsize=7.5)
            ax.set_ylabel("(initial phonon number, interrogation)", fontsize=9)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("$\\log_{10}$(margin), margin $=$ resid$/3\\sigma$", fontsize=8)
    fig.suptitle("Section 7.9.1 joint feasibility set (108-cell corrected scan): "
                 "feasible iff margin $\\geq 1$ "
                 "(combined condition $S-b_{cal}>3\\sigma_{stat}$)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT, dpi=200)
    plt.close(fig)
    print("wrote %s (rows=%d, feasible=%d)" % (OUT, len(rows), N_FEASIBLE_EXPECTED))
    return {"out": OUT, "rows": len(rows), "feasible": N_FEASIBLE_EXPECTED}


if __name__ == "__main__":
    import core
    out = main()
    raise SystemExit(0 if core.structural_ok(out) else 1)