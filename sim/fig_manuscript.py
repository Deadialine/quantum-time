"""
fig_manuscript.py -- the four manuscript figures.

Every plotted number is read from a committed persisted artifact under
sim/results/; nothing is fabricated and nothing is recomputed. Four figures:

  fig_instrument.png        protocol schematic (instrument/model role); the
                            panel is reused verbatim from protocol_figure.py
                            (only the standalone title is adjusted). The
                            boundary panel of that module predates the current
                            certificate and is NOT reproduced here.
  fig_heating_boundary.png  certified margin vs motional heating rate:
                            (a) refined edge, results/boundary_refine.csv
                            (195 data rows: 8 skipped, 187 evaluated,
                            2 certifiable); (b) coarse declared-grid optima
                            from results/analytic_response.json (opt_best,
                            8 points), with the measured Chen et al. rates.
  fig_nist_resources.png    the 8 certifiable cells of
                            results/robust_null.csv (108 rows, 8 feas_cert,
                            all at gamma_h = 0) vs total acquisition time.
  fig_cooling_tradeoff.png  results/cooling_model.csv (64 rows, 1 feas_cert):
                            (a) certified margin vs cooling rate at the four
                            reference cells with no-cooling baselines;
                            (b) measured coherence decay rate vs cooling rate.

The older figures fig_protocol / fig_acquisition / fig_joint_feasible /
fig_phase_noise were produced under the superseded combined criterion
(S - b_cal > 3 sigma) and are not referenced from the manuscript.

Deterministic; writes only the four PNGs above.
"""

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import csv
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

import protocol_figure

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

# Row-count contracts guarding against stale artifacts (pattern follows
# fig_joint_feasible.py).
N_BOUNDARY_ROWS = 195
N_BOUNDARY_SKIPPED = 8
N_BOUNDARY_FEAS = 2
N_OPT_BEST = 8
N_ROBUST_ROWS = 108
N_ROBUST_FEAS = 8
N_COOLING_ROWS = 64
N_COOLING_FEAS = 1

CHEN_STR = 1.0      # s^-1, measured stretch rate (Chen et al., PRL 118, 053002)
CHEN_COM = 10.0     # s^-1, measured centre-of-mass rate (same source)
YEAR_S = 3.156e7    # s, reference line in the resource figure


def _rows(name):
    with open(os.path.join(RESULTS, name), newline="") as f:
        return list(csv.DictReader(f))


def fig_instrument():
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    protocol_figure.panel_protocol(ax)
    ax.set_title("Proper-time-history certification protocol (schematic)",
                 fontsize=10)
    fig.tight_layout()
    out = os.path.join(RESULTS, "fig_instrument.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_heating_boundary():
    rows = _rows("boundary_refine.csv")
    assert len(rows) == N_BOUNDARY_ROWS, len(rows)
    ev = [r for r in rows if r["skipped"] != "True"]
    assert len(rows) - len(ev) == N_BOUNDARY_SKIPPED
    feas = [r for r in ev if r["feas_cert"] == "True"]
    assert len(feas) == N_BOUNDARY_FEAS
    with open(os.path.join(RESULTS, "analytic_response.json")) as f:
        opt = json.load(f)["opt_best"]
    assert len(opt) == N_OPT_BEST

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

    # (a) refined edge: certified margin vs gamma_h on the harmonised grid
    ax = axes[0]
    gh = np.array([float(r["gh"]) for r in ev])
    gap = np.array([float(r["gap_worst"]) for r in ev])
    isf = np.array([r["feas_cert"] == "True" for r in ev])
    ax.scatter(gh[~isf], gap[~isf], s=13, c="#9e9e9e", label="not certified")
    ax.scatter(gh[isf], gap[isf], s=70, c="#1a7f37", marker="*",
               edgecolors="k", linewidths=0.4, label="certified")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.axvspan(0.02, 0.0225, color="#1a7f37", alpha=0.13)
    ax.annotate("refined bracket\n$[0.02,\\,0.0225]\\,\\mathrm{s^{-1}}$",
                xy=(0.02125, gap.max()), xytext=(14, 2),
                textcoords="offset points", va="top", fontsize=8)
    ax.set_xlim(0.018, 0.052)
    ax.set_xlabel("motional heating rate $\\gamma_h$ ($\\mathrm{s^{-1}}$)")
    ax.set_ylabel("worst-case certified margin")
    ax.legend(fontsize=8, loc="best")
    ax.set_title("(a) Refined edge: certified margin vs $\\gamma_h$")

    # (b) coarse declared grid: optimised margin per gamma_h (gamma_h = 0
    # cannot sit on a log axis, so it is annotated at the left edge)
    ax = axes[1]
    gh2 = [r["gh"] for r in opt if r["gh"] > 0]
    sm = [r["S_max"] for r in opt if r["gh"] > 0]
    fc = [r["feasible_any"] for r in opt if r["gh"] > 0]
    ax.plot(gh2, sm, "o--", ms=5, lw=0.9, color="#555555")
    for g, s, f_ in zip(gh2, sm, fc):
        ax.scatter([g], [s], s=60,
                   c="#1a7f37" if f_ else "#b0b0b0",
                   marker="*" if f_ else "o", edgecolors="k", linewidths=0.4)
    lo = min(sm) * 1.12
    hi = max(sm) * 2.0
    ax.set_ylim(lo, hi)
    ax.text(0.0092, hi * 0.95, "$\\gamma_h=0$: $S_{\\max}=0.583$\n(certified)",
            fontsize=8, color="#1a7f37", va="top")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.axvline(CHEN_STR, color="#d62728", ls=":", lw=1.0)
    ax.axvline(CHEN_COM, color="#d62728", ls=":", lw=1.0)
    ax.annotate("measured STR\n$1\\,\\mathrm{s^{-1}}$", xy=(CHEN_STR, hi * 0.62),
                fontsize=7.5, color="#d62728", ha="center", va="top")
    ax.annotate("measured COM\n$10\\,\\mathrm{s^{-1}}$", xy=(CHEN_COM, hi * 0.62),
                fontsize=7.5, color="#d62728", ha="center", va="top")
    ax.set_xscale("log")
    ax.set_xlim(0.008, 30.0)
    ax.set_xlabel("motional heating rate $\\gamma_h$ ($\\mathrm{s^{-1}}$)")
    ax.set_ylabel("optimised margin $S_{\\max}$")
    ax.set_title("(b) Coarse declared grid (optimum per $\\gamma_h$)")

    fig.tight_layout()
    out = os.path.join(RESULTS, "fig_heating_boundary.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_nist_resources():
    rows = _rows("robust_null.csv")
    assert len(rows) == N_ROBUST_ROWS
    feas = [r for r in rows if r["feas_cert"] == "True"]
    assert len(feas) == N_ROBUST_FEAS
    modes = ["NIST-COM-2.7MHz", "NIST-STR-4.8MHz", "Sorci-ref-20MHz"]
    labels = ["COM 2.7 MHz", "STR 4.8 MHz", "Sorci ref. 20 MHz"]
    colors = {"NIST-COM-2.7MHz": "#d62728", "NIST-STR-4.8MHz": "#1f77b4",
              "Sorci-ref-20MHz": "#1a7f37"}
    ypos = {m: i for i, m in enumerate(modes)}
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    for m in modes:
        sel = sorted((r for r in feas if r["mode"] == m),
                     key=lambda r: float(r["T_total_s"]))
        for i, r in enumerate(sel):
            T = float(r["T_total_s"])
            dy = 7 if i % 2 == 0 else -18
            ax.scatter([T], [ypos[m]], s=64, c=colors[m], edgecolors="k",
                       linewidths=0.4, zorder=3)
            ax.annotate("$(n_0,t)=(" + r["n0"] + "," + r["t"] + ")$ s\n"
                        "$N_{\\rm req}=" + r["n_req_cert"] + "$",
                        (T, ypos[m]), textcoords="offset points",
                        xytext=(7, dy), fontsize=7)
    ax.set_yticks(list(ypos.values()))
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.7, 2.7)
    ax.set_xscale("log")
    ax.set_xlim(3e2, 3e8)
    ax.set_xlabel("total acquisition time $T$ (s)")
    ax.axvline(YEAR_S, color="k", ls=":", lw=1.0)
    ax.annotate("1 yr", (YEAR_S, 2.5), fontsize=8, ha="left", va="top")
    ax.set_title("Certified cells on the documented NIST/Sorci modes\n"
                 "(all at ideal heating $\\gamma_h=0$; other 100 rows denied)")
    fig.tight_layout()
    out = os.path.join(RESULTS, "fig_nist_resources.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_cooling_tradeoff():
    rows = _rows("cooling_model.csv")
    assert len(rows) == N_COOLING_ROWS
    feas = [r for r in rows if r["feas_cert"] == "True"]
    assert len(feas) == N_COOLING_FEAS
    # the single certified row is the no-cooling baseline of the certifiable cell
    assert feas[0]["gamma_h"] == "0.02" and feas[0]["t"] == "2.0"
    assert float(feas[0]["gamma_c"]) == 0.0
    refs = [("0.02", "1.0"), ("0.02", "2.0"), ("0.045", "1.0"), ("0.045", "2.0")]
    colors = {"0.02|1.0": "#1f77b4", "0.02|2.0": "#1a7f37",
              "0.045|1.0": "#d62728", "0.045|2.0": "#9467bd"}
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

    # (a) certified margin vs cooling rate
    ax = axes[0]
    for gh, t in refs:
        sel = [r for r in rows if r["gamma_h"] == gh and r["t"] == t]
        base = [r for r in sel if float(r["gamma_c"]) == 0.0]
        cool = sorted((r for r in sel if float(r["gamma_c"]) > 0.0),
                      key=lambda r: (float(r["gamma_c"]), float(r["nbar"])))
        c = colors[gh + "|" + t]
        lab = "$\\gamma_h=" + gh + "\\,\\mathrm{s^{-1}}$, $t=" + t + "\\,\\mathrm{s}$"
        assert len(base) == 1
        ax.plot([0.016], [float(base[0]["gap_worst"])], marker="s", ms=9,
                mfc="none", mec=c, mew=1.4, zorder=4)
        ax.plot([float(r["gamma_c"]) for r in cool],
                [float(r["gap_worst"]) for r in cool],
                "o-", ms=3.5, lw=0.8, color=c, label=lab, zorder=3)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(0.014, 0.75)
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5])
    ax.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.5"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("cooling rate $\\gamma_c$ ($\\mathrm{s^{-1}}$); "
                  "open square = no cooling")
    ax.set_ylabel("worst-case certified margin")
    ax.legend(fontsize=7.5, loc="best")
    ax.set_title("(a) Margin vs cooling: in-hold cooling never extends the window")

    # (b) coherence cost of damping
    ax = axes[1]
    n0 = 50
    gcl = np.geomspace(0.02, 0.5, 50)
    ax.plot(gcl, gcl * n0 / 2.0, "--", color="k", lw=0.9,
            label="$\\gamma_c n_0/2$ (damping only)")
    for gh, t in refs:
        sel = sorted((r for r in rows if r["gamma_h"] == gh and r["t"] == t
                      and float(r["gamma_c"]) > 0.0),
                     key=lambda r: (float(r["gamma_c"]), float(r["nbar"])))
        ax.plot([float(r["gamma_c"]) for r in sel],
                [float(r["coh_decay_rate_measured"]) for r in sel],
                "o-", ms=3.5, lw=0.8, color=colors[gh + "|" + t])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.014, 0.75)
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5])
    ax.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.5"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("cooling rate $\\gamma_c$ ($\\mathrm{s^{-1}}$)")
    ax.set_ylabel("measured coherence decay rate ($\\mathrm{s^{-1}}$)")
    ax.legend(fontsize=8, loc="best")
    ax.set_title("(b) Coherence cost of damping ($n_0=50$)")

    fig.tight_layout()
    out = os.path.join(RESULTS, "fig_cooling_tradeoff.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    outs = [fig_instrument(), fig_heating_boundary(),
            fig_nist_resources(), fig_cooling_tradeoff()]
    for o in outs:
        print("wrote", o, os.path.getsize(o), "bytes")
    print("FIG_MANUSCRIPT_OK")


if __name__ == "__main__":
    main()