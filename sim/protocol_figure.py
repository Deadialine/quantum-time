"""
protocol_figure.py — the manuscript protocol figure (reviewer deliverable).

Panel (a): schematic of the proper-time-history certification protocol.
  A 27Al+ clock qubit (|g>,|e>) and the trap motion (|n0>) are prepared; a
  proper-time coupling imprints the time-dilation phase theta ~ eps_m * n0
  between clock and motion; an intermediate Ramsey pi/2 pulse R recombines the
  two proper-time histories; the motion is erased onto |E_z> = (|0> +- |n0>)/sqrt(2);
  bright/dark postselection + a clock-z measurement yields the witness <Z>.

Panel (b): the certification boundary — separation |<Z>_q - W_cl| vs motional
  heating rate gamma_h (from results/threshold_calib.json).  Under the COMBINED
  condition the quantum point is certified only where sep > cal_halfw + 3 sigma
  (sigma = 1/sqrt(N_max p_+)): it must clear the calibration-widened classical
  null by 3 sigma.  Certified region: gamma_h <= gamma_h* (0.14 on the grid).

Every plotted number is read from a persisted results file; nothing fabricated.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import json
import numpy as np
import core
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def panel_protocol(ax):
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    y_clk, y_mot = 4.6, 1.6
    # wire lines
    ax.plot([1.0, 10.0], [y_clk, y_clk], color="#333333", lw=1.3)
    ax.plot([1.0, 10.0], [y_mot, y_mot], color="#333333", lw=1.3)
    ax.text(0.55, y_clk, "clock\n$27$Al$^+$\n$|g\\rangle,|e\\rangle$",
            ha="center", va="center", fontsize=8.5)
    ax.text(0.55, y_mot, "motion\n(trap)\n$|n_0\\rangle$",
            ha="center", va="center", fontsize=8.5)

    # proper-time coupling (entangling) block
    x0, x1 = 2.2, 5.2
    ax.add_patch(plt.Rectangle((x0, y_mot - 0.62), x1 - x0, (y_clk - y_mot) + 1.24,
                               fill=True, facecolor="#eef3fb", edgecolor="#7fa8d9", lw=1.0))
    ax.plot([x0, x0], [y_mot, y_clk], color="#7fa8d9", lw=1.0)
    ax.plot([x1, x1], [y_mot, y_clk], color="#7fa8d9", lw=1.0)
    ax.text((x0 + x1) / 2, y_clk + 1.0, "proper-time coupling\n$\\theta\\propto\\,\\epsilon_m\\,n_0$",
            ha="center", va="bottom", fontsize=8.5, color="#2c5f9e")

    # Ramsey pi/2 pulse on the clock inside the coupling
    xm = (x0 + x1) / 2
    ax.add_patch(plt.Rectangle((xm - 0.28, y_clk - 0.30), 0.56, 0.60,
                               fill=True, facecolor="#f6d7a7", edgecolor="#c8933a", lw=1.0))
    ax.text(xm, y_clk, "$R$", ha="center", va="center", fontsize=10, color="#7a5410")

    # erasure measurement on the motion
    xe = 6.9
    ax.plot([xe - 0.45, xe + 0.45], [y_mot, y_mot], color="#4a8a4a", lw=2.2)
    ax.add_patch(plt.Rectangle((xe - 0.45, y_mot - 0.42), 0.9, 0.42,
                               fill=False, edgecolor="#4a8a4a", lw=1.2))
    ax.text(xe, y_mot - 0.85, "motional erasure\n$|E_\\pm\\rangle=\\frac{|0\\rangle\\pm|n_0\\rangle}{\\sqrt{2}}$",
            ha="center", va="top", fontsize=8.0, color="#2f6b2f")

    # postselection + clock measurement
    xp = 8.6
    ax.add_patch(plt.Rectangle((xp - 0.5, y_clk - 0.34), 1.0, 0.68,
                               fill=True, facecolor="#f2c4c4", edgecolor="#b04a4a", lw=1.0))
    ax.text(xp, y_clk, "bright /\ndark", ha="center", va="center", fontsize=8.0, color="#8a2f2f")
    ax.text(xp + 0.95, y_clk, "$\\langle Z\\rangle$", ha="left", va="center", fontsize=11, color="#333333")

    # history labels
    ax.text(3.7, y_mot + 0.55, "older history  $|n_0\\rangle$  (red-shifted)",
            ha="center", fontsize=7.8, color="#a04040")
    ax.text(3.7, y_mot - 1.55, "younger history  $|0\\rangle$  (blue-shifted)",
            ha="center", fontsize=7.8, color="#3a5fa0")

    ax.set_title("(a) Proper-time-history certification protocol", fontsize=10)


def panel_certification(ax):
    with open(os.path.join(RESULTS, "threshold_calib.json")) as f:
        tc = json.load(f)
    rows = tc["rows"]
    gh = np.array([r["gh"] for r in rows])
    sep = np.array([r["sep"] for r in rows])
    n3 = np.array([r["n3"] for r in rows])
    cal_hw = tc["cal_halfw"]
    gh_star = tc["gh_star"]

    ax.plot(gh, sep, "o-", color="#2c5f9e", ms=4, lw=1.4, label="separation $|\\langle Z\\rangle_q-W_{cl}|$")
    ax.axhline(cal_hw, color="#c8933a", ls="--", lw=1.2,
               label=f"Gamma-calibration half-width {cal_hw:.2e}")
    pq = np.array([r["pq"] for r in rows])
    nmax = tc["Nmax"]
    sep_min = np.sqrt(9.0 / (nmax * pq))
    ax.plot(gh, sep_min, "--", color="#7a5fa0", lw=1.4,
            label=f"shot-noise min. sep. (N={nmax:.0e})")
    ax.plot(gh, cal_hw + sep_min, "--", color="#b04a4a", lw=1.6,
            label="combined threshold $b_{cal}+3\\sigma$")
    ax.axhline(0, color="0.8", lw=0.5)
    ax.axvline(gh_star, color="#b04a4a", ls=":", lw=1.4)
    ax.text(gh_star + 0.004, ax.get_ylim()[1] * 0.5 if ax.get_ylim()[1] > 0 else 1.6e-3,
            f"$\\gamma_h^*={gh_star}$ s$^{{-1}}$", fontsize=9, color="#8a2f2f", va="center")
    ax.fill_betweenx([0, max(sep) * 1.15], gh_star, gh.max() + 0.01, color="#b04a4a", alpha=0.06)
    ax.text((gh_star + gh.max()) / 2, max(sep) * 0.55, "not\ncertified", ha="center",
            fontsize=8.5, color="#8a2f2f")
    ax.text((gh.min() + gh_star) / 2, max(sep) * 0.55, "certified\n(combined cond.)",
            ha="center", fontsize=8.5, color="#2f6b2f")

    ax.set_xlabel("motional heating rate $\\gamma_h$ (s$^{-1}$)")
    ax.set_ylabel("quantum–classical separation")
    ax.set_title("(b) Calibration-robust certification boundary", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right")
    ax.set_xlim(gh.min() - 0.01, gh.max() + 0.01)
    ax.set_ylim(0, max(sep) * 1.2)
    ax.grid(alpha=0.25)


def run():
    os.makedirs(RESULTS, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    panel_protocol(axes[0])
    panel_certification(axes[1])
    fig.tight_layout()
    out = os.path.join(RESULTS, "fig_protocol.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    out = run()
    raise SystemExit(0 if core.structural_ok(out) else 1)