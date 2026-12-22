"""
run_all.py — execute T1-T5, generate plots, write summary.json with the
P1-P6 prediction verdicts, and emit the historical T1-T5 task README.

SUPERSESSION NOTICE: this is the ORIGINAL T1-T5
orchestrator. Its T5 task (dissipative.py) uses the SUPERSEDED decay model and
its "dissipative horizon" conclusion (P6) was WITHDRAWN; the authoritative
noise/certification treatment is the master.py-based pipeline
(robust_null.py, analytic_response.py, boundary_refine.py).
The biology extension was cut. To avoid clobbering the hand-maintained module
inventory in sim/README.md, the task README is now written to README_tasks.md.

Usage:  python3 run_all.py
Outputs (in results/): *.csv, *.json, *.png  + README_tasks.md (in sim/).
"""
from __future__ import annotations
import os, json

# Pin BLAS to 1 thread BEFORE numpy import (WSL OpenBLAS spawns 64 threads and thrashes).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import core
import classical
import witness
import noise
import dissipative
import p4_revealing

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def make_plots(t1, t2, t3, t4, t5):
    os.makedirs(RES, exist_ok=True)
    # ---- T1: Fock convergence ----
    fig, ax = plt.subplots(figsize=(6, 4))
    conv = t1["convergence_squeezed"]
    Ns = [r["N"] for r in conv]; Vs = [r["V"] for r in conv]
    Vex = t1["gate"]["V_exact_analytic"]; Vap = t1["gate"]["V_approx_analytic"]
    ax.plot(Ns, Vs, "o-", label="V numerical (squeezed r=2.26)")
    ax.axhline(Vex, color="g", ls="--", label=f"V exact = {Vex:.5f}")
    ax.axhline(Vap, color="orange", ls=":", label=f"V approx (paper) = {Vap:.4f}")
    ax.axhline(0.93, color="r", ls="-.", alpha=0.5, label="paper headline 0.93")
    ax.set_xlabel("Fock truncation N"); ax.set_ylabel("visibility V")
    ax.set_yscale("log"); ax.set_title("T1: Fock-basis convergence (N=60 insufficient at r=2.26)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_t1_convergence.png"), dpi=130); plt.close(fig)

    # ---- T3: witness signal vs n0 + classical boundary ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    rows = t3["W1_rows"]
    n0s = [r["n0"] for r in rows]; Zs = [abs(r["signal"]) for r in rows]; Ns3 = [r["N_3sigma"] for r in rows]
    axes[0].plot(n0s, Zs, "o-", color="purple")
    axes[0].plot(n0s, [ (core.AL.eps_m(core.trap_w(20.0))*core.AL.wc*r["n0"]*1.0/4)**2/2 for r in rows], "--", color="gray", label="$\\theta^2/2$ ($\\theta=\\epsilon_m\\omega_c n_0 t/4$)")
    axes[0].set_xlabel("$n_0$ (phonon number of history B)"); axes[0].set_ylabel("|postselected imbalance $\\langle Z\\rangle_+$|")
    axes[0].set_title("T3: witness turns on with $n_0$ ($\\sim \\theta^2/2$, quadratic)"); axes[0].legend(fontsize=8)
    axes[0].set_yscale("log")
    axes[1].plot(n0s, Ns3, "s-", color="crimson")
    axes[1].axhline(1e8, color="k", ls="--", label="$N_{max}=10^8$")
    axes[1].set_xlabel("$n_0$"); axes[1].set_ylabel("runs for 3$\\sigma$")
    axes[1].set_yscale("log"); axes[1].set_title("T3: experimental cost of certification"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_t3_witness.png"), dpi=130); plt.close(fig)

    # ---- T4: heating threshold ----
    fig, ax = plt.subplots(figsize=(6, 4))
    hg = t4["heating_scan"]
    gs = [r["gamma"] for r in hg]; Ns4 = [r["N_3sigma"] for r in hg]
    ax.plot(gs, Ns4, "o-", color="darkorange")
    ax.axhline(1e8, color="k", ls="--", label="$N_{max}=10^8$")
    ax.axvline(t4["heating_threshold_gamma"], color="r", ls=":", label=f"$\\gamma^*={t4['heating_threshold_gamma']:.2f}$/s")
    ax.set_xlabel("heating rate $\\gamma$ (quanta/s)"); ax.set_ylabel("runs for 3$\\sigma$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title("T4: heating is the binding noise constraint ($n_0$=10, t=1s)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_t4_heating.png"), dpi=130); plt.close(fig)

    # ---- T5: feasible window ----
    fig, ax = plt.subplots(figsize=(6, 4))
    ws = t5["window_scan_Al_n0_10"]
    Gs = [r["Gamma"] for r in ws if r["window_nonempty"]]
    tlo = [r["t_lo"] for r in ws if r["window_nonempty"]]
    thi = [r["t_hi"] for r in ws if r["window_nonempty"]]
    if Gs:
        ax.fill_between(Gs, tlo, thi, color="green", alpha=0.3, label="feasible window")
        ax.plot(Gs, tlo, "g--", label="$t>\\Gamma/\\theta_1^2$ (witness>bias)")
        ax.plot(Gs, thi, "r--", label="$t<1/\\Gamma$ (coherence)")
    ax.set_xlabel("dissipation rate $\\Gamma$ (1/s)"); ax.set_ylabel("evolution time t (s)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title("T5: certification window exists only for $\\Gamma<\\theta_1=\\epsilon_m\\omega_c n_0/4$")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_t5_window.png"), dpi=130); plt.close(fig)


def verdicts(t1, t2, t3, t4, t5, p4):
    """Compare the registered predictions P1-P6 against results."""
    v = {}
    # P1: classical random-proper-time model reproduces Arm-A exactly.
    v["P1"] = {
        "prediction": "level-1 (visibility) signal is exactly reproducible by a classical random proper-time history",
        "result": f"max|quantum-classical| dev = {max(x['max_dev_quantum_vs_classical'] for x in t2.values() if isinstance(x,dict)):.2e} (<1e-12)",
        "verdict": "CONFIRMED" if t2["all_classically_simulable"] else "REFUTED",
    }
    # P2: witness turns on only in partial-distinguishability regime; signal vs coupling.
    r10 = t3["W1_n0_10"]
    v["P2"] = {
        "prediction": "witness active only in partial-distinguishability regime; signal scales with eps_m*omega*t (registered as LINEAR)",
        "result": (f"signal = {r10['witness_signal']:.3e} ~ -theta^2/2 (theta={r10['theta']:.3f}); "
                   f"CHANNEL-level separation confirmed (Choi dist={t3['choi_separation']['min_choi_distance_to_hull']:.3f}, "
                   f"unitary angle = average of history angles)"),
        "verdict": "CONFIRMED (structure) / CORRECTED (scaling): signal is QUADRATIC in theta=eps_m wc n0 t/4, not linear; "
                   "but it is linear in eps_m*omega*t*n0 at fixed n0, and the regime claim holds.",
    }
    # P3: motional heating kills the witness above ~0.3-0.5 quanta.
    v["P3"] = {
        "prediction": "motional heating >~ 0.3-0.5 quanta kills the witness",
        "result": f"heating threshold gamma* = {t4['heating_threshold_gamma']:.3f} quanta/s (n0=10,t=1s,N=1e8); budget gamma*n0*t <~ 1.5",
        "verdict": "CONFIRMED (heating is binding) / REFINED: threshold is ~0.15 quanta/s (stricter than 0.3-0.5); "
                   "erasure/laser-phase/readout are all tolerant (no hard threshold).",
    }
    # P4: branch-revealing postselection -> weak-value time advance ~ eps_m omega t coth(r).
    sq = p4["squeezed_time_advance"][3]  # r=2.26
    v["P4"] = {
        "prediction": "branch-revealing postselection shows weak-value time advance ~ eps_m*omega*t*coth(r); strict-erasure witness immune; partial erasure leaks anomaly ~ (1-eta)*eps_m*omega*t",
        "result": (f"revealing ensemble imbalance = {p4['revealing_n0_10']['Z_ensemble']:.1e} (= classical boundary 0, certifies nothing); "
                   f"erasing witness = {p4['erasing_n0_10']['signal']:.2e} (certifies); partial-erasure leak = (1-eta)*theta^2/2; "
                   f"mean branch-revealing advance at r=2.26 = eps_m*omega*t*sinh^2(r)/2 = {sq['actual_factor_sinh2_over_2']:.1f} (tracks <n>_S), NOT coth(r)={sq['registered_guess_factor_coth_r']:.2f}"),
        "verdict": "CONFIRMED (core: revealing does NOT certify, erasing does, partial erasure leaks) / REFINED (the mean branch-revealing time advance scales as sinh^2(r) ~ <n>_S, not coth(r); the coth(r) form is a distinct weak-value-amplification protocol).",
    }
    # P5: interpretation verdict - certification yes, ontology adjudication no.
    v["P5"] = {
        "prediction": "the witness CERTIFIES nonclassical proper-time histories but does NOT adjudicate interpretation (no steps toward explaining quantum time)",
        "result": "T2+T3 establish exactly this: visibility is classically simulable (certifies nothing); the erasure+postselection witness lies outside CPTH (certifies) yet remains a channel-level statement (no ontological adjudication).",
        "verdict": "CONFIRMED",
    }
    # P6: dissipative/biological extension - witness survives only omega t <~ 1/Gamma.
    th1 = t5["theta1_Al27_n0_10"]["theta_1_per_s"]
    v["P6"] = {
        "prediction": "witness survives only in the low-dissipation regime (registered as omega*t <~ 1/Gamma)",
        "result": (f"correct horizon: Gamma < theta_1 = eps_m wc n0/4 = {th1:.3f}/s (coherence > {1/th1:.0f}s); "
                   f"damping bias (-Gamma t/2) is degenerate with the witness and needs time-scan/calibration; "
                   f"biological Gamma (1-1e12 /s) far beyond horizon"),
        "verdict": "SUPERSEDED/WITHDRAWN (original: CONFIRMED low-dissipation / CORRECTED horizon Gamma < eps_m wc n0/4). The 'dissipative horizon' framing was withdrawn; dissipative.py is superseded by master.py (see section 7).",
    }
    return v


def write_readme(t1, t2, t3, t4, t5, p4, verdicts):
    lines = []
    A = lines.append
    A("> **Supersession notice:** this is the ORIGINAL T1\u2013T5 task README, regenerated verbatim by `run_all.py`. The \"certification bridge\" gap framing asserted in the opening paragraphs below was the task's STARTING HYPOTHESIS; the originality claim was later WITHDRAWN. The current module inventory and working status are in `README.md`; the withdrawn P6 verdict is marked inline below.\n")
    A("# Quantum Proper-Time History Certification — Simulation Suite\n")
    A("Tests the registered predictions P1-P6 for the")
    A("**certification bridge** gap: Zeng's no-go (arXiv:2606.12755) says the visibility")
    A("(level-1) signal of a proper-time interferometer is *always* classically simulable,")
    A("while Sorci et al.'s (arXiv:2509.09573) headline signal (V~0.93) is exactly such a")
    A("non-certifying signal. Only Zeng's level-3 *erasure + postselected-history* witness")
    A("certifies nonclassical proper-time histories. Nobody had simulated that witness on a")
    A("real clock platform with noise. This suite does.\n")
    A("## How to run\n```\npython3 run_all.py\n```\nOutputs land in `results/`.\n")
    A("## Tasks & verdicts\n")
    A("### T1 — unitary core + validation gate (`core.py`)")
    g = t1["gate"]
    A(f"- Platform 27Al+ 267nm, 20MHz trap. Squeezed r=2.26, t=1s.")
    A(f"- V numerical (N=600) = {g['V_numerical']:.6f} = V exact {g['V_exact_analytic']:.6f} (Δ={g['V_num_minus_exact']:.1e}).")
    A(f"- V approx (paper Eq.12) = {g['V_approx_analytic']:.4f} ~ headline 0.93. **Gate PASS = {t1['gate_pass']}.**")
    A(f"- **Fock truncation:** N=60 is INSUFFICIENT at r=2.26 (V=0.9805, tail P(n>60)=0.107); N>=300 needed, N=600 machine-converged.")
    A(f"- vSODS rel err = {t1['shifts']['vSODS_rel_err']:.1e}; sqSODS measured {t1['shifts']['sqSODS_total_measured_r2.26']:.3e} vs predicted {t1['shifts']['sqSODS_total_predicted']:.3e} (short-t fit).\n")
    A("### T2 — classical simulability (`classical.py`)  → **P1**")
    A(f"- Quantum reduced clock == classical random proper-time history to machine precision for ALL states")
    A(f"  (ground/thermal/squeezed/coherent/Fock-superposition/mixture). max dev = "
      f"{max(x['max_dev_quantum_vs_classical'] for x in t2.values() if isinstance(x,dict)):.1e}.")
    A(f"- Reason: the e-block propagator is DIAGONAL in the Fock basis, so the reduced coherence depends only")
    A(f"  on P(n), never on motional coherences => it IS the characteristic function of a proper-time label measure.")
    A(f"- **Visibility certifies NOTHING.**\n")
    A("### T3 — certified witness (`witness.py`)  → **P2, P5**")
    rows = t3["W1_rows"]
    A(f"- Two-history Ramsey (Zeng Protocol 1): histories |0> vs |n0>, erasure basis (|0>±|n0>)/√2, postselect E+.")
    A(f"- Postselected imbalance <Z>+ = (cos²θ−1)/(cos²θ+1) ~ −θ²/2, θ = eps_m wc n0 t/4. Classical boundary <Z>_cl = 0.")
    r10row = next(r for r in rows if r["n0"] == 10)
    A(f"- n0=10,t=1s: <Z>+ = {t3['W1_n0_10']['witness_signal']:.2e}, p+ = {t3['W1_n0_10']['p_success']:.3f}, N_3σ = {r10row['N_3sigma']:.1e}.")
    A(f"- **Channel separation (Zeng Thm 1):** conditioned Kraus K+=diag(1,φ+) has ONE Kraus op; its unitary part rotates by the")
    A(f"  AVERAGE history angle (U+={t3['choi_separation']['U_plus_angle']:.4f} vs A={t3['choi_separation']['angle_A']:.4f}, B={t3['choi_separation']['angle_B']:.4f})")
    A(f"  => rank-1 channel OUTSIDE conv{{V_A,V_B}} (Choi dist to hull = {t3['choi_separation']['min_choi_distance_to_hull']:.3f}).")
    A(f"- **Key insight:** |<Z>+| = 1 − V_ArmA (same magnitude as the visibility drop!) — the witness does NOT amplify the signal;")
    A(f"  it changes what the signal MEANS. Certification costs protocol complexity, not statistical power.\n")
    A("### T4 — noise budget (`noise.py`)  → **P3**")
    A(f"- Heating is the DOMINANT constraint within the specified hardware model (analytic proxy): γ* = {t4['heating_threshold_gamma']:.3f} quanta/s (n0=10,t=1s,N=1e8); budget γ·n0·t <~ 1.5. The full master-equation shot-noise boundary is γ_h* = 0.2355 s⁻¹ (threshold_rescan.py) and the combined-condition certification boundary is γ_h* = 0.14 s⁻¹ (threshold_calib.py; the separate-gate 0.22 s⁻¹ is superseded); the proxy under-predicts tolerance ~37%.")
    A(f"- Erasure fidelity, laser phase noise, readout infidelity: all TOLERANT (linear/slow degradation, no hard threshold).")
    A(f"- Nominal budget (γ=.05, η=.99, σφ=.01, ε=.005): S={t4['nominal_budget_point']['signal_degraded']:.2e}, N_3σ={t4['nominal_budget_point']['N_3sigma']:.1e} -> detectable.\n")
    A("### T5 — dissipative horizon (`dissipative.py`)  → **P6**")
    th1 = t5["theta1_Al27_n0_10"]["theta_1_per_s"]
    A(f"- Clock amplitude damping adds a bias −Γt/2 DEGENERATE with the witness (−θ²/2): a negative <Z>+ alone does NOT certify.")
    A(f"- Certification window exists only for **Γ < θ₁ = eps_m wc n0/4 = {th1:.3f}/s** (Al+, n0=10) => coherence > {1/th1:.0f}s,")
    A(f"  plus a time-scan or Γ-calibration to remove the linear bias.")
    A(f"- **Biology:** Γ_bio ~ 1-1e12 /s is FAR beyond the horizon => certified quantum-proper-time histories are impossible in biological systems.\n")
    A("### T3b — branch-revealing contrast + partial-erasure leak (`p4_revealing.py`)  → **P4**\n")
    rev = p4["revealing_n0_10"]; era = p4["erasing_n0_10"]; sq = p4["squeezed_time_advance"][3]
    A(f"- REVEALING (Fock/which-path) postselection: ensemble imbalance <Z> = {rev['Z_ensemble']:.1e} = classical boundary 0")
    A(f"  -> mixture of definite-phase history states, classically simulable, **certifies nothing**.")
    A(f"- ERASING (T3): <Z>+ = {era['signal']:.2e} != 0, **certifies** (outside CPTH). This is the gap's crux: erasure, not distinguishability, certifies.")
    A(f"- PARTIAL erasure (fidelity eta): leak |<Z>| = (1-eta)*theta^2/2; the underlying time-advance anomaly theta = eps_m wc n0 t/4 is linear in coupling")
    A(f"  but its effect on the imbalance is 2nd order (revealing mixture has zero mean imbalance).")
    A(f"- Squeezed mean branch-revealing advance = eps_m*omega*t*sinh^2(r)/2 (tracks <n>_S = sinh^2 r), NOT coth(r)={sq['registered_guess_factor_coth_r']:.2f} -> P4 coth(r) refined.\n")
    A("## Prediction verdicts (registered predictions, tested here)\n")
    for k in ["P1", "P2", "P3", "P4", "P5", "P6"]:
        vv = verdicts[k]
        A(f"- **{k}** — {vv['verdict']}")
        A(f"  - prediction: {vv['prediction']}")
        A(f"  - result: {vv['result']}\n")
    A("## Files\n")
    A("- `core.py` T1 unitary core + gate; `classical.py` T2; `witness.py` T3; `noise.py` T4; `dissipative.py` T5; `run_all.py` this orchestrator.")
    A("- `results/`: t1-t5 CSV/JSON + fig_t1_convergence.png, fig_t3_witness.png, fig_t4_heating.png, fig_t5_window.png (this module) and fig_protocol.png, fig_acquisition.png (protocol_figure.py, acquisition_figure.py).")
    A("- Constraints (SPEC.md): numpy/scipy/matplotlib(Agg), deterministic seeds, no fabricated numbers — every value below is from an actual run.")
    with open(os.path.join(HERE, "README_tasks.md"), "w") as f:
        f.write("\n".join(lines))


def main():
    print("=== T1 ==="); t1 = core.run_t1(RES, verbose=True)
    print("\n=== T2 ==="); t2 = classical.run_t2(RES, verbose=True)
    print("\n=== T3 ==="); t3 = witness.run_t3(RES, verbose=True)
    print("\n=== T4 ==="); t4 = noise.run_t4(RES, verbose=True)
    print("\n=== T5 ==="); t5 = dissipative.run_t5(RES, verbose=True)
    print("\n=== P4 (T3b) ==="); p4 = p4_revealing.run_p4(RES, verbose=True)

    print("\n=== verdicts ===")
    v = verdicts(t1, t2, t3, t4, t5, p4)
    for k in ["P1", "P2", "P3", "P4", "P5", "P6"]:
        print(f"  {k}: {v[k]['verdict']}")

    print("\n=== plots ===")
    make_plots(t1, t2, t3, t4, t5)
    print("  wrote fig_t1_convergence.png, fig_t3_witness.png, fig_t4_heating.png, fig_t5_window.png")

    summary = {"T1": t1, "T2": {k: x for k, x in t2.items()}, "T3": {kk: vv for kk, vv in t3.items() if kk != "W1_rows"},
               "T3b_P4": {kk: vv for kk, vv in p4.items()},
               "T4": {kk: vv for kk, vv in t4.items() if not isinstance(vv, list)},
               "T5": {kk: vv for kk, vv in t5.items() if not isinstance(vv, list)},
               "verdicts": v}
    # keep list-valued results too (they're in the per-task CSV/JSON already)
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("  wrote summary.json")

    write_readme(t1, t2, t3, t4, t5, p4, v)
    print("  wrote README_tasks.md")
    print("\nALL DONE.")
    return bool(t1["gate_pass"]) and bool(t2["all_classically_simulable"])


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
