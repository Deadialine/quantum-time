#!/usr/bin/env python3
"""M2 exact restricted-null theorem for the population-filter instrument.

CLAIM (scalar level, EXACT).  For the population-filter instrument -- clock
qubit prepared in (|g>+|e>)/sqrt2, motional history superposition
(|0>+|n0>)/sqrt2, motion-conditional proper-time phase
H = -(2n+1)*beta_dot |e><e|, heating gamma_h on (a, a^dag), clock decay
Gamma on sigma_-, erasure POVM {P_+, P_-} on the motion (|E_pm> = (|0> +/-
|n0>)/sqrt2), clock readout {|e><e|, |g><g|} -- consider the RESTRICTED
classical set of proper-time-history models in which the motional state of
each clock branch is a FOCK-DIAGONAL mixture and the two branches share the
SAME heating and decay channels (branch-independent motion).  This is an
explicit restriction defining the excluded set: product-state preparation
alone does NOT imply diagonal motion.  For every model in the set the
postselected imbalance equals

    Z_cl = exp(-Gamma t) - 1   exactly,

independently of the motional distribution, the heating rate, n0 and t, and
for any initial clock-population imbalance delta (rho_ee0 = (1/2+delta) rho_m):

    Z_cl(delta) = exp(-Gamma t) - 1 + 2 delta exp(-Gamma t)   exactly.

PROOF (exact factorisation; verified numerically below).  The heating
superoperator L_h = I_clock (x) L_m and the decay superoperator
L_d = L_c (x) I_m act on different tensor factors, so [L_h, L_d] = 0 and
rho(t) = D_t H_t rho0 exactly -- there is NO physical heating-decay
hull; any residual seen at finite timestep is integrator error that shrinks
with dt refinement (checked in G2 below).  With rho0 = rho_c (x) rho_m and
rho_m Fock-diagonal,
    rho_ee(t) = (1/2+delta) e^{-Gamma t} H_t[rho_m],
    rho_gg(t) = [(1/2-delta) + (1-e^{-Gamma t})(1/2+delta)] H_t[rho_m].
The UNNORMALISED weights w_e = A_e+B_e and w_g = A_g+B_g differ under decay,
but the NORMALISED motional distributions rho_mm/w_m of the two blocks are
identical (both equal H_t[rho_m]/W(t)), so in
    Z_+ = (S_e - S_g)/p_+,  S_m = (A_m+B_m+2 Re C_m)/2,  C_m = 0 here,
all weight dependence cancels and Z_cl = Wcl + 2 delta e^{-Gamma t} exactly.
The only remaining classical freedom that moves Wcl is an imperfect Gamma
calibration (+-dG), which is exactly the scan's cal_halfw band.  A classical
model with branch-CORRELATED motion would change the instrument's input
state and is not an admissible model of it at all.

SIGNAL (exact decomposition).  For the quantum run the proper-time signal is
NOT C_e - C_g alone; a normalisation term cancels its decay background:
    Z_q - Wcl = [Re(C_e - C_g) - Wcl * Re(C_e + C_g)] / p_+      (exact).
Consequently the no-conditional-phase (phase-off, participation -> 0) control
equals the null EXACTLY at every Gamma: with beta_dot = 0 one has
C_e = e^{-Gamma t} kappa/2 and C_g = (2-e^{-Gamma t}) kappa/2, so
Re(C_e-C_g) = Wcl * Re(C_e+C_g) and the bracket vanishes identically.

CHECKS (every gate self-gated; numerical error separated from physical
uncertainty).  G1 block identity p_+ = S_e+S_g, Z_+ = (S_e-S_g)/p_+ from the
persisted density matrix (machine precision).  G2 classical-null convergence:
|Z_cl - Wcl| at dt in {0.02, 0.01, 0.005} on the decayed cells; the residual
must SHRINK with refinement and fall below 1e-11 at dt=0.005 (integrator
error, not physics).  G3 exact signal decomposition above, gated at
 dt=0.005 (< 1e-11) because the identities are exact only for the exact
solution and the RK4 state breaks the D_t H_t factorisation at the
integrator-error scale (dt=0.02 value kept as diagnostic), plus classical-run
block diagonality |C_e|,|C_g| < 1e-15.  G4 phase-off
control equals the null at EVERY Gamma (gated at dt=0.005, < 1e-11).  G5 scan
restatement: 27 feasible rows, 0 truncation-limited, min margin >= 1, plus
the heating-regime scope counts (NIST: 0/24 feasible at measured heating,
0/24 at 0.05/s, 8/24 at ideal zero heating).  G6 clock-population-imbalance
law: Z_cl(delta) - (Wcl + 2 delta e^{-Gamma t}) < 1e-9 at dt=0.005 for
delta = +-0.02, +-0.1.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json
import csv
import numpy as np

import core
import master

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

CAL_HW = 4.7633e-4          # threshold_calib cal_halfw (Gamma +- dG = 5e-4)
SCAN_CSV = os.path.join(RESULTS, "nist_joint_scan_corrected.csv")
DT_GRID = (0.02, 0.01, 0.005)
N_FOCK = 60
REFINE_CELLS = ("anchor-decay-heat", "COM-feasible-50-10", "STR-heat-1.0")
IMB_CELLS = {"anchor-decay-heat": (10, 1.0, 0.0485, 0.22),
             "COM-feasible-50-10": (50, 10.0, 0.0485, 0.0)}
IMB_DELTAS = (0.02, -0.02, 0.1, -0.1)


def _participation():
    with open(os.path.join(RESULTS, "mode_participation.json")) as fh:
        mp = json.load(fh)
    return float(mp["checks"]["f_com"]), float(mp["checks"]["f_str"])


def _blocks(rho, N):
    """Clock blocks as motion operators: rho index = cg*N + n."""
    rg = rho[:N, :N]
    re_ = rho[N:, N:]
    return rg, re_


def _span_quantities(rho, n0, N):
    rg, re_ = _blocks(rho, N)
    out = {}
    for name, r in (("e", re_), ("g", rg)):
        A = float(np.real(r[0, 0]))                      # rho_mm[0,0]
        B = float(np.real(r[n0, n0]))
        C = complex(r[0, n0])
        S = 0.5 * (A + B + 2.0 * C.real)
        out[name] = (S, A, B, C)
    Se, Ae, Be, Ce = out["e"]
    Sg, Ag, Bg, Cg = out["g"]
    return dict(S_e=Se, S_g=Sg, A_e=Ae, A_g=Ag, B_e=Be, B_g=Bg,
                C_e=Ce.real, C_g=Cg.real,
                w_e=Ae + Be, w_g=Ag + Bg,
                p_plus=Se + Sg, Z=(Se - Sg) / (Se + Sg))


def _cell(n0, t, trap_mhz, f, gamma, gh, label, dt=0.02):
    w = core.trap_w(trap_mhz)
    kw = dict(N=N_FOCK, dt=dt, gamma_h=gh, Gamma=gamma)
    q = master.noisy_witness(n0, t, core.AL, w, return_rho=True,
                             participation=f, **kw)
    c = master.noisy_witness(n0, t, core.AL, w, classical=True,
                             return_rho=True, participation=f, **kw)
    p0 = master.noisy_witness(n0, t, core.AL, w, participation=0.0,
                              return_rho=True, **kw)
    sq = _span_quantities(q["rho_final"], n0, N_FOCK)
    sc = _span_quantities(c["rho_final"], n0, N_FOCK)
    s0 = _span_quantities(p0["rho_final"], n0, N_FOCK)
    wcl = np.exp(-gamma * t) - 1.0
    # G3 exact signal decomposition: Z_q - Wcl = [Re(Ce-Cg) - Wcl*Re(Ce+Cg)]/p+
    ident = float(q["Z_plus"] - wcl)
    dec = (np.real(sq["C_e"] - sq["C_g"])
           - float(wcl) * np.real(sq["C_e"] + sq["C_g"])) / sq["p_plus"]
    return dict(label=label, n0=n0, t=t, trap_mhz=trap_mhz, f=f, gh=gh,
                Gamma=gamma, dt=dt, Wcl=float(wcl),
                Z_q=float(q["Z_plus"]), p_q=float(q["p_plus"]),
                Z_cl=float(c["Z_plus"]), p_cl=float(c["p_plus"]),
                Z_q_part0=float(p0["Z_plus"]),
                g1_dev_p=float(abs(sq["p_plus"] - q["p_plus"])),
                g1_dev_Z=float(abs(sq["Z"] - q["Z_plus"])),
                g2_dev=float(abs(sc["Z"] - wcl)),
                g3_dev=float(abs(ident - dec)),
                g3_cl_diag=max(abs(sc["C_e"]), abs(sc["C_g"])),
                g3_q_coh_diff=abs(sq["C_e"] - sq["C_g"]),
                g4_dev=float(abs(s0["Z"] - wcl)),
                g4_phaseoff_bracket=float(abs(
                    np.real(s0["C_e"] - s0["C_g"])
                    - float(wcl) * np.real(s0["C_e"] + s0["C_g"]))),
                w_e=sc["w_e"], w_g=sc["w_g"],
                signal=float(q["Z_plus"] - wcl))


def _imbalanced_classical(n0, t, gamma, gh, delta, dt):
    """Classical model with clock-population imbalance delta (G6).

    rho_ee0 = (1/2+delta) rho_m, rho_gg0 = (1/2-delta) rho_m, rho_m the
    Fock-diagonal branch-independent mixture; beta_dot = 0 (a diagonal phase
    cannot move a diagonal block).  Law: Z_cl = Wcl + 2 delta e^{-Gamma t}.
    """
    N = N_FOCK
    rho_m = np.zeros((N, N))
    rho_m[0, 0] = 0.5
    rho_m[n0, n0] = 0.5
    rho0 = np.zeros((2 * N, 2 * N))
    rho0[:N, :N] = (0.5 - delta) * rho_m
    rho0[N:, N:] = (0.5 + delta) * rho_m
    sysop = master.build_operators(N, 0.0)
    rates = (gh, gh, gamma)
    rho_t = master.integrate_master(rho0, sysop, rates, t, dt)
    sq = _span_quantities(rho_t, n0, N)
    wcl = np.exp(-gamma * t) - 1.0
    law = wcl + 2.0 * delta * np.exp(-gamma * t)
    return float(sq["Z"]), float(abs(sq["Z"] - law))


def main():
    f_com, f_str = _participation()
    cells = [
        _cell(10, 1.0, 20.0, 1.0, 0.0, 0.0, "anchor-noise-free"),
        _cell(10, 1.0, 20.0, 1.0, 0.0, 0.22, "anchor-heat-nodecay"),
        _cell(10, 1.0, 20.0, 1.0, 0.0485, 0.22, "anchor-decay-heat"),
        _cell(23, 10.0, 2.7, f_com, 0.0485, 0.0, "COM-feasible-23-10"),
        _cell(50, 10.0, 2.7, f_com, 0.0485, 0.0, "COM-feasible-50-10"),
        _cell(23, 5.0, 20.0, 1.0, 0.0485, 0.05, "Sorci-feasible-23-5"),
        _cell(50, 2.0, 4.8, f_str, 0.0485, 1.0, "STR-heat-1.0"),
    ]
    by_label = {c["label"]: c for c in cells}

    # G2: dt-refinement of the classical null (integrator error must shrink).
    # The algebraic identities (G3 signal decomposition, G4 phase-off bracket)
    # hold EXACTLY only for the exact solution; at finite dt the RK4 state
    # breaks the D_t H_t factorisation at the integrator-error scale, so these
    # gates are evaluated at dt=0.005 with the dt=0.02 values kept as
    # diagnostics (numerical error separated from physical uncertainty).
    refine = {}
    refine_q = {}
    for lab in REFINE_CELLS:
        c = by_label[lab]
        devs = []
        for dt in DT_GRID:
            r = _cell(c["n0"], c["t"], c["trap_mhz"], c["f"], c["Gamma"],
                      c["gh"], lab, dt=dt)
            devs.append((dt, r["g2_dev"]))
        refine[lab] = devs
        rq = []
        for dt in (0.02, 0.005):
            r = _cell(c["n0"], c["t"], c["trap_mhz"], c["f"], c["Gamma"],
                      c["gh"], lab, dt=dt)
            rq.append((dt, r["g3_dev"]))
        refine_q[lab] = rq

    # G4: phase-off control (bracket identically zero) at refined dt.
    part0_ref = {}
    for lab in REFINE_CELLS:
        c = by_label[lab]
        if c["Gamma"] > 0.0:
            r = _cell(c["n0"], c["t"], c["trap_mhz"], c["f"], c["Gamma"],
                      c["gh"], lab, dt=0.005)
            part0_ref[lab] = dict(dev=r["g4_dev"],
                                  bracket=r["g4_phaseoff_bracket"])

    # G6: clock-population-imbalance law.
    imb = []
    for lab, (n0, t, gamma, gh) in IMB_CELLS.items():
        for d in IMB_DELTAS:
            z, dev = _imbalanced_classical(n0, t, gamma, gh, d, 0.005)
            imb.append(dict(label=lab + "-imb%+.2f" % d, delta=d, Z_cl=z,
                            dev=dev))

    # scan-side exclusion restatement + heating-regime scope counts
    rows = list(csv.DictReader(open(SCAN_CSV)))
    feas = [r for r in rows if r["combined_ok"] == "True"]
    trunc_feas = [r for r in rows if r["combined_ok"] == "True"
                  and r["truncation_limited"] == "True"]
    margins = [float(r["resid"]) / float(r["sig3"]) for r in feas]
    nist = [r for r in rows if r["mode"].startswith("NIST")]
    n_nist_gh0 = [r for r in nist if float(r["gh"]) == 0.0]
    n_nist_gh005 = [r for r in nist if float(r["gh"]) == 0.05]
    n_nist_meas = [r for r in nist if r["regime"] == "measured"]

    checks = {}
    checks["g1_max_dev"] = max(max(c["g1_dev_p"], c["g1_dev_Z"])
                               for c in cells)
    checks["g2_refine"] = {k: [(dt, d) for dt, d in v]
                           for k, v in refine.items()}
    checks["g2_max_dev_refined"] = max(d for v in refine.values()
                                       for dt, d in v if dt == 0.005)
    checks["g2_max_dev_dt02"] = max(c["g2_dev"] for c in cells)
    # monotone-shrink test, written plainly: the dt=0.005 residual must be
    # strictly below the dt=0.02 residual on every refined cell.
    checks["g2_shrinks"] = all(
        dict(refine[lab])[0.005] < dict(refine[lab])[0.02]
        for lab in REFINE_CELLS)
    checks["g2_pass"] = (checks["g2_max_dev_refined"] < 1e-11
                         and checks["g2_shrinks"])
    checks["g3_max_dev_dt02"] = max(c["g3_dev"] for c in cells)
    checks["g3_refine"] = {k: [(dt, d) for dt, d in v]
                           for k, v in refine_q.items()}
    checks["g3_max_dev_refined"] = max(d for v in refine_q.values()
                                       for dt, d in v if dt == 0.005)
    checks["g3_cl_diag_max"] = max(c["g3_cl_diag"] for c in cells)
    checks["g3_q_coh_min"] = min(c["g3_q_coh_diff"] for c in cells)
    checks["g4_max_dev"] = max(c["g4_dev"] for c in cells)
    checks["g4_refined_max_dev"] = max(v["dev"] for v in part0_ref.values()) \
        if part0_ref else 0.0
    checks["g4_bracket_refined_max"] = max(v["bracket"]
                                           for v in part0_ref.values()) \
        if part0_ref else 0.0
    checks["g4_phaseoff_bracket_max_dt02"] = max(
        c["g4_phaseoff_bracket"] for c in cells)
    checks["g4_pass"] = (checks["g4_refined_max_dev"] < 1e-11
                         and checks["g4_bracket_refined_max"] < 1e-11)
    checks["g5_min_margin"] = min(margins) if margins else float("nan")
    checks["g5_n_feasible"] = len(feas)
    checks["g5_n_trunc_feasible"] = len(trunc_feas)
    checks["g5_signal_min"] = min(abs(c["signal"]) for c in cells)
    checks["g5_nist_rows"] = len(nist)
    checks["g5_nist_gh0_feasible"] = sum(
        1 for r in n_nist_gh0 if r["combined_ok"] == "True")
    checks["g5_nist_gh005_feasible"] = sum(
        1 for r in n_nist_gh005 if r["combined_ok"] == "True")
    checks["g5_nist_measured_feasible"] = sum(
        1 for r in n_nist_meas if r["combined_ok"] == "True")
    checks["g6_max_dev"] = max(i["dev"] for i in imb)
    checks["g1_pass"] = checks["g1_max_dev"] < 1e-12
    checks["g3_pass"] = (checks["g3_max_dev_refined"] < 1e-11
                         and checks["g3_cl_diag_max"] < 1e-15)
    checks["g5_pass"] = (checks["g5_min_margin"] >= 1.0
                         and checks["g5_n_trunc_feasible"] == 0
                         and checks["g5_n_feasible"] == 27)
    checks["g5b_pass"] = (checks["g5_nist_gh0_feasible"] == 8
                          and checks["g5_nist_gh005_feasible"] == 0
                          and checks["g5_nist_measured_feasible"] == 0)
    checks["g6_pass"] = checks["g6_max_dev"] < 1e-9
    checks["ALL_PASS"] = bool(checks["g1_pass"] and checks["g2_pass"]
                              and checks["g3_pass"] and checks["g4_pass"]
                              and checks["g5_pass"] and checks["g5b_pass"]
                              and checks["g6_pass"])

    payload = dict(cells=cells, refine=refine, refine_q=refine_q,
                   part0_ref=part0_ref, imbalance=imb, checks=checks,
                   cal_hw=CAL_HW, n_scan_rows=len(rows))
    with open(os.path.join(RESULTS, "m2_exclusion.json"), "w") as fh:
        json.dump(payload, fh, indent=1, default=float)
    with open(os.path.join(RESULTS, "m2_exclusion.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["label", "n0", "t", "trap_mhz", "f", "gh", "Gamma",
                     "Wcl", "Z_q", "Z_cl", "Z_q_part0", "signal", "w_e",
                     "w_g", "g2_dev", "g3_dev", "g4_dev"])
        for c in cells:
            wr.writerow([c["label"], c["n0"], c["t"], c["trap_mhz"], c["f"],
                         c["gh"], c["Gamma"], c["Wcl"], c["Z_q"], c["Z_cl"],
                         c["Z_q_part0"], c["signal"], c["w_e"], c["w_g"],
                         c["g2_dev"], c["g3_dev"], c["g4_dev"]])
        for i in imb:
            wr.writerow([i["label"], "", "", "", "", "", "", "", "",
                         i["Z_cl"], "", "", "", "", "", "", i["dev"]])

    print("=== m2_exclusion (exact restricted-null theorem, M2) ===")
    for c in cells:
        print("  %-20s Zq=%+.6e Zcl=%+.6e Wcl=%+.6e part0=%+.6e "
              "g2=%.2e g3=%.2e" % (c["label"], c["Z_q"], c["Z_cl"], c["Wcl"],
                                   c["Z_q_part0"], c["g2_dev"], c["g3_dev"]))
    for lab in REFINE_CELLS:
        print("  refine %-20s %s | q-ident %s" % (lab, ", ".join(
            "dt=%g:%.2e" % (dt, d) for dt, d in refine[lab]),
            ", ".join("dt=%g:%.2e" % (dt, d) for dt, d in refine_q[lab])))
    for lab, v in part0_ref.items():
        print("  part0-ref %-20s dev=%.2e bracket=%.2e" % (lab, v["dev"],
                                                            v["bracket"]))
    for i in imb:
        print("  G6 %-28s delta=%+.2f Z_cl=%+.6e dev=%.2e"
              % (i["label"], i["delta"], i["Z_cl"], i["dev"]))
    print("  g1_max_dev=%.3e g3 refined max=%.3e (dt02 %.3e) g6_max_dev=%.3e"
          % (checks["g1_max_dev"], checks["g3_max_dev_refined"],
             checks["g3_max_dev_dt02"], checks["g6_max_dev"]))
    print("  g2 refined max=%.3e (dt02 max=%.3e) g4 refined max=%.3e "
          "bracket refined max=%.3e"
          % (checks["g2_max_dev_refined"], checks["g2_max_dev_dt02"],
             checks["g4_refined_max_dev"],
             checks["g4_bracket_refined_max"]))
    print("  g5: feasible=%d trunc_feasible=%d min_margin=%.3f | NIST "
          "gh0=%d gh005=%d measured=%d (of %d rows)"
          % (checks["g5_n_feasible"], checks["g5_n_trunc_feasible"],
             checks["g5_min_margin"], checks["g5_nist_gh0_feasible"],
             checks["g5_nist_gh005_feasible"],
             checks["g5_nist_measured_feasible"], checks["g5_nist_rows"]))
    print("  GATE: g1=%s g2=%s g3=%s g4=%s g5=%s g5b=%s g6=%s -> ALL_PASS=%s"
          % (checks["g1_pass"], checks["g2_pass"], checks["g3_pass"],
             checks["g4_pass"], checks["g5_pass"], checks["g5b_pass"],
             checks["g6_pass"], checks["ALL_PASS"]))
    print("wrote results/m2_exclusion.json + .csv")
    return checks["ALL_PASS"]


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)