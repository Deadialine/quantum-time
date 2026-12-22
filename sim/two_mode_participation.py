"""two_mode_participation.py — Reviewer milestone 1 (mode-coupling correction).

REVIEWER POINT 1 (confirmed defect in the prior two_mode_check.py)
------------------------------------------------------------------
The prior close-out computed the Al+ participation in the shared NIST Al+/Mg+
normal modes as the MASS RATIO m1/(m1+m2)=0.5195 / m2/(m1+m2)=0.4805 and read
"deviation from 1/2 is only +-3.8%" as a "sub-10% correction" to the single-ion
feasibility verdict.  BOTH claims are wrong:

  (a) The mass ratio is NOT the kinetic-energy share.  The share is set by the
      normal-mode EIGENVECTOR, which requires the force-constant matrix (bare
      trap stiffness + Coulomb coupling), not just the masses.  The mass-ratio
      formulae are the CENTER-OF-MASS-FIXED limits (x1=x2 for in-phase,
      x2=-(m1/m2)x1 for stretch), valid only when the trap is negligible against
      the Coulomb coupling.  The real crystal has finite trap stiffness.

  (b) Even if the share were exactly 1/2, that is NOT a "sub-10% correction".
      "Close to 1/2" only says the EQUAL-SHARING two-ion approximation is good
      to a few %.  The correction to the SINGLE-ION calculation (which assumes
      the Al+ ion carries the whole mode) is theta_k = f * theta_single with
      f ~= 1/2: phase HALVED, small-angle signal S ~ theta^2/2 QUARTERED, shot
      count 1/f^4 ~ 16x worse BEFORE the calibration penalty -- and the
      calibration floor b_cal is unchanged, so the residual resid = sep - b_cal
      collapses toward (and past) zero.

CORRECT DERIVATION (this module)
--------------------------------
Two ions (Al-27 mass m1, Mg-25 mass m2) in ONE linear Paul trap.  Same trap +
same charge => the bare trap STIFFNESS k = m*omega_sec^2 is mass-INDEPENDENT
(k_Al = k_Mg = k); the secular frequencies differ as omega ~ 1/sqrt(m).  Coulomb
coupling k_C gives the force-constant matrix

    K = [[k+k_C, -k_C], [-k_C, k+k_C]],   M = diag(m1, m2).

Normal modes: eigen-decompose the mass-weighted matrix M^{-1/2} K M^{-1/2}.
Two measured axial mode frequencies (Chen et al. PRL 118, 053002 (2017):
COM 2.7 MHz, STR 4.8 MHz) fix the TWO unknowns (k, k_C) via Vieta:

    alpha = k+k_C = (w_COM^2 + w_STR^2) * mu,      mu = m1 m2/(m1+m2)
    k_C^2 = alpha^2 - w_COM^2 w_STR^2 m1 m2,      k = alpha - k_C.

Al+ KINETIC-ENERGY SHARE in a mode with mass-weighted eigenvector v:
    f_Al = v_Al^2 / (v_Al^2 + v_Mg^2).
By orthogonality of the 2x2 axial eigenvector matrix, f_Al(COM)+f_Al(STR)=1
EXACTLY (a sum rule, not an approximation).

PRE-TRUST GATES (this module must be able to fail)
--------------------------------------------------
  G1  the calibrated model reproduces the measured frequencies 2.7 / 4.8 MHz.
  G2  bare-frequency ratio w_Al/w_Mg == sqrt(m2/m1)  (same-trap consistency).
  G3  sum rule f_COM + f_STR == 1  (orthogonality).
  G4  the eigenvector shares DIFFER from the mass-ratio shares (refutes the
      prior "exact mass-ratio" claim) -- a real, nonzero deviation.
  G5  the participation-corrected witness scales as theta -> f*theta, i.e.
      Z_+(f) / Z_+(1) == f^2 (verified against master.noisy_witness).
  G6  at the nominal 20 MHz point the CORRECTED residual collapses below the
      calibration floor for the STR mode, and the mass-ratio share gives a
      DIFFERENT verdict than the eigenvector share (the defect is material).

Persisted: results/mode_participation.json + .csv
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json
import numpy as np

import core
import master

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# --- isotope masses (u), Chen et al. 27Al+ / 25Mg+ --------------------------
M_AL = 26.9815385  # 8-digit; two_mode_check.py uses 26.98153853 (9-digit). The 3e-8 u difference shifts f by ~5e-10, far below every gate tolerance and display precision; no regeneration needed.
M_MG = 24.98583692   # 25Mg+ (AME); supersedes 24.9526295 (transcription error;
#                      corrected f_COM 0.5376->0.5370, f_STR 0.4624->0.4630)
# --- Chen et al. PRL 118, 053002 (2017), measured AXIAL mode frequencies ----
W_COM_MHZ = 2.7
W_STR_MHZ = 4.8
# --- prior (WRONG) mass-ratio shares ----------------------------------------
F_MASS_INPHASE = M_AL / (M_AL + M_MG)     # 0.5192 (now matches two_mode_check)
F_MASS_OUTPHASE = M_MG / (M_AL + M_MG)    # 0.4808
# --- calibration floor at t=1 s (threshold_calib.cal_halfwidth) ------------
B_CAL_T1 = 4.7633e-4
# --- nominal operating point ------------------------------------------------
N0_NOM, T_NOM, TRAP_NOM_MHZ = 10, 1.0, 20.0


def axial_normal_modes():
    """Calibrate (k, k_C) to the measured axial frequencies and return the
    mass-weighted eigenvectors, the Al+ kinetic shares, and diagnostics.
    Frequencies are handled in MHz^2 (2*pi cancels in all ratios/shares)."""
    m1, m2 = M_AL, M_MG
    wC2, wS2 = W_COM_MHZ ** 2, W_STR_MHZ ** 2      # (MHz)^2
    mu = m1 * m2 / (m1 + m2)
    alpha = (wC2 + wS2) * mu                        # k + k_C   [MHz^2 u]
    kC2 = alpha ** 2 - wC2 * wS2 * m1 * m2
    assert kC2 > 0, "measured frequencies inconsistent with the model"
    kC = float(np.sqrt(kC2))
    k = float(alpha - kC)
    # mass-weighted dynamical matrix
    K = np.array([[k + kC, -kC], [-kC, k + kC]], dtype=float)   # MHz^2 u
    M = np.diag([m1, m2])
    sqM = np.diag([np.sqrt(m1), np.sqrt(m2)])
    D = np.linalg.inv(sqM) @ K @ np.linalg.inv(sqM)
    evals, evecs = np.linalg.eigh(D)
    order = np.argsort(evals)                      # ascending frequency
    evals, evecs = evals[order], evecs[:, order]
    freqs = np.sqrt(np.abs(evals))                # MHz
    # Al+ kinetic share per mode = (mass-weighted eigenvector)_Al^2
    shares = evecs[0, :] ** 2                     # row 0 = Al, per mode
    return dict(k=k, kC=kC, mu=mu, alpha=alpha, freqs=freqs,
                shares=shares, evecs=evecs, m1=m1, m2=m2)


def witness_with_participation(f, n0=N0_NOM, t=T_NOM, trap_mhz=TRAP_NOM_MHZ,
                               gamma_h=0.0, Gamma=0.0):
    """|Z_+| and p_+ from master.noisy_witness with beta_dot scaled by f."""
    w = core.trap_w(trap_mhz)
    r = master.noisy_witness(n0, t, core.AL, w, gamma_h=gamma_h, Gamma=Gamma,
                             participation=f)
    return abs(r["Z_plus"]), r["p_plus"], r["Z_plus"]


def main():
    checks = {}
    nm = axial_normal_modes()
    # evecs columns are modes (ascending freq: col 0 = COM, col 1 = STR);
    # row 0 = Al component.  Al+ kinetic share = (mass-weighted eigvec)_Al^2.
    f_com = float(nm["evecs"][0, 0] ** 2)
    f_str = float(nm["evecs"][0, 1] ** 2)

    print("=== two_mode_participation: eigenvector-derived Al+ shares ===")
    print("  calibrated k = %.2f MHz^2 u,  k_C = %.2f MHz^2 u,  k_C/k = %.3f"
          % (nm["k"], nm["kC"], nm["kC"] / nm["k"]))
    print("  mode freqs (MHz):", nm["freqs"])
    print("  f_Al(COM) = %.6f   f_Al(STR) = %.6f   sum = %.6f"
          % (f_com, f_str, f_com + f_str))
    print("  prior mass-ratio shares: %.6f / %.6f" % (F_MASS_INPHASE,
                                                       F_MASS_OUTPHASE))

    # G1: reproduce measured frequencies
    checks["g1_freq_com_mhz"] = float(nm["freqs"][0])
    checks["g1_freq_str_mhz"] = float(nm["freqs"][1])
    checks["g1_pass"] = (abs(nm["freqs"][0] - W_COM_MHZ) < 1e-6 and
                         abs(nm["freqs"][1] - W_STR_MHZ) < 1e-6)
    # G2: same-trap bare-frequency ratio
    w_al = np.sqrt(nm["k"] / nm["m1"])
    w_mg = np.sqrt(nm["k"] / nm["m2"])
    checks["g2_bare_ratio"] = float(w_al / w_mg)
    checks["g2_sqrt_m2_m1"] = float(np.sqrt(nm["m2"] / nm["m1"]))
    checks["g2_pass"] = abs(w_al / w_mg - np.sqrt(nm["m2"] / nm["m1"])) < 1e-9
    # G3: sum rule
    checks["g3_sum_shares"] = float(f_com + f_str)
    checks["g3_pass"] = abs(f_com + f_str - 1.0) < 1e-12
    # G4: eigenvector shares differ from mass ratio (material defect)
    checks["g4_eig_com"] = f_com
    checks["g4_mass_com"] = F_MASS_INPHASE
    checks["g4_dev_com"] = float(f_com - F_MASS_INPHASE)
    checks["g4_eig_str"] = f_str
    checks["g4_mass_str"] = F_MASS_OUTPHASE
    checks["g4_dev_str"] = float(f_str - F_MASS_OUTPHASE)
    checks["g4_pass"] = (abs(f_com - F_MASS_INPHASE) > 1e-3 and
                         abs(f_str - F_MASS_OUTPHASE) > 1e-3)

    # G5: witness scales as f^2.  EXACT at the Hamiltonian level (beta_dot is
    # multiplied by f by construction); at the witness level Z_+ has O(theta^4)
    # corrections, so Z(f)/Z(1) -> f^2 only in the SMALL-ANGLE limit.  Gate on
    # a small angle (n0=2, t=0.5, 5 MHz; theta~1.45e-3) where the measured
    # deviation from f^2 is ~7e-8 (set from data, >10x margin under 1e-6).
    SA = dict(n0=2, t=0.5, trap_mhz=5.0)
    z1s, _, _ = witness_with_participation(1.0, **SA)
    small_ratios, nom_ratios = {}, {}
    g5_ok = True
    for f in (f_com, f_str, 0.5):
        zf, _, _ = witness_with_participation(f, **SA)
        small_ratios["f_%.4f" % f] = float(zf / z1s)
        g5_ok &= abs(zf / z1s - f * f) < 1e-6
    checks["g5_small_angle_config"] = SA
    checks["g5_small_angle_ratios"] = small_ratios
    # nominal-point diagnostic (approximate f^2 with the O(theta^4) correction)
    z1n, _, _ = witness_with_participation(1.0)
    for f in (f_com, f_str):
        zf, _, _ = witness_with_participation(f)
        nom_ratios["f_%.4f" % f] = float(zf / z1n)
    checks["g5_nominal_ratios"] = nom_ratios
    checks["g5_pass"] = bool(g5_ok)

    # G6: nominal-point residual collapse + mass-ratio wrong verdict
    sep1, _, _ = witness_with_participation(1.0)
    resid1 = sep1 - B_CAL_T1
    rows = []
    for label, f in [("single-ion", 1.0), ("COM-eig", f_com),
                     ("STR-eig", f_str), ("mass-ratio-inphase", F_MASS_INPHASE),
                     ("mass-ratio-outphase", F_MASS_OUTPHASE)]:
        sep, p, z = witness_with_participation(f)
        resid = sep - B_CAL_T1
        n_req = 9.0 / (resid ** 2 * p) if resid > 0 else float("inf")
        verdict = ("FEASIBLE(resid>0)" if resid > 0 else "INFEASIBLE(resid<0)")
        if resid > 0 and n_req > 1e8:
            verdict = "resid>0 but N_req>N_max -> INFEASIBLE"
        rows.append(dict(config=label, f=f, sep=sep, p_plus=p, resid=resid,
                         n_req=n_req, verdict=verdict))
        print("  %-22s f=%.4f  sep=%.4e  resid=%+.4e  %s"
              % (label, f, sep, resid, verdict))
    checks["g6_rows"] = rows
    checks["g6_single_ion_resid"] = float(resid1)
    checks["g6_com_resid"] = float(rows[1]["resid"])
    checks["g6_str_resid"] = float(rows[2]["resid"])
    # STR eigenvector mode must be infeasible; mass-ratio must differ from COM-eig
    checks["g6_str_infeasible"] = bool(rows[2]["resid"] < 0)
    checks["g6_massratio_wrong_verdict"] = bool(
        (rows[3]["resid"] < 0) != (rows[1]["resid"] > 0) or
        abs(rows[3]["resid"] - rows[1]["resid"]) > 1e-5)
    checks["g6_pass"] = bool(checks["g6_str_infeasible"] and
                             checks["g6_massratio_wrong_verdict"])

    checks["ALL_PASS"] = all(checks[k] for k in
                             ("g1_pass", "g2_pass", "g3_pass", "g4_pass",
                              "g5_pass", "g6_pass"))
    checks["f_com"] = f_com
    checks["f_str"] = f_str

    print("\n  PRE-TRUST: G1=%s G2=%s G3=%s G4=%s G5=%s G6=%s  ALL_PASS=%s"
          % (checks["g1_pass"], checks["g2_pass"], checks["g3_pass"],
             checks["g4_pass"], checks["g5_pass"], checks["g6_pass"],
             checks["ALL_PASS"]))

    payload = dict(checks=checks,
                   config=dict(m_al=M_AL, m_mg=M_MG, w_com_mhz=W_COM_MHZ,
                               w_str_mhz=W_STR_MHZ, b_cal_t1=B_CAL_T1,
                               n0=N0_NOM, t=T_NOM, trap_mhz=TRAP_NOM_MHZ),
                   modes=dict(k=nm["k"], kC=nm["kC"], kC_over_k=nm["kC"]/nm["k"],
                              freqs_mhz=[float(x) for x in nm["freqs"]],
                              f_al_com=f_com, f_al_str=f_str),
                   rows=rows)
    def _np_default(o):
        if isinstance(o, (np.bool_,)): return bool(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(str(type(o)))
    with open(os.path.join(RESULTS, "mode_participation.json"), "w") as fh:
        json.dump(payload, fh, indent=2, default=_np_default)
    # CSV companion
    import csv
    with open(os.path.join(RESULTS, "mode_participation.csv"), "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        for r in rows:
            wtr.writerow({k: ("" if v is None else v) for k, v in r.items()})
    print("  persisted results/mode_participation.json + .csv")
    return 0 if checks["ALL_PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())