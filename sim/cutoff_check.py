#!/usr/bin/env python3
"""Cutoff-sufficiency close-out for the Fock-cutoff defect (audit-correspondence
label "defect 3"; NOT the manuscript's Defect 3, two-ion mode structure).

The Fock-cutoff defect (audit label "defect 3"): the fixed N=60 cutoff is insufficient under stress.  For
the stressed cell (n0=50, gamma_h=10, t=10) the INTENDED mean occupation is
<n>_intended = n0/2 + gamma_h*t = 125, while N=60 admits at most Fock index 59.
The truncated model returns <n>=29.47 -- grossly wrong -- yet the state is a
perfectly VALID density matrix (min_eig>0, trace=1, finite).  So the
physicality guard is BLIND to cutoff error: it fails silently.

This module establishes that the cutoff error does NOT overturn any feasibility
verdict, by two independent routes:

  (A) N-CONVERGENCE at the most demanding FEASIBLE cells.  Feasibility lives only
      at idealized gamma_h=0 with large n0*t, where <n>=n0/2 <= 25 << 59.  We
      re-integrate the two feasible 2.7 MHz cells (n0=50,t=10 and n0=23,t=10) at
      N=60/90/120 with the eigenvector participation factor and require the
      separation `sep` to be N-converged (spread < CONV_TOL).  A feasible verdict
      that is N-converged is cutoff-trustworthy.  G5 additionally ties the N=60
      value back to the corrected scan's persisted sep for the same cell.

  (B) CUTOFF DIAGNOSTIC over the corrected scan.  Every row is flagged
      truncation_limited when <n>_intended = n0/2 + gamma_h*t reaches within 5 of
      the cutoff (N-5=55).  We verify the structural safety property:
        - every truncation-limited row is INFEASIBLE (heating destroys the
          |0>-|n0> coherence, so Zq collapses onto the classical decay null and
          sep -> 0); and
        - NO feasible row is truncation-limited.
      Together with (A) this proves the cutoff error cannot manufacture a
      feasible certificate.

SCOPE (follow-up audit of 8fc50b7): route (B) is a negative-existence gate
      against FALSE POSITIVES only -- it shows truncation cannot CREATE a
      feasible verdict.  It does not exclude FALSE NEGATIVES (truncation
      suppressing a would-be-feasible row).  For this grid an independent
      infinite-oscillator reference agrees with all 108 saved classifications
      (max |dp| = 0.01004 in the stressed row), which is the direct
      cross-check; our own probabilities are NOT globally converged, and the
      physicality guard is not a universal accuracy guarantee.

PRE-TRUST: this module must be able to fail.  Gates:
  G1  convergence spread < CONV_TOL at both feasible cells
  G2  no row is both truncation_limited and feasible
  G3  every NIST measured-heating row has sep < cal_hw (below the calibration
      floor).  The Sorci-ref-20MHz measured regime (gamma_h=0.05) is EXCLUDED:
      it is the hypothetical stiff trap where certification remains feasible and
      that feasibility is documented in the joint scan -- it is not part of the
      Fock-cutoff NIST-grid cutoff-sufficiency claim.
  G4  the stressed-cell diagnostic: (a) <n>_intended = 125 (sanity) and
      (b) RE-INTEGRATION of the stressed cell at N=60, recomputing the truncated
      <n> and the state physicality from rho_final, so the guard-blindness claim
      above is reproducible from committed code (not just read from the scan).
  G5  the N=60 converged sep equals the corrected scan's persisted sep
ALL_PASS gates the exit code.

Artifacts: results/cutoff_check.json, results/cutoff_check.csv (convergence rows).
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
import json
import csv

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "results")

import threshold_calib as tc
import two_mode_participation as tmp

N_FOCK = 60                 # the scan's fixed cutoff (max Fock index 59)
CONV_TOL = 1.0e-9           # N-convergence tolerance on `sep`
SEP_MATCH_TOL = 1.0e-12     # G5: converged sep must equal the scan's sep
TRAP_COM_MHZ = 2.7
COM_MODE_LABEL = "NIST-COM-2.7MHz"

# Feasible 2.7 MHz cells from the corrected scan (optimistic_gh0 regime),
# i.e. the most demanding cells a feasibility claim could ever live at.
FEASIBLE_CELLS = [(50, 10.0), (23, 10.0)]   # (n0, t)


def convergence_cells(f_com):
    """(A) re-integrate each feasible cell at N=60/90/120; one dict per cell."""
    cells = []
    for n0, t in FEASIBLE_CELLS:
        seps = []
        per_n = []
        for N in (60, 90, 120):
            res = tc.threshold_scan(trap_mhz=TRAP_COM_MHZ, n0=n0, t=t, N=N,
                                    gh_grid=[0.0], participation=f_com,
                                    verbose=False)
            r = res["rows"][0]
            seps.append(r["sep"])
            per_n.append(dict(N=N, n_intended=n0 / 2.0, sep=r["sep"],
                              Zq=r["Zq"], pq=r["pq"],
                              combined_ok=r["combined_ok"]))
            print("  n0=%2d t=%4.1f  N=%3d  sep=%.14e  combined_ok=%s"
                  % (n0, t, N, r["sep"], r["combined_ok"]), flush=True)
        spread = max(seps) - min(seps)
        cells.append(dict(cell="n0=%d,t=%.0f" % (n0, t), n0=n0, t=t,
                          seps=seps, spread=spread,
                          converged=bool(spread < CONV_TOL),
                          n60_sep=seps[0], per_n=per_n))
        print("    spread=%.4e  CONVERGED=%s" % (spread, spread < CONV_TOL),
              flush=True)
    return cells


def read_scan_rows():
    """(B) load the corrected scan CSV and attach the cutoff diagnostic."""
    scan_csv = os.path.join(RES, "nist_joint_scan_corrected.csv")
    rows = []
    with open(scan_csv) as fh:
        for r in csv.DictReader(fh):
            n0 = int(float(r["n0"]))
            t = float(r["t"])
            gh = float(r["gh"])
            n_int = n0 / 2.0 + gh * t
            rows.append(dict(
                mode=r["mode"], regime=r["regime"], n0=n0, t=t, gh=gh,
                sep=float(r["sep"]), cal_hw=float(r["cal_hw"]),
                combined_ok=(str(r["combined_ok"]).strip() == "True"),
                n_intended=n_int,
                truncation_limited=bool(n_int >= N_FOCK - 5)))
    return rows


def stress_cell_recompute(f_com):
    """Re-integrate the stressed cell (n0=50, gamma_h=10, t=10, Gamma=G_DECAY)
    at the scan's fixed cutoff N=60 with the scan's participation factor, then
    recompute the truncated mean occupation <n> and the state physicality from
    rho_final.  This makes the guard-blindness claim in the module docstring
    reproducible from committed code (the previous G4 only read n_intended out
    of the scan CSV).  Returns None if the integrator cannot reach a physical
    state (RuntimeError from the stability guard)."""
    import numpy as np
    import master
    import core
    w = core.trap_w(TRAP_COM_MHZ)
    try:
        res = master.noisy_witness(50, 10.0, core.AL, w, gamma_h=10.0,
                                   Gamma=tc.G_DECAY, N=N_FOCK, dt=tc.DT,
                                   return_rho=True, participation=f_com)
    except RuntimeError as exc:
        print("  stress integration FAILED: %s" % exc, flush=True)
        return None
    rho = res["rho_final"]
    nmot = rho.shape[0] // 2
    n_op = np.kron(np.eye(2), np.diag(np.arange(nmot, dtype=float)))
    n_trunc = float(np.real(np.trace(rho @ n_op)))
    eig = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    return dict(n_truncated=n_trunc, min_eig=float(eig.min()),
                trace=float(np.real(np.trace(rho))),
                p_plus=res["p_plus"], Z_plus=res["Z_plus"],
                finite=bool(np.all(np.isfinite(rho))))


def main():
    nm = tmp.axial_normal_modes()
    f_com = float(nm["evecs"][0, 0] ** 2)
    print("=== cutoff_check (Fock-cutoff defect close-out) ===", flush=True)
    print("  f_COM=%.16f" % f_com, flush=True)

    print("--- (A) N-convergence at the feasible cells ---", flush=True)
    cells = convergence_cells(f_com)

    print("--- (B) cutoff diagnostic over the corrected scan ---", flush=True)
    scan_rows = read_scan_rows()

    # G4 sanity: the stressed cell must show <n>_intended = 125
    stress = [r for r in scan_rows
              if r["mode"] == COM_MODE_LABEL and r["regime"] == "measured"
              and r["n0"] == 50 and r["t"] == 10.0]
    stress_n_int = stress[0]["n_intended"] if stress else float("nan")

    # G4(b): re-integrate the stressed cell at N=60 and recompute <n>_trunc +
    # physicality from rho_final (makes the guard-blindness claim reproducible).
    print("--- (G4b) stressed-cell re-integration (N=60) ---", flush=True)
    stress_re = stress_cell_recompute(f_com)

    # G5 lookup: scan's persisted sep for each feasible cell
    scan_sep = {(r["n0"], r["t"]): r["sep"] for r in scan_rows
                if r["mode"] == COM_MODE_LABEL
                and r["regime"] == "optimistic_gh0"}

    checks = {}
    # G1: N-convergence at the feasible cells
    checks["g1_max_spread"] = float(max(c["spread"] for c in cells))
    checks["g1_pass"] = all(c["converged"] for c in cells)
    # G2: no truncation-limited row is feasible
    checks["g2_trunc_and_feasible"] = sum(
        1 for r in scan_rows if r["truncation_limited"] and r["combined_ok"])
    checks["g2_trunc_limited_count"] = sum(
        1 for r in scan_rows if r["truncation_limited"])
    checks["g2_feasible_count"] = sum(1 for r in scan_rows if r["combined_ok"])
    checks["g2_pass"] = (checks["g2_trunc_and_feasible"] == 0)
    # G3: every NIST measured-heating row is below the calibration floor.
    # Scope: the Sorci-ref-20MHz "measured" regime (gamma_h=0.05) is the
    # hypothetical stiff trap where certification remains feasible (documented
    # in the joint scan / 7.9.1).  Including it would fail G3 for a physical
    # reason unrelated to cutoff sufficiency, so it is excluded; G3 is a
    # Fock-cutoff (NIST-grid) statement, not a claim about Sorci's target trap.
    meas = [r for r in scan_rows
            if r["regime"] == "measured" and r["mode"].startswith("NIST")]
    checks["g3_measured_count"] = len(meas)
    checks["g3_measured_max_sep"] = max((r["sep"] for r in meas),
                                        default=float("nan"))
    checks["g3_pass"] = all(r["sep"] < r["cal_hw"] for r in meas)
    # G4: stressed-cell diagnostic.  (a) <n>_intended = 125 sanity;
    # (b) re-integration reproduces the truncated <n> + physicality, proving the
    # physicality guard is BLIND to cutoff error: the state is valid
    # (min_eig>0, trace=1, finite) yet <n>_trunc is grossly below the intended
    # heating-driven occupation (125), i.e. the cutoff silently discards quanta.
    checks["g4_stress_n_intended"] = float(stress_n_int)
    if stress_re is not None:
        checks["g4_stress_n_truncated"] = stress_re["n_truncated"]
        checks["g4_stress_min_eig"] = stress_re["min_eig"]
        checks["g4_stress_trace"] = stress_re["trace"]
        checks["g4_stress_p_plus"] = stress_re["p_plus"]
        checks["g4_stress_Z_plus"] = stress_re["Z_plus"]
        checks["g4_stress_finite"] = stress_re["finite"]
        g4_physical = (stress_re["min_eig"] > -1e-9
                       and abs(stress_re["trace"] - 1.0) < 1e-6
                       and stress_re["finite"])
        # cutoff insufficient: intended occupation exceeds truncated by >10
        g4_insufficient = (stress_n_int - stress_re["n_truncated"]) > 10.0
    else:
        checks["g4_stress_n_truncated"] = float("nan")
        checks["g4_stress_min_eig"] = float("nan")
        checks["g4_stress_trace"] = float("nan")
        checks["g4_stress_p_plus"] = float("nan")
        checks["g4_stress_Z_plus"] = float("nan")
        checks["g4_stress_finite"] = False
        g4_physical = False
        g4_insufficient = False
    checks["g4_stress_physical"] = g4_physical
    checks["g4_stress_cutoff_insufficient"] = g4_insufficient
    checks["g4_pass"] = (abs(stress_n_int - 125.0) < 1e-9
                         and g4_physical and g4_insufficient)
    # G5: converged N=60 sep equals the scan's persisted sep
    g5_devs = []
    for c in cells:
        s_scan = scan_sep.get((c["n0"], c["t"]))
        if s_scan is None:
            g5_devs.append(float("nan"))
        else:
            g5_devs.append(abs(c["n60_sep"] - s_scan))
    checks["g5_max_dev_vs_scan"] = float(max(g5_devs))
    checks["g5_pass"] = all(d < SEP_MATCH_TOL for d in g5_devs)

    checks["ALL_PASS"] = all(checks[k] for k in
                             ("g1_pass", "g2_pass", "g3_pass", "g4_pass",
                              "g5_pass"))

    print("--- gates ---", flush=True)
    for k in ("g1_max_spread", "g1_pass", "g2_trunc_and_feasible",
              "g2_trunc_limited_count", "g2_feasible_count", "g2_pass",
              "g3_measured_count", "g3_measured_max_sep", "g3_pass",
              "g4_stress_n_intended", "g4_stress_n_truncated",
              "g4_stress_min_eig", "g4_stress_trace", "g4_stress_finite",
              "g4_stress_physical", "g4_stress_cutoff_insufficient",
              "g4_pass", "g5_max_dev_vs_scan",
              "g5_pass", "ALL_PASS"):
        print("  %-28s %s" % (k, checks[k]), flush=True)

    # persist convergence rows (CSV) + full payload (JSON)
    conv_csv = os.path.join(RES, "cutoff_check.csv")
    keys = ["cell", "N", "n_intended", "sep", "Zq", "pq", "combined_ok",
            "spread", "converged"]
    with open(conv_csv, "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        wtr.writeheader()
        for c in cells:
            for pn in c["per_n"]:
                wtr.writerow(dict(cell=c["cell"], **pn))
            wtr.writerow(dict(cell=c["cell"], N=None, spread=c["spread"],
                              converged=c["converged"]))
    payload = dict(checks=checks, f_com=f_com, n_fock=N_FOCK,
                   conv_tol=CONV_TOL, sep_match_tol=SEP_MATCH_TOL,
                   cells=cells,
                   config=dict(feasible_cells=FEASIBLE_CELLS,
                               trap_mhz=TRAP_COM_MHZ,
                               scan_csv="nist_joint_scan_corrected.csv"))
    with open(os.path.join(RES, "cutoff_check.json"), "w") as fh:
        json.dump(payload, fh, indent=2, default=float)
    print("wrote results/cutoff_check.json + .csv", flush=True)
    print("GATE: g1=%s g2=%s g3=%s g4=%s g5=%s -> ALL_PASS=%s"
          % (checks["g1_pass"], checks["g2_pass"], checks["g3_pass"],
             checks["g4_pass"], checks["g5_pass"], checks["ALL_PASS"]),
          flush=True)
    return 0 if checks["ALL_PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())