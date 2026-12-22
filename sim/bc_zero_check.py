#!/usr/bin/env python3
"""Gate: calibration-band-zeroed robust certificate on the NIST rows.

Purpose: the claim that
the no-certification verdict is robust to the calibration band was previously
supported only by a historical log.  This producer re-evaluates the REPAIRED
robust certificate (robust_null.certify_cell) on every NIST row of
results/robust_null.csv with the calibration half-width zeroed (dG = 0), so
the claim rests on a persisted artifact instead of a historical log.

Method: robust_null.null_meas(t, dm, dG, em) builds the measured null
endpoints from the decay-rate band [G0-dG, G0+dG]; setting dG = 0 collapses
the band to the nominal decay rate.  The stored quantum response z_q is
unchanged (it is evaluated at the central decay rate), so the dG=0 run is a
pure null-side perturbation.  certify_cell calls null_meas(t, dm, em=em)
with the module-level dG default, so the band is zeroed by temporarily
rebinding robust_null.null_meas to a wrapper that forces dG=0.0, then
restoring the original.

Gates (the claim being gated is the manuscript's: zeroing the calibration
band flips no verdict in the measured-heating or gh=0.05 subsets):
  G1  row contract: exactly 72 NIST rows (COM + STR) are read.
  G2  monotonicity: gap(dG=0) >= gap(dG=5e-4) - 1e-12 for every row.
  G3  feasibility: NO row with gh > 0 is certifiable at dG = 0, and none was
      certifiable at dG = 5e-4 (read from the source CSV).
  G4  margin: max gap(dG=0) over the gh > 0 rows is < 0.
  G5  verdict stability: the certifiable set is IDENTICAL before and after
      (the gh = 0 NIST rows stay certifiable; gh > 0 rows stay infeasible).

Outputs: results/bc_zero_check.json and results/bc_zero_check.csv.
Exit code 2 on any gate failure.  Pure ASCII; BLAS pinned before numpy.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import csv
import json
import sys

import robust_null as rn

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
NIST_MODES = ("NIST-COM-2.7MHz", "NIST-STR-4.8MHz")
N_EXPECT = 72
TOL_MONO = 1e-12


def main():
    with open(os.path.join(RESULTS, "robust_null.csv"), newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["mode"] in NIST_MODES]
    ok_g1 = len(rows) == N_EXPECT

    orig_null = rn.null_meas

    def null_zero(t, dm, dG=None, em=rn.EM):
        return orig_null(t, dm, dG=0.0, em=em)

    rn.null_meas = null_zero
    out_rows = []
    try:
        for r in rows:
            c = rn.certify_cell(float(r["pq"]), float(r["z_q"]),
                                float(r["t"]), dm=rn.DM_MAIN, em=rn.EM)
            out_rows.append({
                "mode": r["mode"], "gh": float(r["gh"]), "n0": float(r["n0"]),
                "t": float(r["t"]),
                "gap_worst_dg0": c["gap_worst"],
                "gap_worst_dg5e-4": float(r["gap_worst"]),
                "feas_cert_dg0": bool(c["feas_cert"]),
                "n_req_cert_dg0": c["n_req_cert"],
            })
    finally:
        rn.null_meas = orig_null

    ok_g2 = all(r["gap_worst_dg0"] >= r["gap_worst_dg5e-4"] - TOL_MONO
                for r in out_rows)
    pos = [r for r in out_rows if r["gh"] > 0.0]
    ok_g3 = (not any(r["feas_cert_dg0"] for r in pos)) and \
            (not any(r0["feas_cert"] == "True" and float(r0["gh"]) > 0.0
                     for r0 in rows))
    max_gap0 = max(r["gap_worst_dg0"] for r in pos)
    ok_g4 = max_gap0 < 0.0
    ok_g5 = all(bool(r["feas_cert_dg0"]) == (r0["feas_cert"] == "True")
                for r0, r in zip(rows, out_rows))

    checks = {
        "G1_row_contract": bool(ok_g1),
        "G2_monotonicity": bool(ok_g2),
        "G3_no_feasible_at_dg0_gh_pos": bool(ok_g3),
        "G4_max_gap_negative_gh_pos": bool(ok_g4),
        "G5_verdict_stability": bool(ok_g5),
        "n_rows": len(rows),
        "max_gap_worst_dg0_gh_pos": max_gap0,
        "max_gap_worst_dg5e-4_gh_pos": max(r["gap_worst_dg5e-4"] for r in pos),
        "max_gap_worst_dg0_all": max(r["gap_worst_dg0"] for r in out_rows),
        "DG_zeroed": 0.0,
        "DG_nominal": rn.DG,
        "ALL_PASS": bool(ok_g1 and ok_g2 and ok_g3 and ok_g4 and ok_g5),
    }
    with open(os.path.join(RESULTS, "bc_zero_check.json"), "w") as fh:
        json.dump({"config": {"source": "robust_null.csv", "n_expect": N_EXPECT,
                              "certify_cell": "robust_null.certify_cell",
                              "dg": 0.0},
                   "checks": checks, "rows": out_rows}, fh, indent=1)
    with open(os.path.join(RESULTS, "bc_zero_check.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(json.dumps(checks, indent=1))
    if not checks["ALL_PASS"]:
        print("BC_ZERO_CHECK_FAIL", file=sys.stderr)
        sys.exit(2)
    print("BC_ZERO_CHECK_OK")


if __name__ == "__main__":
    main()