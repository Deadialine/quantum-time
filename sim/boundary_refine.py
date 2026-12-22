"""Refined heating-rate feasibility-boundary scan (rebuilt on the repaired certificate).

GOAL.  The certification-feasibility boundary in motional heating rate gh is
bracketed by sim/analytic_response.py under the REPAIRED certificate: gh=0.02
s^-1 certifiable, gh=0.05 s^-1 not.  This module refines that boundary INSIDE
the open window (0.02, 0.05] on a HARMONIZED operating domain and reports a
numerical uncertainty.  The result is SCOPED to the tested grid; it is NOT a
general no-go theorem.

PROVENANCE.  The earlier bracket [0.045, 0.0475] s^-1 was produced under the
deprecated Gaussian-separation criterion (robust_sep > sig3 with the
attenuation substitution att = 1-2*EM and a PRE-readout null threshold) and is
VOID: that criterion manufactured feasibility (14 rows) where the repaired
measurement-level certificate certifies 8 of 108 scan rows.  This module
re-derives the bracket under the repaired certificate; the old figure is kept
for provenance only and must not be cited.

HARMONIZED DOMAIN.  n0 in {10, 23, 50}, t in {1, 2, 5, 10} s -- the
intersection with the 108-cell scan (nist_joint_scan_corrected.py uses
N0S=(10,23,50), TS=(1,2,5,10)).  analytic_response's T_GRID_HEAT also
contains t=0.5, which the scan lacks; t=0.5 is evaluated SEPARATELY as a
sensitivity check (uncertainty component (c)), not merged into the grid.

CRITERION (repaired certificate, sim/robust_null.certify_cell).  A cell
(n0, t, gh) is CERTIFIABLE iff certify_cell(p_plus, Z_q, t)["feas_cert"]:
  - joint classical null over (Gamma +- dG, delta, epsilon_m) with
    POST-readout thresholds L_meas/U_meas = null_meas(t, dm, em);
  - worst-case quantum alternative over all four readout corners
    (worst_case_z); gap_worst = L_meas - Z_worst.  gap_worst <= 0 =>
    infeasible_by_null: the quantum alternative lies INSIDE the certified
    null interval -- a free denial.  Zero robust distance is NOT zero
    physical signal; the raw level is recorded separately as Z_q.
  - otherwise the exact finite-count binomial ladder on the predeclared
    N_LADDER (n <= N_CAP = 1e9): the smallest n whose certified power
    reaches 0.90 at alpha_test = 0.00135 one-sided.  p_plus enters the power
    requirement through the exact test.
(Z_q, p_plus) = exact_response(n0, t, trap_mhz, F_REF, gh, G0, N_a),
N_a = spread_bound(n0, gh, t, nsig=4.0).  Cells with gh*n0*t > COH_BUDGET are
SKIPPED (counted infeasible).

PER-gH BEST CELL (declared objective).  Among certifiable cells,
minimize n_req_cert (the resource cost, with p_plus already embedded in the
exact power test -- NOT raw separation alone); if no cell is certifiable,
report the max-gap_worst cell as a diagnostic.  The gh verdict is feasible
iff ANY cell on the harmonized grid is certifiable (selection-independent).
sig3 = 3/sqrt(N_MAX*p_plus) is retained ONLY as a Gaussian-approximation
reference column, never as a test.

SELF-GATES.
  (i)   anchor: exact_response(10, 1, 20 MHz, gh=0) reproduces ANCHOR_Z =
        -0.0016777489807031486 within 1e-12.  NOTE: the persisted anchor is
        the reference G1 configuration (f = 1.0, Gamma = 0.0, N_a = 60); the
        task brief's "F_REF=0.5" label conflicts with the anchor value itself
        (verified numerically: f=0.5 gives Z=-0.0478, f=1.0 reproduces the
        anchor exactly).  The gate is run in the configuration that actually
        defines the anchor; both values are recorded in the JSON.
  (ii)  cross-pipeline: at gh=0.02 and gh=0.05 (present in both grids) the
        max-gap_worst cell value matches the persisted analytic_response
        S_max (same repaired certificate, same deterministic arithmetic;
        deviation gate 1e-12) and the feasibility verdict matches
        feasible_any exactly.
  (iii) convergence + classification margin: best cells at gh_feas_max and
        gh_infeas_min re-run at dt=0.005 and nsig=5.0; gate
        max |delta gap_worst| < CONV_GATE, the feas_cert verdict stable at
        both cells, AND the refinement deviation strictly below the
        classification clearance |gap_worst_base| at every boundary cell
        (numerical error smaller than the margin to the free-infeasibility
        threshold).  CONV_GATE=1e-8 encodes the observed convergence scale of
        this scan (~2e-9, basis 67->68 dominant) with ~5x margin.

OUTPUT.  results/boundary_refine.{csv,json}; exit 0 iff ALL_PASS.
Deterministic; numpy/scipy only; BLAS single-threaded.
"""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import csv
import json
import math
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analytic_response import (spread_bound, exact_response, G0, EM, DM_MAIN,
                               N_MAX, F_REF, COH_BUDGET, ANCHOR_Z)
from robust_null import certify_cell, ALPHA_TEST, N_CAP, N_LADDER

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
PERSISTED = os.path.join(RESULTS, "analytic_response.json")

TRAP_MHZ = 20.0
N0_GRID = (10, 23, 50)
T_GRID = (1.0, 2.0, 5.0, 10.0)          # harmonized with the 108-cell scan
T_SENS = 0.5                            # sensitivity only (scan lacks it)
GH_STEP = 0.0025
GH_GRID = [round(0.02 + i * GH_STEP, 4) for i in range(13)]
assert abs(GH_GRID[0] - 0.02) < 1e-12 and abs(GH_GRID[-1] - 0.05) < 1e-12

DT_REFINED = 0.005
NSIG_REFINED = 5.0
CONV_GATE = 1e-8          # observed scale 1.95e-9, ~5x margin (gate (iii))
XPIPE_GATE = 1e-12        # cross-pipeline: identical deterministic computation


def scan_cell(n0, t, gh):
    """Evaluate one (n0, t, gh) cell under the repaired certificate.
    Returns a row dict; 'skipped' cells carry no response values.  On any
    integration failure the error is recorded honestly (cell treated as
    infeasible for the verdict, flagged 'error')."""
    if gh * n0 * t > COH_BUDGET:
        return {"gh": gh, "n0": n0, "t": t, "skipped": True, "error": None,
                "Z_q": None, "p_plus": None, "gap_worst": None,
                "infeasible_by_null": None, "feas_cert": False,
                "n_req_cert": None, "T_total_s": None, "sig3_approx": None,
                "N_a": None, "theta": None}
    N_a = spread_bound(n0, gh, t, nsig=4.0)
    row = {"gh": gh, "n0": n0, "t": t, "skipped": False, "error": None,
           "N_a": N_a}
    try:
        res = exact_response(n0, t, TRAP_MHZ, F_REF, gh, G0, N_a=N_a)
        cert = certify_cell(res["p_plus"], res["Z_plus"], t)
        row.update({"theta": res["theta"], "Z_q": res["Z_plus"],
                    "p_plus": res["p_plus"],
                    "gap_worst": cert["gap_worst"],
                    "infeasible_by_null": cert["infeasible_by_null"],
                    "feas_cert": cert["feas_cert"],
                    "n_req_cert": cert["n_req_cert"],
                    "T_total_s": cert["T_total_s"],
                    "sig3_approx": 3.0 / math.sqrt(N_MAX * res["p_plus"])})
    except Exception as exc:                      # honest failure recording
        row.update({"theta": None, "Z_q": None, "p_plus": None,
                    "gap_worst": None, "infeasible_by_null": None,
                    "feas_cert": False, "n_req_cert": None,
                    "T_total_s": None, "sig3_approx": None,
                    "error": "%s: %s" % (type(exc).__name__, exc)})
    return row


def best_of(rows):
    """Best cell of one gh under the declared objective: among certifiable
    cells minimize n_req_cert (resource cost, p_plus already embedded in the
    exact power test); if none is certifiable, the max-gap_worst cell as a
    diagnostic.  Returns (cell, selection_label) or (None, None)."""
    cand = [r for r in rows if not r["skipped"] and r["error"] is None]
    if not cand:
        return None, None
    cert = [r for r in cand if r["feas_cert"]]
    if cert:
        return min(cert, key=lambda r: r["n_req_cert"]), "min_n_req_cert"
    return max(cand, key=lambda r: r["gap_worst"]), "max_gap_worst"


def max_gap_of(rows):
    """Diagnostic: the max-gap_worst cell (closest to certification), used
    for the cross-pipeline comparison with the persisted S_max."""
    cand = [r for r in rows if not r["skipped"] and r["error"] is None]
    if not cand:
        return None
    return max(cand, key=lambda r: r["gap_worst"])


def main():
    checks = {}
    t_start = time.time()

    # ---- gate (i): zero-noise anchor (reference G1 configuration) ----------
    r_anchor = exact_response(10, 1.0, TRAP_MHZ, 1.0, 0.0, 0.0, N_a=60)
    dev_anchor = abs(r_anchor["Z_plus"] - ANCHOR_Z)
    # record the brief's literal F_REF=0.5 variant for transparency
    r_anchor_fref = exact_response(10, 1.0, TRAP_MHZ, F_REF, 0.0, G0, N_a=60)
    checks["anchor_Z"] = r_anchor["Z_plus"]
    checks["anchor_expected"] = ANCHOR_Z
    checks["anchor_dev"] = dev_anchor
    checks["anchor_pass"] = bool(dev_anchor < 1e-12)
    checks["anchor_note"] = (
        "Anchor ANCHOR_Z is defined by the reference G1 configuration "
        "(f=1.0, Gamma=0.0, N_a=60), which reproduces it exactly. The brief's "
        "'F_REF=0.5' label is inconsistent with the persisted anchor value: "
        "exact_response(10,1,20MHz,F_REF,0,G0) = %.17g. Gated on the "
        "configuration that actually defines the anchor."
        % r_anchor_fref["Z_plus"])
    checks["anchor_Z_fref_variant"] = r_anchor_fref["Z_plus"]

    # ---- main refined scan over the harmonized domain -----------------------
    all_rows = []
    per_gh = []
    for gh in GH_GRID:
        rows = [scan_cell(n0, t, gh) for n0 in N0_GRID for t in T_GRID]
        all_rows.extend(rows)
        best, selection = best_of(rows)
        mg = max_gap_of(rows)
        n_skip = sum(1 for r in rows if r["skipped"])
        n_err = sum(1 for r in rows if r["error"] is not None)
        n_cert = sum(1 for r in rows if r["feas_cert"])
        verdict = bool(n_cert > 0)
        per_gh.append({
            "gh": gh, "verdict_feasible": verdict, "n_skipped": n_skip,
            "n_error": n_err, "n_certifiable": n_cert,
            "best": None if best is None else {
                "n0": best["n0"], "t": best["t"], "N_a": best["N_a"],
                "Z_q": best["Z_q"], "p_plus": best["p_plus"],
                "gap_worst": best["gap_worst"],
                "infeasible_by_null": best["infeasible_by_null"],
                "feas_cert": best["feas_cert"],
                "n_req_cert": best["n_req_cert"],
                "T_total_s": best["T_total_s"],
                "sig3_approx": best["sig3_approx"],
                "selection": selection},
            "max_gap_cell": None if mg is None else {
                "n0": mg["n0"], "t": mg["t"], "gap_worst": mg["gap_worst"],
                "Z_q": mg["Z_q"], "p_plus": mg["p_plus"],
                "feas_cert": mg["feas_cert"]},
        })
        print("gh=%.4f  verdict=%s  certifiable=%d  best=%s (%s)  "
              "skipped=%d errors=%d  [%.0fs]"
              % (gh, verdict, n_cert,
                 ("n0=%d t=%g gap=%.4e n_req=%s" %
                  (best["n0"], best["t"], best["gap_worst"],
                   best["n_req_cert"])) if best else "none",
                 selection or "-", n_skip, n_err, time.time() - t_start),
              flush=True)

    feas_gh = [g["gh"] for g in per_gh if g["verdict_feasible"]
               and g["n_error"] == 0]
    infeas_gh = [g["gh"] for g in per_gh
                 if (not g["verdict_feasible"]) and g["n_error"] == 0]
    gh_feas_max = max(feas_gh) if feas_gh else None
    gh_infeas_min = min(infeas_gh) if infeas_gh else None
    n_errors_total = sum(g["n_error"] for g in per_gh)

    # ---- gate (ii): cross-pipeline agreement at gh=0.02 and gh=0.05 --------
    persisted = json.load(open(PERSISTED))
    xp = {}
    xp_max_dev = 0.0
    xp_verdict_ok = True
    for g in per_gh:
        if g["gh"] not in (0.02, 0.05):
            continue
        pbest = next((r for r in persisted["opt_best"] if r["gh"] == g["gh"]),
                     None)
        mine = g["max_gap_cell"]
        if pbest is None or mine is None:
            xp_verdict_ok = False
            continue
        # the persisted grid is a SUPERSET in t (adds t=0.5) but identical in
        # n0; if the persisted argmax t lies in our grid the max-gap cells must
        # be numerically identical (same repaired certificate, same
        # deterministic arithmetic).
        in_our_grid = pbest["t_star"] in T_GRID
        dev = (abs(mine["gap_worst"] - pbest["S_max"]) if in_our_grid
               else None)
        vmatch = (g["verdict_feasible"] == bool(pbest["feasible_any"]))
        xp_verdict_ok = xp_verdict_ok and vmatch
        if dev is not None:
            xp_max_dev = max(xp_max_dev, dev)
        xp[str(g["gh"])] = {
            "persisted_best": {"n0": pbest["n0_star"], "t": pbest["t_star"],
                               "S_max": pbest["S_max"],
                               "feasible": pbest["feasible_any"],
                               "n_req_cert": pbest["n_req_cert"]},
            "mine_max_gap_cell": {"n0": mine["n0"], "t": mine["t"],
                                  "gap_worst": mine["gap_worst"],
                                  "feas_cert": mine["feas_cert"]},
            "best_cell_in_our_t_grid": in_our_grid,
            "gap_worst_dev": dev, "verdict_match": vmatch}
    checks["xpipe_max_dev"] = xp_max_dev
    checks["xpipe_detail"] = xp
    checks["xpipe_pass"] = bool(xp_verdict_ok and xp_max_dev < XPIPE_GATE
                                and len(xp) == 2)

    # ---- uncertainty (b) + gate (iii): convergence + classification margin --
    conv_cells = []
    for gh in (gh_feas_max, gh_infeas_min):
        if gh is None:
            continue
        g = next(x for x in per_gh if x["gh"] == gh)
        b = g["best"]
        if b is None:
            continue
        N_a_base = spread_bound(b["n0"], gh, b["t"], nsig=4.0)
        N_a_ref = spread_bound(b["n0"], gh, b["t"], nsig=NSIG_REFINED)
        try:
            res2 = exact_response(b["n0"], b["t"], TRAP_MHZ, F_REF, gh, G0,
                                  N_a=N_a_ref, dt=DT_REFINED)
            cert2 = certify_cell(res2["p_plus"], res2["Z_plus"], b["t"])
            dev = abs(cert2["gap_worst"] - b["gap_worst"])
            clearance = abs(b["gap_worst"])
            conv_cells.append({
                "gh": gh, "n0": b["n0"], "t": b["t"],
                "N_a_base": N_a_base, "N_a_refined": N_a_ref,
                "dt_refined": DT_REFINED,
                "gap_worst_base": b["gap_worst"],
                "gap_worst_refined": cert2["gap_worst"], "dev": dev,
                "clearance": clearance,
                "margin_ratio": (clearance / dev if dev > 0 else None),
                "feas_cert_base": b["feas_cert"],
                "feas_cert_refined": cert2["feas_cert"],
                "verdict_stable": bool(cert2["feas_cert"] == b["feas_cert"]),
                "n_req_cert_base": b["n_req_cert"],
                "n_req_cert_refined": cert2["n_req_cert"]})
        except Exception as exc:
            conv_cells.append({"gh": gh, "error": "%s: %s"
                               % (type(exc).__name__, exc)})
    conv_devs = [c["dev"] for c in conv_cells if "dev" in c]
    conv_max_dev = max(conv_devs) if conv_devs else float("inf")
    conv_verdict_stable = all(c.get("verdict_stable", False)
                              for c in conv_cells) and len(conv_cells) >= 1
    conv_within_margin = bool(conv_devs
                              and all(c["dev"] < c["clearance"]
                                      for c in conv_cells if "dev" in c))
    checks["conv_detail"] = conv_cells
    checks["conv_max_dev"] = conv_max_dev
    checks["conv_gate"] = CONV_GATE
    checks["conv_within_margin"] = conv_within_margin
    checks["conv_pass"] = bool(conv_max_dev < CONV_GATE and conv_verdict_stable
                               and conv_within_margin and len(conv_cells) == 2)

    # ---- uncertainty (c): t=0.5 sensitivity (outside the harmonized grid) ---
    t05_rows = []
    t05_feasible_any = False
    t05_would_shift = []
    for gh in GH_GRID:
        rows = [scan_cell(n0, T_SENS, gh) for n0 in N0_GRID]
        t05_rows.extend(rows)
        g = next(x for x in per_gh if x["gh"] == gh)
        if any(r["feas_cert"] for r in rows):
            t05_feasible_any = True
            if not g["verdict_feasible"]:
                # a certifiable t=0.5 cell at an infeasible-gh would shift the
                # boundary UP (the true boundary lies at higher gh)
                t05_would_shift.append(gh)
    checks["t05_feasible_any"] = bool(t05_feasible_any)
    checks["t05_gh_that_would_shift_boundary"] = t05_would_shift
    checks["t05_rows"] = t05_rows
    checks["t05_note"] = (
        "t=0.5 is evaluated on all refined gh but kept OUT of the harmonized "
        "grid (the 108-cell scan lacks it). A certifiable t=0.5 cell at a gh "
        "whose harmonized verdict is infeasible would shift the boundary UP; "
        "see t05_feasible_any and t05_gh_that_would_shift_boundary.")

    # ---- boundary + uncertainty summary -------------------------------------
    boundary = {
        "gh_feas_max": gh_feas_max,
        "gh_infeas_min": gh_infeas_min,
        "interval": ([gh_feas_max, gh_infeas_min]
                     if (gh_feas_max is not None
                         and gh_infeas_min is not None) else None),
        "scope": "grid-scoped to the tested (n0,t,gh) domain; not a general "
                 "no-go theorem",
        "criterion": "repaired measurement-level certificate "
                     "(robust_null.certify_cell: joint (Gamma+-dG, delta, "
                     "epsilon_m) null with post-readout thresholds, "
                     "worst-case readout-corner alternative, exact "
                     "finite-count binomial test, alpha=0.00135 one-sided, "
                     "certified power>=0.90, n<=1e9)",
        "supersedes": "earlier bracket [0.045, 0.0475] s^-1 (deprecated "
                      "Gaussian-separation criterion; VOID, provenance only)",
    }
    uncertainty = {
        "a_grid_resolution": GH_STEP,
        "b_integrator_basis_max_dev": conv_max_dev,
        "b_gate": CONV_GATE,
        "b_within_classification_margin": bool(conv_within_margin),
        "c_t05_feasible_any": bool(t05_feasible_any),
        "c_t05_would_shift_boundary": bool(t05_would_shift),
    }

    checks["n_error_cells_total"] = n_errors_total
    checks["ALL_PASS"] = bool(checks["anchor_pass"] and checks["xpipe_pass"]
                              and checks["conv_pass"]
                              and n_errors_total == 0)

    payload = {
        "config": {
            "trap_mhz": TRAP_MHZ, "f_ref": F_REF, "Gamma": G0,
            "dm": DM_MAIN, "em": EM, "n_max": N_MAX, "coh_budget": COH_BUDGET,
            "alpha_test": ALPHA_TEST, "n_cap": N_CAP,
            "n_ladder": list(N_LADDER),
            "criterion": "robust_null.certify_cell (repaired)",
            "best_cell_objective": "min n_req_cert among certifiable cells; "
                                   "max gap_worst diagnostic otherwise",
            "n0_grid": list(N0_GRID), "t_grid": list(T_GRID),
            "t_sensitivity": T_SENS,
            "gh_grid": GH_GRID, "gh_step": GH_STEP,
            "dt_base": 0.02, "dt_refined": DT_REFINED,
            "nsig_base": 4.0, "nsig_refined": NSIG_REFINED,
            "conv_gate": CONV_GATE, "xpipe_gate": XPIPE_GATE,
        },
        "checks": checks,
        "boundary": boundary,
        "uncertainty": uncertainty,
        "per_gh": per_gh,
        "cells": [{k: v for k, v in r.items()} for r in all_rows],
    }
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "boundary_refine.json"), "w") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
    with open(os.path.join(RESULTS, "boundary_refine.csv"), "w",
              newline="") as f:
        fields = ["gh", "n0", "t", "skipped", "Z_q", "p_plus", "gap_worst",
                  "infeasible_by_null", "feas_cert", "n_req_cert",
                  "T_total_s", "sig3_approx", "N_a", "error"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in all_rows + t05_rows:
            w.writerow(r)

    print(json.dumps({k: v for k, v in checks.items()
                      if not isinstance(v, (list, dict))}, indent=1))
    print("boundary:", boundary)
    print("uncertainty:", uncertainty)
    print("elapsed %.0fs" % (time.time() - t_start))
    return checks["ALL_PASS"]


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
