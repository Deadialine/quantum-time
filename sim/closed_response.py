"""R6 exact-response lemma: closed-form verification of the noisy instrument
response.

This module replaces the earlier "the response has no closed form" obstruction
claim with a verified exact-response lemma.  Every formula below is checked
against the INDEPENDENT full-density-matrix path
(``analytic_response.exact_response``, which integrates the restricted null's
Liouvillian with ``master.integrate_master``); agreement with that solver is the
arbiter, and the closed forms are never used to define the comparison.

The verified structure of the response is:

  (L1) motion coherence (heating-only power law)
       rho_m_heat[0,n0](t) = (1/2) (1 + gh t)^{-(n0+1)}
       (exact for the infinite oscillator; verified to 3.15e-11 over 15 cells)

  (L2) e-block coherence (carries the conditional phase -> the interference)
       c_e(t) = (1/4) e^{-Gam t} (1 + gh t)^{-(n0+1)} e^{-2 i theta}
       theta = beta_dot n0 t.  Verified vs exact_response["c_e"] to 3.32e-12.

  (L3) e-block populations
       A_e = (1/2) e^{-Gam t} P0(t),   P0(t) = [1 + x^{n0}] / [2 (1 + gh t)],
       x = gh t / (1 + gh t)              (exact generating function)
       B_e = (1/2) e^{-Gam t} Pn0(t)
       Pn0(t) = rho_m_heat[n0,n0](t) = (1/2) [ s^{n0}/(1+s)^{n0+1}
               + sum_{k=0}^{n0} C(n0,k)^2 s^{2k} / (1+s)^{2 n0+1} ], s = gh t
       (finite binomial sum: P_{n0|0} from the PGF G_0(z,s) = 1/[1+s(1-z)]
       plus P_{n0|n0}; verified vs the density-matrix path, gate G7; the s=0
       edge gives exactly 1/2).  ALL ingredients of the response are closed form.

  (L4) g-block exact factorization
       rho_gg[m,n](t) = rho_m_heat[m,n](t) * F_{m-n}(t)
       F_D(t) = 1/2 + (Gam/2) [1 - e^{-(Gam - 2 i D beta_dot) t}] / (Gam - 2 i D beta_dot)
       (the decay+phase feed into the g-block factorizes against the heating-only
       motion matrix; verified vs exact_response["c_g"] to 4.06e-13)

  (L5) full postselected witness
       S_e = (1/2)(A_e + B_e + 2 Re c_e)
       S_g = (1/2)(P0 F_0 + Pn0 F_0 + 2 Re[Cm F_{-n0}])
       Z_+ = (S_e - S_g)/(S_e + S_g),   p_+ = S_e + S_g
       both built entirely from closed forms (no density-matrix input);
       verified vs exact_response["Z_plus"]/["p_plus"] to ~1e-11.

Scope: this is the EXACT per-operating-point response.  It does NOT by itself
give the globally optimized, nuisance-robust S_max(omega, n0, t; b_cal); that is
a separate optimization problem deferred to the paper's "next paper" and is NOT
claimed here, and no impossibility for it is claimed.

Gates: G1 e-block coherence; G2 P0 generating function; G3 motion-coherence power
law; G4 g-block factorization; G5 full witness Z_+; G6 full witness p_+; G7
population Pn0 closed form.  Exit code reflects ALL_PASS.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import csv
import json
import math

import numpy as np
from scipy.special import gammaln, logsumexp

import master
import analytic_response as AR

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
OUT_JSON = os.path.join(RESULTS, "closed_response.json")
OUT_CSV = os.path.join(RESULTS, "closed_response.csv")

TRAP_MHZ = 20.0
F_PART = 1.0          # participation factor (single-mode share, default 1.0)
DT = 0.005            # integrator step (matches the verification probes)
G0 = 0.0485           # NIST decay rate used for the decayed cells

# (n0, t, gh, Gam) cells spanning the operating domain; includes gh=0 and
# Gam=0 edges.  gh*n0*t <= 4.5 keeps the Fock residual well inside the gates.
CELLS = [
    (10, 1.0, 0.02, G0),
    (10, 2.0, 0.02, G0),
    (20, 1.0, 0.045, 0.0),
    (20, 2.0, 0.02, G0),
    (50, 1.0, 0.02, G0),
    (30, 1.0, 0.05, G0),
    (10, 1.0, 0.0, G0),     # no heating edge
    (20, 1.0, 0.0, 0.0),    # zero-noise anchor edge (Theorem 1)
    (50, 2.0, 0.045, G0),
    (30, 2.0, 0.05, 0.0),
]

# Thresholds set from the observed verification deviations with explicit margin
# (observed: coherence 3.3e-12, P0 4.4e-16, power law ~1e-13, g-block 4.1e-13,
# Z ~3e-12, p ~2e-11, Pn0 ~3e-11 at dt=0.005).
TOL_COH = 1.0e-10
TOL_P0 = 1.0e-12
TOL_POW = 1.0e-9
TOL_GBLOCK = 1.0e-10
TOL_Z = 1.0e-9
TOL_P = 1.0e-9
TOL_PN = 1.0e-9


def pn_closed_form(n0, s):
    """Closed form for the heating-only [n0,n0] population of the balanced
    superposition (|0>+|n0>)/sqrt(2)  (s = gh t):

        Pn0(t) = (1/2) [ s^{n0}/(1+s)^{n0+1}
                       + sum_{k=0}^{n0} C(n0,k)^2 s^{2k} / (1+s)^{2 n0+1} ].

    First term: P_{n0|0} from the PGF G_0(z,s) = 1/[1+s(1-z)].  Second term:
    P_{n0|n0}.  At s=0 the superposition is unchanged and Pn0 = 1/2 exactly.
    Evaluated in log space for large n0.
    """
    if s == 0.0:
        return 0.5
    t1 = math.exp(n0 * math.log(s) - (n0 + 1) * math.log1p(s))
    j = np.arange(n0 + 1)
    logs = (2.0 * (gammaln(n0 + 1) - gammaln(j + 1) - gammaln(n0 - j + 1))
            + 2.0 * j * math.log(s) - (2.0 * n0 + 1.0) * math.log1p(s))
    return 0.5 * (t1 + float(np.exp(logsumexp(logs))))


def F_delta(Delta, gh_unused, Gam, beta_dot, t):
    """g-block decay+phase feed factor F_D(t) (L4).  D is the motion-index
    difference m-n; beta_dot is the conditional-phase rate."""
    d = Gam - 2j * Delta * beta_dot
    if abs(d) < 1e-14:                      # limit [1-e^{-dt}]/d -> t
        return 0.5 + 0.5 * Gam * t
    return 0.5 + 0.5 * Gam * (1.0 - np.exp(-d * t)) / d


def closed_form_cell(n0, t, gh, Gam):
    """Return (cf_dict, ex_dict, heat_only_motion) for one operating point."""
    th, beta_dot = AR.theta_of(n0, t, TRAP_MHZ, F_PART)
    ex = AR.exact_response(n0, t, TRAP_MHZ, F_PART, gh, Gam, dt=DT)

    # heating-only motion matrix rho_m_heat = 2 * (g-block of heating-only joint)
    Na = AR.spread_bound(n0, gh, t)
    sysH = master.build_operators(Na, 0.0)
    rhoH = master.integrate_master(
        master.initial_state(n0, Na, classical=False), sysH, [gh, gh, 0.0],
        t, DT)
    P0_h = 2.0 * rhoH[0, 0].real
    Pn0_h = 2.0 * rhoH[n0, n0].real
    Cm_h = 2.0 * rhoH[0, n0].real

    # closed forms
    P0_cf = AR.p0_generating(n0, gh, t)
    Pn0_cf = pn_closed_form(n0, gh * t)
    Cm_cf = 0.5 * (1.0 + gh * t) ** (-(n0 + 1))
    ce_cf = 0.25 * math.exp(-Gam * t) * (1.0 + gh * t) ** (-(n0 + 1)) \
        * np.exp(-2j * th)
    F0 = F_delta(0.0, gh, Gam, beta_dot, t)
    Fmn = F_delta(-n0, gh, Gam, beta_dot, t)
    A_e = 0.5 * math.exp(-Gam * t) * P0_cf
    B_e = 0.5 * math.exp(-Gam * t) * Pn0_cf
    S_e = 0.5 * (A_e + B_e + 2.0 * ce_cf.real)
    S_g = 0.5 * ((P0_cf * F0).real + (Pn0_cf * F0).real
                 + 2.0 * (Cm_cf * Fmn).real)
    p_cf = S_e + S_g
    Z_cf = (S_e - S_g) / p_cf
    # g-block coherence from the factorization (L4)
    gblock_cf = Cm_h * Fmn

    cf = {"theta": th, "beta_dot": beta_dot, "P0_cf": P0_cf, "Cm_cf": Cm_cf,
          "Pn0_cf": Pn0_cf, "ce_cf": ce_cf, "A_e": A_e, "B_e": B_e,
          "S_e": S_e, "S_g": S_g, "Z_cf": Z_cf, "p_cf": p_cf,
          "gblock_cf": gblock_cf, "F0": F0, "Fmn": Fmn}
    heat = {"P0_h": P0_h, "Pn0_h": Pn0_h, "Cm_h": Cm_h}
    return cf, ex, heat


def main():
    checks = {}
    rows = []
    dev = {"coh": 0.0, "p0": 0.0, "pow": 0.0, "gblock": 0.0, "Z": 0.0,
           "p": 0.0, "pn": 0.0}

    for (n0, t, gh, Gam) in CELLS:
        cf, ex, heat = closed_form_cell(n0, t, gh, Gam)

        d_coh = abs(cf["ce_cf"] - ex["c_e"])
        d_p0 = abs(cf["P0_cf"] - heat["P0_h"])
        d_pn = abs(cf["Pn0_cf"] - heat["Pn0_h"])
        d_pow = abs(cf["Cm_cf"] - heat["Cm_h"])
        d_gb = abs(cf["gblock_cf"] - ex["c_g"])
        d_Z = abs(cf["Z_cf"] - ex["Z_plus"])
        d_p = abs(cf["p_cf"] - ex["p_plus"])

        dev["coh"] = max(dev["coh"], d_coh)
        dev["p0"] = max(dev["p0"], d_p0)
        dev["pn"] = max(dev["pn"], d_pn)
        dev["pow"] = max(dev["pow"], d_pow)
        dev["gblock"] = max(dev["gblock"], d_gb)
        dev["Z"] = max(dev["Z"], d_Z)
        dev["p"] = max(dev["p"], d_p)

        rows.append({
            "n0": n0, "t": t, "gh": gh, "Gam": Gam, "theta": cf["theta"],
            "P0_cf": cf["P0_cf"], "P0_heat": heat["P0_h"], "dp0": d_p0,
            "Pn0_cf": cf["Pn0_cf"], "Pn0_heat": heat["Pn0_h"], "dpn": d_pn,
            "Cm_cf": cf["Cm_cf"], "Cm_heat": heat["Cm_h"], "dpow": d_pow,
            "ce_re_cf": cf["ce_cf"].real, "ce_im_cf": cf["ce_cf"].imag,
            "ce_re_ex": ex["c_e"].real, "ce_im_ex": ex["c_e"].imag,
            "dcoh": d_coh, "gblock_cf_re": cf["gblock_cf"].real,
            "gblock_cf_im": cf["gblock_cf"].imag, "gblock_ex_re": ex["c_g"].real,
            "gblock_ex_im": ex["c_g"].imag, "dgblock": d_gb,
            "Z_cf": cf["Z_cf"], "Z_ex": ex["Z_plus"], "dZ": d_Z,
            "p_cf": cf["p_cf"], "p_ex": ex["p_plus"], "dp": d_p,
        })

    checks["n_cells"] = len(CELLS)
    checks["g1_coh_max_dev"] = dev["coh"]
    checks["g1_pass"] = bool(dev["coh"] < TOL_COH)
    checks["g2_p0_max_dev"] = dev["p0"]
    checks["g2_pass"] = bool(dev["p0"] < TOL_P0)
    checks["g3_power_law_max_dev"] = dev["pow"]
    checks["g3_pass"] = bool(dev["pow"] < TOL_POW)
    checks["g4_gblock_max_dev"] = dev["gblock"]
    checks["g4_pass"] = bool(dev["gblock"] < TOL_GBLOCK)
    checks["g5_Z_max_dev"] = dev["Z"]
    checks["g5_pass"] = bool(dev["Z"] < TOL_Z)
    checks["g6_p_max_dev"] = dev["p"]
    checks["g6_pass"] = bool(dev["p"] < TOL_P)
    checks["g7_pn_max_dev"] = dev["pn"]
    checks["g7_pass"] = bool(dev["pn"] < TOL_PN)

    checks["ALL_PASS"] = all(v for k, v in checks.items()
                             if k.endswith("_pass"))

    payload = {
        "config": {"trap_mhz": TRAP_MHZ, "f_part": F_PART, "dt": DT,
                   "Gamma": G0, "cells": [list(c) for c in CELLS],
                   "tolerances": {"coh": TOL_COH, "p0": TOL_P0,
                                  "pow": TOL_POW, "gblock": TOL_GBLOCK,
                                  "Z": TOL_Z, "p": TOL_P, "pn": TOL_PN}},
        "checks": checks,
        "rows": rows,
        "note": ("Exact-response lemma. L1-L5 verified against the independent "
                 "exact_response full-density-matrix path. ALL ingredients are "
                 "closed form, including Pn0(t) = (1/2)[s^n0/(1+s)^(n0+1) + "
                 "sum_k C(n0,k)^2 s^(2k)/(1+s)^(2 n0+1)] (gate G7); the witness "
                 "is built entirely from closed forms. This is the per-point "
                 "response, NOT the globally optimized nuisance-robust S_max."),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(json.dumps({k: v for k, v in checks.items()
                      if not isinstance(v, (list, dict))}, indent=1))
    print("\nper-cell max deviations:")
    for r in rows:
        print("  n0=%-3d t=%-4.1f gh=%-5.3f Gam=%-6.4f  dcoh=%.1e dp0=%.1e "
              "dpn=%.1e dpow=%.1e dgblock=%.1e dZ=%.1e dp=%.1e"
              % (r["n0"], r["t"], r["gh"], r["Gam"], r["dcoh"], r["dp0"],
                 r["dpn"], r["dpow"], r["dgblock"], r["dZ"], r["dp"]))
    print("\nALL_PASS:", checks["ALL_PASS"])
    return checks["ALL_PASS"]


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)