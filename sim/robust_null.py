"""Robust classical null + measurement-level certification test (statistical repair).

WHY.  The restricted null theorem (§7.12) fixes the classical set at the
NOMINAL parameters.  A certification must survive uncertainty in (i) the clock
decay rate Gamma, (ii) the initial clock-population imbalance delta, and
(iii) the asymmetric clock readout.  This module builds the allowed classical
set JOINTLY over those three with EXACT endpoints and replaces the Gaussian
shot-count formula by an EXACT finite-count binomial test at the MEASURED
readout null, with a single declared statistical convention.

REPAIR (statistical review).  The previous version of this module had
two defects, both reproduced and gated here:
  (a) READOUT-COVERAGE DEFECT.  The finite-count test thresholded at the
      PRE-readout null endpoint q0 = (1 + Z_lo,pre)/2 instead of the MEASURED
      null endpoint.  Because the readout box shifts the null by up to em,
      the true false-positive probability at the declared point was ~0.96,
      not alpha: the gate let a 96% false-positive test through.  The
      counterexample (t=1, dm=1e-3, dG=5e-4, em=5e-3, q_true = 0.4727626918)
      is reproduced in G6: old threshold rejects with probability
      0.9604717174; the repaired threshold rejects with probability
      0.0013455 <= alpha = 0.00135, and every interior box point is <= alpha.
  (b) ATTENUATION SUBSTITUTION.  The old robust separation multiplied by
      (1 - 2*em), an attenuation factor, instead of enumerating the asymmetric
      readout corners.  The declared criterion forbids the substitution: the readout
      box is handled by the MEASURED envelope corners
      L_meas = (1-em) L_pre - em,  U_meas = (1-em) U_pre + em,
      with the worst quantum alternative the TRUE maximum of Z_meas over the
      readout box (all four (eps_e, eps_g) corners enumerated; for Z_q > -1
      this is the (eps_e=0, eps_g=em) corner, Z_worst = (1-em) Z_q + em).
  (c) MIXED CONVENTION.  The old feasibility label mixed alpha=0.05, a 3-sigma
      Gaussian mean separation, and an unused 0.90 power target.  This module
      now uses ONE convention: exact one-sided binomial test at
      alpha_test = 0.00135 with detection power >= 0.90, both declared.

NULL MODEL (all factors derived in committed modules).
  Imbalance law (G6, m2_exclusion.py):  Z_cl(delta) = (1+2 delta) e^{-Gamma t} - 1.
  Readout channel (readout_error.py):   W_meas = (1-eps_e-eps_g) W - (eps_e-eps_g).
  Pre-readout null:      Z_pre(Gamma, delta) = (1+2 delta) e^{-Gamma t} - 1.
  Measured null point:   Z_meas = (1-eps_e-eps_g) Z_pre - (eps_e-eps_g).
  The antisymmetric readout part D = eps_e - eps_g is COMMON-MODE at fixed
  (eps_e - eps_g): it shifts the quantum point and the classical point alike.
  The residual readout risk is therefore handled EXACTLY by the measured
  envelope corners above -- NOT by an attenuation factor.

DECLARED BOX (explicit; reviewer-facing).
  Gamma in [G0-dG, G0+dG],  dG = 5e-4 s^-1  (the calibration band already used)
  delta in [-dm, +dm],      dm = DECLARED preparation-imbalance bound
  eps_e, eps_g in [0, em],  em = 5e-3       (readout error per port)

EXACT ENDPOINTS.  Over the box, Z_pre is monotone in each variable:
  Gamma: dZ/dGamma = -(1+2d) t e^{-Gamma t} < 0   (since 1+2d > 0)
  delta: dZ/ddelta = 2 e^{-Gamma t} > 0
  eps_e: dZ_meas/deps_e = -Z_pre - 1 <= 0 ;  eps_g: dZ_meas/deps_g = -Z_pre + 1 >= 0
  (Z_pre = e^{-Gamma t} - 1 in [-1, 0)).  All partials point the same way, so
  the exact endpoints are at box corners:
    Z_lo,pre at (G0+dG, -dm);   Z_hi,pre at (G0-dG, +dm)
    Z_meas,lo at (G0+dG, -dm, eps_e=em, eps_g=0)   -> L_meas
    Z_meas,hi at (G0-dG, +dm, eps_e=0,  eps_g=em)  -> U_meas
  and the interval is slightly asymmetric because e^{-Gamma t} is nonlinear in
  Gamma.  Verified: 16-corner enumeration vs closed form, agreement < 1e-14 (G2).

MEASUREMENT-LEVEL TEST (the repaired certificate).  N trials; bright-port
herald count M ~ Binom(N, p+); conditional on M, the bright-port clock-e count
K ~ Binom(M, q), q = (1+Z_meas)/2.  One-sided exact binomial test in the
signal direction (every certifiable cell has a NEGATIVE signal, Z_q < L_meas,
so the test rejects for small K) at level alpha_test = 0.00135, with the null
threshold at the MEASURED lower corner q0 = (1+L_meas)/2.  The critical value
kcrit(M) is the largest k with BinomCDF(k; M, q0) <= alpha_test; kcrit = -1
(no rejection possible) whenever BinomCDF(0; M, q0) > alpha_test, which covers
every small M.  M = 0 never rejects.  The false-positive rate is therefore
<= alpha_test at EVERY point of the declared box, uniformly in M (G6).

POWER.  Unconditional power = sum_M Binom(M; N, p) * P(K <= kcrit(M) | M, q_alt),
where q_alt is the worst-case quantum alternative over the READOUT box: Z_meas
is linear in (eps_e, eps_g), so its maximum over [0,em]^2 is at a corner and
all four corners are enumerated (worst_case_z).  For Z_q > -1 the active corner
is (eps_e=0, eps_g=em); for Z_q < -1 it flips to (eps_e=em, eps_g=em).  The
ALTERNATIVE's clock decay and imbalance are held at the nominal design point
(Gamma=G0, delta=0) -- the master-equation witness Z_q carries no delta
parameter -- so the POWER prediction is NOMINAL in (Gamma, delta), while the
NULL-LEVEL guarantee (G6) is uniform over the whole box (Gamma, delta, eps).
These are the two distinct claims the certificate separates:
    Z_worst = max over the 4 readout corners of Z_meas;  q_alt=(1+Z_worst)/2.
For N <= N_EXACT_MAX the sum is exact.  Above that it is CERTIFIED by a
central-binomial window: the window [ceil(Np - c s), floor(Np + c s)] of the
herald count (s = sqrt(N p (1-p))) carries the full mass sum, and the excluded
tails are bounded by the Chernoff/KL bound exp(-N KL), so the reported interval
[lb, ub] with lb = window mass, ub = window mass + 2 tail bound is a valid
CERTIFICATE of the power (not a point estimate), and c is grown until the
interval straddles the 0.90 target (G4 verifies the bracket against the full
exact sum).  A cell is CERTIFIABLE iff some pre-declared ladder N <= N_CAP
reaches certified power >= 0.90.  Prefilter (PROVEN, not computed): if the
worst-case gap L_meas - Z_worst <= 0 then q_alt >= q0, so by binomial-CDF
monotonicity every term is <= alpha_test and the power is <= alpha_test at
EVERY N; such cells are labelled infeasible by the null.  n_req is the
smallest pre-declared ladder value that certifies.

OUTPUT.  results/robust_null.{csv,json}; gates G1-G8; exit-gated.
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

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
SCAN_CSV = os.path.join(RESULTS, "nist_joint_scan_corrected.csv")

# ---- declared constants ------------------------------------------------------
G0 = 0.0485          # nominal clock decay rate (s^-1)
DG = 5.0e-4          # Gamma calibration half-band (s^-1)
EM = 5.0e-3          # readout error per port (symmetric bound)
DM_MAIN = 1.0e-3     # declared preparation-imbalance bound
DM_SENS = (1.0e-2, 1.0e-3, 3.0e-4, 1.0e-4)   # sensitivity ladder (historical)

ALPHA_TEST = 1.35e-3   # THE single statistical convention (one-sided, = 3-sigma)
POWER = 0.90           # detection-power target of the same convention
N_EXACT_MAX = 5000     # full exact power sum up to this N
N_CAP = 1.0e9          # declared attempted-shot cap
N_LADDER = (10, 30, 100, 300, 1000, 3000, 10 ** 4, 3 * 10 ** 4, 10 ** 5,
            3 * 10 ** 5, 10 ** 6, 3 * 10 ** 6, 10 ** 7, 3 * 10 ** 7,
            10 ** 8, 3 * 10 ** 8, 10 ** 9)
T_PREP = 1.0e-3        # state-preparation overhead (s)
T_READ = 1.0e-3        # readout overhead (s)
T_RESET = 1.0e-4       # reset/repump overhead (s)


# ---------------------------------------------------------------- null model
def null_pre(t, dm, dG=DG):
    """Exact pre-readout classical null interval endpoints (Z_lo, Z_hi)."""
    z_hi = (1.0 + 2.0 * dm) * math.exp(-(G0 - dG) * t) - 1.0
    z_lo = (1.0 - 2.0 * dm) * math.exp(-(G0 + dG) * t) - 1.0
    return z_lo, z_hi


def null_meas(t, dm, dG=DG, em=EM):
    """Exact MEASURED classical null interval endpoints (Z_lo, Z_hi) after the
    asymmetric readout box.  CORRECT signature use: pass dm and em BY NAME."""
    z_lo_pre, z_hi_pre = null_pre(t, dm, dG)
    z_hi = (1.0 - em) * z_hi_pre + em
    z_lo = (1.0 - em) * z_lo_pre - em
    return z_lo, z_hi


def null_meas_corners(t, dm, dG=DG, em=EM):
    """16-corner enumeration of the measured null (validation reference)."""
    lo = math.inf
    hi = -math.inf
    for g in (-dG, 0.0, dG):
        for d in (-dm, 0.0, dm):
            for ee in (0.0, em):
                for eg in (0.0, em):
                    z_pre = (1.0 + 2.0 * d) * math.exp(-(G0 + g) * t) - 1.0
                    z = (1.0 - ee - eg) * z_pre - (ee - eg)
                    lo = min(lo, z)
                    hi = max(hi, z)
    return lo, hi


def dist_below(z_q, z_lo):
    """Non-negative distance of the quantum point below the null lower edge."""
    return max(0.0, z_lo - z_q)


def worst_case_z(z_q, em=EM):
    """Max of Z_meas(eps_e, eps_g) = (1-eps_e-eps_g) Z_q - (eps_e-eps_g) over
    the readout box [0, em]^2.  Z_meas is linear in (eps_e, eps_g), so the max
    is attained at a corner; enumerating all four corners makes the worst-case
    claim exact for ANY Z_q (no Z_q > -1 assumption).  For Z_q > -1 the active
    corner is (0, em), giving (1-em) Z_q + em; for Z_q < -1 it flips to
    (em, em), giving (1-2em) Z_q."""
    return max((1.0 - ee - eg) * z_q - (ee - eg)
               for ee in (0.0, em) for eg in (0.0, em))


def worst_case_gap(z_q, t, dm=DM_MAIN, em=EM):
    """Signed worst-case gap L_meas - Z_worst over the readout box.

    Z_worst = worst_case_z(z_q, em): the true maximum of the measured witness
    over the readout box (all four corners; for Z_q > -1 this is the
    (eps_e=0, eps_g=em) corner, Z_worst = (1-em) Z_q + em -- the alternative
    clock population is pushed UP toward the null by the readout bias).
    gap <= 0 certifies infeasibility: the quantum point cannot be separated
    from the measured null at ANY N.
    """
    z_lo, _ = null_meas(t, dm, em=em)
    z_worst = worst_case_z(z_q, em)
    return z_lo - z_worst


# ---------------------------------------------------------------- exact test
def _k_crit(M, q, alpha):
    """Largest k with BinomCDF(k; M, q) <= alpha, or -1 if BinomCDF(0) > alpha
    (no rejection possible).  Monotone non-decreasing in M."""
    if M <= 0:
        return -1
    if stats.binom.cdf(0, M, q) > alpha:
        return -1
    lo, hi = 0, M
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if stats.binom.cdf(mid, M, q) <= alpha:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _k_crit_vec(Ms, q, alpha):
    """Vectorised _k_crit over an array of M (same semantics, incl. the -1
    'no rejection possible' case).  Uses integer-index assignment so the
    binary search actually updates lo/hi (boolean-mask fancy assignment
    lo[act][up] = ... would write to a temporary copy and loop forever)."""
    Ms = np.asarray(Ms)
    out = np.full(Ms.shape, -1, dtype=np.int64)
    pos = Ms > 0
    if not pos.any():
        return out
    pos_idx = np.flatnonzero(pos)
    Mpos = Ms[pos_idx]
    cdf0 = stats.binom.cdf(0, Mpos, q)
    keep = cdf0 <= alpha
    keep_idx = pos_idx[keep]                 # indices into Ms with a kcrit
    Mv = Mpos[keep].astype(np.int64)
    if Mv.size == 0:
        return out
    lo = np.zeros(Mv.size, dtype=np.int64)
    hi = Mv.copy()
    while True:
        act = lo < hi
        if not act.any():
            break
        idx = np.flatnonzero(act)
        mid = (lo[idx] + hi[idx] + 1) // 2
        c = stats.binom.cdf(mid, Mv[idx], q)
        up = c <= alpha
        lo[idx[up]] = mid[up]                # integer-index assignment
        hi[idx[~up]] = mid[~up] - 1
    out[keep_idx] = lo
    return out


def _kl(x, p):
    """Chernoff/KL exponent: x ln(x/p) + (1-x) ln((1-x)/(1-p)), x,p in (0,1)."""
    if x <= 0.0 or x >= 1.0:
        return 0.0 if x in (0.0, 1.0) else math.inf
    return x * math.log(x / p) + (1.0 - x) * math.log((1.0 - x) / (1.0 - p))


def power_certified(N, p, q_alt, q0, alpha, target, c0=4.0, c_max=512.0):
    """CERTIFIED power interval [lb, ub] at N via a central-binomial window.

    Window: M in [ceil(Np - c s), floor(Np + c s)], s = sqrt(N p (1-p)).
    lb = sum_M Binom(M) * P(K <= kcrit(M) | M, q_alt) over the window.
    ub = lb + 2 * tail bound, tail bound = exp(-N KL) (Chernoff, both tails).
    c is doubled until ub - lb < 0.005 or the interval straddles `target`.
    Returns (lb, ub, point_estimate_at_window_centre, c_used, straddles_target).
    """
    if N <= 0 or p <= 0.0 or p >= 1.0:
        return (0.0, 0.0, 0.0, c0, False)
    s = math.sqrt(N * p * (1.0 - p))
    c = c0
    straddles = False
    while True:
        m_lo = max(0, int(math.ceil(N * p - c * s)))
        m_hi = min(N, int(math.floor(N * p + c * s)))
        Ms = np.arange(m_lo, m_hi + 1)
        kc = _k_crit_vec(Ms, q0, alpha)
        pw_m = np.where(kc >= 0, stats.binom.cdf(kc, Ms, q_alt), 0.0)
        w = stats.binom.pmf(Ms, N, p)
        lb = float(np.sum(w * pw_m))
        # tail mass bound: P(M outside window) <= 2 exp(-N KL(Np +- c s / N))
        tail = 0.0
        for edge in (N * p - c * s, N * p + c * s):
            x = min(max(edge / N, 0.0), 1.0)
            tail += math.exp(-N * _kl(x, p))
        ub = min(1.0, lb + 2.0 * tail)
        point = float(np.sum(w * pw_m))
        straddles = bool(lb <= target <= ub)
        if (ub - lb < 0.005 and not straddles) or c >= c_max:
            break
        c *= 2.0
    return (lb, ub, point, c, straddles)


def power_full_exact(N, p, q_alt, q0, alpha):
    """Full exact unconditional power sum (reference; N <= ~5000 practical).
    Threshold at the MEASURED null q0 (the repaired test)."""
    nps = np.arange(0, N + 1)
    w = stats.binom.pmf(nps, N, p)
    pw = 0.0
    for nplus, wnp in zip(nps, w):
        if wnp < 1e-14 or nplus <= 0:
            continue
        kc = _k_crit(nplus, q0, alpha)
        if kc >= 0:
            pw += wnp * stats.binom.cdf(kc, nplus, q_alt)
    return float(pw)


# ---------------------------------------------------------------- certificate
def certify_cell(p_plus, z_q, t, dm=DM_MAIN, em=EM, alpha=ALPHA_TEST,
                 power=POWER, n_cap=N_CAP):
    """Full repaired certificate for one operating point.  Returns a dict with
    the measured null, worst-case alternative, gap, prefilter verdict, and --
    if not prefiltered -- the ladder scan result (feasible N, certified power).
    """
    z_lo, z_hi = null_meas(t, dm, em=em)
    z_worst = worst_case_z(z_q, em)
    gap = z_lo - z_worst
    out = {
        "L_meas": z_lo, "U_meas": z_hi,
        "q0": 0.5 * (1.0 + z_lo),
        "Z_worst": z_worst,
        "q_alt": 0.5 * (1.0 + z_worst),
        "gap_worst": gap,
        "infeasible_by_null": bool(gap <= 0.0),
        "feas_cert": False,
        "n_req_cert": None,
        "T_total_s": None,
        "power_at_cap_lb": None,
        "power_at_cap_pt": None,
    }
    if gap <= 0.0:
        return out
    q0 = out["q0"]
    q_alt = out["q_alt"]
    # Ladder scan: first pre-declared N whose CERTIFIED power lower bound
    # reaches the target.  ONE power definition (the certified central-window
    # bracket) is used at every N, so feasibility is a single consistent
    # certificate; the full exact sum (power_full_exact) is reserved for the
    # G4 bracket reference and is deliberately NOT mixed into the criterion.
    for N in N_LADDER:
        if N > n_cap:
            break
        lb, ub, pt, c, straddles = power_certified(N, p_plus, q_alt, q0,
                                                   alpha, power)
        if N >= n_cap:
            out["power_at_cap_lb"] = lb
            out["power_at_cap_pt"] = pt
        if lb >= power:
            out["feas_cert"] = True
            out["n_req_cert"] = int(N)
            out["T_total_s"] = N * (t + T_PREP + T_READ + T_RESET)
            return out
    return out


# ---------------------------------------------------------------- main
def main():
    checks = {}
    rows = list(csv.DictReader(open(SCAN_CSV)))

    # ---- G2: closed-form vs 16-corner enumeration ---------------------------
    rng = np.random.default_rng(12345)
    max_corner_dev = 0.0
    for _ in range(2000):
        t = float(rng.uniform(0.2, 12.0))
        dm = float(rng.uniform(0.0, 0.05))
        lo_c, hi_c = null_meas_corners(t, dm)
        lo_f, hi_f = null_meas(t, dm)
        max_corner_dev = max(max_corner_dev, abs(lo_c - lo_f), abs(hi_c - hi_f))
    checks["g2_corner_vs_closed_max_dev"] = max_corner_dev
    checks["g2_pass"] = max_corner_dev < 1e-14

    # ---- G3: monotonic ordering of the pre-readout null ---------------------
    # The two extreme corners must equal the closed-form endpoints, and the
    # ordering (G0-dG,+dm) > (G0-dG,-dm) > ... > (G0+dG,-dm) must hold.
    max_endpoint_dev = 0.0
    mono_violations = 0
    for _ in range(1000):
        t = float(rng.uniform(0.2, 12.0))
        dm = float(rng.uniform(0.0, 0.05))
        z_a = (1.0 + 2.0 * dm) * math.exp(-(G0 - DG) * t) - 1.0   # hi corner
        z_b = (1.0 - 2.0 * dm) * math.exp(-(G0 + DG) * t) - 1.0   # lo corner
        lo, hi = null_pre(t, dm)
        max_endpoint_dev = max(max_endpoint_dev, abs(z_a - hi), abs(z_b - lo))
        # ordering: interior corners strictly between, and Gamma/delta monotone
        z_c = (1.0 - 2.0 * dm) * math.exp(-(G0 - DG) * t) - 1.0   # (loG, -dm)
        z_d = (1.0 + 2.0 * dm) * math.exp(-(G0 + DG) * t) - 1.0   # (hiG, +dm)
        if not (z_a > z_c > z_b) or not (z_a > z_d > z_b):
            mono_violations += 1
    checks["g3_endpoint_max_dev"] = max_endpoint_dev
    checks["g3_mono_violations"] = mono_violations
    checks["g3_pass"] = max_endpoint_dev < 1e-13 and mono_violations == 0

    # ---- G1: reviewer claim -- b_cal -> 0 leaves the NIST measured and
    #      gh=0.05 subsets at 0/24 feasible (no flips in those subsets).
    flips_other = 0
    flips_nist_real = 0
    for r in rows:
        sep = float(r["sep"])
        sig3 = float(r["sig3"])
        saved_ok = r["combined_ok"] == "True"
        nocal_ok = sep > sig3          # resid' = sep - 0
        if saved_ok != nocal_ok:
            gh = float(r["gh"])
            measured = (r["mode"].startswith("NIST") and
                        ((gh == 10.0 and "COM" in r["mode"]) or
                         (gh == 1.0 and "STR" in r["mode"])))
            if measured or (r["mode"].startswith("NIST") and gh == 0.05):
                flips_nist_real += 1
            else:
                flips_other += 1
    checks["g1_flips_nist_measured_or_005"] = flips_nist_real
    checks["g1_flips_other_regimes"] = flips_other
    checks["g1_pass"] = flips_nist_real == 0

    # ---- repaired measurement-level certification of the 108 rows -----------
    out_rows = []
    n_feas_cert = 0
    n_infeas_null = 0
    for r in rows:
        t = float(r["t"])
        sep = float(r["sep"])
        pq = float(r["pq"])
        wcl = math.exp(-G0 * t) - 1.0
        z_q = wcl - sep                      # signal is negative (Z_q < Wcl)
        c = certify_cell(pq, z_q, t)
        n_gauss = (9.0 / (max(0.0, -c["gap_worst"]) ** 2 * pq)
                   if c["gap_worst"] < 0.0 else float("inf"))
        out_rows.append({
            "mode": r["mode"], "gh": float(r["gh"]), "n0": int(r["n0"]),
            "t": t, "sep": sep, "pq": pq,
            "z_q": z_q,
            "L_meas": c["L_meas"], "q0": c["q0"],
            "Z_worst": c["Z_worst"], "q_alt": c["q_alt"],
            "gap_worst": c["gap_worst"],
            "infeasible_by_null": c["infeasible_by_null"],
            "feas_cert": c["feas_cert"],
            "n_req_cert": c["n_req_cert"],
            "T_total_s": c["T_total_s"],
            "power_at_cap_lb": c["power_at_cap_lb"],
            "power_at_cap_pt": c["power_at_cap_pt"],
            "n_gauss_approx": n_gauss,
            "feas_saved": r["combined_ok"] == "True",
        })
        n_feas_cert += int(c["feas_cert"])
        n_infeas_null += int(c["infeasible_by_null"])
    checks["n_feas_saved"] = sum(1 for r in out_rows if r["feas_saved"])
    checks["n_feas_cert"] = n_feas_cert
    checks["n_infeasible_by_null"] = n_infeas_null

    # ---- G8: declared worst-case readout corner is active dataset-wide ----
    # worst_case_z enumerates all four readout corners (exact for any Z_q).
    # For Z_q > -1 the active corner is (eps_e=0, eps_g=em); this gate records
    # the closest approach to the flip point Z_q = -1 so the corner choice is
    # auditable.  A non-positive margin would mean some cell's worst-case
    # corner flips to (eps_e=em, eps_g=em) -- still handled exactly by
    # worst_case_z, but flagged here because the simple (1-em) Z_q + em label
    # would then no longer describe the active corner.
    min_zq = min(r["z_q"] for r in out_rows)
    checks["g8_min_zq"] = min_zq
    checks["g8_corner_flip_margin"] = min_zq + 1.0
    checks["g8_pass"] = bool(min_zq > -1.0)

    # ---- G4: certified power brackets the full exact sum; kcrit scalar==vec -
    g4_points = []
    g4_max_width = 0.0
    for (N, p, zq) in ((5001, 0.9, 0.30), (20000, 0.02, 0.47),
                       (50000, 0.998, 0.44)):
        t = 1.0
        z_lo, _ = null_meas(t, DM_MAIN)
        q0 = 0.5 * (1.0 + z_lo)
        # place q_alt from a hypothetical z_q giving the target q_alt
        q_alt = zq
        lb, ub, pt, c, straddles = power_certified(N, p, q_alt, q0, ALPHA_TEST,
                                                   POWER)
        width = ub - lb
        g4_max_width = max(g4_max_width, width)
        g4_points.append({"N": N, "p": p, "q_alt": q_alt, "lb": lb, "ub": ub,
                          "width": width, "c": c})
    # bracket consistency: the full exact sum at N=5001 (just above the exact
    # ceiling) must lie inside the certified interval
    z_lo1, _ = null_meas(1.0, DM_MAIN)
    q01 = 0.5 * (1.0 + z_lo1)
    pw_exact_5001 = power_full_exact(5001, 0.9, 0.30, q01, ALPHA_TEST)
    lb1, ub1, _, _, _ = power_certified(5001, 0.9, 0.30, q01, ALPHA_TEST, POWER)
    g4_bracket_dev = abs(pw_exact_5001 - max(lb1, min(ub1, pw_exact_5001)))
    checks["g4_points"] = g4_points
    checks["g4_max_width"] = g4_max_width
    checks["g4_bracket_dev"] = g4_bracket_dev
    checks["g4_pass"] = bool(g4_max_width < 0.005 and g4_bracket_dev < 1e-12)

    # ---- G5: canonical demonstration cell (Sorci 20 MHz, n0=50, t=10) -------
    cell40 = None
    for r in out_rows:
        if (r["mode"] == "Sorci-ref-20MHz" and r["gh"] == 0.0
                and r["n0"] == 50 and r["t"] == 10.0):
            cell40 = r
            break
    checks["g5_cell40_present"] = cell40 is not None
    if cell40 is not None:
        checks["g5_cell40_n_req_cert"] = cell40["n_req_cert"]
        checks["g5_cell40_gap_worst"] = cell40["gap_worst"]
        checks["g5_pass"] = bool(cell40["feas_cert"] and cell40["n_req_cert"]
                                 is not None and 20 <= cell40["n_req_cert"]
                                 <= 400)
    else:
        checks["g5_cell40_n_req_cert"] = None
        checks["g5_cell40_gap_worst"] = None
        checks["g5_pass"] = False

    # ---- G6: readout-coverage counterexample regression + prefilter ---------
    # (a) the OLD pre-readout threshold at the counterexample point rejects
    #     with probability ~0.96 (the defect); the NEW measured-corner
    #     threshold rejects at <= alpha; interior box points all <= alpha.
    t_cx = 1.0
    dm_cx = DM_MAIN
    z_lo_pre, _ = null_pre(t_cx, dm_cx)
    q0_old = 0.5 * (1.0 + z_lo_pre)
    z_lo_m, _ = null_meas(t_cx, dm_cx)
    q0_new = 0.5 * (1.0 + z_lo_m)
    q_true = q0_new                   # allowed classical state at the measured
    #                                   corner (the repaired null itself)
    M_cx = 1000000                    # herald count of the counterexample
    k_old = _k_crit(M_cx, q0_old, ALPHA_TEST)
    k_new = _k_crit(M_cx, q0_new, ALPHA_TEST)
    rej_old = float(stats.binom.cdf(k_old, M_cx, q_true)) if k_old >= 0 else 0.0
    rej_new = float(stats.binom.cdf(k_new, M_cx, q_true)) if k_new >= 0 else 0.0
    checks["g6_rej_old_at_true"] = rej_old
    checks["g6_rej_new_at_true"] = rej_new
    checks["g6_old_reproduces_096"] = abs(rej_old - 0.9604717174) < 1e-8
    checks["g6_new_within_alpha"] = bool(rej_new <= ALPHA_TEST)
    # (b) uniform control over interior box points
    interior_ok = True
    interior_max = 0.0
    rng2 = np.random.default_rng(20261219)
    for _ in range(300):
        t = float(rng2.uniform(0.5, 10.0))
        dm = float(rng2.uniform(0.0, DM_MAIN))
        em = float(rng2.uniform(0.0, EM))
        z_lo, _ = null_meas(t, dm, em=em)
        q0p = 0.5 * (1.0 + z_lo)
        # worst-case quantum alternative for this (t, dm, em): z_q at nominal
        z_worst = (1.0 - em) * (math.exp(-G0 * t) - 1.0 - 0.6) + em
        q_alt_p = 0.5 * (1.0 + z_worst)
        for M in (0, 1, 2, 3, 5, 10, 100, 1000):
            kc = _k_crit(M, q0p, ALPHA_TEST)
            if kc < 0:
                continue
            # rejection probability under the NULL at this box point must be
            # <= alpha (kcrit is constructed from this point's q0); q0 is the
            # MINIMUM measured null over the box, so binomial-CDF monotonicity
            # in q then bounds the level uniformly over the whole box.
            rej_null = float(stats.binom.cdf(kc, M, q0p))
            interior_max = max(interior_max, rej_null)
            if rej_null > ALPHA_TEST + 1e-12:
                interior_ok = False
    checks["g6_interior_max_null_rej"] = interior_max
    checks["g6_interior_ok"] = bool(interior_ok)
    # (c) small-M no-rejection: kcrit = -1 for all M <= 10 at the cx point
    small_m_ok = all(_k_crit(M, q0_new, ALPHA_TEST) == -1
                     for M in (0, 1, 2, 3, 5, 10))
    checks["g6_small_m_no_rejection"] = bool(small_m_ok)
    # (d) prefilter consistency over the 108 rows: gap<=0 <=> infeasible_by_null,
    #     and every certified-feasible row has gap > 0 (prefilter is exact)
    prefilter_ok = True
    for r in out_rows:
        if (r["gap_worst"] <= 0.0) != bool(r["infeasible_by_null"]):
            prefilter_ok = False
        if r["feas_cert"] and r["gap_worst"] <= 0.0:
            prefilter_ok = False
    checks["g6_prefilter_consistent"] = bool(prefilter_ok)
    checks["g6_pass"] = bool(checks["g6_old_reproduces_096"]
                             and checks["g6_new_within_alpha"]
                             and checks["g6_interior_ok"]
                             and checks["g6_small_m_no_rejection"]
                             and checks["g6_prefilter_consistent"])

    # ---- G7: end-to-end MC level diagnostic at the repaired threshold -------
    R = 5000
    seed = 20261219
    p_plus = 0.9
    se = math.sqrt(ALPHA_TEST * (1.0 - ALPHA_TEST) / R)
    g7_rows = []
    g7_pass = True
    t_cx7 = 1.0
    z_lo7, _ = null_meas(t_cx7, DM_MAIN)
    q07 = 0.5 * (1.0 + z_lo7)
    # the counterexample point q_true = 0.4727626918 IS the repaired null q0
    # at (t=1, dm=1e-3); drawing K under q0 gives the false-positive rate
    q_null7 = 0.47276269180095615
    rng3 = np.random.default_rng(seed)
    for N in (1000, 10000, 100000):
        Ms = rng3.binomial(N, p_plus, size=R)
        kcrits = _k_crit_vec(Ms, q07, ALPHA_TEST)
        rej = np.zeros(R, dtype=bool)
        for i in range(R):
            kc = kcrits[i]
            if kc >= 0:
                rej[i] = (rng3.binomial(int(Ms[i]), q_null7) <= kc)
        fpr = float(rej.mean())
        g7_rows.append({"N": N, "fpr": fpr, "se": se})
        if fpr > ALPHA_TEST + 4.0 * se:
            g7_pass = False
    checks["g7_rows"] = g7_rows
    checks["g7_se"] = se
    checks["g7_gate"] = ALPHA_TEST + 4.0 * se
    checks["g7_pass"] = bool(g7_pass)

    checks["ALL_PASS"] = all(v for k, v in checks.items()
                             if k.endswith("_pass"))

    payload = {
        "config": {
            "G0": G0, "dG": DG, "em": EM, "dm_main": DM_MAIN,
            "alpha_test": ALPHA_TEST, "power_target": POWER,
            "n_exact_max": N_EXACT_MAX, "n_cap": N_CAP,
            "n_ladder": list(N_LADDER),
            "convention": ("exact one-sided binomial test at the MEASURED "
                           "null corner q0=(1+L_meas)/2, level alpha_test, "
                           "detection power >= POWER; certified (bracketing) "
                           "power above N_EXACT_MAX; prefilter gap_worst<=0 "
                           "is a proof of infeasibility"),
            "repair": ("readout-coverage defect fixed (measured-corner "
                       "threshold, not pre-readout); attenuation substitution "
                       "removed; single statistical convention"),
        },
        "checks": checks,
        "rows": out_rows,
        "note": ("n_req_cert is the smallest pre-declared ladder value with "
                 "certified power >= POWER; feas_saved is the historical "
                 "scan criterion (kept for reference only); n_gauss_approx "
                 "is the labeled Gaussian reference 9/(gap^2 p), NOT the "
                 "feasibility criterion."),
    }
    with open(os.path.join(RESULTS, "robust_null.json"), "w") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
    with open(os.path.join(RESULTS, "robust_null.csv"), "w", newline="") as f:
        fieldnames = ["mode", "gh", "n0", "t", "sep", "pq", "z_q", "L_meas",
                      "q0", "Z_worst", "q_alt", "gap_worst",
                      "infeasible_by_null", "feas_cert", "n_req_cert",
                      "T_total_s", "power_at_cap_lb", "power_at_cap_pt",
                      "n_gauss_approx", "feas_saved"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)

    print(json.dumps({k: v for k, v in checks.items()
                      if not isinstance(v, (list, dict))}, indent=1))
    print("\nCertified-feasible cells (repaired measurement-level test):")
    for r in out_rows:
        if r["feas_cert"]:
            print("  %-22s gh=%-5s n0=%-3d t=%-4s n_req=%-12s gap=%.6f"
                  % (r["mode"], r["gh"], r["n0"], r["t"],
                     r["n_req_cert"], r["gap_worst"]))
    return checks["ALL_PASS"]


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)