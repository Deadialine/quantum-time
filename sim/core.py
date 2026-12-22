"""
core.py — Unitary core for trapped-ion proper-time clock simulation (T1).

Physics (Sorci et al., arXiv:2509.09573; SPEC.md):
    H = Hc + hbar*w*(n+1/2) + Hc*P^2/(2 m c^2),      Hc = hbar*wc*|e><e|
    eps_c = hbar*wc/(m c^2),  eps_m = hbar*w/(m c^2),  eps_m*wc = eps_c*w

The proper-time term slows the clock for higher motional occupation:
    wc'(n) = wc*(1 - eps_m*(2n+1)/4)                (Eq. 6, paper)
which is the anchor used everywhere here (it fixes the sign unambiguously).

Leading-order (Eq. 6) evolution, interaction frame w.r.t. the clock laser
(carrier e^{-i wc t} dropped; the common trap factor e^{-i w t (n+1/2)} acts
only on the motion and cancels in the reduced clock):

    |psi(t)> = ( |g>|phi> + |e> e^{-i wc'(n) t} |phi> ) / sqrt2
    =>  2 rho_eg = <phi| e^{+i beta (2 n+1)} |phi>,   beta = eps_m wc t / 4

Visibility V(t) = 2|rho_eg|,  phase = arg(2 rho_eg)  (interaction frame).

Full Eq.(1) evolution (includes U_cm ~ Hc P^2 and the exact trap structure) is
built from the Fock-space Hamiltonian and used as the unambiguous arbiter and
for the qSODS (quantum second-order Doppler) check.
"""
from __future__ import annotations
import os

# Pin BLAS to 1 thread BEFORE numpy import (WSL OpenBLAS spawns 64 threads and thrashes).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
from scipy.linalg import expm

# ----------------------------------------------------------------------------
# Constants and platforms
# ----------------------------------------------------------------------------
HBAR = 1.054571817e-34          # J s
C_LIGHT = 2.99792458e8          # m/s
U_MASS = 1.66053906660e-27      # kg

class Platform:
    """Trapped-ion clock platform. wc in rad/s, mass in atomic mass units."""
    def __init__(self, name: str, mass_u: float, wc_hz: float):
        self.name = name
        self.mass_u = mass_u
        self.wc_hz = wc_hz
        self.wc = 2.0 * np.pi * wc_hz

    def eps_c(self) -> float:
        return HBAR * self.wc / (self.mass_u * U_MASS * C_LIGHT ** 2)

    def eps_m(self, w: float) -> float:
        """w in rad/s (trap angular frequency)."""
        return HBAR * w / (self.mass_u * U_MASS * C_LIGHT ** 2)


# 27Al+ clock: 267 nm line, wc = 2*pi*1121 THz. 10B+: wc = 2*pi*1119 THz.
AL = Platform("27Al+", 27.0, 1121e12)
B10 = Platform("10B+", 10.0, 1119e12)

# Trap angular frequencies used (rad/s): 1, 5, 20 MHz.
TRAPS_MHZ = {"1MHz": 1e6, "5MHz": 5e6, "20MHz": 20e6}


def trap_w(mhz: float) -> float:
    return 2.0 * np.pi * mhz * 1.0e6


# ----------------------------------------------------------------------------
# Fock-space operators and motional states
# ----------------------------------------------------------------------------
def a_matrix(N: int) -> np.ndarray:
    """Lowering operator a|n> = sqrt(n)|n-1> in Fock basis (N x N)."""
    a = np.zeros((N, N))
    for n in range(1, N):
        a[n - 1, n] = np.sqrt(n)
    return a


def squeeze_matrix(r: float, N: int) -> np.ndarray:
    """S(r) = exp( (r/2)(a^2 - a^2dagger) ); S(r)|0> is squeezed vacuum."""
    a = a_matrix(N)
    a2 = a @ a
    return expm(0.5 * r * (a2 - a2.T))


def thermal_probabilities(nbar: float, N: int) -> np.ndarray:
    x = nbar / (1.0 + nbar)
    n = np.arange(N)
    return (1.0 - x) * x ** n


def thermal_amplitudes(nbar: float, N: int) -> np.ndarray:
    """Pure-state unraveling of the thermal state (real positive amplitudes);
    gives the same reduced-clock coherence as the mixed state."""
    return np.sqrt(thermal_probabilities(nbar, N))


def coherent_amplitudes(alpha: float, N: int) -> np.ndarray:
    n = np.arange(N)
    from scipy.special import gammaln
    logamp = -0.5 * alpha ** 2 + n * np.log(alpha) - 0.5 * gammaln(n + 1)
    return np.exp(logamp)


def squeezed_amplitudes(r: float, N: int) -> np.ndarray:
    return squeeze_matrix(r, N)[:, 0]


# ----------------------------------------------------------------------------
# Evolution operators (interaction frame: carrier e^{-i wc t} dropped)
# ----------------------------------------------------------------------------
def _p2_x2(N: int):
    """P^2 and X^2 with P = i(a^d - a)/sqrt2, X = (a + a^d)/sqrt2."""
    a = a_matrix(N)
    n = np.arange(N)
    # P^2 = (n+1/2) - (a^2 + a^2dagger)/2.  The (n+1/2) term MUST be a diagonal
    # matrix; a bare 1-D array would be broadcast across every row (bug fixed
    # 2026-12: it corrupted ue_matrix_eq1 / coherence_full, the Eq.(1) arbiter).
    P2 = np.diag(n + 0.5) - 0.5 * (a @ a + (a @ a).T)
    X = (a + a.T) / np.sqrt(2.0)
    X2 = X @ X
    return P2, X2


def ug_matrix(t: float, w: float, N: int) -> np.ndarray:
    """Ground-state motional propagator (no carrier): e^{-i w t (n+1/2)}."""
    n = np.arange(N)
    return np.diag(np.exp(-1j * w * (n + 0.5) * t))


def ue_matrix_eq6(t: float, plat: Platform, w: float, N: int) -> np.ndarray:
    """Eq.(6) e-block propagator in the interaction frame:
    diagonal phase e^{+i beta (2n+1)}, beta = eps_m wc t / 4."""
    epsm = plat.eps_m(w)
    beta = epsm * plat.wc * t / 4.0
    n = np.arange(N)
    return np.diag(np.exp(1j * beta * (2.0 * n + 1.0)))


def ue_matrix_eq1(t: float, plat: Platform, w: float, N: int) -> np.ndarray:
    """Full Eq.(1) e-block propagator, interaction frame (carrier dropped):
    H_e/hbar - wc = w[(1-eps_c)P^2 + X^2]/2  (includes U_cm)."""
    epsc = plat.eps_c()
    P2, X2 = _p2_x2(N)
    He = w * ((1.0 - epsc) * P2 + X2) / 2.0
    return expm(-1j * He * t)


def ue_matrix_eq3(t: float, plat: Platform, w: float, N: int, zeta=None):
    """Eq.(3)/C4 e-block propagator, interaction frame (carrier dropped):
    U_e = S(zeta) e^{-i lambda w t (n+1/2)} S(zeta)^dagger,
    zeta = -ln(1-eps_c)/4 ~= eps_c/4,  lambda = 1 - eps_c."""
    epsc = plat.eps_c()
    if zeta is None:
        zeta = -np.log(1.0 - epsc) / 4.0
    lam = 1.0 - epsc
    n = np.arange(N)
    S = squeeze_matrix(zeta, N)
    D = np.diag(np.exp(-1j * lam * w * (n + 0.5) * t))
    return S @ D @ S.conj().T


# ----------------------------------------------------------------------------
# Reduced-clock coherence (the central object)
# ----------------------------------------------------------------------------
def coherence_eq6(weights: np.ndarray, t: float, plat: Platform, w: float) -> complex:
    """2 rho_eg (interaction frame) for a motional state with Fock weights
    `weights` (must sum to 1), under Eq.(6) proper-time evolution."""
    epsm = plat.eps_m(w)
    beta = epsm * plat.wc * t / 4.0
    n = np.arange(len(weights))
    return np.sum(weights * np.exp(1j * beta * (2.0 * n + 1.0)))


def coherence_full(psi_m: np.ndarray, t: float, plat: Platform, w: float,
                   order: str = "eq1") -> complex:
    """2 rho_eg (interaction frame) = <psi_m| U_g^dagger U_e |psi_m> for the
    full Eq.(1) (order='eq1') or Eq.(3) (order='eq3') evolution."""
    N = len(psi_m)
    Ug = ug_matrix(t, w, N)
    if order == "eq1":
        Ue = ue_matrix_eq1(t, plat, w, N)
    elif order == "eq3":
        Ue = ue_matrix_eq3(t, plat, w, N)
    else:
        raise ValueError(order)
    return np.vdot(psi_m, Ug.conj().T @ (Ue @ psi_m))


def visibility_phase(z: complex):
    """V = 2|rho_eg| = |z|; phase = arg(z) (interaction frame)."""
    return abs(z), np.angle(z)


# ----------------------------------------------------------------------------
# Analytic formulas (paper + SPEC)
# ----------------------------------------------------------------------------
def V_exact_squeezed(r: float, t: float, plat: Platform, w: float) -> float:
    """Exact squeezed-vacuum visibility (SPEC / paper Eq.12 exact form):
    V = [1 + sinh^2(2r) sin^2(eps_m wc t / 2)]^{-1/4}
      = [cosh^2(2r) sin^2(eps_m wc t/2) + cos^2(eps_m wc t/2)]^{-1/4}."""
    epsm = plat.eps_m(w)
    psi = epsm * plat.wc * t
    return (1.0 + np.sinh(2.0 * r) ** 2 * np.sin(psi / 2.0) ** 2) ** (-0.25)


def V_approx_squeezed(r: float, t: float, plat: Platform, w: float) -> float:
    """First-order approximation (paper Eq.12, source of the '0.93' headline):
    V ~= 1 - (eps_m wc t)^2 sinh^2(2r) / 16."""
    epsm = plat.eps_m(w)
    return 1.0 - (epsm * plat.wc * t) ** 2 * np.sinh(2.0 * r) ** 2 / 16.0


def z_thermal_int(nbar: float, t: float, plat: Platform, w: float) -> complex:
    """Exact thermal 2 rho_eg (interaction frame), closed geometric form:
    z = e^{i beta} / ((1+nbar) - nbar e^{2 i beta}),  beta = eps_m wc t / 4."""
    epsm = plat.eps_m(w)
    beta = epsm * plat.wc * t / 4.0
    return np.exp(1j * beta) / ((1.0 + nbar) - nbar * np.exp(2j * beta))


def V_thermal(nbar: float, t: float, plat: Platform, w: float) -> float:
    """Exact thermal visibility: V = [1 + 4 nbar (1+nbar) sin^2(beta)]^{-1/2}."""
    epsm = plat.eps_m(w)
    beta = epsm * plat.wc * t / 4.0
    return (1.0 + 4.0 * nbar * (1.0 + nbar) * np.sin(beta) ** 2) ** (-0.5)


def V_thermal_C1(nbar: float, t: float, plat: Platform, w: float) -> float:
    """Appendix C1 visibility: [cos^2(eps) + sin^2(eps)(2nbar+1)^2]^{-1/2},
    eps = eps_c w t / 4.  (Algebraically identical to V_thermal.)"""
    epsc = plat.eps_c()
    eps = epsc * w * t / 4.0
    return (np.cos(eps) ** 2 + np.sin(eps) ** 2 * (2.0 * nbar + 1.0) ** 2) ** (-0.5)


def phase_thermal_C1(nbar: float, t: float, plat: Platform, w: float) -> float:
    """Appendix C1 interaction-frame phase: arctan(tan(eps)(2nbar+1))."""
    epsc = plat.eps_c()
    eps = epsc * w * t / 4.0
    return np.arctan(np.tan(eps) * (2.0 * nbar + 1.0))


def z_C8(t: float, plat: Platform, w: float, zeta=None) -> complex:
    """Appendix C8 (rho_m = |0>): interaction-frame 2 rho_eg:
    z = e^{(i w t/2)(lambda-1)} (cosh^2 zeta - e^{2 i lambda w t} sinh^2 zeta)^{-1/2}."""
    epsc = plat.eps_c()
    if zeta is None:
        zeta = -np.log(1.0 - epsc) / 4.0
    lam = 1.0 - epsc
    pref = np.exp(1j * w * t / 2.0 * (lam - 1.0))
    return pref * (np.cosh(zeta) ** 2 - np.exp(2j * lam * w * t) * np.sinh(zeta) ** 2) ** (-0.5)


def V_C9(t: float, plat: Platform, w: float, zeta=None) -> float:
    """Appendix C9 visibility (as transcribed): [sech^2/(1+tanh^4-2tanh^2 cos)]^{1/4}."""
    epsc = plat.eps_c()
    if zeta is None:
        zeta = -np.log(1.0 - epsc) / 4.0
    th = np.tanh(zeta)
    denom = 1.0 + th ** 4 - 2.0 * th ** 2 * np.cos(2.0 * (1.0 - epsc) * w * t)
    return ((1.0 / np.cosh(zeta) ** 2) / denom) ** 0.25


# ----------------------------------------------------------------------------
# Frequency-shift extraction
# ----------------------------------------------------------------------------
def fit_shift(t_grid: np.ndarray, phase_grid: np.ndarray, plat: Platform):
    """Linear fit of interaction-frame phase phi(t); returns
    (dnu_nu, slope) with dnu/nu = -slope/wc  (phase = -(dnu/nu) wc t)."""
    # unwrap then linear least squares
    ph = np.unwrap(phase_grid)
    slope, intercept = np.polyfit(t_grid, ph, 1)
    return -slope / plat.wc, slope, intercept


# ----------------------------------------------------------------------------
# T1 runner
# ----------------------------------------------------------------------------
def run_t1(results_dir: str, N: int = 60, verbose: bool = True):
    """Execute T1: validation gate + convergence + shift checks.
    Returns a dict of all numbers (also written to CSV/PNG by run_all)."""
    os.makedirs(results_dir, exist_ok=True)
    out = {}

    plat = AL
    w = trap_w(20.0)
    epsm = plat.eps_m(w)
    epsc = plat.eps_c()
    out["platform"] = {"name": plat.name, "mass_u": plat.mass_u,
                       "wc_hz": plat.wc_hz, "eps_m": epsm, "eps_c": epsc,
                       "eps_m_wc": epsm * plat.wc}
    out["trap_mhz"] = 20.0

    # ---- GATE: squeezed vacuum r=2.26, t=1s ----
    # NB: strongly squeezed states need a LARGE Fock basis (tail weight is not
    # negligible at N=60); the converged value requires N>=300-600. We compute
    # the gate visibility at N_gate=600 (converged to machine precision) and
    # keep the N=60 value as a diagnostic of the truncation error.
    r_gate, t_gate = 2.26, 1.0
    N_gate = 600
    psi = squeezed_amplitudes(r_gate, N)          # diagnostic basis (N=60)
    P = np.abs(psi) ** 2
    z = coherence_eq6(P, t_gate, plat, w)
    V_num60, _ = visibility_phase(z)
    psi_g600 = squeezed_amplitudes(r_gate, N_gate)
    z_g600 = coherence_eq6(np.abs(psi_g600) ** 2, t_gate, plat, w)
    V_num, _ = visibility_phase(z_g600)            # converged
    V_ex = V_exact_squeezed(r_gate, t_gate, plat, w)
    V_ap = V_approx_squeezed(r_gate, t_gate, plat, w)
    out["gate"] = {
        "r": r_gate, "t": t_gate, "N": N_gate,
        "V_numerical": float(V_num),
        "V_numerical_N60_diagnostic": float(V_num60),
        "V_exact_analytic": float(V_ex),
        "V_approx_analytic": float(V_ap),
        "paper_headline": 0.93,
        "gate_window": [0.925, 0.935],
        "V_num_minus_exact": float(V_num - V_ex),
    }
    # tail weight (recompute with a large basis, diagnostic only)
    P_big = np.abs(squeezed_amplitudes(r_gate, 400)) ** 2
    out["gate"]["P_n_gt_40"] = float(P_big[40:].sum())
    out["gate"]["P_n_gt_60"] = float(P_big[60:].sum())
    out["gate"]["P_n_gt_80"] = float(P_big[80:].sum())
    out["gate"]["P_n_gt_150"] = float(P_big[150:].sum())

    # ---- Convergence N = 40/60/80 (+ diagnostic beyond) ----
    conv_rows = []
    for Nc in [40, 60, 80, 120, 200, 400]:
        psi_c = squeezed_amplitudes(r_gate, Nc)
        P_c = np.abs(psi_c) ** 2
        z_c = coherence_eq6(P_c, t_gate, plat, w)
        V_c, ph_c = visibility_phase(z_c)
        conv_rows.append({"N": Nc, "V": float(V_c), "phase": float(ph_c),
                          "dV_vs_exact": float(V_c - V_ex)})
    out["convergence_squeezed"] = conv_rows

    # ground-state convergence (should be machine precision at all N)
    conv_ground = []
    for Nc in [40, 60, 80]:
        psi_g = np.zeros(Nc); psi_g[0] = 1.0
        z_g = coherence_eq6(np.abs(psi_g) ** 2, t_gate, plat, w)
        V_g, ph_g = visibility_phase(z_g)
        conv_ground.append({"N": Nc, "V": float(V_g), "phase": float(ph_g)})
    out["convergence_ground"] = conv_ground

    # ---- vSODS / SODS / sqSODS shifts ----
    # ground-state phase accumulation -> dnu/nu = -eps_m/4
    t_grid = np.linspace(0.0, 2.0, 41)
    psi_g = np.zeros(N); psi_g[0] = 1.0
    ph_g = np.array([np.angle(coherence_eq6(np.abs(psi_g) ** 2, t, plat, w)) for t in t_grid])
    dnu_g, slope_g, _ = fit_shift(t_grid, ph_g, plat)
    out["shifts"] = {
        "vSODS_measured": float(dnu_g),
        "vSODS_predicted": float(-epsm / 4.0),
        "vSODS_rel_err": float(abs(dnu_g + epsm / 4.0) / (epsm / 4.0)),
    }
    # thermal SODS
    nbar = 5.0
    P_th = thermal_probabilities(nbar, 300)
    t_grid_th = np.linspace(0.0, 0.2, 41)   # short window: clean first-order slope
    ph_th = np.array([np.angle(coherence_eq6(P_th, t, plat, w)) for t in t_grid_th])
    dnu_th, _, _ = fit_shift(t_grid_th, ph_th, plat)
    out["shifts"]["SODS_fit_window_s"] = [0.0, 0.2]
    out["shifts"]["SODS_measured_nbar5"] = float(dnu_th)
    out["shifts"]["SODS_predicted_nbar5"] = float(-epsm * (2 * nbar + 1) / 4.0)
    # squeezed sqSODS (Eq. 11): -(eps_m/4) cosh(2r).
    # The leading-order (linear-in-t) formula is only valid at SHORT t for a
    # strongly squeezed state (higher-order terms ~ psi^2 sinh^2(2r)/16 grow
    # fast); fit over t in [0, 0.1] s to isolate the clean first-order slope.
    P_sq = np.abs(squeezed_amplitudes(r_gate, 600)) ** 2
    t_grid_sq = np.linspace(0.0, 0.1, 51)
    ph_sq = np.array([np.angle(coherence_eq6(P_sq, t, plat, w)) for t in t_grid_sq])
    dnu_sq, _, _ = fit_shift(t_grid_sq, ph_sq, plat)
    out["shifts"]["sqSODS_fit_window_s"] = [0.0, 0.1]
    out["shifts"]["sqSODS_total_measured_r2.26"] = float(dnu_sq)
    out["shifts"]["sqSODS_total_predicted"] = float(-epsm * np.cosh(2 * r_gate) / 4.0)
    out["shifts"]["sqSODS_component_predicted"] = float(-epsm * np.cosh(2 * r_gate) / 4.0 + epsm / 4.0)

    # ---- full Eq.(1) evolution cross-check (qSODS) at the gate point ----
    # Use the CONVERGED N=600 state so this is a like-for-like comparison with
    # V_num (also N=600).  (Previously fed the N=60 diagnostic state, which is
    # unconverged at r=2.26, confounding the Fock-truncation error with the
    # Eq.(1) check.)
    z1 = coherence_full(psi_g600, t_gate, plat, w, order="eq1")
    V1, ph1 = visibility_phase(z1)
    z8 = z_C8(t_gate, plat, w)
    V8, ph8 = visibility_phase(z8)
    out["eq1_check"] = {
        "V_eq1_numerical": float(V1),
        "V_eq6_leading": float(V_num),
        "V_C8_analytic": float(V8),
        "phase_eq1": float(ph1),
        "phase_C8": float(ph8),
        "phase_C10_leading": float(-epsc * w * t_gate / 4.0),
        "qSODS_visibility_scale_eps_c_sq_16": float(epsc ** 2 / 16.0),
    }

    # ---- explicit gate verdict ----
    s = out["shifts"]
    checks = {
        "V_converged_to_exact": abs(out["gate"]["V_num_minus_exact"]) < 1e-5,
        "V_approx_matches_paper_0.93": abs(out["gate"]["V_approx_analytic"] - 0.93) < 0.005,
        "vSODS_rel_err_lt_1e-3": s["vSODS_rel_err"] < 1e-3,
        "sqSODS_first_order_within_5pct": (
            abs(s["sqSODS_total_measured_r2.26"] - s["sqSODS_total_predicted"])
            / abs(s["sqSODS_total_predicted"]) < 0.05),
    }
    out["gate_checks"] = checks
    out["gate_pass"] = all(checks.values())

    if verbose:
        g = out["gate"]
        print("[T1 GATE] r=%.2f t=%.1f s  %s  %s" % (r_gate, t_gate, plat.name, "20MHz"))
        print("  V_numerical(N=%d) = %.6f   (N=60 diagnostic = %.6f)" % (g["N"], g["V_numerical"], g["V_numerical_N60_diagnostic"]))
        print("  V_exact_analytic = %.6f   (V_num - V_exact = %+.2e)" % (g["V_exact_analytic"], g["V_num_minus_exact"]))
        print("  V_approx_analytic = %.6f  (paper headline 0.93; gate window 0.93+/-0.005)" % g["V_approx_analytic"])
        print("  tail weight: P(n>40)=%.4f P(n>60)=%.4f P(n>80)=%.4f P(n>150)=%.4f"
              % (g["P_n_gt_40"], g["P_n_gt_60"], g["P_n_gt_80"], g["P_n_gt_150"]))
        s = out["shifts"]
        print("  vSODS measured = %.4e  predicted = %.4e  rel.err = %.2e"
              % (s["vSODS_measured"], s["vSODS_predicted"], s["vSODS_rel_err"]))
        print("  SODS(nbar=5) measured = %.4e predicted = %.4e"
              % (s["SODS_measured_nbar5"], s["SODS_predicted_nbar5"]))
        print("  sqSODS total(r=2.26) measured = %.4e predicted = %.4e"
              % (s["sqSODS_total_measured_r2.26"], s["sqSODS_total_predicted"]))
    return out


def structural_ok(obj):
    """Recursive finiteness gate for producer outputs (dict/list/tuple/scalar).

    Returns True iff every numeric leaf is finite. Used by descriptive
    producers whose __main__ must still gate its exit code (a module that
    cannot fail is not a verification, but a descriptive probe has no
    pass/fail criterion beyond "ran and produced finite numbers").
    """
    if isinstance(obj, dict):
        return all(structural_ok(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(structural_ok(v) for v in obj)
    if isinstance(obj, str) or obj is None:
        return True
    try:
        return bool(np.isfinite(np.asarray(obj)))
    except (TypeError, ValueError):
        return True


if __name__ == "__main__":
    out = run_t1("results")
    raise SystemExit(0 if out["gate_pass"] else 1)
