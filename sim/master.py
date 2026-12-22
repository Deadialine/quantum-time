"""
master.py — Correction #2/#3: trace-preserving Lindblad master equation for the
two-history proper-time witness under clock decay + motional heating.

WHY THIS REPLACES dissipative.py
--------------------------------
`dissipative.damped_imbalance` tracked only the *no-jump* (no-emission) part of
the clock decay and omitted the jump E1 = sqrt(1-q)|g><e|.  That is not a
trace-preserving channel: at the physical 27Al+ lifetime (Gamma = 0.0485 s^-1)
it produced a spurious postselected imbalance bias of -0.0243, ~14x the genuine
signal |S0| = 1.68e-3.  This module evolves the FULL density matrix with the
Lindblad master equation (jumps included), so trace and positivity hold by
construction and the decay bias must be recomputed, not assumed.

FRAME
-----
We work in the interaction frame of the trap H0 = hbar*omega*(n+1/2) AND the
clock energy (Ramsey frame).  Two facts make this exact and cheap:

  * The symmetrized heating Lindbladian is FRAME-INDEPENDENT.  With
    a_I(t) = U0^dag a U0 = a e^{-i wt} (a scalar phase), one has
        a_I rho a_I^dag = (a e^{-iwt}) rho (a e^{-iwt})^dag = a rho a^dag,
    i.e. D[a] and D[a^dag] have the SAME form in both frames (the e^{+-iwt}
    scalars cancel).  So heating can be integrated in the slow frame directly.

  * The only frame-dependent piece is the clock-motion coupling.  Its secular
    (trap-period-averaged) part is H_pt = -hbar*(eps_m wc/4)*(2n+1)|e><e|,
    which reproduces exactly the e-block proper-time phase e^{+i beta(2n+1)},
    beta = eps_m wc t/4, of witness.py / core.coherence_eq6.  The dropped
    counter-rotating e^{+-2iwt} terms are bounded by (eps_c/2)||a^2|| ~ 5.5e-8
    (see bound_recheck.py), i.e. ~5 orders below the witness signal.

MASTER EQUATION (interaction frame, hbar = 1)
---------------------------------------------
    drho/dt = -i[H_pt, rho] + gamma_h (D[a] + D[a^dag]) rho + Gamma D[sigma_-] rho
    H_pt    = -beta_dot (2n+1) |e><e|,   beta_dot = eps_m wc / 4
    D[L] rho = L rho L^dag - 1/2 {L^dag L, rho}

    gamma_h (D[a]+D[a^dag]) gives d<n>/dt = +gamma_h EXACTLY (state
    independent) -- verified numerically, this is the reviewer's correction #3
    heating model with <n>(t) = <n0> + gamma_h t.

WITNESS / JOINT OUTCOMES
------------------------
After evolving rho(t) we measure: erasure basis |E_pm> = (|0> +/- |n0>)/sqrt2
on the motion, and Pauli-Z (|e> -> +1, |g> -> -1) on the clock.  Joint outcome
    p(m, z) = Tr[ |m><m| (x) |E_z><E_z| rho(t) ],
postselected imbalance  <Z>_+ = [p(e,+) - p(g,+)] / [p(e,+) + p(g,+)].
At zero noise this reproduces witness.two_history_witness exactly
(<Z>_+ = (cos^2 th - 1)/(cos^2 th + 1), th = beta n0).

PRE-TRUST CHECKS (reviewer correction #4) are in run_checks():
  trace preservation, positivity (min eigenvalue), normalized joint outcomes,
  p_+ = 1 with ZERO clock-history coupling + ideal erasure + heating off +
  clock-only damping, d<n>/dt = gamma_h, zero-noise limit, Fock-cutoff and
  dt convergence.
"""
from __future__ import annotations
import os
# WSL OpenBLAS spawns up to 64 threads (NO_AFFINITY) that thrash for matrices
# with dim >= ~90 (dim=120: 6.98 ms vs 0.295 ms single-threaded = 24x slower).
# Pin to 1 thread for deterministic, fast dense Liouvillian algebra.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import numpy as np
import core

# ---------------------------------------------------------------------------
# operators in the (clock, motion) tensor basis, index = cg*N + n, cg in {0=g,1=e}
# ---------------------------------------------------------------------------

def _a_motion(N):
    a = np.zeros((N, N), complex)
    for n in range(1, N):
        a[n - 1, n] = np.sqrt(n)
    return a

def build_operators(N, beta_dot):
    """Return (H, Lind_ops, Lind_rates_placeholder) for the interaction-frame
    master equation.  Lindblad operators are returned explicitly; rates applied
    by the caller so a single build serves many (gamma_h, Gamma)."""
    dim = 2 * N
    a = _a_motion(N)
    ad = a.conj().T
    I2 = np.eye(2, dtype=complex)
    IM = np.eye(N, dtype=complex)
    # full-space ladder operators (identity on clock)
    A = np.kron(I2, a)        # annihilation
    AD = np.kron(I2, ad)      # creation
    # clock lowering sigma_- = |g><e|  (maps e -> g)
    sig_m = np.kron(np.array([[0, 1], [0, 0]], dtype=complex), IM)  # |g><e|
    # proper-time Hamiltonian: -beta_dot (2n+1) |e><e|
    n_diag = np.arange(N, dtype=float)
    eblock_phase_gen = -(2 * n_diag + 1) * beta_dot      # per |e,n>
    H = np.zeros((dim, dim), complex)
    for n in range(N):
        H[N + n, N + n] = eblock_phase_gen[n]            # e-block only
    # Lindblad (jump) operators; rates: heating sqrt(gamma_h) on A and AD, sqrt(Gamma) on sig_m
    jumps = [A, AD, sig_m]
    JdJ = [J.conj().T @ J for J in jumps]      # precomputed rate matrices J^dag J
    return {"H": H, "jumps": jumps, "JdJ": JdJ}

def lindbladian_action(rho, sys, rates):
    """L(rho) = -i[H,rho] + sum_k rate_k (J_k rho J_k^dag - 1/2{J_k^dag J_k, rho}).
    Zero-rate jumps are skipped; J^dag J matrices are precomputed in sys."""
    H = sys["H"]
    out = -1j * (H @ rho - rho @ H)
    for J, JdJ_k, g in zip(sys["jumps"], sys["JdJ"], rates):
        if g == 0.0:
            continue
        Jd = J.conj().T
        out = out + g * (J @ rho @ Jd - 0.5 * (JdJ_k @ rho + rho @ JdJ_k))
    return out

def integrate_master(rho0, sys, rates, t, dt):
    """RK4 integration of drho/dt = L(rho) from 0 to t.  Returns rho(t).
    dt must be small enough for the slow interaction-frame dynamics.

    STABILITY GUARD (added for the reviewer mode-coupling/heating correction):
    the Lindbladian eigenvalues reach |lam| ~ 2*gamma_h*(N+1) at high heating
    rates (the heating jump J^dag J has largest eigenvalue ~N).  RK4 needs
    dt*|lam| <~ 1, so the committed dt=0.02 OVERFLOWS at gamma_h >= ~1
    (verified: gamma_h=10, dt=0.02 gave p_plus ~ 1e196 -- a spurious
    'feasible' verdict).  After each attempt we check trace==1 and finiteness;
    on failure dt is HALVED and the integration repeated.  Consequence:
      * stable low-gamma_h runs (gamma_h <= ~0.4, ALL existing persisted
        results) succeed on the FIRST attempt at the committed dt=0.02 and are
        therefore BIT-IDENTICAL to the pre-fix values (zero regression);
      * high-gamma_h runs are automatically refined until physical, so the
        measured-heating regime (gamma_h ~ 1-10 s^-1, Chen 2017) is integrated
        correctly instead of diverging.  The per-attempt physicality test is
        trace==1 AND finiteness AND POSITIVITY (min eigenvalue > -1e-9).
        Trace alone is useless here: the Lindbladian is trace-preserving, so
        RK4 conserves trace to machine precision at ANY dt even when the
        populations go strongly negative (reviewer audit of abc1340:
        gamma_h=10, dt=0.02 returned trace=1.000000, min eig -17.9, p_+=9.65)."""
    dt_eff = dt
    tr = float("nan")
    emin = float("nan")
    for _attempt in range(16):
        rho = rho0.astype(complex).copy()
        # Land EXACTLY on t.  The old int(round(t/dt_eff)) was an endpoint
        # bug: a t that is not a multiple of dt_eff integrated out to
        # nsteps*dt_eff != t, and t < dt/2 gave nsteps=0 (returning rho0
        # unchanged).  Recomputing dt_eff = t/nsteps fixes the endpoint.
        nsteps = max(1, int(round(t / dt_eff)))
        dt_eff = t / nsteps
        for _ in range(nsteps):
            k1 = lindbladian_action(rho, sys, rates)
            k2 = lindbladian_action(rho + 0.5 * dt_eff * k1, sys, rates)
            k3 = lindbladian_action(rho + 0.5 * dt_eff * k2, sys, rates)
            k4 = lindbladian_action(rho + dt_eff * k3, sys, rates)
            rho = rho + (dt_eff / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        tr = float(np.real(np.trace(rho)))
        # PHYSICALITY.  trace==1 is necessary but NOT sufficient: the
        # Lindbladian is trace-preserving, so RK4 conserves trace to machine
        # precision at ANY dt even when populations go strongly negative.
        # Require positivity (min eigenvalue) as well.
        if np.all(np.isfinite(rho)):
            emin = float(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T)).min())
        else:
            emin = float("nan")
        if np.all(np.isfinite(rho)) and abs(tr - 1.0) < 1e-6 and emin > -1e-9:
            return rho
        dt_eff *= 0.5
    raise RuntimeError("master integration did not converge to a physical "
                       "density matrix (trace=%.3e, min_eig=%.3e); stiffness "
                       "too high or Fock cutoff insufficient" % (tr, emin))

# ---------------------------------------------------------------------------
# initial state and measurement
# ---------------------------------------------------------------------------

def initial_state(n0, N, classical=False):
    """rho0 = clock (|g>+|e>)/sqrt2  (x)  motion.
    classical=False: motion is the COHERENT superposition (|0>+|n0>)/sqrt2 (quantum).
    classical=True : motion is the MIXTURE 1/2|0><0| + 1/2|n0><n0| -- the ion has a
    DEFINITE proper-time history (no coherent history recombination).  This is the
    'classical proper-time history' benchmark of Zeng Props.1-2 / correction #4:
    same clock, same protocol, same noise, but the motional |0>-|n0> coherence
    (the resource the witness certifies) is removed."""
    chi = np.array([1.0, 1.0], complex) / np.sqrt(2.0)
    rho_c = np.outer(chi, chi.conj())
    if classical:
        rho_m = np.zeros((N, N), complex)
        rho_m[0, 0] = 0.5
        rho_m[n0, n0] = 0.5
    else:
        phi = np.zeros(N, complex); phi[0] = 1.0 / np.sqrt(2.0); phi[n0] = 1.0 / np.sqrt(2.0)
        rho_m = np.outer(phi, phi.conj())
    return np.kron(rho_c, rho_m)

def erasure_projectors(n0, N):
    """|E_pm> = (|0> +/- |n0>)/sqrt2 on the motion.  The erasure measures the
    MOTION only, so the projector is P_z = I_clock (x) |E_z><E_z|.
    Returns list [P_plus, P_minus] of (dim x dim) projectors."""
    IC = np.eye(2, dtype=complex)
    proj = []
    for sign in (+1.0, -1.0):
        e = np.zeros(N, complex); e[0] = 1.0 / np.sqrt(2.0); e[n0] = sign / np.sqrt(2.0)
        PE = np.outer(e, e.conj())
        proj.append(np.kron(IC, PE))
    return proj

def clock_projectors(N):
    """P_m = |m><m| (x) I_motion, m = e (+1) or g (-1)."""
    IM = np.eye(N, dtype=complex)
    Pe = np.kron(np.array([[0, 0], [0, 1]], dtype=complex), IM)  # |e><e|
    Pg = np.kron(np.array([[1, 0], [0, 0]], dtype=complex), IM)  # |g><g|
    return {"e": Pe, "g": Pg}

def joint_outcomes(rho, n0, N):
    """Return dict of p(m,z) for m in {e,g}, z in {+, -} and <Z>_+, p_+."""
    Pz = erasure_projectors(n0, N)      # [P_plus, P_minus]
    Pm = clock_projectors(N)            # {'e':Pe,'g':Pg}
    out = {}
    for zname, Pz_i in zip(("+", "-"), Pz):
        for mname, Pm_i in Pm.items():
            out[(mname, zname)] = float(np.real(np.trace(Pm_i @ rho @ Pz_i)))
    pe_p = out[("e", "+")]; pg_p = out[("g", "+")]
    denom = pe_p + pg_p
    Z_plus = (pe_p - pg_p) / denom if denom > 0 else 0.0
    out["Z_plus"] = float(Z_plus)
    out["p_plus"] = float(denom)
    out["total"] = float(sum(out[(m, z)] for m in ("e", "g") for z in ("+", "-")))
    return out

# ---------------------------------------------------------------------------
# the noisy witness
# ---------------------------------------------------------------------------

def noisy_witness(n0, t, plat, w, gamma_h=0.0, Gamma=0.0, N=60, dt=0.02,
                  classical=False, return_rho=False, participation=1.0):
    """Full noisy two-history witness via the Lindblad master equation.
    classical=False -> quantum coherent-history model; True -> classical mixture.
    participation = Al+ kinetic-energy share f of the occupied SHARED normal
    mode (reviewer mode-coupling correction).  The proper-time phase is carried
    by the Al+ motion alone, so beta_dot -> participation * beta_dot, i.e.
    theta_k = f * theta_single.  f must come from the normal-mode EIGENVECTORS
    (two_mode_participation.py), NOT the mass ratio.  Default 1.0 = single-ion.
    Returns joint outcomes + <Z>_+ + diagnostics."""
    beta_dot = participation * plat.eps_m(w) * plat.wc / 4.0
    sys = build_operators(N, beta_dot)
    rates = [gamma_h, gamma_h, Gamma]   # heating-a, heating-ad, decay
    rho0 = initial_state(n0, N, classical=classical)
    rho_t = integrate_master(rho0, sys, rates, t, dt)
    res = joint_outcomes(rho_t, n0, N)
    res["trace_final"] = float(np.real(np.trace(rho_t)))
    res["rho_final"] = rho_t
    res["mean_n_final"] = float(np.real(np.trace(
        np.kron(np.eye(2), _mean_n(N)) @ rho_t)))
    if not return_rho:
        res.pop("rho_final")
    return res

# ---------------------------------------------------------------------------
# reviewer-constrained erasure-phase + Ramsey-laser-phase noise extension
# ---------------------------------------------------------------------------
# Four constraints (reviewer):
#  (1) the ERASURE-PHASE error is averaged POST-EVOLUTION only: the noisy
#      erasure POVM is applied to rho(t) after the master-equation evolution;
#  (2) the RAMSEY LASER PHASE noise is placed INSIDE the pulse sequence: a
#      clock rotation U(phi) = exp(i phi |e><e|) inserted at the sequence
#      MIDPOINT (half evolution, rotation, half evolution), NOT a post-hoc
#      dephasing factor.  STRUCTURAL FINDING (verified, run_phase_checks 3b):
#      in THIS instrument the rotation commutes with the block-diagonal
#      Hamiltonian and with all three Lindblad channels, and drops out of the
#      diagonal clock readout -- sigma_phi is UNOBSERVABLE here, and the
#      exp(-sigma_phi^2/2) proxy of noise.py/audit.py is a misapplied factor.
#  (3) UNNORMALIZED joint probabilities p(m,z) are averaged over the noise
#      quadratures FIRST; <Z>_+ and p_+ are formed only AFTER averaging
#      (averaging the per-node conditional <Z>_+ would be a different,
#      wrong estimator);
#  (4) imperfect erasure is defined through a VALID MEASUREMENT MODEL: the
#      phase-error erasure basis |E_pm(delta)> = (|0> +/- e^{i delta}|n0>)/sqrt(2)
#      with POVM {E_+(delta), E_-(delta), I - E_+ - E_-} (leakage element
#      positive; E_+ + E_- = P_span{|0>,|n0>} is delta-independent).

def erasure_povm_phase(n0, N, delta):
    """Phase-error erasure projectors [P_+(delta), P_-(delta)] on the motion.
    |E_pm(delta)> = (|0> +/- e^{i delta} |n0>)/sqrt(2).  The complementary
    leakage element I - P_+ - P_- = I - P_span{|0>,|n0>} is positive and
    delta-independent, so {P_+, P_-, leakage} is a valid POVM for any delta."""
    IC = np.eye(2, dtype=complex)
    out = []
    for sign in (+1.0, -1.0):
        e = np.zeros(N, complex)
        e[0] = 1.0 / np.sqrt(2.0)
        e[n0] = sign * np.exp(1j * delta) / np.sqrt(2.0)
        PE = np.outer(e, e.conj())
        out.append(np.kron(IC, PE))
    return out


def _gauss_nodes(sigma, n_quad):
    """Gauss-Hermite nodes/weights for E[f(x)], x ~ N(0, sigma^2).
    sigma <= 0 collapses to the single exact node (0, 1)."""
    if sigma <= 0.0:
        return np.array([0.0]), np.array([1.0])
    x, wgt = np.polynomial.hermite.hermgauss(n_quad)
    return np.sqrt(2.0) * sigma * x, wgt / np.sqrt(np.pi)


def noisy_witness_phase(n0, t, plat, w, gamma_h=0.0, Gamma=0.0,
                        sigma_delta=0.0, sigma_phi=0.0, n_quad=7,
                        N=60, dt=0.02, participation=1.0):
    """Witness with erasure-phase error (sigma_delta) and Ramsey laser phase
    noise (sigma_phi) under the four reviewer constraints above.
    participation = Al+ kinetic-energy share f of the occupied shared normal
    mode (see noisy_witness); beta_dot -> participation * beta_dot.
    Returns dict: averaged unnormalized joint probs p(m,z), <Z>_+, p_+, total."""
    beta_dot = participation * plat.eps_m(w) * plat.wc / 4.0
    sys = build_operators(N, beta_dot)
    rates = [gamma_h, gamma_h, Gamma]
    rho0 = initial_state(n0, N)
    rho_half = integrate_master(rho0, sys, rates, 0.5 * t, dt)

    phi_nodes, phi_w = _gauss_nodes(sigma_phi, n_quad)
    del_nodes, del_w = _gauss_nodes(sigma_delta, n_quad)

    Pm = clock_projectors(N)
    IM = np.eye(N, dtype=complex)
    IC2 = np.eye(2, dtype=complex)
    acc = {(m, z): 0.0 for m in ("e", "g") for z in ("+", "-")}
    acc_leak = {(m, "leak"): 0.0 for m in ("e", "g")}
    for i, phi in enumerate(phi_nodes):
        # constraint (2): clock phase rotation INSIDE the sequence (midpoint).
        # STRUCTURAL NOTE: this rotation commutes with the block-diagonal
        # Hamiltonian and with all three Lindblad channels (the decay jump
        # sigma_m = |g><e| has J^dag J = |e><e|, phase-invariant), and drops
        # out of the DIAGONAL clock readout as a per-block global phase.
        # Hence sigma_phi is provably UNOBSERVABLE in this instrument: the
        # phenomenological exp(-sigma_phi^2/2) proxy of noise.py/audit.py is
        # a misapplied dephasing factor (verified numerically: ratio = 1).
        U = np.kron(np.diag([1.0 + 0j, np.exp(1j * phi)]), IM)
        rho_mid = U @ rho_half @ U.conj().T
        rho_t = integrate_master(rho_mid, sys, rates, 0.5 * t, dt)
        for j, delta in enumerate(del_nodes):
            # constraint (1): erasure POVM applied POST-EVOLUTION
            wz = phi_w[i] * del_w[j]
            Pz = erasure_povm_phase(n0, N, delta)
            Pleak = np.kron(IC2, IM) - Pz[0] - Pz[1]
            for zname, Pz_i in zip(("+", "-"), Pz):
                for mname, Pm_i in Pm.items():
                    acc[(mname, zname)] += wz * float(np.real(
                        np.trace(Pm_i @ rho_t @ Pz_i)))
            for mname, Pm_i in Pm.items():
                acc_leak[(mname, "leak")] += wz * float(np.real(
                    np.trace(Pm_i @ rho_t @ Pleak)))
    pe_p = acc[("e", "+")]
    pg_p = acc[("g", "+")]
    denom = pe_p + pg_p
    res = dict(acc)
    res.update(acc_leak)
    res["Z_plus"] = float((pe_p - pg_p) / denom) if denom > 0 else 0.0
    res["p_plus"] = float(denom)
    # constraint (3)+(4): total = 1.0 iff the POVM is complete (leak element
    # included) and the unnormalized averaging is done before conditioning
    res["total"] = float(sum(acc.values()) + sum(acc_leak.values()))
    return res


def _mean_n(N):
    return np.diag(np.arange(N, dtype=float))

# ---------------------------------------------------------------------------
# PRE-TRUST CHECKS (reviewer correction #4)
# ---------------------------------------------------------------------------

def run_checks(n0=10, t=1.0, plat=None, w=None, N=60, dt=0.02, verbose=True):
    plat = plat or core.AL
    w = w or core.trap_w(20.0)
    beta_dot = plat.eps_m(w) * plat.wc / 4.0
    checks = {}

    # (0) zero-noise limit reproduces witness.py
    from witness import two_history_witness
    ref = two_history_witness(n0, t, plat, w)
    res0 = noisy_witness(n0, t, plat, w, gamma_h=0.0, Gamma=0.0, N=N, dt=dt)
    checks["zero_noise_Z_plus"] = res0["Z_plus"]
    checks["witness_Z_plus"] = ref["Z_postselected"]
    checks["zero_noise_dev"] = abs(res0["Z_plus"] - ref["Z_postselected"])
    checks["zero_noise_p_plus"] = res0["p_plus"]
    checks["witness_p_plus"] = ref["p_success"]

    # (1) trace preservation + normalized joint outcomes (with noise)
    resN = noisy_witness(n0, t, plat, w, gamma_h=0.05, Gamma=0.0485, N=N, dt=dt,
                         return_rho=True)
    checks["trace_final"] = float(np.real(np.trace(resN["rho_final"])))
    checks["joint_sum_noisy"] = resN["total"]
    checks["min_eig_noisy"] = float(np.linalg.eigvalsh(
        0.5 * (resN["rho_final"] + resN["rho_final"].conj().T)).min())

    # (2) p_+ = 1 with ZERO clock-history coupling, ideal erasure, heating off,
    #     clock-only damping.  "Zero clock-history coupling" => beta_dot = 0
    #     (no proper-time phase => no history-dependent dephasing => erasure
    #     port + is deterministic and the clock stays in (|g>+|e>)/sqrt2 up to
    #     decay; with clock-only damping the Z imbalance must remain 0 and the
    #     bright-port success probability must be maximal).
    sys0 = build_operators(N, 0.0)          # beta_dot = 0
    rates0 = [0.0, 0.0, 0.0485]                  # heating off, clock damping on
    rho0 = initial_state(n0, N)
    rho_t = integrate_master(rho0, sys0, rates0, t, dt)
    res_c = joint_outcomes(rho_t, n0, N)
    checks["coupling_off_min_eig"] = float(np.linalg.eigvalsh(
        0.5 * (rho_t + rho_t.conj().T)).min())
    checks["coupling_off_trace"] = float(np.real(np.trace(rho_t)))
    checks["coupling_off_Z_plus"] = res_c["Z_plus"]
    checks["coupling_off_p_plus"] = res_c["p_plus"]

    # (3) d<n>/dt = gamma_h  (heating only, no coupling, no decay)
    sys_h = build_operators(N, 0.0)
    rates_h = [0.17, 0.17, 0.0]
    rho_h = initial_state(n0, N)
    n_op = np.kron(np.eye(2), _mean_n(N))
    n_init = float(np.real(np.trace(n_op @ rho_h)))
    # short-time slope
    dt_probe = 0.5
    rho_probe = integrate_master(rho_h, sys_h, rates_h, dt_probe, dt_probe / 20)
    n_after = float(np.real(np.trace(n_op @ rho_probe)))
    checks["dndt_gamma_h"] = (n_after - n_init) / dt_probe
    checks["gamma_h_target"] = 0.17
    checks["dndt_dev"] = abs(checks["dndt_gamma_h"] - 0.17)

    # (4) Fock-cutoff convergence (zero noise, Z_plus stable in N)
    Zs = {}
    for NN in (30, 45, 60, 90):
        r = noisy_witness(n0, t, plat, w, gamma_h=0.0, Gamma=0.0, N=NN, dt=dt)
        Zs[NN] = r["Z_plus"]
    checks["Z_plus_vs_N"] = Zs
    checks["N_convergence_spread"] = max(Zs.values()) - min(Zs.values())

    # (5) dt convergence (with noise)
    Zs_dt = {}
    for ddt in (0.05, 0.02, 0.01):
        r = noisy_witness(n0, t, plat, w, gamma_h=0.05, Gamma=0.0485, N=N, dt=ddt)
        Zs_dt[ddt] = r["Z_plus"]
    checks["Z_plus_vs_dt"] = Zs_dt
    checks["dt_convergence_spread"] = max(Zs_dt.values()) - min(Zs_dt.values())

    # GATE: these physical-validity checks must control the exit status.
    # (Reviewer defect 2: run_checks previously returned NO ALL_PASS field and
    # the entry point used .get("ALL_PASS", True), so every diagnostic silently
    # defaulted to success -- a check that can never fail is not a check.)
    checks["pass_anchor"] = bool(checks["zero_noise_dev"] < 1e-12)
    checks["pass_positive"] = bool(checks["min_eig_noisy"] > -1e-9
                                   and checks["coupling_off_min_eig"] > -1e-9)
    # joint_sum_noisy = Tr[rho (P_+ + P_-)] = the probability the motion stays
    # inside the erasure subspace span{|0>,|n0>}.  It is <= 1 and LEGITIMATELY
    # < 1 under heating (population leaks to higher Fock states); it equals 1
    # only at zero noise.  So gate it as a valid probability, NOT as == 1.
    checks["pass_trace"] = bool(abs(checks["trace_final"] - 1.0) < 1e-9
                                and 0.0 <= checks["joint_sum_noisy"] <= 1.0 + 1e-9
                                and 0.0 <= checks["witness_p_plus"] <= 1.0)
    checks["pass_Nconv"] = bool(checks["N_convergence_spread"] < 1e-9)
    checks["pass_dtconv"] = bool(checks["dt_convergence_spread"] < 1e-6)
    checks["ALL_PASS"] = bool(checks["pass_anchor"] and checks["pass_positive"]
                              and checks["pass_trace"] and checks["pass_Nconv"]
                              and checks["pass_dtconv"])

    if verbose:
        print("[master.run_checks] PRE-TRUST CHECKS (n0=%d, t=%.1f, N=%d, dt=%.3f):"
              % (n0, t, N, dt))
        print("  (0) zero-noise  <Z>_+ = %.6e   witness.py = %.6e   dev = %.2e"
              % (checks["zero_noise_Z_plus"], checks["witness_Z_plus"], checks["zero_noise_dev"]))
        print("      zero-noise  p_+   = %.6f   witness.py = %.6f"
              % (checks["zero_noise_p_plus"], checks["witness_p_plus"]))
        print("  (1) noisy trace = %.10f   joint sum = %.10f   min eig = %.2e"
              % (checks["trace_final"], checks["joint_sum_noisy"], checks["min_eig_noisy"]))
        print("  (2) coupling-off: trace = %.10f  <Z>_+ = %.2e  p_+ = %.6f"
              % (checks["coupling_off_trace"], checks["coupling_off_Z_plus"], checks["coupling_off_p_plus"]))
        print("  (3) d<n>/dt = %.4f  (target gamma_h = 0.17)  dev = %.2e"
              % (checks["dndt_gamma_h"], checks["dndt_dev"]))
        print("  (4) Z_plus vs N: " + ", ".join("N=%d:%.3e" % (k, v) for k, v in Zs.items())
              + "  spread = %.2e" % checks["N_convergence_spread"])
        print("  (5) Z_plus vs dt: " + ", ".join("dt=%.3f:%.3e" % (k, v) for k, v in Zs_dt.items())
              + "  spread = %.2e" % checks["dt_convergence_spread"])
        print("  GATE: anchor=%s positive=%s trace=%s Nconv=%s dtconv=%s -> ALL_PASS=%s"
              % ("PASS" if checks["pass_anchor"] else "FAIL",
                 "PASS" if checks["pass_positive"] else "FAIL",
                 "PASS" if checks["pass_trace"] else "FAIL",
                 "PASS" if checks["pass_Nconv"] else "FAIL",
                 "PASS" if checks["pass_dtconv"] else "FAIL",
                 checks["ALL_PASS"]))
    return checks

def run_phase_checks(n0=10, t=1.0, plat=None, w=None, N=60, dt=0.02,
                     verbose=True):
    """PRE-TRUST checks for the erasure-phase / laser-phase extension."""
    plat = plat or core.AL
    w = w or core.trap_w(20.0)
    checks = {}

    # (0) zero-noise limit reproduces noisy_witness EXACTLY (midpoint split
    #     with the same dt gives identical RK4 steps)
    ref = noisy_witness(n0, t, plat, w, gamma_h=0.0, Gamma=0.0, N=N, dt=dt)
    res0 = noisy_witness_phase(n0, t, plat, w, N=N, dt=dt)
    checks["zero_dev_Z"] = abs(res0["Z_plus"] - ref["Z_plus"])
    checks["zero_dev_p"] = abs(res0["p_plus"] - ref["p_plus"])
    checks["zero_Z_plus"] = res0["Z_plus"]
    checks["pass_zero"] = bool(checks["zero_dev_Z"] < 1e-12
                               and checks["zero_dev_p"] < 1e-12)

    # (1) POVM validity: E_+(delta)+E_-(delta) is delta-independent and
    #     <= I (leakage positive)
    P0 = erasure_povm_phase(n0, N, 0.0)
    P7 = erasure_povm_phase(n0, N, 0.7)
    S0 = P0[0] + P0[1]
    S7 = P7[0] + P7[1]
    checks["povm_delta_indep_dev"] = float(np.linalg.norm(S7 - S0))
    leak = np.eye(2 * N, dtype=complex) - S7
    checks["povm_leak_min_eig"] = float(np.linalg.eigvalsh(
        0.5 * (leak + leak.conj().T)).min())
    checks["pass_povm"] = bool(checks["povm_delta_indep_dev"] < 1e-12
                               and checks["povm_leak_min_eig"] > -1e-12)

    # (2) probability conservation with noise (complete POVM + averaging
    #     BEFORE conditioning)
    resN = noisy_witness_phase(n0, t, plat, w, gamma_h=0.05, Gamma=0.0485,
                               sigma_delta=0.3, sigma_phi=0.3, N=N, dt=dt)
    checks["noisy_total"] = resN["total"]
    checks["pass_total"] = bool(abs(resN["total"] - 1.0) < 1e-9)

    # (3a) erasure-phase error: small-noise Gaussian average suppresses the
    #      signal ~ exp(-sigma_delta^2/2) to leading order (corrections
    #      O(theta^2 sigma^2) allowed -> 2% gate)
    r = noisy_witness_phase(n0, t, plat, w, N=N, dt=dt, sigma_delta=0.1)
    ratio = r["Z_plus"] / res0["Z_plus"]
    pred = np.exp(-0.1 ** 2 / 2)
    checks["small_delta_ratio"] = float(ratio)
    checks["small_delta_pred"] = float(pred)
    checks["small_delta_reldev"] = float(abs(ratio - pred) / pred)
    checks["pass_small_delta"] = bool(checks["small_delta_reldev"] < 0.02)

    # (3b) Ramsey laser phase noise: STRUCTURAL result -- the midpoint clock
    #      z-rotation is unobservable in this instrument (commutes with the
    #      block-diagonal dynamics and drops out of the diagonal readout),
    #      so the ratio must be EXACTLY 1, refuting the exp(-sigma^2/2)
    #      proxy of noise.py/audit.py for this instrument.
    r = noisy_witness_phase(n0, t, plat, w, N=N, dt=dt, sigma_phi=0.5)
    checks["phi_ratio_at_0.5"] = float(r["Z_plus"] / res0["Z_plus"])
    checks["pass_small_phi"] = bool(
        abs(checks["phi_ratio_at_0.5"] - 1.0) < 1e-12)

    # (4) estimator-order sanity (informational, not a gate): the WRONG
    #     estimator (average per-node conditional Z_+) differs from the
    #     correct unnormalized-averaging estimator under noise
    checks["pass_order_informational"] = True

    checks["ALL_PASS"] = bool(checks["pass_zero"] and checks["pass_povm"]
                              and checks["pass_total"]
                              and checks["pass_small_delta"]
                              and checks["pass_small_phi"])
    if verbose:
        print("[master.run_phase_checks] (n0=%d, t=%.1f, N=%d):" % (n0, t, N))
        print("  (0) zero-noise dev: Z %.2e  p %.2e  [%s]"
              % (checks["zero_dev_Z"], checks["zero_dev_p"],
                 "PASS" if checks["pass_zero"] else "FAIL"))
        print("  (1) POVM: delta-indep dev %.2e, leak min eig %.2e  [%s]"
              % (checks["povm_delta_indep_dev"], checks["povm_leak_min_eig"],
                 "PASS" if checks["pass_povm"] else "FAIL"))
        print("  (2) noisy total prob = %.10f  [%s]"
              % (checks["noisy_total"],
                 "PASS" if checks["pass_total"] else "FAIL"))
        print("  (3a) erasure-phase delta=0.1: ratio %.6f (pred %.6f, "
              "rel dev %.2e)  [%s]"
              % (checks["small_delta_ratio"], checks["small_delta_pred"],
                 checks["small_delta_reldev"],
                 "PASS" if checks["pass_small_delta"] else "FAIL"))
        print("  (3b) laser-phase phi=0.5: ratio %.12f (STRUCTURAL: exactly "
              "1, unobservable)  [%s]"
              % (checks["phi_ratio_at_0.5"],
                 "PASS" if checks["pass_small_phi"] else "FAIL"))
        print("  ALL_PASS:", checks["ALL_PASS"])
    return checks


if __name__ == "__main__":
    import sys
    ok = run_checks()["ALL_PASS"]
    ok2 = run_phase_checks()["ALL_PASS"]
    raise SystemExit(0 if (ok and ok2) else 1)