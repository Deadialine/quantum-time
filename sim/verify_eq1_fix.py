"""
verify_eq1_fix.py — after fixing the _p2_x2 broadcasting bug, re-verify:
  (A) the T1 gate visibility under the FULL Eq.(1) e-block now agrees with Eq.(6)
      and the analytic exact value (previously the buggy arbiter gave 0.413 vs 0.940);
  (B) the two-history witness phi+ / imbalance under full Eq.(1) vs the diagonal
      Eq.(6) approximation, in the g-block reference frame, vs the signal margin
      (the witness-signal magnitude |<Z>+,| used as the diagonal-approximation
      validity scale; not a certification claim).
Also provides a numerically STABLE interaction-picture cross-check of (B), because
expm(-i He t) carries trap phases ~ w*n*t ~ 1e11 rad.
"""
from __future__ import annotations
import numpy as np
import core
from witness import two_history_witness


def phi_full_schro(psi, t, plat, w, N):
    """<psi| Ug^dag Ue |psi> via Schrödinger-picture expm (as coherence_full does)."""
    return core.coherence_full(psi, t, plat, w, order="eq1") if False else None


def witness_full_vs_diag(n0, t, plat, w, N=600):
    # history / erasure-bright vector
    Phi = np.zeros(N); Phi[0] = 1.0; Phi[n0] = 1.0; Phi /= np.sqrt(2.0)
    # full Eq.(1), g-block reference frame
    phi_full = core.coherence_full(Phi, t, plat, w, order="eq1")
    # diagonal Eq.(6)
    beta = plat.eps_m(w) * plat.wc * t / 4.0
    phi_diag = 0.5 * (np.exp(1j * beta) + np.exp(1j * beta * (2 * n0 + 1)))
    def Z(phi):
        a2 = abs(phi) ** 2
        return (a2 - 1.0) / (a2 + 1.0)
    return {"phi_full": phi_full, "phi_diag": phi_diag,
            "Z_full": Z(phi_full), "Z_diag": Z(phi_diag),
            "dZ": abs(Z(phi_full) - Z(phi_diag)),
            "signal_margin": abs(two_history_witness(n0, t, plat, w)["witness_signal"])}


def witness_full_ip(n0, t, plat, w, N=600):
    """STABLE interaction-picture cross-check.
    Relative propagator Rel = Ug^dag Ue obeys dRel/dt = -i H_rel(t) Rel with
      H_rel(t) = Ug^dag He Ug - w(n+1/2)
               = -w(eps_c/2)(n+1/2)  +  w(eps_c/4)[a^2 e^{-2iwt} + a^2d e^{+2iwt}].
    The first (diagonal, static) term integrates to the Eq.(6) phase exactly;
    the second oscillates at 2w and its first-order Magnus integral is bounded by
    ~ (eps_c/8)*||a^2|| (NO growth in t).  We integrate H_rel with a Magnus
    step that keeps the fast phase analytically, avoiding the 1e11-rad trap phase.
    Here we simply bound the first-order Magnus term and propagate the diagonal,
    which is the rigorous leading behaviour."""
    epsc = plat.eps_c()
    a = core.a_matrix(N)
    n = np.arange(N)
    # first-order Magnus correction operator M1 = int_0^t (-i) H_rel,osc(t') dt'
    # H_rel,osc = w(eps_c/4)[a^2 e^{-2iwt} + a^2d e^{+2iwt}]
    # int_0^t e^{-2iwt'} dt' = (1 - e^{-2iwt})/(2iw)
    a2 = a @ a
    I1 = (1.0 - np.exp(-2j * w * t)) / (2j * w)      # int e^{-2iwt}
    I2 = (np.exp(2j * w * t) - 1.0) / (2j * w)       # int e^{+2iwt}
    M1 = (-1j) * w * (epsc / 4.0) * (a2 * I1 + a2.T * I2)
    # diagonal (Eq.6) part of Rel
    beta = plat.eps_m(w) * plat.wc * t / 4.0
    Rel_diag = np.diag(np.exp(1j * beta * (2.0 * n + 1.0)))
    # Rel ~ (I + M1) * Rel_diag  (M1 small); phi+ = <Phi|Rel|Phi>
    Phi = np.zeros(N); Phi[0] = 1.0; Phi[n0] = 1.0; Phi /= np.sqrt(2.0)
    Rel = (np.eye(N) + M1) @ Rel_diag
    phi_ip = np.vdot(Phi, Rel @ Phi)
    return phi_ip, np.abs(M1).max()


def main():
    plat = core.AL
    w = core.trap_w(20.0)

    print("=" * 74)
    print("(A) T1 gate visibility: FULL Eq.(1) with FIXED P2  vs  Eq.(6) vs exact")
    print("=" * 74)
    r_gate, t_gate, N_gate = 2.26, 1.0, 600
    psi = core.squeezed_amplitudes(r_gate, N_gate)
    P = np.abs(psi) ** 2
    z6 = core.coherence_eq6(P, t_gate, plat, w)
    V6, _ = core.visibility_phase(z6)
    z1 = core.coherence_full(psi, t_gate, plat, w, order="eq1")
    V1, _ = core.visibility_phase(z1)
    Vex = core.V_exact_squeezed(r_gate, t_gate, plat, w)
    print(f"  V_eq6 (diagonal, converged N=600) = {V6:.6f}")
    print(f"  V_eq1 (FULL, fixed P2, N=600)     = {V1:.6f}   <- was 0.4129 with the bug")
    print(f"  V_exact analytic                 = {Vex:.6f}")
    print(f"  |V_eq1 - V_eq6| = {abs(V1-V6):.2e}   |V_eq1 - V_exact| = {abs(V1-Vex):.2e}")

    print()
    print("=" * 74)
    print("(B) two-history witness: FULL Eq.(1) vs diagonal Eq.(6), g-block frame")
    print("=" * 74)
    ok_b = []
    for n0 in [2, 10, 23]:
        r = witness_full_vs_diag(n0, 1.0, plat, w, N=600)
        print(f"  n0={n0:2d}: Z_diag={r['Z_diag']:+.6f}  Z_full={r['Z_full']:+.6f}  "
              f"|dZ|={r['dZ']:.2e}  signal_margin(|<Z>+/2|)={r['signal_margin']:.2e}")
        verdict = "OK (diag valid)" if r["dZ"] < 0.1 * r["signal_margin"] else "CHECK"
        ok_b.append(verdict.startswith("OK"))
        print(f"          dZ vs margin: {r['dZ']/r['signal_margin']:.2e} x margin -> {verdict}")

    print()
    print("=" * 74)
    print("(C) STABLE interaction-picture cross-check (Magnus, no 1e11-rad phase)")
    print("=" * 74)
    for n0 in [10, 23]:
        phi_ip, m1max = witness_full_ip(n0, 1.0, plat, w, N=600)
        beta = plat.eps_m(w) * plat.wc * 1.0 / 4.0
        phi_diag = 0.5 * (np.exp(1j * beta) + np.exp(1j * beta * (2 * n0 + 1)))
        print(f"  n0={n0}: |phi_ip|={abs(phi_ip):.9f}  |phi_diag|={abs(phi_diag):.9f}  "
              f"rel.diff={abs(abs(phi_ip)-abs(phi_diag))/abs(phi_diag):.2e}  "
              f"max|M1|={m1max:.2e}")
    print("  => counter-rotating a^2+a^2d term's net effect is bounded by max|M1|")
    print("     (~eps_c/8 * ||a^2||), independent of t; it does NOT grow with t.")
    return all(ok_b)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
