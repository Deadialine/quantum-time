"""
bound_recheck.py — reviewer correction #2: recheck the counter-rotating (a^2+a^2d)
bound that was previously quoted as "~eps_c/8 * ||a^2|| ~ 6e-17, independent of t".

Findings being verified:
  (1) The generic operator-norm bound is ||M1|| <= (eps_c/2)*||a^2||, which at N=600
      is ~5.5e-8 (NOT 6e-17). The previously quoted 6.2e-17 was np.abs(M1).max(), a
      single MATRIX ENTRY, evaluated at t=1.0 s where w*t is an exact integer number
      of trap periods => e^{-2 i w t} = 1 => the oscillating Magnus integral I1,I2
      cancel to floating-point noise. That is a coincidence of the chosen t, not a
      physical bound, and it is NOT "independent of t".
  (2) Sorci's EXACT e-block trap frequency is w*sqrt(1-eps_c); the first-order
      expansion w*(1-eps_c/2) differs by w*eps_c^2/8, a phase that ACCUMULATES with t.
  (3) Precision-convergence: is the ~1e-7 V_eq1-vs-V_eq6 residual numerical (Fock
      cutoff / expm) or physical (the eps_c^2 frequency term)?
"""
from __future__ import annotations
import numpy as np
import core


def magnus_bound(plat, w, N, t):
    epsc = plat.eps_c()
    a = core.a_matrix(N)
    a2 = a @ a
    nrm_a2 = np.linalg.norm(a2, 2)              # spectral norm ||a^2||
    I1 = (1.0 - np.exp(-2j * w * t)) / (2j * w)
    I2 = (np.exp(2j * w * t) - 1.0) / (2j * w)
    M1 = (-1j) * w * (epsc / 4.0) * (a2 * I1 + a2.T * I2)
    bound_op = (epsc / 2.0) * nrm_a2            # generic operator-norm bound
    return {
        "||a^2||": nrm_a2,
        "bound_(eps_c/2)||a^2||": bound_op,
        "||M1||_operator": np.linalg.norm(M1, 2),
        "max|M1|_entry": np.abs(M1).max(),
        "|1-e^{-2iwt}|": abs(1.0 - np.exp(-2j * w * t)),
        "w*t/(2pi)": w * t / (2 * np.pi),
    }


def freq_second_order(plat, w, t):
    epsc = plat.eps_c()
    w_exact = w * np.sqrt(1.0 - epsc)
    w_first = w * (1.0 - epsc / 2.0)
    dw = w_exact - w_first                      # ~ -w eps_c^2 / 8
    dphi = dw * t                               # accumulated phase difference
    return {"w_exact": w_exact, "w_first": w_first, "dw": dw,
            "dphi(t)": dphi, "pred_-w*eps_c^2/8*t": -w * epsc**2 / 8.0 * t}


def precision_convergence(plat, w, r, t, Ns):
    """V_eq1 (full expm) vs V_eq6 (diagonal) vs exact, across Fock cutoffs."""
    rows = []
    for N in Ns:
        psi = core.squeezed_amplitudes(r, N)
        P = np.abs(psi) ** 2
        z6 = core.coherence_eq6(P, t, plat, w); V6, _ = core.visibility_phase(z6)
        z1 = core.coherence_full(psi, t, plat, w, order="eq1"); V1, _ = core.visibility_phase(z1)
        Vex = core.V_exact_squeezed(r, t, plat, w)
        rows.append((N, V6, V1, Vex, abs(V1 - V6)))
    return rows


def main():
    plat = core.AL
    w = core.trap_w(20.0)
    print("=" * 78)
    print("(1) Counter-rotating Magnus term: bound vs the t=1.0s coincidence")
    print("=" * 78)
    for t in [1.0, 0.5, 0.25, 0.9, 1.1]:
        b = magnus_bound(plat, w, 600, t)
        print(f"  t={t:4.2f}s  w*t/2pi={b['w*t/(2pi)']:14.4f}  |1-e^-2iwt|={b['|1-e^{-2iwt}|']:.3e}"
              f"  ||M1||_op={b['||M1||_operator']:.2e}  max|M1|_entry={b['max|M1|_entry']:.2e}")
    b600 = magnus_bound(plat, w, 600, 0.5)
    print(f"\n  ||a^2|| (N=600)            = {b600['||a^2||']:.2f}")
    print(f"  generic bound (eps_c/2)||a^2|| = {b600['bound_(eps_c/2)||a^2||']:.3e}   <- the real operator bound")
    print(f"  reviewer's (eps_c/8)||a^2||    = {plat.eps_c()/8*b600['||a^2||']:.3e}   (same order, tighter prefactor)")
    print(f"  previously quoted '6e-17'     = 6.2e-17  <- was a matrix ENTRY at t=1.0s (integer trap period), NOT this bound")

    print()
    print("=" * 78)
    print("(2) Exact vs first-order e-block frequency; accumulated phase difference")
    print("=" * 78)
    for t in [1.0, 10.0, 100.0]:
        f = freq_second_order(plat, w, t)
        print(f"  t={t:6.1f}s  dw=w*sqrt(1-eps_c)-w(1-eps_c/2)={f['dw']:.3e}  "
              f"accumulated dphi={f['dphi(t)']:.3e}  (pred -w*eps_c^2/8*t={f['pred_-w*eps_c^2/8*t']:.3e})")

    print()
    print("=" * 78)
    print("(3) Precision convergence: V_eq1 vs V_eq6 vs exact across Fock cutoff")
    print("=" * 78)
    rows = precision_convergence(plat, w, 2.26, 1.0, [200, 300, 600, 900])
    for N, V6, V1, Vex, d in rows:
        print(f"  N={N:4d}  V_eq6={V6:.9f}  V_eq1={V1:.9f}  V_exact={Vex:.9f}  |V_eq1-V_eq6|={d:.2e}")
    print("  (if |V_eq1-V_eq6| shrinks with N -> numerical; if it plateaus -> physical eps_c^2 term)")


if __name__ == "__main__":
    rows = main()
    raise SystemExit(0 if core.structural_ok(rows) else 1)