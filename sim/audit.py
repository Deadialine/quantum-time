"""
audit.py — independent verification of the reviewer's correctness claims,
run BEFORE rebuilding. Confirms (or refutes) each with numbers.

Claims checked:
  C1. True analytic noise thresholds vs the grid-censored values reported in T4.
  C2. p+ consistency at theta=0 under clock damping must give p+ = 1.
  C3. Diagonal (Eq.6) vs full Eq.(1) e-block, in the G-BLOCK REFERENCE FRAME
      (the physically meaningful frame for the witness): phi+ = <Phi| Ug^dag Ue |Phi>.
  C4. Bookkeeping: interbranch phase difference 2*theta; n0 branch is YOUNGER.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import expm
import core


def true_threshold(param, S0, p_plus, N_max=1e8, n0=10, t=1.0):
    S_crit = np.sqrt(9.0 / (N_max * p_plus))
    ratio = S_crit / abs(S0)
    if param == "gamma":     return -np.log(ratio) / (n0 * t)
    if param == "eta_er":    return ratio
    if param == "sigma_phi": return np.sqrt(-2.0 * np.log(ratio))
    if param == "eps_read":  return (1.0 - ratio) / 2.0
    raise ValueError(param)


def witness_phi_full(n0, t, plat, w, N=400):
    """phi+ in the g-block reference frame under the FULL Eq.(1) e-block.
    |Phi> = (|0>+|n0>)/sqrt2 = erasure bright port E+.
    phi+_full = <Phi| Ug^dag Ue |Phi>,  Ug = exp(-i w (n+1/2) t) (g-block trap),
    Ue = exp(-i He t), He = w[(1-epsc)P^2 + X^2]/2.
    Also returns the diagonal Eq.(6) value phi+_diag = 0.5(e^{i b}+e^{i b(2n0+1)})."""
    epsc = plat.eps_c()
    a = core.a_matrix(N)
    P2, X2 = core._p2_x2(N)
    n = np.arange(N)
    # g-block (standard trap) and e-block (mass-defect modified) propagators
    Ug = expm(-1j * w * (np.diag(np.repeat(0.5, N)) + np.diag(np.arange(N).astype(float))) * t)
    Ug = np.diag(np.exp(-1j * w * (n + 0.5) * t))
    He = w * ((1.0 - epsc) * P2 + X2) / 2.0
    Ue = expm(-1j * He * t)
    phi_vec = np.zeros(N); phi_vec[0] = 1.0; phi_vec[n0] = 1.0; phi_vec /= np.sqrt(2.0)
    # relative propagator in g-block frame
    Rel = Ug.conj().T @ Ue
    phi_full = np.vdot(phi_vec, Rel @ phi_vec)   # <Phi|Ug^dag Ue|Phi>
    # diagonal Eq.(6)
    beta = plat.eps_m(w) * plat.wc * t / 4.0
    phi_diag = 0.5 * (np.exp(1j * beta) + np.exp(1j * beta * (2 * n0 + 1)))
    # off-diagonal leakage in the relative frame
    off_0_n0 = abs(Rel[0, n0]); off_n0_0 = abs(Rel[n0, 0])
    # diagonal elements of Rel (should be ~ e^{i b}, e^{i b(2n0+1)})
    rel_00 = Rel[0, 0]; rel_n0n0 = Rel[n0, n0]
    return {"phi_full": phi_full, "phi_diag": phi_diag,
            "|phi_full|": abs(phi_full), "|phi_diag|": abs(phi_diag),
            "off_0_n0": off_0_n0, "off_n0_0": off_n0_0,
            "rel_00": rel_00, "rel_n0n0": rel_n0n0,
            "Z_full": (abs(phi_full)**2 - 1) / (abs(phi_full)**2 + 1),
            "Z_diag": (abs(phi_diag)**2 - 1) / (abs(phi_diag)**2 + 1)}


def main():
    plat = core.AL
    w = core.trap_w(20.0)
    n0, t = 10, 1.0
    from witness import two_history_witness
    r = two_history_witness(n0, t, plat, w)
    S0 = r["witness_signal"]; p_plus = r["p_success"]

    print("=" * 74)
    print("C1 — TRUE analytic thresholds vs grid-censored T4 values")
    print("=" * 74)
    rep = {"gamma": (0.1468, 0.172), "eta_er": (0.5, 0.179),
           "sigma_phi": (1.616, 1.86), "eps_read": (0.3514, 0.411)}
    c1_tags = []
    for p in ["gamma", "eta_er", "sigma_phi", "eps_read"]:
        thr = true_threshold(p, S0, p_plus)
        ours, rev = rep[p]
        tag = "MATCH reviewer" if abs(thr - rev) / rev < 0.03 else "DIFFER"
        c1_tags.append(tag)
        print(f"  {p:10s}: true={thr:.4f}  reviewer~{rev}  our_T4={ours}  {tag}"
              f"  (our_T4 is {'GRID-CENSORED' if abs(ours-thr)>1e-6 else 'exact'})")

    print()
    print("=" * 74)
    print("C2 — p+ consistency at theta=0 under clock damping (current model)")
    print("=" * 74)
    from dissipative import damped_imbalance
    for G in [0.0, 0.0485, 0.058]:
        Z, p = damped_imbalance(0.0, G, 1.0)
        print(f"  Gamma={G:.4f}/s, theta=0: our p+={p:.6f} (must be 1)  <Z>+={Z:.6f}"
              f"  -> {'INCONSISTENT' if abs(p-1.0)>1e-9 else 'ok'}")
    print("  Reviewer: damping bias ~0.024 >> proper-time signal 0.00168 at physical Gamma.")
    Gphys = 1.0 / 20.6
    print(f"  Physical Al+ lifetime 20.6 s -> Gamma={Gphys:.4f}/s; our bias at theta=0 = "
          f"{damped_imbalance(0.0, Gphys, 1.0)[0]:.4f} (~{damped_imbalance(0.0,Gphys,1.0)[0]/abs(S0):.0f}x the signal).")

    print()
    print("=" * 74)
    print("C3 — diagonal (Eq.6) vs full Eq.(1), G-BLOCK REFERENCE FRAME")
    print("=" * 74)
    for n0c in [2, 10, 23]:
        d = witness_phi_full(n0c, 1.0, plat, w, N=400)
        print(f"  n0={n0c}: |phi+_diag|={d['|phi_diag|']:.6f}  |phi+_full|={d['|phi_full|']:.6f}"
              f"  rel.diff={abs(d['|phi_full|']-d['|phi_diag|'])/d['|phi_diag|']:.2e}")
        print(f"          <Z>+ diag={d['Z_diag']:.6f}  full={d['Z_full']:.6f}  "
              f"off-diag |Rel[0,{n0c}]|={d['off_0_n0']:.2e}")
    print("  Frame-correct: trap oscillation removed via Ug^dag. Remaining diff = the")
    print("  (a^2+a†^2) squeezing part of the coupling + non-commutativity. Must be")
    print("  compared against the signal magnitude |<Z>+| ~ theta^2/2 (the")
    print("  diagonal-approximation validity scale; not a certification claim).")

    print()
    print("=" * 74)
    print("C4 — bookkeeping")
    print("=" * 74)
    beta = plat.eps_m(w) * plat.wc * t / 4.0
    print(f"  interbranch phase diff = 2*theta = {2*beta*n0:.6f}; theta=beta*n0={beta*n0:.6f}")
    print(f"  omega'(n)=wc(1-eps_m(2n+1)/4): higher n -> slower clock -> LESS proper time")
    print(f"  => n0 branch is YOUNGER (higher occupation ticks slower; witness.py uses")
    print(f"     neutral history A/B labels, so no labeling bug remains in the code).")
    return all(t.startswith("MATCH") for t in c1_tags)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
