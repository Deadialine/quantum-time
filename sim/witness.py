"""
witness.py — T3: the level-3 certified witness (Zeng Protocol 1 instantiated
on the trapped-ion proper-time clock platform).

Two proper-time histories encoded in a coherent motional superposition:
    |Phi> = (|0> + |n0>)/sqrt2
      history A: 0 phonons   -> clock e-block phase e^{+i beta}
      history B: n0 phonons  -> clock e-block phase e^{+i beta (2 n0+1)}
      beta = eps_m wc t / 4
Clock prepared by a Ramsey pi/2: (|g>+|e>)/sqrt2.

Controlled evolution (interaction frame; e-block diagonal in Fock basis):
    U = |g><g| (x) I  +  |e><e| (x) D,   D = diag(e^{+i beta (2n+1)}).

ERASURE: project the motion onto |E_pm> = (|0> +/- |n0>)/sqrt2 (recombined
basis -> erases which-history information). Conditioned Kraus on the clock:
    K+ = <E+| U | . > = (V_A + V_B)/2 = diag(1, phi+),
    phi+ = (e^{i beta} + e^{i beta(2n0+1)})/2 = e^{i beta(n0+1)} cos(th),
    th = beta n0  (relative proper-time phase between the two histories).

Postselected clock state (input (|g>+|e>)/sqrt2):  |chi+> ~ |g> + phi+ |e>
    <Z>+ = (|phi+|^2 - 1)/(|phi+|^2 + 1) = (cos^2 th - 1)/(cos^2 th + 1) ~ -th^2/2
    p+  = (1 + cos^2 th)/2
Classical-mixture boundary (Zeng CPTH of two histories): <Z>_cl = 0.

CHANNEL-LEVEL separation (Zeng Thm 1, Choi-rank): the conditioned operation
E+(rho) = K+ rho K+^dag has a single Kraus operator; its unitary part (polar
decomposition) is U+ = diag(1, e^{i arg(phi+)}) = diag(1, e^{i beta(n0+1)}),
a z-rotation by the AVERAGE of the two history angles -- hence NOT equal to
V_A (angle beta) or V_B (angle beta(2n0+1)), and (being a pure/rank-1 channel)
not in the convex hull of the two distinct unitary history channels.

Arm A (visibility, trace out motion): V_A = |<phi|D|phi>| = |cos th| -- same
~th^2 deviation scale but provably inside CPTH (see T2), so it certifies nothing.

Also runs Sorci's suggested erasure basis (|0>+|2>)/sqrt2 for histories {|0>,|2>}.
"""
from __future__ import annotations
import os, csv, json
import numpy as np
import core


def two_history_witness(n0: int, t: float, plat, w: float, erasure_n: int = None):
    """Two-history Ramsey witness. erasure_n lets you pick the history pair
    {|0>, erasure_n} (default: {|0>, n0})."""
    ne = erasure_n if erasure_n is not None else n0
    beta = plat.eps_m(w) * plat.wc * t / 4.0
    th = beta * ne
    phi_plus = 0.5 * (np.exp(1j * beta) + np.exp(1j * beta * (2 * ne + 1)))
    # phi_plus = e^{i beta(ne+1)} cos(th)  =>  |phi_plus| = |cos th|
    abs_phi = abs(phi_plus)

    # postselected clock state for input (|g>+|e>)/sqrt2:  |chi+> ~ |g> + phi+|e>
    c_g = 1.0
    c_e = phi_plus
    p_plus = abs(c_g) ** 2 + abs(c_e) ** 2                 # ~ (1+cos^2 th)/2 * (1/2 scale cancels)
    p_plus = p_plus / 2.0                                   # proper success prob (input norm 1)
    Z_plus = (abs(c_e) ** 2 - abs(c_g) ** 2) / (abs(c_e) ** 2 + abs(c_g) ** 2)
    Z_cl = 0.0                                              # classical boundary

    # Arm A visibility (trace out motion): |<phi|D|phi>| for |phi>=(|0>+|ne>)/sqrt2
    V_A = abs_phi

    # conditioned Kraus (clock space): K+ = diag(1, phi+)
    K_plus = np.diag([1.0 + 0j, phi_plus]).astype(complex)
    # history channels (clock unitaries): V_A = diag(1, e^{i beta}), V_B = diag(1, e^{i beta(2ne+1)})
    D_A = np.diag([1.0 + 0j, np.exp(1j * beta)]).astype(complex)
    D_B = np.diag([1.0 + 0j, np.exp(1j * beta * (2 * ne + 1))]).astype(complex)
    # unitary part of K+ (polar): U+ = diag(1, phi+/|phi+|)
    U_plus = np.diag([1.0 + 0j, phi_plus / abs_phi if abs_phi > 0 else 1.0]).astype(complex)

    return {
        "n0": ne, "t": t, "beta": beta, "theta": th,
        "Z_postselected": float(Z_plus), "Z_classical_boundary": Z_cl,
        "witness_signal": float(Z_plus - Z_cl), "p_success": float(p_plus),
        "visibility_ArmA": float(V_A),
        "phi_plus": phi_plus, "abs_phi": abs_phi,
        "K_plus": K_plus, "D_A": D_A, "D_B": D_B, "U_plus": U_plus,
        "U_plus_angle": float(np.angle(U_plus[1, 1])),
        "angle_A": float(np.angle(D_A[1, 1])), "angle_B": float(np.angle(D_B[1, 1])),
    }


def choi_of_unitary(U: np.ndarray) -> np.ndarray:
    """Choi matrix of rho -> U rho U^dag : sum_ab |a><b| (x) U|a><b|U^dag / d."""
    d = U.shape[0]
    C = np.zeros((d * d, d * d), dtype=complex)
    for a in range(d):
        for b in range(d):
            Eab = np.zeros((d, d), dtype=complex); Eab[a, b] = 1.0
            C += np.kron(Eab, U @ Eab @ U.conj().T)
    return C / d


def choi_of_kraus(K: np.ndarray) -> np.ndarray:
    """Choi of the (subnormalized) map rho -> K rho K^dag : sum_ab |a><b| (x) K|a><b|K^dag."""
    d = K.shape[0]
    C = np.zeros((d * d, d * d), dtype=complex)
    for a in range(d):
        for b in range(d):
            Eab = np.zeros((d, d), dtype=complex); Eab[a, b] = 1.0
            C += np.kron(Eab, K @ Eab @ K.conj().T)
    return C


def run_t3(results_dir="results", verbose=True):
    os.makedirs(results_dir, exist_ok=True)
    plat = core.AL
    w = core.trap_w(20.0)
    out = {}

    # ---- W1: n0 sweep at t=1s ----
    rows = []
    for n0 in [1, 2, 5, 10, 20, 23, 30, 50]:
        r = two_history_witness(n0, 1.0, plat, w)
        signal = r["witness_signal"]; p = r["p_success"]
        # 3-sigma total runs: per-shot Z var ~1 among postselected; N_post=9/sig^2; N_tot=N_post/p
        N3 = (9.0 / (signal ** 2 * p)) if signal != 0 else np.inf
        rows.append({"n0": n0, "t": 1.0, "theta": r["theta"], "Z_post": r["Z_postselected"],
                     "Z_cl": 0.0, "signal": signal, "p_succ": p, "V_ArmA": r["visibility_ArmA"],
                     "N_3sigma": N3})
        out[f"W1_n0_{n0}"] = {k: v for k, v in r.items()
                              if not isinstance(v, np.ndarray) and k not in ("K_plus", "D_A", "D_B", "U_plus")}
    out["W1_rows"] = rows

    # ---- Choi / unitary-angle separation (W1, n0=10, t=1s) ----
    r = two_history_witness(10, 1.0, plat, w)
    K = r["K_plus"]; D_A = r["D_A"]; D_B = r["D_B"]; U_plus = r["U_plus"]
    C_post = choi_of_kraus(K)
    C_A = choi_of_unitary(D_A); C_B = choi_of_unitary(D_B)
    grid = [(p, 1 - p) for p in np.linspace(0, 1, 401)]
    best = (np.inf, None)
    for wts in grid:
        C = wts[0] * C_A + wts[1] * C_B
        dist = np.linalg.norm(C_post - C)
        if dist < best[0]:
            best = (dist, wts)
    # unitary-angle separation (clean Zeng Thm 1 statement)
    ang_U, ang_A, ang_B = r["U_plus_angle"], r["angle_A"], r["angle_B"]
    out["choi_separation"] = {
        "n0": 10, "t": 1.0,
        "postselected_channel_trace": float(np.real(np.trace(C_post))),
        "min_choi_distance_to_hull": float(best[0]),
        "best_hull_weights": list(best[1]),
        "U_plus_angle": ang_U, "angle_A": ang_A, "angle_B": ang_B,
        "angle_separation_from_A": abs(ang_U - ang_A),
        "angle_separation_from_B": abs(ang_U - ang_B),
        "unitary_part_separated": bool(abs(ang_U - ang_A) > 1e-9 and abs(ang_U - ang_B) > 1e-9),
        "note": ("conditioned channel E+(rho)=K+rhoK+dag has ONE Kraus operator; its unitary "
                 "part rotates by the AVERAGE history angle beta(n0+1), distinct from both "
                 "history angles beta and beta(2n0+1) => rank-1 channel outside conv{V_A,V_B} "
                 "(Zeng Thm 1 Choi-rank separation). The subnormalized Choi also differs from "
                 "any trace-1 hull element (trace separation)."),
    }

    # ---- Sorci erasure variant: histories {|0>,|2>}, erasure (|0>+|2>)/sqrt2 ----
    r2 = two_history_witness(2, 1.0, plat, w, erasure_n=2)
    out["W3_sorci_0_2"] = {k: v for k, v in r2.items()
                           if not isinstance(v, np.ndarray) and k not in ("K_plus", "D_A", "D_B", "U_plus")}

    # ---- t sweep at n0=10 ----
    t_rows = []
    for t in [0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0]:
        r = two_history_witness(10, t, plat, w)
        t_rows.append({"t": t, "theta": r["theta"], "signal": r["witness_signal"],
                       "p_succ": r["p_success"], "V_ArmA": r["visibility_ArmA"],
                       "N_3sigma": 9.0 / (r["witness_signal"] ** 2 * r["p_success"])})
    out["t_sweep_n0_10"] = t_rows

    # ---- platform comparison at n0=23 (~sinh^2 r, r=2.26), t=1s ----
    for name, pl in [("Al27", plat), ("B10", core.B10)]:
        r = two_history_witness(23, 1.0, pl, w)
        out[f"platform_{name}_n0_23"] = {
            "eps_m": pl.eps_m(w), "theta": r["theta"], "signal": r["witness_signal"],
            "p_succ": r["p_success"],
            "N_3sigma": 9.0 / (r["witness_signal"] ** 2 * r["p_success"])}

    if verbose:
        print("[T3] Two-history Ramsey witness (Zeng Protocol 1 on ion clock):")
        print(f"   {'n0':>4s} {'theta':>10s} {'<Z>+':>12s} {'p_succ':>8s} {'V_ArmA':>8s} {'N_3sig':>10s}")
        for row in rows:
            print(f"   {row['n0']:>4d} {row['theta']:>10.2e} {row['signal']:>12.3e} "
                  f"{row['p_succ']:>8.4f} {row['V_ArmA']:>8.4f} {row['N_3sigma']:>10.2e}")
        cs = out["choi_separation"]
        print(f"   Choi separation (n0=10,t=1s): min dist to hull = {cs['min_choi_distance_to_hull']:.3e}; "
              f"unitary angle U+ = {cs['U_plus_angle']:.4f} vs A = {cs['angle_A']:.4f}, B = {cs['angle_B']:.4f}")
        print(f"   unitary part separated from both histories: {cs['unitary_part_separated']}")
        print("   => P2 (corrected): witness signal ~ -theta^2/2 (quadratic, NOT linear);")
        print("      theta = eps_m wc n0 t/4. Classical boundary <Z>_cl = 0; deviation certifies")
        print("      a nonclassical proper-time history at BOTH the population and channel level.")

    with open(os.path.join(results_dir, "t3_witness.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    with open(os.path.join(results_dir, "t3_summary.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    return out


if __name__ == "__main__":
    out = run_t3()
    raise SystemExit(0 if out["choi_separation"]["unitary_part_separated"] else 1)
