"""
p4_revealing.py — T3b / P4: the branch-REVEALING contrast and the partial-erasure leak.

P4 (registered): "branch-revealing postselection shows effective time advance
~eps_m*omega*t*coth(r)-scale (Kaku effect); strict-erasure witness is immune;
partial erasure leaks the anomaly at order (1-erasure-fidelity)*eps_m*omega*t."

Why this matters for the GAP: it shows WHY erasure (not mere distinguishability)
is what certifies. A branch-revealing measurement (Fock basis) is a which-path
measurement: the postselected ensemble is a CLASSICAL mixture of definite-phase
history states -> classically simulable -> certifies nothing. Only the ERASING
recombination (T3) lifts the ensemble outside CPTH.

We compute, for histories {|0>, |n0>} (motion) coupled to the clock:
  (1) REVEALING postselection (project motion onto |n>): conditioned clock =
      history evolution with phase beta(2n+1); ensemble over the initial
      superposition is a mixture of pure history states; imbalance/phase are
      classically reproducible. Effective time advance per history = the
      proper-time phase difference.
  (2) ERASING postselection (T3): certified (reference; imbalance != 0 boundary).
  (3) PARTIAL erasure (fidelity eta): postselected ensemble = eta*(erasing part)
      + (1-eta)*(revealing mixture). The revealing part LEAKS an anomaly of order
      (1-eta)*(proper-time phase). We compute the leaked imbalance and confirm
      the (1-eta)*eps_m*omega*t*n0 scaling.
  (4) Squeezed motional input: the MEAN branch-revealing time advance scales with
      the mean phonon number <n>_S = sinh^2(r); we report the actual factor and
      compare to the registered coth(r) guess (adjudicate, no fabrication).
"""
from __future__ import annotations
import os, csv, json
import numpy as np
import core


def clock_state_after_history(n, beta):
    """Clock state (interaction frame) after the proper-time history with n phonons,
    starting from (|g>+|e>)/sqrt2: e-block picks up phase e^{+i beta (2n+1)}."""
    ph = np.exp(1j * beta * (2 * n + 1))
    # (|g> + e^{i phi}|e>)/sqrt2
    return np.array([1.0, ph]) / np.sqrt(2.0), ph


def z_of(clock_state):
    """<Z> = |e><e| - |g><g| for a normalized 2-component clock state [c_g, c_e]."""
    cg, ce = clock_state
    return (abs(ce) ** 2 - abs(cg) ** 2) / (abs(cg) ** 2 + abs(ce) ** 2)


def revealing_ensemble(n0, t, plat, w, weights=(0.5, 0.5)):
    """Branch-REVEALING: motion measured in Fock basis {|0>, |n0>}.
    Initial motion (|0>+|n0>)/sqrt2 -> outcomes |0> (prob 1/2), |n0> (prob 1/2).
    Each outcome leaves the clock in the corresponding definite-phase history state.
    Returns the ensemble-averaged clock rho and its imbalance, plus per-history phases."""
    beta = plat.eps_m(w) * plat.wc * t / 4.0
    s0, ph0 = clock_state_after_history(0, beta)
    sn, phn = clock_state_after_history(n0, beta)
    rho = weights[0] * np.outer(s0, s0.conj()) + weights[1] * np.outer(sn, sn.conj())
    Z_avg = weights[0] * z_of(s0) + weights[1] * z_of(sn)   # each history: <Z>=0
    # effective time advance (phase difference between histories)
    time_advance_phase = phn - ph0  # = beta*(2 n0) ... relative phase
    return {"beta": beta, "phase_0": ph0, "phase_n0": phn,
            "relative_phase": float(np.angle(phn) - np.angle(ph0)) % (2 * np.pi),
            "Z_ensemble": float(Z_avg), "rho_offdiag": rho[0, 1],
            "classically_simulable": True}


def partial_erasure_leak(n0, t, plat, w, eta):
    """PARTIAL erasure with fidelity eta: the measurement is eta*(erasing basis)
    + (1-eta)*(Fock/which-path). The postselected (E+) ensemble is a mixture:
        rho_post = eta * |chi+><chi+|/p+   +   (1-eta) * (revealing mixture)
    where |chi+> = |g> + phi+|e> (erasing, T3) and the revealing part is the
    incoherent mixture of history states. Returns the leaked imbalance and the
    clean (eta=1) witness for comparison."""
    beta = plat.eps_m(w) * plat.wc * t / 4.0
    phi_plus = 0.5 * (np.exp(1j * beta) + np.exp(1j * beta * (2 * n0 + 1)))
    # erasing part (normalized): |chi+> ~ |g> + phi+|e>
    chi = np.array([1.0, phi_plus]); chi /= np.linalg.norm(chi)
    Z_erase = z_of(chi)
    # revealing part: incoherent mixture of the two history states (each <Z>=0)
    s0, _ = clock_state_after_history(0, beta)
    sn, _ = clock_state_after_history(n0, beta)
    Z_reveal = 0.5 * z_of(s0) + 0.5 * z_of(sn)   # = 0
    # postselected imbalance at fidelity eta (linear mixture of the two contributions)
    Z_partial = eta * Z_erase + (1.0 - eta) * Z_reveal
    # the LEAK = deviation from the clean erasing witness, carried by the revealing part
    leak = Z_partial - Z_erase   # = (1-eta)*(Z_reveal - Z_erase) = -(1-eta)*Z_erase
    return {"eta": eta, "Z_erase_clean": float(Z_erase), "Z_reveal": float(Z_reveal),
            "Z_partial": float(Z_partial), "leak": float(leak),
            "leak_magnitude": float(abs(leak)),
            "theta": beta * n0}


def squeezed_mean_time_advance(r, t, plat, w):
    """Squeezed motional input |S(r)>: the MEAN branch-revealing time advance.
    Proper-time phase per Fock n is beta(2n+1); mean over the squeezed distribution
    <n>_S = sinh^2(r). Mean relative phase vs ground = beta*2<n>_S = eps_m wc t sinh^2(r)/2.
    We also form the weak-value-style ratio to adjudicate the registered coth(r) guess."""
    beta = plat.eps_m(w) * plat.wc * t / 4.0
    nbar = np.sinh(r) ** 2
    mean_rel_phase = beta * 2 * nbar            # = eps_m wc t sinh^2(r) / 2
    # registered guess scale: eps_m wc t * coth(r)
    coth_r = 1.0 / np.tanh(r)
    guess_scale = beta * 4 * coth_r             # eps_m wc t coth(r)  (beta*4 = eps_m wc t)
    return {"r": r, "nbar_squeezed": float(nbar), "mean_rel_phase": float(mean_rel_phase),
            "mean_phase_over_eps_wc_t": float(mean_rel_phase / (beta * 4)),  # = sinh^2(r)/2
            "coth_r": float(coth_r),
            "registered_guess_factor_coth_r": float(coth_r),
            "actual_factor_sinh2_over_2": float(np.sinh(r) ** 2 / 2)}


def run_p4(results_dir="results", verbose=True):
    os.makedirs(results_dir, exist_ok=True)
    plat = core.AL
    w = core.trap_w(20.0)
    out = {}

    # (1) revealing vs (2) erasing at n0=10, t=1s
    n0, t = 10, 1.0
    rev = revealing_ensemble(n0, t, plat, w)
    out["revealing_n0_10"] = {k: v for k, v in rev.items()}
    # erasing reference (T3)
    from witness import two_history_witness
    era = two_history_witness(n0, t, plat, w)
    out["erasing_n0_10"] = {"Z_post": era["Z_postselected"], "signal": era["witness_signal"],
                            "theta": era["theta"], "p_succ": era["p_success"]}

    # (3) partial-erasure leak scan
    leak_rows = []
    for eta in [1.0, 0.99, 0.95, 0.9, 0.75, 0.5, 0.25, 0.1, 0.0]:
        d = partial_erasure_leak(n0, t, plat, w, eta)
        leak_rows.append(d)
    out["partial_erasure_leak"] = leak_rows
    # confirm leak ~ (1-eta)*eps_m*omega*t*n0 scaling: leak = -(1-eta)*Z_erase, Z_erase~-theta^2/2
    # so |leak| ~ (1-eta)*theta^2/2 ; the ANOMALY (time-advance phase) ~ theta ~ eps_m wc t n0/4
    # report both scalings
    out["leak_scaling"] = {
        "imbalance_leak_form": "|leak| = (1-eta)*theta^2/2  (quadratic in eps_m wc t n0)",
        "underlying_time_advance_phase": "theta = eps_m wc n0 t/4  (LINEAR in eps_m wc t, the registered P4 anomaly scale)",
        "note": ("the partial-erasure leak carries the LINEAR-in-coupling time-advance anomaly "
                 "(theta), but its effect on the IMBALANCE observable is second order ((1-eta)*theta^2/2) "
                 "because the revealing mixture has zero mean imbalance."),
    }

    # (4) squeezed mean time advance vs coth(r) guess
    sq_rows = []
    for r in [0.5, 1.0, 1.5, 2.26, 3.0]:
        d = squeezed_mean_time_advance(r, 1.0, plat, w)
        sq_rows.append(d)
    out["squeezed_time_advance"] = sq_rows
    out["coth_adjudication"] = {
        "registered_guess": "effective time advance ~ eps_m*omega*t*coth(r)",
        "computed_mean_branch_revealing_advance": "eps_m*omega*t*sinh^2(r)/2  (scales with MEAN PHONON NUMBER <n>_S=sinh^2 r)",
        "verdict": ("REFINED/REFUTED: the mean branch-revealing time advance scales as sinh^2(r) (mean phonon "
                    "number), NOT coth(r). At r=2.26: sinh^2(r)/2 = "
                    f"{np.sinh(2.26)**2/2:.1f} vs coth(r) = {1.0/np.tanh(2.26):.3f} — differ by ~"
                    f"{(np.sinh(2.26)**2/2)/(1.0/np.tanh(2.26)):.0f}x. The coth(r) form corresponds to a "
                    "specific weak-value AMPLIFICATION protocol (near-orthogonal postselection), a distinct "
                    "follow-up; the straightforward branch-revealing advance tracks <n>_S."),
    }

    if verbose:
        print("[P4] Branch-revealing vs erasing contrast + partial-erasure leak:")
        print(f"   REVEALING (n0={n0},t={t}s): ensemble imbalance <Z> = {rev['Z_ensemble']:.2e} "
              f"(= classical boundary 0); relative history phase = {rev['relative_phase']:.4f} rad")
        print(f"      -> which-path measurement; ensemble is a mixture of definite-phase history states;")
        print(f"         classically simulable; CERTIFIES NOTHING.")
        print(f"   ERASING (T3): <Z>+ = {era['Z_postselected']:.3e} != 0 boundary; CERTIFIES (outside CPTH).")
        print(f"   PARTIAL ERASURE: leak |<Z>| = (1-eta)*theta^2/2; underlying time-advance anomaly theta = eps_m wc n0 t/4 (linear in coupling).")
        print(f"   SQUEEZED advance: mean branch-revealing phase = eps_m wc t sinh^2(r)/2 (tracks <n>_S),")
        print(f"      NOT coth(r) as registered -> P4 coth(r) claim REFINED (see coth_adjudication).")

    with open(os.path.join(results_dir, "p4_partial_erasure_leak.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(leak_rows[0].keys()))
        wr.writeheader(); wr.writerows(leak_rows)
    with open(os.path.join(results_dir, "p4_squeezed_advance.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(sq_rows[0].keys()))
        wr.writeheader(); wr.writerows(sq_rows)
    with open(os.path.join(results_dir, "p4_summary.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    return out


if __name__ == "__main__":
    out = run_p4()
    raise SystemExit(0 if core.structural_ok(out) else 1)
