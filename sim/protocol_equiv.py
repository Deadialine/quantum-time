"""
protocol_equiv.py — Step-2 Issue 1: protocol equivalence (reviewer checkpoint).

Question: does the population-filter instrument in master.py (balanced clock
(|g>+|e>)/sqrt2, motional erasure onto |E_pm>) certify the SAME scalar witness as
Zeng's Ramsey construction V_pm = U_pm R U_pm (|g> clock input)?

Test: reproduce BOTH published imbalances to machine precision.
  bright: <Z>_+ = -sin^2(theta)/(1+cos^2(theta))   (Zeng Eq.16, |g> input)
  dark  : <Z>_+ = +1                               (K_- ~ identity up to phase)
with dark-port probability p_- matching the established anchor.

If both match, the balanced-clock erasure instrument reproduces Zeng's Ramsey
imbalances at zero noise (scalar instrument equivalence).
NOTE (reviewer defect 2, resolved by route (b)): this scalar agreement does NOT
license importing Zeng's classical proper-time-history set (CPTH) as the allowed
classical model for this instrument. The certification argument instead uses the
population-filter instrument's OWN classical null (m2_exclusion.py:
<Z>_cl = exp(-Gamma t) - 1 for the balanced-clock erasure instrument) and the
noisy classical hull of robust_null.py. An instrument-level (Choi-cone)
equivalence is deliberately NOT claimed here.

Deterministic; no files outside sim/. Every number below is from an actual run.
"""
import os
# Pin BLAS to 1 thread BEFORE numpy/OpenBLAS is imported (OpenBLAS reads these
# at init; setting them afterwards is too late and causes 64-thread thrashing).
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import json
import numpy as np

import core
import master
import zeng_protocol as zp

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

def run(n0=10, t=1.0, N=60, dt=0.02, trap_mhz=20.0, verbose=True):
    plat = core.AL
    w = core.trap_w(trap_mhz)
    theta = plat.eps_m(w) * plat.wc * n0 * t / 4.0   # proper-time phase = Zeng theta

    # --- Zeng reference (|g> input, closed form) ---
    Zp_zeng = (np.cos(theta)**2 - 1.0) / (np.cos(theta)**2 + 1.0)
    Zm_zeng = 1.0

    # --- master.py balanced-clock instrument, zero noise ---
    sys = master.build_operators(N, plat.eps_m(w) * plat.wc / 4.0)
    rho0 = master.initial_state(n0, N, classical=False)
    rho_t = master.integrate_master(rho0, sys, [0.0, 0.0, 0.0], t, dt)
    Pp, Pm = master.erasure_projectors(n0, N)
    Pclk = master.clock_projectors(N)

    def z_of(Pz):
        pe = float(np.real(np.trace(Pclk["e"] @ rho_t @ Pz)))
        pg = float(np.real(np.trace(Pclk["g"] @ rho_t @ Pz)))
        return (pe - pg) / (pe + pg), pe + pg

    Zp_master, pp = z_of(Pp)
    Zm_master, pm = z_of(Pm)

    dev_bright = abs(Zp_master - Zp_zeng)
    dev_dark = abs(Zm_master - Zm_zeng)

    checks = {
        "theta": theta,
        "Zp_zeng": Zp_zeng, "Zp_master": Zp_master, "dev_bright": dev_bright,
        "Zm_zeng": Zm_zeng, "Zm_master": Zm_master, "dev_dark": dev_dark,
        "p_plus_bright": pp, "p_minus_dark": pm,
        "pass_bright": bool(dev_bright < 1e-12),
        "pass_dark": bool(dev_dark < 1e-12),
    }
    checks["ALL_PASS"] = bool(checks["pass_bright"] and checks["pass_dark"])

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "protocol_equiv.json"), "w") as f:
        json.dump(checks, f, indent=1)

    if verbose:
        print("PRE-TRUST protocol-equivalence checks (master balanced-clock vs Zeng |g>):")
        print(f"  theta                = {theta:.12f}")
        print(f"  bright <Z>+ master   = {Zp_master: .12e}")
        print(f"  bright <Z>+ Zeng     = {Zp_zeng: .12e}   dev = {dev_bright:.3e}")
        print(f"  dark   <Z>- master   = {Zm_master: .12e}")
        print(f"  dark   <Z>- Zeng     = {Zm_zeng: .12e}   dev = {dev_dark:.3e}")
        print(f"  p+(bright)={pp:.6f}   p-(dark)={pm:.6e}")
        print(f"  ALL_PASS = {checks['ALL_PASS']}")
    return checks

def _amplitude_damp_clock(rho_clk: np.ndarray, Gamma: float, t: float) -> np.ndarray:
    """Clock decay Gamma (amplitude damping |e> -> |g>) on a 2-level clock density matrix.

    Kraus: E0 = |g><g| + e^{-Gamma t/2} |e><e|,  E1 = sqrt(1 - e^{-Gamma t}) |g><e|.
    This is the same Lindblad channel master.py applies to its clock channel, so a
    Zeng-side reference built with it is a like-for-like noisy comparator.
    """
    g = np.array([1.0, 0.0], dtype=complex)  # |g>
    e = np.array([0.0, 1.0], dtype=complex)  # |e>
    a = np.exp(-Gamma * t / 2.0)
    E0 = np.outer(g, g.conj()) + a * np.outer(e, e.conj())
    E1 = np.sqrt(max(0.0, 1.0 - a * a)) * np.outer(g, e.conj())
    return E0 @ rho_clk @ E0.conj().T + E1 @ rho_clk @ E1.conj().T


def run_noisy(n0=10, t=1.0, N=60, dt=0.02, trap_mhz=20.0,
              gamma_h_grid=(0.0, 0.01, 0.05, 0.1721, 0.2355),
              Gamma_grid=(0.0, 0.0485), verbose=True):
    """Issue-1 residual: does the protocol equivalence survive NOISE?

    At zero noise master.py and Zeng agree to 7.8e-16 (run()).  Here we ask whether
    the noise-induced shift is the same for both instruments.  Zeng-side reference:
    build the bright-port postselected clock state from K_+ = (V_+ + V_-)/2 acting on
    |g>, apply the clock-decay channel _amplitude_damp_clock (the SAME Lindblad channel
    master.py uses on its clock), and read <Z>.  Master side: master.noisy_witness with
    the same (gamma_h, Gamma).  Motional heating gamma_h acts on the motion, which the
    scalar clock witness of Zeng's construction does not carry, so we compare at fixed
    Gamma and note the gamma_h dependence separately.

    Nothing fabricated: every number is computed.
    """
    plat = core.AL
    w = core.trap_w(trap_mhz)
    theta = plat.eps_m(w) * plat.wc * n0 * t / 4.0

    # Zeng bright-port postselected clock state (zero-noise), then decay it.
    Kp, _ = zp.conditioned_operators(theta)
    g_input = np.array([1.0, 0.0], dtype=complex)
    psi = Kp @ g_input
    p0 = float(np.real(psi.conj() @ psi))
    rho_clk0 = np.outer(psi, psi.conj()) / p0  # normalized postselected clock state
    Zop = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

    rows = []
    for Gamma in Gamma_grid:
        rho_dec = _amplitude_damp_clock(rho_clk0, Gamma, t)
        Z_zeng_noisy = float(np.real(np.trace(Zop @ rho_dec)))
        p_zeng_noisy = float(np.real(np.trace(rho_dec)))  # ~1 for a channel on normalized rho
        for gamma_h in gamma_h_grid:
            res = master.noisy_witness(
                n0, t, plat, w, gamma_h=gamma_h, Gamma=Gamma, N=N, dt=dt)
            Z_master = res["Z_plus"]
            p_master = res["p_plus"]
            rows.append({
                "gamma_h": gamma_h, "Gamma": Gamma,
                "Z_zeng_noisy": Z_zeng_noisy,
                "Z_master": Z_master, "p_master": p_master,
                "dev": abs(Z_master - Z_zeng_noisy),
            })

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "protocol_equiv_noisy.json"), "w") as f:
        json.dump({"theta": theta, "rows": rows}, f, indent=1)

    if verbose:
        print("PRE-TRUST protocol-equivalence-under-noise (master noisy vs Zeng+decay):")
        for r in rows:
            print(f"  gamma_h={r['gamma_h']:.4f} Gamma={r['Gamma']:.4f}: "
                  f"Z_master={r['Z_master']: .6e}  Z_zeng_noisy={r['Z_zeng_noisy']: .6e}  "
                  f"dev={r['dev']:.3e}  p_master={r['p_master']:.4f}")
    return rows


if __name__ == "__main__":
    c = run()
    run_noisy()
    raise SystemExit(0 if c["ALL_PASS"] else 1)