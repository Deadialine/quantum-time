# Certification limits of proper-time-history interference in trapped-ion clocks: an exact noisy response and a computed heating no-certification boundary

Dimitrios Ntentia

Purdue University

## Abstract

We determine what can be certified about proper-time-history interference in a
trapped-ion clock realized by a population-filter (erasure) witness: a balanced clock
qubit, a motional $(|0\rangle+|n_0\rangle)/\sqrt{2}$ superposition, a motion-conditional
proper-time phase, erasure postselection, and a postselected imbalance statistic $Z_+$.
Three results carry the paper. **(i) An exact infinite-oscillator response.** Under
common motional heating $\gamma_h$ and common clock decay $\Gamma$, the witness-read block
couples only to a Fock ladder truncated at the declared
cutoff, so the basis-converged
Liouvillian solution *is* the exact infinite-oscillator response (convergence verified,
not assumed); independently, the motional $|0\rangle$ population obeys the closed form
$p_0(t)=\big[1+\big(\frac{\gamma_h t}{1+\gamma_h t}\big)^{n_0}\big]\big/\big[2(1+\gamma_h t)\big]$,
reproduced here to $9\times10^{-13}$. **(ii) A calibration-robust certification method.**
We construct the allowed classical interval *jointly* over clock-decay uncertainty,
initial clock imbalance, and readout asymmetry, with exact endpoints, and pair it with an
exact finite-count binomial test whose false-positive rate and detection power are stated.
**(iii) A heating no-certification boundary.** A coarse declared optimization grid locates the
largest *tested* feasible heating rate at $\gamma_h=0.02\ \mathrm{s^{-1}}$; a refined scan on a
harmonised grid (step $0.0025\ \mathrm{s^{-1}}$) resolves the edge to the bracket
$\gamma_h\in[0.02,0.0225]\ \mathrm{s^{-1}}$ (grid-scoped, not a general no-go theorem),
with the certifiable signal falling monotonically and no cell clearing the calibration-robust
certificate above $\gamma_h=0.0225\ \mathrm{s^{-1}}$ on the tested domain.
The refined bracket lies roughly $500\times$ below the centre-of-mass and $\sim 50\times$
below the stretch measured electric-field-noise heating of the
documented NIST $^{27}\mathrm{Al}^+$ clock (Chen *et al.*, *Phys. Rev. Lett.* **118**,
053002 (2017), verified from the primary source). The consequence is a clean negative
result: **at measured heating no operating point of the documented NIST clock is
certifiable even under perfect calibration; within the declared model, parameter ranges, and
acquisition budget, certification survives only up to the refined heating boundary: feasible
through $\gamma_h=0.02\ \mathrm{s^{-1}}$, empty at $\gamma_h=0.0225\ \mathrm{s^{-1}}$ on the
refined $0.0025\ \mathrm{s^{-1}}$ grid (grid-scoped).** The
binding constraint is heating, not calibration. An explicit damping-plus-diffusion model of in-hold cooling shows that cooling does not extend this window on the tested grid. This paper is not a certification success
and claims no hardware calibration; all confidence is simulation-level.

## 1. Introduction

Proper-time-history interference asks whether a clock running along two different
worldlines can witness a genuinely quantum superposition of elapsed proper times. Two
results frame the problem, and we credit them first. Sorci, Foo, Leibfried, Sanner and
Pikovski (arXiv:2509.09573; published as *Physical Review Letters* **136**, 163602
(2026)) establish the trapped-ion platform: the $^{27}\mathrm{Al}^+$ 267 nm clock
transition, the clock–motion coupling Hamiltonian, and a proposed 20 MHz trap whose
headline signal is an interference-visibility drop. Zeng (arXiv:2606.12755) proves the
no-go that motivates certification: the level-1 single-time signal (visibility) is always
classically simulable, and only conditioned coherent recombination of histories with
selective erasure and postselection can leave the classical proper-time hierarchy,
witnessed by a Choi-rank separation (Theorem 1) with a hard zero $\langle Z\rangle_{\rm
cl}=0$ for its Ramsey instrument at zero noise.

On the noise side of clock interferometry, three works are closest to ours. Zhao (*Int. J. Theor. Phys.* (2026); doi:10.1007/s10773-026-06421-2) derives exact visibility bounds, with and without spin-echo recovery, for a two-level clock under amplitude damping in a proper-time interferometer — the closest prior account of exact noisy clock interference found in our searches, but for internal-clock damping and path visibility rather than a postselected motional erasure instrument. Verma, Zych and Costa (*Quantum* **5**, 525 (2021); doi:10.22331/q-2021-08-17-525) generalize clock-interferometry visibility to environmental noise on the clock; again a visibility-level result, not an exact postselected-imbalance response. Hu, Lock and Woods (*Quantum Sci. Technol.* **9** (2024); doi:10.1088/2058-9565/ad752c) assess the feasibility of detecting quantum-delocalization effects on relativistic time dilation in optical-lattice clocks — the closest prior noise-budgeted feasibility study, but for a different platform and observable. None of the three addresses heating-induced motional decoherence, erasure postselection, or certification intervals for the population-filter instrument.

What is missing is a *certification* account: given a noisy instrument, which observed
statistics can be attributed to nonclassical proper-time histories, and which cannot?
This paper answers that question for the population-filter (erasure) instrument. Our
contribution is methodological and negative. Methodologically, we give the exact noisy
response of the instrument in closed form and a calibration-robust certification test with
stated error rates. Negatively, we show that the binding obstacle to certification is
motional heating: the certifiable set is empty at the heating rates measured in the only
documented $^{27}\mathrm{Al}^+$ clock, so no amount of improved calibration can certify
that device as built. A restricted exact classical null (§3) is a component of the
certification argument, not the headline result; it fixes the classical benchmark against
which the quantum response is compared.

## 2. The instrument and its exact noisy response

One protocol cycle: **(1) Prepare** the clock in $(|g\rangle+|e\rangle)/\sqrt{2}$ and the
motion in $(|0\rangle+|n_0\rangle)/\sqrt{2}$ (product preparation, A1). **(2) Entangle**:
the motion-conditional proper-time phase $H=-(2n+1)\,\dot\beta\,|e\rangle\langle e|$
accumulates a branch-dependent phase $\theta=\dot\beta\,n_0\,t$ with
$\dot\beta=f\,\epsilon_m(\omega)\,\omega_c/4$, $f$ the motional participation of the clock
ion. **(3) Erase**: a postselection POVM on the motion in the basis
$|E_\pm\rangle=(|0\rangle\pm|n_0\rangle)/\sqrt{2}$. **(4) Read out** the clock populations
and record the certificate statistic $Z_+=(S_e-S_g)/p_+$ with the erasure-success
probability $p_+=S_e+S_g$ recorded alongside, where $S_m=\langle E_+|\rho_{mm}|E_+\rangle$.
Noise channels are common motional heating $\gamma_h(\mathcal{D}[a]+\mathcal{D}[a^\dagger])$
and common clock decay $\Gamma\mathcal{D}[\sigma_-]$.

**Choice of heating channel.** The heating term is the symmetrized form $\gamma_h(\mathcal{D}[a]+\mathcal{D}[a^\dagger])$ — equal rates for adding and removing a quantum — a phenomenological coarse-graining rather than thermal relaxation to a finite occupancy. Two exact properties justify it for the certification argument: it reproduces the net heating law $d\langle n\rangle/dt=\gamma_h$ matched to the Chen *et al.* measurements, and it destroys the $(0,n_0)$ motional coherence at leading rate $\gamma_h(n_0+1)\approx\gamma_h n_0$, so the certifiable set empties on the same timescale as heating adds $\sim n_0$ quanta. Its long-time tail $p_0\to(\gamma_h t)^{-1}$ is a diffusive effective description within the declared budget $\gamma_h n_0 t\le 15$, not relaxation to a Bose–Einstein value. A thermal channel at occupancy $\bar{n}$ with the same net heating instead decoheres the $(0,n_0)$ coherence more slowly — rate $\gamma_h[n_0(\bar n+\frac{1}{2})+\bar n]$ versus $\gamma_h(n_0+1)$ for the symmetrized channel, about a factor of two slower at $\bar n=0$, $n_0=50$ — so the symmetrized channel is the more restrictive of the two for the negative verdicts: under a net-heating-matched thermal channel the certifiable set can only be larger. Every negative verdict below — the documented-mode infeasibility, the heating bracket's upper edge, the cooling result — is therefore scoped to the declared symmetrized channel, and quantifying the boundary under a net-heating-matched thermal channel is left to future work.

**Exact response.** Writing the state in clock blocks $\rho_{mm}$ (each a motion
operator), the erasure projector acts on the motion only, so
$Z_+=(S_e-S_g)/p_+$ with $S_m=\frac12\big(A_m+B_m+2\,\mathrm{Re}\,C_m\big)$,
$A_m=\rho_{mm}[0,0]$, $B_m=\rho_{mm}[n_0,n_0]$, $C_m=\rho_{mm}[0,n_0]$. Two structural
facts make the response exact rather than approximate. First, under heating the Lindblad
drivers $\{a,a^\dagger\}$ couple the witness-read block $\{|0\rangle\langle 0|,
|n_0\rangle\langle n_0|,|0\rangle\langle n_0|\}$ to the whole Fock ladder, so the reachable
set is finite only after the declared Fock cutoff; the truncated response equals the
infinite-oscillator response only in the basis-converged limit, which is verified by
basis-refinement gates, not assumed (§5). Second, the motional
$|0\rangle$ population of the heated oscillator has the closed form

$$p_0(t)=\frac{1+\big(\frac{\gamma_h t}{1+\gamma_h t}\big)^{n_0}}{2\,(1+\gamma_h t)},$$

which interpolates from $p_0(0)=\frac12$ (for $n_0>0$) to $p_0\to(\gamma_h t)^{-1}$ at
long times and is reproduced by the density-matrix evolution to $9\times10^{-13}$ (§5).
The off-diagonal coherence is **not** a single exponential -- its decay is a power law,
not an exponential -- but it is nevertheless available in exact closed form. Under the
heating channel alone the $(0,n_0)$ motional coherence obeys
$$C(t)\equiv\rho^{\rm heat}_{m}(0,n_0;t)=\frac{1}{2}\,(1+\gamma_h t)^{-(n_0+1)},$$
reproduced by the density-matrix evolution to $6\times10^{-12}$ on the verified grid.
The conditional-phase unitary conjugates
$a\mapsto e^{-2i\dot\beta t}\,a$, a scalar phase that cancels in the Lindbladian, so
heating is covariant under it and the decay and heating dependences factorize exactly.
The interference-carrying e-block coherence is then
$$c_e(t)=\frac{1}{4}\,e^{-\Gamma t}\,(1+\gamma_h t)^{-(n_0+1)}\,e^{-2i\theta},\qquad \theta=\dot\beta n_0 t,$$
verified against the full density-matrix path to $3\times10^{-12}$, with
populations $A_e=\frac{1}{2}e^{-\Gamma t}p_0(t)$ and $B_e=\frac{1}{2}e^{-\Gamma t}p_{n_0}(t)$.
The g-block factorizes exactly against the heating-only motion matrix,
$$\rho_{gg}[m,n](t)=\rho^{\rm heat}_{m}[m,n](t)\,F_{m-n}(t),\qquad F_\Delta(t)=\frac{1}{2}+\frac{\Gamma}{2}\,\frac{1-e^{-(\Gamma-2i\Delta\dot\beta)t}}{\Gamma-2i\Delta\dot\beta},$$
verified to $4\times10^{-13}$. Combining the two blocks gives the postselected
witness in closed form, $Z_+=(S_e-S_g)/(S_e+S_g)$ and $p_+=S_e+S_g$, with
$S_e=\frac{1}{2}(A_e+B_e+2\,\mathrm{Re}\,c_e)$ and
$S_g=\frac{1}{2}\big(p_0F_0+p_{n_0}F_0+2\,\mathrm{Re}[C\,F_{-n_0}]\big)$, reproduced to
$2\times10^{-11}$. The heating-only population is itself closed form,
$$p_{n_0}(t)=\frac{1}{2}\left[\frac{s^{n_0}}{(1+s)^{n_0+1}}+\sum_{k=0}^{n_0}\binom{n_0}{k}^{2}\,\frac{s^{2k}}{(1+s)^{2n_0+1}}\right],\qquad s=\gamma_h t,$$
where the first term is $P_{n_0|0}$ from the generating function $G_0(z,s)=[1+s(1-z)]^{-1}$
and the second is $P_{n_0|n_0}$; at $s=0$ it equals $\frac{1}{2}$ exactly. Verified
against the density-matrix path to $3\times10^{-11}$, every ingredient of the
witness -- coherence, populations and feed factors alike -- is an explicit closed form.
Because the coherence decays as a power law
rather than an exponential, no *single* decoherence timescale describes the certifiable
set, which is why §5 optimises $S_{\max}$ over the grid rather than reading it off one
rate. The noise-free anchor of the instrument is
$\theta=0.05791049097558423$, $Z_+=-0.0016777489807031486$ at $(n_0,t)=(10,1)$ s in the
configuration that defines it (single-mode share $f=1.0$, 20 MHz trap, $\Gamma=0$,
$N_a=60$), reproduced to all quoted digits.

![Figure 1 — The instrument (schematic).](sim/results/fig_instrument.png)

**Figure 1 — The instrument (schematic).** Proper-time-history certification protocol of §2: a balanced $^{27}\mathrm{Al}^+$ clock qubit prepared jointly with a motional $(|0\rangle+|n_0\rangle)/\sqrt{2}$ superposition; the motion-conditional proper-time coupling imprints the phase (in the small-signal regime the certified signal scales as $f^2$, §2); an intermediate Ramsey $\pi/2$ pulse recombines the proper-time histories; the motion is erased onto $|E_z\rangle=(|0\rangle\pm|n_0\rangle)/\sqrt{2}$; bright/dark postselection plus a clock-$z$ readout yields the postselected imbalance $Z_+$. Assumptions A1–A5 of §2 apply. Schematic only — no data. Produced by `sim/fig_manuscript.py`, reusing the protocol panel of `sim/protocol_figure.py`.

## 3. The restricted classical null (a component)

Certification compares the quantum response to the best classical proper-time-history
model. We fix that benchmark on an explicitly declared set.

**Assumptions.** **A1** balanced product preparation; **A2** the excluded classical set
consists of branch-independent motional states that are **Fock-diagonal** mixtures
(diagonal in the number basis) — an explicit restriction, not a consequence of product
preparation; **A3** common heating on the motion factor; **A4** clock decay on the clock
factor; **A5** ideal trusted measurements.

**Lemma (exact restricted null).** Under A1–A5 every classical proper-time-history model
in the restricted set predicts

$$Z_{\rm cl}=e^{-\Gamma t}-1\quad\text{(exactly)},$$

independently of the motional distribution, $\gamma_h$, $n_0$ and $t$; with an initial
clock-population imbalance $\delta$ the null obeys $Z_{\rm cl}(\delta)=W_{\rm
cl}+2\delta e^{-\Gamma t}$, $W_{\rm cl}=e^{-\Gamma t}-1$.

The mechanism is a factorisation: the heating superoperator acts on the motion factor and
the decay superoperator on the clock factor, so they commute and the evolution is
$\rho(t)=D_tH_t\rho(0)$ with **no heating–decay hull** to bound. With $\rho_m$
Fock-diagonal, the two clock blocks have *different* unnormalised weights under decay but
*identical* normalised motional distributions, so all weight dependence cancels from
$S_e-S_g$ and from $p_+$. We stress the scope, because it is often misread. The lemma is
exact **on the declared set**; A2 excludes branch-**correlated** motion by construction,
so the lemma says nothing about such models, and it is a statement about the scalar
statistic $Z_+$, not an instrument-level Choi-cone equivalence. Its role here is to fix
the classical benchmark of §4; the substantive results are the exact response of §2 and
the heating boundary of §5.

## 4. Calibration-robust certification

A certification claim must survive the uncertainty in the classical null. We therefore
do **not** test the measured separation against a single null point; we construct the
allowed classical interval jointly over three nuisance parameters and test against its
worst case.

- **Joint null.** We construct the allowed classical interval *jointly* over clock-decay
  uncertainty $\Gamma\pm dG$, initial imbalance $\delta\in[-d_m,d_m]$, and readout
  asymmetry $\epsilon_m$, with exact endpoints attained at the box corners. The readout is
  modelled as a three-element POVM, $L_{\rm meas}=(1-\epsilon_m)L_{\rm pre}-\epsilon_m$ and
  $U_{\rm meas}=(1-\epsilon_m)U_{\rm pre}+\epsilon_m$ (not an attenuation-factor
  substitution), and the worst-case quantum alternative is enumerated over all four
  readout corners; the certified margin is $\Delta=\mathrm{L_{meas}}-Z_{\rm worst}$.
- **Exact finite-count test.** With $n_+$ erasure successes out of $N$ trials, the
  certificate statistic is an exact binomial, tested one-sided at false-positive rate
  $\alpha=0.00135$ (the Gaussian "$3\sigma$" shorthand); the finite-count power sum is
  exact for $N\le 5\times10^3$ and certified by a central-binomial window above that,
  with detection power $\ge 0.90$ over a predeclared shot ladder up to $N\le 10^9$.
- **Deliverable per cell.** Because $\delta$ does not cancel like the readout asymmetry,
  the useful output is the certified margin `gap_worst` and, when it clears the null
  uniformly over the whole nuisance box, the smallest certified shot count `n_req_cert`;
  a cell is certifiable only under that uniform clearance, never against a single null
  point.
- **Scope of the power prediction.** The null-level guarantee (uniform clearance over the whole nuisance box) holds for every enumerated nuisance value; the *power* prediction is nominal in $(\Gamma,\delta)$ — the worst-case alternative is evaluated at the central decay rate $\Gamma=0.0485\ \mathrm{s^{-1}}$, $\delta=0$, with only the readout corners enumerated — so certified power is a design-stage quantity and the uniform clearance is the certificate.

Applied to the corrected 108-cell scan, **8 operating points are certified and all 8 sit at
ideal heating $\gamma_h=0$** (six at the 20 MHz Sorci reference, one at each measured NIST
frequency). The 108-cell grid tests heating values $\gamma_h\in\{0,0.05,1,10\}\
\mathrm{s^{-1}}$ only, so this is a statement about scan coverage, not a prohibition on
small nonzero heating: the refined optimization of §5 locates the certifiable edge at
$\gamma_h\le 0.02\ \mathrm{s^{-1}}$ under the same certificate, at points the §4
grid does not contain. The robust scan is not extended to those points because it audits
the heating rates the cited hardware realizes (ideal $0$, the $0.05\ \mathrm{s^{-1}}$
Sorci-reference rate, and the two measured NIST rates $1$ and $10\ \mathrm{s^{-1}}$) on
the corrected hardware scan's own cells. A looser combined criterion
$S-b_{\rm cal}>3\sigma_{\rm stat}$ marks 27 rows feasible; the difference is exactly the
rows that fail under the full joint nuisance box and the post-readout thresholds. We report
the certified count (8) as the certification-relevant number and the looser count (27) only
as an upper reference. The cheapest certifiable cell is the 20 MHz reference at
$(n_0,t)=(50,10)$ s: $N_{\rm req}=100$ trials at $\alpha=0.00135$, total certification
time $\approx 1000$ s under a declared calibration band. Throughout, *certifiable* denotes clearance of this declared-model certificate — a statement about the simulated system under the declared nuisance box and shot budget, not a measurement. Experimental certification would additionally require measuring the nuisance parameters ($\Gamma$, $\delta$, $\epsilon_m$) and the operating point ($n_0$, $t$) and confirming they lie within the declared ranges.

## 5. A heating no-certification boundary

The central quantitative result is where certification is *impossible*. For each heating
rate $\gamma_h$ we maximise the worst-case certified margin $S_{\max}(\gamma_h)$ over the
declared grid $n_0\in\{10,23,50\}$, $t\in\{0.5,\dots,20\}$ s under the
certificate of §4 (joint nuisance null with post-readout thresholds, worst-case
readout-corner alternative, and exact finite-count binomial test at $\alpha=0.00135$ with
certified power $\ge 0.90$), and report the smallest certified shot count $N_{\rm req}$.
The boundary is monotone decreasing in $\gamma_h$ and is summarised:

| $\gamma_h$ (s$^{-1}$) | $n_0^*$ | $t^*$ (s) | $S_{\max}$ | certifiable? | $N_{\rm req}$ |
|---|---|---|---|---|---|
| 0 | 50 | 10 | $5.83\times10^{-1}$ | yes | 100 |
| 0.02 | 50 | 2 | $2.22\times10^{-3}$ | yes | $3\times10^{7}$ |
| 0.05 | 50 | 1 | $<0$ | no | — |
| $\ge 0.1$ | — | — | $<0$ | no | — |

![Figure 2 — Heating no-certification boundary.](sim/results/fig_heating_boundary.png)

**Figure 2 — Heating no-certification boundary (central quantitative result).** Worst-case certified margin (worst-case quantum alternative minus the joint-nuisance null upper endpoint, §4) versus motional heating rate $\gamma_h$ ($\mathrm{s^{-1}}$). (a) Refined scan on the harmonised grid $n_0\in\{10,23,50\}$, $t\in\{1,2,5,10\}$ s, $\gamma_h$ stepped by $0.0025\ \mathrm{s^{-1}}$ over $[0.02,0.05]$ (195 rows: 156 harmonised-grid cells plus 39 $t=0.5$ sensitivity rows; 187 evaluated within the coherence budget): two certifiable cells (stars), both at $\gamma_h=0.02$; shaded bracket $[0.02,0.0225]\ \mathrm{s^{-1}}$. (b) Coarse declared grid, optimized margin per $\gamma_h$: monotone decrease, negative above $0.02\ \mathrm{s^{-1}}$; at ideal heating $S_{\max}=0.583$ (certified, annotated). Dotted lines: measured $^{27}\mathrm{Al}^+$ heating, STR $1\ \mathrm{s^{-1}}$ and COM $10\ \mathrm{s^{-1}}$ (Chen *et al.*, *Phys. Rev. Lett.* **118**, 053002 (2017)). Declared nuisance box: $\Gamma=0.0485\ \mathrm{s^{-1}}$, $|\delta G|\le5\times10^{-4}$, $\epsilon_m\le5\times10^{-3}$; test $\alpha=0.00135$ one-sided with certified power $\ge0.90$, $N\le10^9$. Grid-scoped, not a general no-go theorem. Sources: `sim/results/boundary_refine.csv`, `sim/results/analytic_response.json` (`opt_best`).

The largest *tested* feasible heating rate on this coarse grid is $\gamma_h=0.02\ \mathrm{s^{-1}}$,
reported as an upper bound rather than a resolved critical value. A dedicated refinement
resolves the edge on a harmonised domain under the same
certificate: identical nuisance bounds
($\Gamma=0.0485\ \mathrm{s^{-1}}$, $dG=5\times10^{-4}$, $\varepsilon_M=5\times10^{-3}$,
$d_m=10^{-3}$), identical certificate budget ($N_{\rm cap}=10^9$, coherence budget
$\gamma_h n_0 t\le 15$), $n_0\in\{10,23,50\}$ and
$t\in\{1,2,5,10\}$ s, with $\gamma_h$ stepped by $0.0025\ \mathrm{s^{-1}}$ over
$[0.02,0.05]$. Certification remains feasible at $\gamma_h=0.02\ \mathrm{s^{-1}}$ (two
certifiable cells, best certified margin $2.22\times10^{-3}$ at $N_{\rm req}=3\times10^{7}$)
and is empty at $\gamma_h=0.0225\ \mathrm{s^{-1}}$ (the closest cell misses the null by
$3.97\times10^{-4}$): **the refined boundary is the bracket
$[0.02,0.0225]\ \mathrm{s^{-1}}$**.
The numerical uncertainty is reported as three separate components, not a single error bar:
(a) grid resolution $0.0025\ \mathrm{s^{-1}}$; (b) integrator/basis convergence, max
deviation $2.14\times10^{-10}$ against a $10^{-8}$ gate, verdict-stable at both bracket
edges; (c) domain sensitivity: the refined grid omits the coarse heating grid's $t=0.5$ s
point, which is certifiable at no tested $\gamma_h$, so its omission cannot shift the
bracket. At the two grid points shared with the coarse pipeline ($\gamma_h=0.02$ and
$0.05$) the refinement reproduces the persisted optimum bit-identically (certified-margin
deviation $0$), cross-validating the two producers. Above the edge certification fails
outright: for $\gamma_h\ge 0.05\ \mathrm{s^{-1}}$ no cell clears the null, and for
$\gamma_h\ge 0.1\ \mathrm{s^{-1}}$ the coherence budget $\gamma_h n_0 t$ exceeds the
declared bound and the motional coherence that carries the proper-time phase is destroyed. The boundary is **grid-scoped**: it is a
rigorous computed necessary condition on the declared grid with monotonicity and
basis-convergence gates, not a general closed-form no-go theorem for arbitrary
$(\omega,n_0,t)$. The per-operating-point response itself is available in exact closed
form (§2); what remains open is the *globally optimized,
nuisance-robust* $S_{\max}(\omega,n_0,t;b_{\rm cal})$ iff-condition, which requires
maximising over the operating domain jointly with the calibration box and is not settled
by the exact-response lemma. We claim no impossibility for that optimisation; closing it
to an iff-condition is deferred to a follow-up and is the natural next step.

**Comparison with measured heating.** The documented NIST $^{27}\mathrm{Al}^+$ clock
(Chen *et al.*, *Phys. Rev. Lett.* **118**, 053002 (2017); full text verified) reports
electric-field-noise heating $\bar n\approx 10\ \mathrm{quanta/s}$ (centre-of-mass) and
$\approx 1\ \mathrm{quanta/s}$ (stretch) at secular frequencies 2.7/4.8 MHz, with a
Raman-scattering floor below $10^{-4}$ quanta/µs. The refined feasible edge $\gamma_h=0.02\ \mathrm{s^{-1}}$ (refined bracket
$[0.02,0.0225]\ \mathrm{s^{-1}}$) is therefore $\sim 500\times$ below the COM and
$\sim 50\times$ below the STR measured heating. **No documented $^{27}\mathrm{Al}^+$
operating point is certifiable at its measured heating**, and this conclusion is robust
to the calibration band: setting the calibration half-width $b_{\rm cal}\to 0$ flips no
verdict in the measured-heating or $\gamma_h=0.05$ subsets (0 feasible before and after; the band-zeroed re-evaluation is gated in `sim/bc_zero_check.py` → `sim/results/bc_zero_check.json`).
Heating, not calibration, is the binding constraint.

**A demonstrated cooling route, with an open superposition caveat.** The heating constraint can in principle be relaxed by sympathetic cooling. Dawel *et al.*, *Phys. Rev. Research* **8**, 023327 (2026), demonstrated continuous sympathetic ground-state cooling of a single $^{27}\mathrm{Al}^+$ clock ion during clock interrogation, using electromagnetically induced transparency of a co-trapped $\mathrm{Ca}^+$ ion. The cooling suppresses motional heating and keeps the Al$^+$ ion close to the motional ground state independently of interrogation time, at a relative time-dilation shift of $(-1.69 \pm 0.20)\times10^{-18}$, with an additional $(-9.3 \pm 1.1)\times10^{-18}$ light shift from the Ca$^+$ cooling light. This establishes that strong motional cooling in an Al$^+$ clock is experimentally real. **It is, however, a ground-state (thermal, low-occupation) demonstration: it does not establish that the $|0\rangle+|n_0\rangle$ motional superposition carrying the proper-time phase survives cooling.** Damping toward the ground state acts to collapse that superposition, so low occupation and preserved interference are distinct requirements. This paper answers the survival question directly rather than by substitution.

**Explicit cooling model: in-hold cooling does not extend the certifiable window.** To test whether sympathetic cooling can rescue the boundary, we model active cooling explicitly rather than by substituting a smaller effective heating rate: the Liouvillian gains two channels alongside the committed heating channels, a damping jump $a$ at rate $\gamma_c(\bar{n}+1)$ and an ambient-absorption jump $a^\dagger$ at rate $\gamma_c\bar{n}$. The model reproduces the exact mean-occupation law $d\langle n\rangle/dt=\gamma_h-\gamma_c(\langle n\rangle-\bar{n})$ to $1.8\times10^{-15}$ (steady state $n_{\mathrm{ss}}=\bar{n}+\gamma_h/\gamma_c$, transient decay rate $\gamma_c$, $\langle n\rangle_{\rm init}=n_0/2$), is bit-identical to the committed heating-only pipeline in the zero-cooling limit, and verifies that pure damping decays the $|0\rangle+|n_0\rangle$ coherence at exactly $\gamma_c n_0/2$ (log-deviation $1.3\times10^{-11}$); cooling-laser photon-scattering and AC-Stark shifts are assumed to enter only through the declared calibration band, introducing no new free parameter. On the tested grid ($n_0=50$, $t\in\{1,2\}\ \mathrm{s}$, 20 MHz trap, $\gamma_h\in\{0.02,0.045\}\ \mathrm{s^{-1}}$, $\gamma_c\in\{0.02,\ldots,0.5\}\ \mathrm{s^{-1}}$, $\bar{n}\in\{10^{-3},10^{-2},10^{-1}\}$) cooling **never extends the certifiable window**: at the single certifiable cell ($\gamma_h=0.02$, $t=2\ \mathrm{s}$) the best cooling cell degrades the certificate (certified margin falls from $+2.22\times10^{-3}$ to $-5.87\times10^{-3}$), and at the other three reference cells cooling changes neither verdict (already infeasible, and the margin only falls). Cooling does suppress heating — $\langle n\rangle$ falls from $\approx25.0$ (no cooling) to $\approx9.2$–$24.6$ across the grid — but the certified margin is never improved by cooling at any tested point: the damping channel decays the certifiable $(0,n_0)$ coherence at rate $\gamma_c n_0/2$, up to $12.5\ \mathrm{s^{-1}}$ at $\gamma_c=0.5\ \mathrm{s^{-1}}$, against a heating-only coherence decay of $0.96\ \mathrm{s^{-1}}$ at $\gamma_h=0.02\ \mathrm{s^{-1}}$ ($2.2\ \mathrm{s^{-1}}$ at $\gamma_h=0.045\ \mathrm{s^{-1}}$), so in-hold cooling consumes the coherence faster than its heating suppression repays. This qualifies — it does not contradict — the §6 observation that certification currently holds only at ideal heating: cooling as *preparation* toward near-ideal heating remains the identified remedy, but in-hold cooling does not extend the window. The result is grid-scoped; sideband-cooling preparation acting before the interference lies outside the modelled channel structure.

![Figure 3 — Coherence-versus-cooling trade-off.](sim/results/fig_cooling_tradeoff.png)

**Figure 3 — Coherence-versus-cooling trade-off.** (a) Worst-case certified margin versus cooling rate $\gamma_c$ ($\mathrm{s^{-1}}$, log scale) at the four reference cells ($\gamma_h\in\{0.02,0.045\}\ \mathrm{s^{-1}}$, $t\in\{1,2\}$ s, $n_0=50$, 20 MHz reference); open squares are the no-cooling baselines. At the single certifiable cell ($\gamma_h=0.02$, $t=2$ s) active cooling degrades the certificate (margin falls from $+2.22\times10^{-3}$ to $-5.87\times10^{-3}$); at the other three cells cooling changes neither verdict. (b) Measured motional coherence decay rate versus $\gamma_c$ (log–log) against the damping-only law $\gamma_c n_0/2$: damping toward the ground state destroys the $|0\rangle+|n_0\rangle$ coherence faster than heating suppression repays. Standard-thermal convention: $d\langle n\rangle/dt=\gamma_h-\gamma_c(\langle n\rangle-\bar{n})$, $\bar{n}\in\{10^{-3},10^{-2},10^{-1}\}$; 64 rows. Source: `sim/results/cooling_model.csv`.

## 6. Feasibility on documented NIST modes

The feasibility map is the participation-corrected 108-cell joint scan (3 modes $\times$
heating regimes $\times$ $n_0\in\{10,23,50\}$ $\times$ $t\in\{1,2,5,10\}$ s; 108 labelled
rows, 96 unique physical settings). In the two-ion crystal the Al$^+$ motion occupies
shared normal modes; the mass-weighted Coulomb-coupled eigenvector shares, calibrated to
the Chen *et al.* frequencies, are $f_{\rm COM}=0.5370$ and $f_{\rm STR}=0.4630$, and the
20 MHz reference mode takes the half share $f=0.5$.

**Scaling, qualified.** In the small-signal limit $S\gg b_{\rm cal}$ the signal scales as
$S\propto f^2$ (since $\theta\propto f$) and the shot count as $N_{\rm req}\propto f^{-4}$;
at $f_{\rm COM}=0.5370$ this is a ${\approx}12\times$ shot-count penalty relative to the
single-ion reference. This is a *local* result: as the signal approaches the calibration
floor, $N_{\rm req}\approx 9/\big(p_+[S(\omega)-b_{\rm cal}]^2\big)$ diverges as
$(\omega-\omega_c)^{-2}$ and the $f^{-4}$ law is invalid; there is a frequency
$f\le f_c$ below which certification is impossible for any $N$. All boundary statements
are therefore quoted with the calibration band that produced them.

**Documented modes.** On the corrected scan the NIST rows give **0/24 feasible at the
measured heating and 0/24 at $\gamma_h=0.05\ \mathrm{s^{-1}}$**; 8 rows are feasible only
at ideal zero heating (15 at $b_{\rm cal}=0$). The counts are nested by criterion and subset: the looser combined criterion $S-b_{\rm cal}>3\sigma_{\rm stat}$ marks 27 of 108 rows (§4), of which 8 are NIST rows, all at $\gamma_h=0$; zeroing the calibration band raises the NIST count to 15, still all at $\gamma_h=0$; the robust joint-nuisance criterion of §4 leaves 8 of 108 rows and 2 of the 72 NIST rows. The minimum acquisition time at each mode's best zero-heating cell is $3.0\times10^7$ s ($\approx347$ d, COM 2.7 MHz), $3.0\times10^5$ s (3.5 d, STR 4.8 MHz) and 1000 s (20 MHz reference); every such point lies at ideal heating, and even the refined feasible edge $\gamma_h=0.02\ \mathrm{s^{-1}}$ is 50–500× below the measured Chen *et al.* values and is not demonstrated experimentally. The 20 MHz trap is Sorci *et al.*'s **proposed target**, not
documented hardware; the cited source reports no 20 MHz trap.

![Figure 4 — Certification resources on the documented NIST/Sorci modes.](sim/results/fig_nist_resources.png)

**Figure 4 — Certification resources on the documented NIST/Sorci modes.** The eight cells of the 108-row corrected scan that the §4 certificate certifies (all at ideal heating $\gamma_h=0$), versus total acquisition time $T$ (s, log scale; $T$ includes preparation/readout/reset dead time $\le0.105\%$ of the cycle). At the measured NIST frequencies certification costs $3.0\times10^7$ s ($\approx347$ d) for the 2.7 MHz COM mode and $3.0\times10^5$ s (3.5 d) for the 4.8 MHz STR mode; the Sorci *et al.* 20 MHz reference — a proposed target, not documented hardware — certifies from $10^3$ s. The other 100 rows are denied by the joint-nuisance null or by insufficient certified power. Assumptions: declared nuisance box and shot budget of §4. Source: `sim/results/robust_null.csv`.

## 7. Resource requirements

For the cheapest certifiable cell (20 MHz reference, $n_0=50$, $t=10$ s, $N_{\rm req}=100$ at $\alpha=0.00135$) the full cycle time $t_{\rm cycle}=t+t_{\rm prep}+t_{\rm read}+t_{\rm reset}$ gives a total certification time of **1000 s** if the classical null is taken from a declared calibration band, or **2000 s** if the null must be self-calibrated on the same apparatus (two measurement passes). Preparation/readout/reset dead time is at most $0.105\%$ of the cycle. Two calibration regimes are bracketed and reported per cell; the declared-band figure is optimistic and the self-calibrated figure is the conservative one. Every certifiable cell lies at $\gamma_h=0$, consistent with the §5 conclusion. The two analyses use the same certificate but sample different operating domains — the §5 boundary scan refines the heating grid around the certifiable edge, whereas this resource scan covers the fixed NIST/Sorci grid — so they bracket the certifiable heating rate rather than point-by-point confirming one another; the matched identical-operating-point comparison is the appropriate cross-check. Both place certification in the low-heating regime: affordable only under ideal heating.

## 8. Novelty and limitations

**Novelty (scoped).** Within the queries and venues checked to 2026-12-18 (arXiv and
OpenAlex; fourteen keyword searches plus two recency sweeps), no prior work gives (a) an
exact infinite-oscillator noisy response for the population-filter clock interferometer,
(b) a calibration-robust certification interval with exact finite-count binomial
certification for a proper-time-history instrument, (c) a computed heating
no-certification boundary tied to measured $^{27}\mathrm{Al}^+$ heating, or (d) an explicit damping-plus-diffusion demonstration that in-hold sympathetic cooling does not extend the certification window for this instrument. Zeng's hard
zero is a zero-noise statement for a different Kraus structure; Sorci *et al.* prove no
classical null and give no simulability bound. The certification machinery used here — finite-statistics self-testing (Bancal *et al.*, *Quantum* **5**, 401 (2021); doi:10.22331/q-2021-03-02-401), noise-robust certification from temporal correlations (Das *et al.*, *Quantum* **6**, 716 (2022); doi:10.22331/q-2022-05-19-716), and device-independent certification of indefinite causal order (van der Lugt, Barrett and Chiribella, *Nat. Commun.* **14** (2023); doi:10.1038/s41467-023-40162-8) — is established for other targets; claim (b) is its instantiation for a proper-time-history instrument, not the methodology. This claim is bounded by the searches
performed and is not an evidence-of-absence statement.

**Limitations.** (i) The heating boundary is grid-scoped: the exact-response lemma (§2)
gives a closed form for the per-operating-point response, but the globally optimized
$S_{\max}(\omega,n_0,t;b_{\rm cal})$ is a computed grid quantity, not a closed-form
theorem. The refined bracket $[0.02,0.0225]\ \mathrm{s^{-1}}$ tightens the coarse
$[0.02,0.05]$ bracket but remains grid-scoped. (ii) The result is scalar-level (the statistic $Z_+$); no instrument-level
Choi-cone equivalence is claimed or required. (iii) The calibration band is illustrative;
no measured clock calibration enters any verdict. (iv) Confidence is simulation-level;
real hardware could carry unmodelled systematics. (v) Branch-correlated motion lies
outside A2 by construction. (vi) The restricted-null lemma of §3 is a component; it is
exact only on the declared Fock-diagonal set and should not be read as a theorem about
all classical history models. (vii) The cooling model covers in-hold damping and diffusion at the tested $(\gamma_c,\bar{n})$ values; sideband-cooling preparation acting before the interference, and cooling-induced frequency shifts beyond the declared calibration band, lie outside the modelled channel structure.

## 9. Conclusion

For the population-filter proper-time-history instrument we have given the exact
infinite-oscillator noisy response, a calibration-robust certification test with stated
error rates, and a computed heating no-certification boundary. The physics is sharp: the
proper-time signal lives in motional coherence that common heating destroys, so the
certifiable set is empty unless heating is suppressed to
$\gamma_h\lesssim 0.02\ \mathrm{s^{-1}}$ (refined bracket $[0.02,0.0225]\ \mathrm{s^{-1}}$,
grid-scoped)
— a regime roughly $50$–$500\times$ below the only measured
$^{27}\mathrm{Al}^+$ heating rates. The go/no-go criterion for a real experiment is
therefore a **measured** $\gamma_h$: within the declared model, parameter ranges, and
acquisition budget, certification at ideal heating is already available at both
measured NIST frequencies (2.7 MHz COM at $N_{\rm req}=3\times10^6$, 4.8 MHz STR at
$N_{\rm req}=3\times10^4$), whereas every tested nonzero heating rate on the NIST grid
($\gamma_h\ge0.05\ \mathrm{s^{-1}}$) is unreachable within the declared shot budget; at
measured heating ($\gamma_h\sim 1\text{–}10\ \mathrm{s^{-1}}$) the certified experiment
fails by construction, independent of calibration. This is a limitation result, not a
certification success, and we present it as such. An explicit damping-plus-diffusion cooling model further shows that in-hold active cooling does not extend the certifiable window on the tested grid: the motional-coherence penalty $\gamma_c n_0/2$ grows with $n_0$ while the heating suppression it provides repays more slowly (§5).

## Reproducibility (supporting material)

Every number above regenerates from an exit-gated committed producer in `sim/`: the exact
response and heating boundary from `sim/analytic_response.py`
(`sim/results/analytic_response.{json,csv}`), the exact-response lemma's closed forms and
gates G1–G7 from `sim/closed_response.py` (`sim/results/closed_response.{json,csv}`), the
robust certification from
`sim/robust_null.py` (`sim/results/robust_null.{json,csv}`), the refined heating bracket from
`sim/boundary_refine.py` (`sim/results/boundary_refine.{json,csv}`), the Monte-Carlo
certification cross-check from `sim/mc_certification_check.py`
(`sim/results/mc_certification_check.{json,csv}`; the cross-check validates the test machinery at small $N$ and sub-threshold gaps, while certified-regime feasibility rests on the exact bracket), the calibration-band-zeroed robust re-evaluation from `sim/bc_zero_check.py` (`sim/results/bc_zero_check.{json,csv}`), the explicit damping-plus-diffusion cooling model from `sim/cooling_model.py` (`sim/results/cooling_model.{json,csv}`), the resource model from
`sim/resource_model.py` (`sim/results/resource_model.{json,csv}`), the restricted-null
gates from `sim/m2_exclusion.py`, and the feasibility map from
`sim/nist_joint_scan_corrected.py`; the four manuscript figures are produced by
`sim/fig_manuscript.py` from the persisted artifacts above (the instrument schematic reuses
the protocol panel of `sim/protocol_figure.py`; the earlier `fig_protocol`,
`fig_joint_feasible` and `fig_acquisition` figures are superseded-criterion artifacts
and are not referenced). Numerical error is reported separately from physical
uncertainty throughout, and basis-convergence and dt-refinement evidence is integrator
evidence, not a physical band. Runtime, BLAS pinning and the full reproduce list are in
`ENVIRONMENT.md`. Code and data availability: the complete release (producers, gates, persisted result artifacts, figures and environment record) is publicly archived at https://github.com/Deadialine/quantum-time, pinned to the release tag `v1.0.0`; the release pins the exact source revision, configuration, persisted result artifacts and figure inputs used for every number above; `sim/reproduce.py` is the single reproduction entry point (check/quick/full modes; missing or malformed inputs fail rather than silently skip), and `RELEASE.md` states the environment, conventions, seeds, tolerances and the archive/deposit plan.