# Quantum-time for publication on International Journal of Theoretical Physics

Simulation code and data for the manuscript

> Certification limits of proper-time-history interference in trapped-ion
> clocks: an exact noisy response and a computed heating no-certification
> boundary

The project studies a trapped-ion clock interferometer (a 27Al+ clock qubit
coupled to a motional Fock superposition) under common motional heating and
clock decay, and asks what a population-filter (erasure) witness can
certify about proper-time-history interference. The main result is negative:
at the heating rates measured in the NIST 27Al+ clock (Chen et al., Phys.
Rev. Lett. 118, 053002 (2017)) no operating point of the instrument is
certifiable, and on the declared grid the certifiable heating edge lies in
the bracket [0.02, 0.0225] s^-1, roughly 50-500x below the measured values.
Heating, not calibration, is the binding constraint.

## Contents

- `PAPER.md`: the manuscript (Markdown source).
- `sim/`: all producers, gates and persisted result artifacts.
  - `sim/reproduce.py`: single reproduction entry point (below).
  - `sim/results/`: every JSON/CSV/PNG artifact behind the paper's numbers
    and figures, committed rather than regenerated on use.
  - `sim/SPEC.md`: numerical conventions the producers obey.
  - `sim/README.md`: module map.
- `ENVIRONMENT.md`: runtime versions, BLAS pinning, determinism notes.
- `RELEASE.md`: release conventions, tolerances, seeds and the archive plan.

## Reproduction

Python with numpy, scipy and matplotlib (tested on Python 3.14):

    pip install numpy scipy matplotlib

    cd sim
    python3 reproduce.py --mode check   # ~1 min; validates every artifact
    python3 reproduce.py --mode quick   # ~25 min; fast producers, byte-compare
    python3 reproduce.py --mode full    # ~3 h; whole chain, byte-compare

`check` exits with code 2 on any missing or malformed input; nothing is
skipped silently. Reruns are bit-identical: BLAS is pinned to one thread
before numpy is imported, and the only stochastic producer
(`mc_certification_check.py`) uses a fixed seed.

## Figures

The four manuscript figures are in `sim/results/`:
`fig_instrument.png`, `fig_heating_boundary.png`, `fig_cooling_tradeoff.png`
and `fig_nist_resources.png`. They are produced by `sim/fig_manuscript.py`
from the committed artifacts only.

## License

MIT (see `LICENSE`). Cited papers are linked from `RELEASE.md` and are not
redistributed here.
