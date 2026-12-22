#!/usr/bin/env python3
"""Single reproduction entry point for the paper.

Modes:
  check  (default, ~1 min)  Validate the environment, the persisted result
                            artifacts the paper depends on (schema + row
                            counts + gate flags), and the four manuscript
                            figures against their source tables; print the
                            source-hash manifest. Missing or malformed
                            required inputs FAIL (exit 2) - a gate is never
                            silently turned into a skip.
  quick  (~25 min)          Re-run the fast central producers (closed-form
                            lemma, Monte-Carlo certificate cross-check,
                            robust-null reclassification, refined boundary,
                            figure producer) into a fresh output directory
                            and byte-compare every regenerated artifact
                            against the committed one.
  full   (~3 h)             Re-run the whole documented producer chain in
                            order into a fresh output directory and
                            byte-compare. nist_joint_scan.py is an
                            OPTIONAL, superseded producer: it is reported
                            as NOT RUN and supports no closure claim.

Determinism: all producers are deterministic (fixed grids / quadrature; the
only stochastic diagnostic, mc_certification_check.py, uses fixed seed
20261218). BLAS threads are pinned to 1 here and inside every producer
before numpy import. No tolerance in any producer is modified by this
script; tolerances are the ones justified in each producer's gates.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")

FAILURES = []
NOT_RUN = []


def ok(cond, msg):
    tag = "PASS" if cond else "FAIL"
    print("[%s] %s" % (tag, msg))
    if not cond:
        FAILURES.append(msg)
    return cond


def load_json(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as fh:
        return json.load(fh)


def load_csv(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def env_block():
    import numpy as np
    import scipy
    import matplotlib
    print("== environment ==")
    print("python        : %s" % sys.version.split()[0])
    print("platform      : %s" % platform.platform())
    print("numpy         : %s" % np.__version__)
    print("scipy         : %s" % scipy.__version__)
    print("matplotlib    : %s (backend %s)" % (matplotlib.__version__,
                                               matplotlib.get_backend()))
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        print("blas pin %-22s: %s" % (v, os.environ.get(v)))
    print("stochastic seed: mc_certification_check.py SEED=20261218 "
          "(fixed; all other producers deterministic)")


def check_manifest():
    print("== required persisted artifacts ==")
    ok(os.path.isfile(os.path.join(RESULTS, "nist_joint_scan_corrected.csv")),
       "nist_joint_scan_corrected.csv present")
    rn = load_csv("robust_null.csv")
    ok(len(rn) == 108, "robust_null.csv has 108 rows (got %d)" % len(rn))
    feas = [r for r in rn if r["feas_cert"] == "True"]
    ok(len(feas) == 8, "robust_null.csv has 8 feas_cert rows (got %d)"
       % len(feas))
    nist = [r for r in feas if r["mode"].startswith("NIST")]
    ok(len(nist) == 2, "robust_null.csv has 2 NIST feas_cert rows (got %d)"
       % len(nist))
    br = load_csv("boundary_refine.csv")
    ok(len(br) == 195, "boundary_refine.csv has 195 rows (got %d)" % len(br))
    ok(sum(1 for r in br if r["feas_cert"] == "True") == 2,
       "boundary_refine.csv has 2 feas_cert rows")
    ok(sum(1 for r in br if r["skipped"] == "True") == 8,
       "boundary_refine.csv has 8 skipped rows")
    bc = load_csv("bc_zero_check.csv")
    ok(len(bc) == 72, "bc_zero_check.csv has 72 rows (got %d)" % len(bc))
    ok(all(r["feas_cert_dg0"] == "False" for r in bc if float(r["gh"]) > 0.0),
       "bc_zero_check.csv: no gh>0 row certifiable at dG=0")
    cm = load_csv("cooling_model.csv")
    ok(len(cm) == 64, "cooling_model.csv has 64 rows (got %d)" % len(cm))
    ok(sum(1 for r in cm if r["feas_cert"] == "True") == 1,
       "cooling_model.csv has 1 feas_cert row")
    for name, flags in (
            ("robust_null.json", ("ALL_PASS",)),
            ("analytic_response.json", ("ALL_PASS",)),
            ("cooling_model.json", ("ALL_PASS",)),
            ("mc_certification_check.json", ("ALL_PASS",)),
            ("closed_response.json", ("ALL_PASS",)),
            ("cutoff_check.json", ()),
            ("m2_exclusion.json", ()), 
            ("resource_model.json", ("ALL_PASS",)),
            ("bc_zero_check.json", ("ALL_PASS",))):
        d = load_json(name)
        ch = d["checks"]
        for f in flags:
            ok(ch.get(f) is True or d.get(f) is True,
               "%s ALL_PASS is True" % name)
        if name in ("cutoff_check.json", "m2_exclusion.json"):
            ok(ch.get("ALL_PASS") is True or d.get("ALL_PASS") is True,
               "%s ALL_PASS is True" % name)
        if name == "cooling_model.json":
            ok(all(ch[k]["pass"] for k in ("K1", "K2", "K3", "K4", "K5")),
               "cooling_model.json K1-K5 all pass")
        if name == "mc_certification_check.json":
            ok(ch["m1_fpr_control_pass"] and ch["m2_power_agreement_pass"],
               "mc_certification_check.json M1+M2 pass")
    for f in ("fig_instrument.png", "fig_heating_boundary.png",
              "fig_nist_resources.png", "fig_cooling_tradeoff.png"):
        p = os.path.join(RESULTS, f)
        ok(os.path.isfile(p) and os.path.getsize(p) > 10000,
           "%s present and non-trivial" % f)


def validate_figures():
    print("== figures vs source tables ==")
    ar = load_json("analytic_response.json")
    ob = {round(float(r["gh"]), 6): r for r in ar["opt_best"]}
    ok(len(ar["opt_best"]) == 8, "analytic_response opt_best has 8 entries")
    ok(abs(float(ob[0.0]["S_max"]) - 0.5834073144564509) < 1e-12,
       "fig 2: S_max(gh=0) = 0.5834 (caption 0.583)")
    ok(abs(float(ob[0.02]["S_max"]) - 0.00222023002877636) < 1e-12,
       "fig 2: S_max(gh=0.02) = 2.22e-3 (caption +2.22e-3)")
    br = load_csv("boundary_refine.csv")
    gh_all = sorted(set(float(r["gh"]) for r in br))
    gh_feas = set(float(r["gh"]) for r in br if r["feas_cert"] == "True")
    gh_inf = sorted(g for g in gh_all if g not in gh_feas)
    ok(max(gh_feas) == 0.02, "fig 2: max certifiable gh = 0.02")
    ok(min(gh_inf) == 0.0225,
       "fig 2: first non-certifiable gh = 0.0225 (bracket [0.02, 0.0225])")
    rn = load_csv("robust_null.csv")
    com = [r for r in rn if r["mode"] == "NIST-COM-2.7MHz"
           and r["feas_cert"] == "True"]
    str_ = [r for r in rn if r["mode"] == "NIST-STR-4.8MHz"
            and r["feas_cert"] == "True"]
    ok(com and abs(float(com[0]["T_total_s"]) - 3.00063e7) < 1e3,
       "fig 4: COM 2.7 MHz T = 3.0e7 s (~347 d)")
    ok(str_ and abs(float(str_[0]["T_total_s"]) - 3.00063e5) < 1e2,
       "fig 4: STR 4.8 MHz T = 3.0e5 s (3.5 d)")
    sor = [r for r in rn if r["mode"] == "Sorci-ref-20MHz"
           and r["feas_cert"] == "True"]
    ok(sor and abs(float(min(float(r["T_total_s"]) for r in sor)) - 1000.21)
       < 1.0, "fig 4: Sorci 20 MHz cheapest T = 1.0e3 s")
    cm = load_csv("cooling_model.csv")
    cell = [r for r in cm if r["gamma_h"] == "0.02" and r["t"] == "2.0"
            and r["n0"] == "50"]
    base = [r for r in cell if float(r["gamma_c"]) == 0.0][0]
    cool = [r for r in cell if float(r["gamma_c"]) > 0.0]
    ok(abs(float(base["gap_worst"]) - 0.00222023002877636) < 1e-9,
       "fig 3: no-cooling margin at certifiable cell = +2.22e-3")
    best = max(float(r["gap_worst"]) for r in cool)
    ok(-5.9e-3 < best < -5.8e-3,
       "fig 3: best-cooling margin degrades to ~-5.87e-3 (got %.3e)" % best)


def hashes():
    print("== source hash manifest (sha256) ==")
    names = sorted(n for n in os.listdir(HERE) if n.endswith(".py"))
    names += ["../PAPER.md"]
    for n in names:
        p = os.path.join(HERE, n)
        with open(p, "rb") as fh:
            print("%s  %s" % (hashlib.sha256(fh.read()).hexdigest(), n))
    try:
        g = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                           cwd=REPO, capture_output=True, text=True, timeout=30)
        if g.returncode == 0:
            print("git HEAD (short): %s" % g.stdout.strip())
    except Exception:
        pass


def figure_regen_check():
    print("== figure producer regeneration (temp copy, md5 compare) ==")
    tmp = os.path.join("/tmp", "qt_fig_regen_check")
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    shutil.copytree(HERE, tmp, ignore=shutil.ignore_patterns("results",
                                                             "__pycache__"))
    os.makedirs(os.path.join(tmp, "results"))
    for f in ("fig_instrument.png", "fig_heating_boundary.png",
              "fig_nist_resources.png", "fig_cooling_tradeoff.png"):
        shutil.copy(os.path.join(RESULTS, f), os.path.join(tmp, "results"))
    # fig_manuscript reads the persisted artifacts; copy the four it needs
    for f in ("boundary_refine.csv", "analytic_response.json",
              "robust_null.csv", "cooling_model.csv"):
        shutil.copy(os.path.join(RESULTS, f), os.path.join(tmp, "results"))
    r = subprocess.run([sys.executable, "-u", "fig_manuscript.py"], cwd=tmp,
                       capture_output=True, text=True, timeout=300)
    ok(r.returncode == 0, "fig_manuscript.py re-run exits 0")
    for f in ("fig_instrument.png", "fig_heating_boundary.png",
              "fig_nist_resources.png", "fig_cooling_tradeoff.png"):
        a = hashlib.md5(open(os.path.join(RESULTS, f), "rb").read()).hexdigest()
        b = hashlib.md5(open(os.path.join(tmp, "results", f), "rb").read()).hexdigest()
        ok(a == b, "fig %s regenerates byte-identically" % f)
    shutil.rmtree(tmp)


CHAIN_FULL = [
    ("run_all.py", False, 3600),
    ("threshold_calib.py", False, 900),
    ("zeng_bench.py", False, 600),
    ("protocol_equiv.py", False, 600),
    ("zeng_protocol.py", False, 600),
    ("nist_trap_check.py", False, 600),
    ("two_mode_check.py", False, 600),
    ("nist_joint_scan.py", True, 3600),
    ("two_mode_participation.py", False, 600),
    ("nist_joint_scan_corrected.py", False, 5400),
    ("cutoff_check.py", False, 1200),
    ("acquisition_map.py", False, 900),
    ("phase_noise_scan.py", False, 900),
    ("protocol_figure.py", False, 600),
    ("acquisition_figure.py", False, 600),
    ("fig_phase_noise.py", False, 600),
    ("fig_joint_feasible.py", False, 600),
    ("m2_exclusion.py", False, 1800),
    ("robust_null.py", False, 1800),
    ("bc_zero_check.py", False, 300),
    ("analytic_response.py", False, 3600),
    ("resource_model.py", False, 1200),
    ("boundary_refine.py", False, 1500),
    ("cooling_model.py", False, 2700),
    ("mc_certification_check.py", False, 900),
    ("closed_response.py", False, 600),
    ("fig_manuscript.py", False, 600),
]

CHAIN_QUICK = [
    ("closed_response.py", False, 600),
    ("mc_certification_check.py", False, 900),
    ("robust_null.py", False, 1800),
    ("boundary_refine.py", False, 1500),
    ("fig_manuscript.py", False, 600),
]


def mode_run(chain, out):
    src = os.path.join(out, "sim")
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(src)
    for n in os.listdir(HERE):
        if n.endswith(".py") or n == "SPEC.md":
            shutil.copy(os.path.join(HERE, n), os.path.join(src, n))
    os.makedirs(os.path.join(src, "results"))
    # committed data is part of the release: producers that consume
    # persisted inputs (e.g. robust_null.py reads
    # results/nist_joint_scan_corrected.csv) must find them in a clean copy
    pre_mtime = {}
    for f in sorted(os.listdir(RESULTS)):
        p = os.path.join(RESULTS, f)
        if os.path.isfile(p):
            dst = os.path.join(src, "results", f)
            shutil.copy2(p, dst)
            pre_mtime[f] = os.path.getmtime(dst)
    print("== running chain into %s ==" % out)
    for script, optional, tmo in chain:
        if optional:
            NOT_RUN.append("%s (optional, superseded - supports no closure "
                           "claim)" % script)
            print("[NOT RUN] %s" % script)
            continue
        r = subprocess.run([sys.executable, "-u", script], cwd=src,
                           capture_output=True, text=True, timeout=tmo)
        ok(r.returncode == 0, "%s exits 0" % script)
        if r.returncode != 0:
            print(r.stdout[-2000:])
            print(r.stderr[-2000:])
    print("== byte-compare regenerated artifacts ==")
    new_res = os.path.join(src, "results")
    for f in sorted(os.listdir(new_res)):
        a = os.path.join(new_res, f)
        b = os.path.join(RESULTS, f)
        if not os.path.isfile(b):
            ok(False, "%s regenerated but not committed" % f)
            continue
        if f in pre_mtime and os.path.getmtime(a) <= pre_mtime[f] + 1e-6:
            print("[PASS] %s unchanged (committed input, not regenerated "
                  "by this chain)" % f)
            continue
        ha = hashlib.sha256(open(a, "rb").read()).hexdigest()
        hb = hashlib.sha256(open(b, "rb").read()).hexdigest()
        ok(ha == hb, "%s byte-identical to committed artifact" % f)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("check", "quick", "full"),
                    default="check")
    ap.add_argument("--out", default="/tmp/quantum_time_repro")
    args = ap.parse_args()
    if args.mode == "check":
        env_block()
        check_manifest()
        validate_figures()
        figure_regen_check()
        hashes()
    else:
        env_block()
        mode_run(CHAIN_QUICK if args.mode == "quick" else CHAIN_FULL,
                 args.out)
    print("== not run ==")
    for n in NOT_RUN:
        print("[NOT RUN] %s" % n)
    if not NOT_RUN and args.mode != "full":
        print("(none)")
    print("== summary ==")
    print("failures: %d" % len(FAILURES))
    for f in FAILURES:
        print("  FAIL %s" % f)
    sys.exit(2 if FAILURES else 0)


if __name__ == "__main__":
    main()