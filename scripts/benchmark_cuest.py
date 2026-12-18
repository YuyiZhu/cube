"""Time the cuEST RHF pilot against CPU PySCF. See docs/site/surface-cuda.md."""
import argparse
from contextlib import ExitStack
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np
from pyscf import gto, lib

from validate_cuest import Integrals, XYZ, project, read_xyz, run_scf


BACKENDS = ("cpu", "cuest")


def rhf(atoms, basis, backend, checkpoint, stack):
    mol = gto.M(atom=atoms, basis=basis, unit="Angstrom", verbose=0)
    if backend == "cpu":
        mf = run_scf(mol, checkpoint)
    else:
        ao = Integrals(stack, mol)
        mf = run_scf(mol, checkpoint, ao, ao.matrices())
        if not ao.calls:
            raise AssertionError("no J/K calls to cuEST")
    return mf


def calculation(folder, basis, backend, transfer):
    """Start with XYZ, always rebuild SCF objects/plans and write new checkpoints."""
    folder.mkdir()
    start = perf_counter()
    with ExitStack() as stack:
        atoms = read_xyz(XYZ)
        if transfer:
            a = rhf(atoms[:6], basis, backend, folder/"A.chk", stack)
            b = rhf(atoms[6:], basis, backend, folder/"B.chk", stack)
        ab = rhf(atoms, basis, backend, folder/"AB.chk", stack)
        if transfer:
            vs = [project((a, b), ab, i) for i in (7, 8)]
    # Every cuEST compute synchronizes and copies its result to host. Include teardown.
    elapsed = perf_counter() - start
    models = (a, b, ab) if transfer else (ab,)
    result = dict(seconds=elapsed, nao=ab.mol.nao, cycles=[mf.cycles for mf in models],
                  energies=[float(mf.e_tot) for mf in models])
    if transfer:
        result["abs_couplings_ev"] = vs
    return result


def fresh_process(folder, basis, backend):
    start = perf_counter()
    run = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(folder),
                          "--first", backend, "--basis", basis],
                         stdout=subprocess.PIPE, text=True, check=True)
    wall = perf_counter() - start
    out = json.loads(run.stdout)
    out["process_seconds"] = wall
    return out


def check(pair):
    a, b = (pair[key] for key in BACKENDS)
    np.testing.assert_allclose(a["energies"], b["energies"], rtol=0, atol=1e-8)
    if "abs_couplings_ev" in a:
        np.testing.assert_allclose(a["abs_couplings_ev"], b["abs_couplings_ev"], rtol=0, atol=1e-7)


def paired(fn, repeats):
    records = []
    for i in range(repeats):
        pair = {}
        for key in (BACKENDS if i % 2 == 0 else BACKENDS[::-1]):
            gc.collect()
            pair[key] = fn(i, key)
        check(pair)
        records.append(pair)
    return records


def stats(records, key="seconds"):
    values = {backend: median(row[backend][key] for row in records) for backend in BACKENDS}
    return dict(cpu_s=values["cpu"], cuest_s=values["cuest"],
                cpu_over_cuest=values["cpu"]/values["cuest"])


def jk_test(folder, basis, count):
    """One fixed symmetric density. Compare the two paths actually used during RHF."""
    mol = gto.M(atom=read_xyz(XYZ), basis=basis, unit="Angstrom", verbose=0)
    mf = run_scf(mol, folder/"density.chk")
    dm = mf.make_rdm1()
    with ExitStack() as stack:
        obj = Integrals(stack, mol)
        calls = {"cpu": lambda: mf.get_jk(dm=dm), "cuest": lambda: obj.jk(dm)}
        ref, gpu = calls["cpu"](), calls["cuest"]()
        np.testing.assert_allclose(ref, gpu, rtol=0, atol=1e-8)
        records = []
        for i in range(count):
            pair = {}
            for name in (BACKENDS if i % 2 == 0 else BACKENDS[::-1]):
                start = perf_counter()
                calls[name]()
                pair[name] = dict(seconds=perf_counter()-start)
            records.append(pair)
    return dict(cpu_cached_eri=mf._eri is not None, records=records, median=stats(records),
                max_abs_error=float(np.max(np.abs(np.asarray(ref)-np.asarray(gpu)))))


def benchmark(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    report = dict(
        model=XYZ.name, method="RHF", conv_tol=1e-12, python=platform.python_version(),
        versions={p: version(p) for p in ("numpy", "scipy", "pyscf", "nvidia-cuest-cu12", "cupy-cuda12x")},
        cpu=next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                  if line.startswith("model name")), platform.processor()),
        omp_threads=lib.num_threads(),
        thread_env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        cases={})
    first = args.basis[0]
    if args.cold_runs:
        # Each subprocess imports NumPy and PySCF. Only cuEST needs a CUDA context.
        cold = paired(lambda i, b: fresh_process(root/f"cold-{i}-{b}", first, b), args.cold_runs)
        report["first_dimer"] = dict(basis=first, records=cold, median=stats(cold),
                                     process_median=stats(cold, "process_seconds"))
        print("fresh process", first, report["first_dimer"]["process_median"], flush=True)
    import cupy as cp
    report.update(gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                  driver=cp.cuda.runtime.driverGetVersion(), runtime=cp.cuda.runtime.runtimeGetVersion())
    print(report["cpu"], report["gpu"], "threads", report["omp_threads"], flush=True)
    for basis in args.basis:
        folder = root/basis
        folder.mkdir()
        case = report["cases"][basis] = {}
        for name, transfer in [("dimer", False), ("transfer", True)]:
            def run(i, backend):
                return calculation(folder/f"{name}-{i}-{backend}", basis, backend, transfer)
            paired(run, 1)  # Separate warm-up, excluded from reported times.
            samples = paired(lambda i, b: run(i+1, b), args.repeats)
            case[name] = dict(records=samples, median=stats(samples))
            print(basis, name, case[name]["median"], flush=True)
        case["jk"] = jk_test(folder, basis, 21)
        print(basis, "J/K", case["jk"]["median"], flush=True)
        (root/"timing.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for results")
    parser.add_argument("--basis", nargs="+", choices=["sto-3g", "6-31g", "6-311g", "6-311++g"],
                        default=["sto-3g", "6-31g", "6-311g"])
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--cold-runs", type=int, default=3)
    parser.add_argument("--first", choices=BACKENDS, help=argparse.SUPPRESS)
    opts = parser.parse_args()
    if opts.repeats < 1 or opts.cold_runs < 0:
        parser.error("positive repeats and nonnegative cold-runs required")
    if opts.first:
        print(json.dumps(calculation(opts.output, opts.basis[0], opts.first, False), allow_nan=False))
    else:
        benchmark(opts)
