"""Single-geometry GPU pilot, deliberately separate from the Slater FOB-SH model.

Requires NVIDIA cuEST 0.3.0 for CUDA 12 (installed separately), CuPy and PySCF.
Run from the repository with PYTHONPATH=src. See docs/site/surface-cuda.md.
"""
import argparse
from contextlib import ExitStack
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil

import numpy as np
from pyscf import gto, scf
from pyscf.data.nist import HARTREE2EV
from scipy.linalg import block_diag

from cube.quantum.coupling import lowdin
from cube.quantum.geometry import read_xyz
from cube.surface_hopping.fob_projection import project as project_orbital
from cube.surface_hopping.runner import run_control

XYZ = Path(__file__).resolve().parents[1] / "examples/surface-hopping/ethene-dimer.xyz"


def shells(mol):
    """Map PySCF's normalized s/p contractions to Cartesian cuEST shells."""
    for i in range(mol.nbas):
        angular = mol.bas_angular(i)
        if angular not in (0, 1):
            raise ValueError("This pilot only handles s/p Gaussian functions")
        alpha = mol.bas_exp(i)
        factors = (2 * alpha / np.pi)**0.75 * (2 * np.sqrt(alpha))**angular
        for column in mol.bas_ctr_coeff(i).T:
            yield mol.bas_atom(i), angular, alpha.tolist(), (column * factors).tolist()


class Workspace:
    """Keep both buffers alive while cuEST holds the workspace pointer."""
    def __init__(self, cp, sizes):
        host, device = map(int, sizes)
        self.host = np.empty(host, dtype=np.uint8)
        self.device = cp.empty(device, dtype=cp.uint8)
        self.record = np.array([self.host.ctypes.data if host else 0, host,
                                self.device.data.ptr if device else 0, device], dtype=np.uint64)


class Integrals:
    """Own the native plans and their workspaces for exactly one geometry."""
    def __init__(self, stack, mol):
        import cupy as cp
        import cuest.bindings as ce

        self.cp, self.ce = cp, ce
        self.stack = stack
        self.persistent = []
        self.parameters = {}
        self.handle = ce.cuestHandle()
        self.call("Create", handle=self.handle, parameters=self.params("Handle"))
        stack.callback(self.call, "Destroy", handle=self.handle)
        ao, counts = [], [0] * mol.natm
        params = self.params("AOShell")
        for atom, angular, alpha, coefs in shells(mol):
            shell = ce.cuestAOShellHandle()
            self.call("AOShellCreate", handle=self.handle, isPure=0, L=angular,
                      numPrimitive=len(alpha), exponents=alpha, coefficients=coefs,
                      parameters=params, outShell=shell)
            stack.callback(self.call, "AOShellDestroy", handle=shell)
            ao.append(shell)
            counts[atom] += 1
        basis = self.create("AOBasis", "outBasis", numAtoms=mol.natm,
                            numShellsPerAtom=counts, shells=ao)
        n = ce.data_uint64_t()
        self.call("Query", handle=self.handle, type=ce.CuestType.CUEST_AOBASIS,
                  object=basis, attribute=ce.CuestAOBasisAttributes.CUEST_AOBASIS_NUM_AO,
                  attributeValue=n)
        if n.value != mol.nao:
            raise ValueError(f"AO count mismatch: {n.value} vs {mol.nao}")
        self.shape = (mol.nao, mol.nao)
        self.coords = cp.asarray(mol.atom_coords(unit="Bohr"), dtype=cp.float64, order="C")
        self.charges = cp.asarray(-mol.atom_charges(), dtype=cp.float64)
        pairs = self.create("AOPairList", "outPairList", basis=basis, numAtoms=mol.natm,
                            xyz=self.coords.get().ravel().tolist(), thresholdPQ=1.e-14)
        self.one = self.create("OEIntPlan", "outPlan", basis=basis, pairList=pairs)
        self.direct = self.create("DirectIntPlan", "outPlan", primaryBasis=basis, pairList=pairs)
        self.calls = 0

    def call(self, name, **kwargs):
        status = getattr(self.ce, "cuest" + name)(**kwargs)
        if status != self.ce.CuestStatus.CUEST_STATUS_SUCCESS:
            raise RuntimeError(f"cuEST {name} returned {status}")

    def params(self, name):
        if name in self.parameters:
            return self.parameters[name]
        category = getattr(self.ce.CuestParametersType, f"CUEST_{name.upper()}_PARAMETERS")
        obj = getattr(self.ce, "cuest" + name + "Parameters")()
        self.call("ParametersCreate", parametersType=category, outParameters=obj)
        self.stack.callback(self.call, "ParametersDestroy", parametersType=category, parameters=obj)
        self.parameters[name] = obj
        return obj

    def execute(self, name, persistent=False, **kwargs):
        sizes = np.zeros(2, dtype=np.uint64)
        extra = {}
        if persistent:
            fixed = np.zeros(2, dtype=np.uint64)
            extra["persistentWorkspaceDescriptor"] = fixed.ctypes.data
        self.call(name + "WorkspaceQuery", handle=self.handle, **kwargs,
                  temporaryWorkspaceDescriptor=sizes.ctypes.data, **extra)
        if persistent:
            keep = Workspace(self.cp, fixed)
            self.persistent.append(keep)
            kwargs["persistentWorkspace"] = keep.record.ctypes.data
        temp = Workspace(self.cp, sizes)
        self.call(name, handle=self.handle, temporaryWorkspace=temp.record.ctypes.data, **kwargs)
        self.cp.cuda.Stream.null.synchronize()

    def create(self, name, key, **kwargs):
        obj = getattr(self.ce, "cuest" + name + "Handle")()
        self.execute(name + "Create", persistent=True, parameters=self.params(name),
                     **kwargs, **{key: obj})
        self.stack.callback(self.call, name + "Destroy", handle=obj)
        return obj

    def compute(self, name, key, shape=None, **kwargs):
        def ptr(array):
            value = self.ce.Pointer()
            value.value = np.intp(array.data.ptr)
            return value

        out = self.cp.zeros(shape or self.shape, dtype=self.cp.float64)
        kwargs[key] = out
        args = {k: ptr(v) if isinstance(v, self.cp.ndarray) else v for k, v in kwargs.items()}
        plan = self.direct if name.startswith("Direct") else self.one
        method = name + "Compute"
        self.execute(method, parameters=self.params(method), plan=plan, **args)
        return out.get()

    def matrices(self):
        return (self.compute("Overlap", "outSMatrix"),
                self.compute("Kinetic", "outTMatrix"),
                self.compute("Potential", "outVMatrix", numCharges=len(self.charges),
                             xyz=self.coords, q=self.charges))

    def jk(self, dm):
        if dm.shape != self.shape or not np.allclose(dm, dm.T) or np.iscomplexobj(dm):
            raise ValueError("expected one real symmetric density matrix")
        inputs = dict(numDensityMatrices=1,
                      densityMatrices=self.cp.asarray(dm, dtype=self.cp.float64, order="C"))
        self.calls += 1
        return (self.compute("DirectCoulomb", "outCoulombMatrices", **inputs),
                self.compute("DirectSymmetricExchange", "outExchangeMatrices", **inputs))

    def gradient(self, weights):
        return self.compute("OverlapDerivative", "outGradient", self.coords.shape,
                            densityMatrix=self.cp.asarray(weights, dtype=self.cp.float64, order="C"))


def compare(label, test, ref, atol):
    test, ref = np.asarray(test), np.asarray(ref)
    if test.shape != ref.shape or not np.isfinite(test).all() or not np.isfinite(ref).all():
        raise ValueError(f"invalid data in {label}")
    error = float(abs(test - ref).max())
    print(f"{label} max abs error = {error:.6g}", flush=True)
    if error > atol:
        raise AssertionError(f"{label}: {error} exceeds {atol}")
    return error


def overlap_gradient(mol, weights):
    # ipovlp differentiates electronic coordinates on the bra only.
    ip = -mol.intor("int1e_ipovlp", comp=3)
    grad = np.einsum("xij,ij->ix", ip, weights + weights.T)
    return np.array([grad[start:end].sum(0) for _, _, start, end in mol.aoslice_by_atom()])


def run_scf(mol, checkpoint, ao=None, matrices=None):
    mf = scf.RHF(mol)
    mf.chkfile = str(checkpoint)
    if ao is not None:
        s, t, v = matrices
        mf.get_ovlp = lambda mol=None: s
        mf.get_hcore = lambda mol=None: t + v

        def get_jk(mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None):
            if hermi != 1 or not with_j or not with_k or omega is not None:
                raise ValueError("only full-range symmetric RHF J/K is supported")
            return ao.jk(dm)
        mf.get_jk = get_jk
        mf.direct_scf = False
    mf.conv_tol = 1e-12
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF failed to converge")
    return mf


def project(monomers, dimer, orbital):
    coeff = block_diag(*(mf.mo_coeff[:, [orbital]] for mf in monomers))
    f = dimer.get_fock(dm=dimer.make_rdm1())
    overlap = coeff.T @ dimer.get_ovlp() @ coeff
    heff, _, _ = lowdin(coeff.T @ f @ coeff, overlap)
    return abs(float(heff[0, 1])) * HARTREE2EV


def run_fob(directory, backend):
    """Use the same projected HOMO on these two translation-equivalent sites."""
    model = json.loads(XYZ.with_name("fob-sh.json").read_text())
    projection = project_orbital(directory / "A.chk", 8, [[1, 2, 3], [2, 1, 6]],
                                 model["zeta_bohr_inv"])
    if projection["occupation"] != 2 or projection["projected_norm_squared"] < 0.95:
        raise ValueError("unexpected ethene HOMO or poor Slater projection")
    for site in model["fragments"].values():
        ids = site["atoms"]
        site["pi"] = [[ids[i-1], ids[j-1], ids[k-1], coeff]
                      for i, j, k, coeff in projection["pi"]]
    (directory / "fob-sh.json").write_text(json.dumps(model, indent=2) + "\n")
    shutil.copy(XYZ, directory)
    cfg = directory / "fob-sh.toml"
    shutil.copy(XYZ.with_name(cfg.name), cfg)
    report = run_control(cfg, backend=backend, output=directory / "trajectory")
    if report["status"] != "completed" or report["backend"] != backend:
        raise RuntimeError("incomplete FOB-SH run")
    return dict(homo_projection=projection, backend=backend, hops=report["hops"],
                trajectories=report["config"]["trajectories"], steps=report["config"]["steps"],
                mean_final_populations=report["mean_final_diabatic_populations"],
                max_norm_error=report["max_norm_error"])


def validate(directory):
    import cupy as cp
    directory.mkdir(parents=True, exist_ok=False)
    for folder in ("cpu", "cuest"):
        (directory / folder).mkdir()
    result = dict(python=platform.python_version(),
                  versions={name: version(name) for name in
                            ["nvidia-cuest-cu12", "cupy-cuda12x", "numpy", "scipy", "pyscf"]},
                  gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                  driver=cp.cuda.runtime.driverGetVersion(), runtime=cp.cuda.runtime.runtimeGetVersion(),
                  model="ethene-dimer.xyz RHF/STO-3G", molecules={}, orbitals={})
    print(result)
    atoms = read_xyz(XYZ)
    cpu, gpu = [], []
    with ExitStack() as stack:
        for label, group in [("A", atoms[:6]), ("B", atoms[6:]), ("AB", atoms)]:
            print(label, flush=True)
            mol = gto.M(atom=group, basis="sto-3g", unit="Angstrom", verbose=0)
            ref = run_scf(mol, directory / "cpu" / (label + ".chk"))
            ao = Integrals(stack, mol)
            matrices = ao.matrices()
            metrics = {}
            for name, trial, integral in zip("STV", matrices, ["ovlp", "kin", "nuc"], strict=True):
                metrics[name] = compare(name, trial, mol.intor("int1e_" + integral), 1e-10)
            dm = ref.make_rdm1()
            for name, trial, truth in zip("JK", ao.jk(dm), ref.get_jk(dm=dm), strict=True):
                metrics[name] = compare(name, trial, truth, 1e-9)
            trial = run_scf(mol, directory / "cuest" / (label + ".chk"), ao, matrices)
            if ao.calls <= 1:
                raise AssertionError("SCF did not call cuEST")
            metrics["total_energy_hartree"] = compare("E", trial.e_tot, ref.e_tot, 1e-9)
            result["molecules"][label] = dict(nao=mol.nao, cpu_hartree=float(ref.e_tot),
                                              cuest_hartree=float(trial.e_tot),
                                              scf_jk_calls=ao.calls-1, max_abs_error=metrics)
            cpu.append(ref)
            gpu.append(trial)
        for name, orbital in [("HOMO", 7), ("LUMO", 8)]:
            print(name)
            ref = project(cpu[:2], cpu[-1], orbital)
            value = project(gpu[:2], gpu[-1], orbital)
            error = compare("|V| (eV)", value, ref, 1e-8)
            # Translated copies of the same molecule. Reuse A's coefficients on
            # B so phase and any SCF differences cannot affect the dS test.
            v = cpu[0].mo_coeff[:, orbital]
            w = np.zeros(ao.shape)
            w[:len(v), len(v):] = np.outer(v, v) / 2
            w += w.T.copy()
            g = ao.gradient(w)
            diff = compare("projected dS", g, overlap_gradient(mol, w), 1e-10)
            result["orbitals"][name] = dict(cpu_abs_coupling_ev=ref, cuest_abs_coupling_ev=value,
                                            coupling_error_ev=error, projected_overlap=float((w*matrices[0]).sum()),
                                            dS_dz_B_per_bohr=float(g[6:, 2].sum()),
                                            gradient_max_abs_error_per_bohr=diff)
    paths = result["fob_sh"] = {}
    for folder, backend in [("cpu", "cpu"), ("cuest", "cuda")]:
        paths[folder] = run_fob(directory / folder, backend)
    if paths["cuest"]["hops"] != paths["cpu"]["hops"]:
        raise AssertionError("FOB-SH hop counts differ")
    paths["max_population_difference"] = compare(
        "FOB-SH mean final populations", paths["cuest"]["mean_final_populations"],
        paths["cpu"]["mean_final_populations"], 1e-8)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for checkpoints, trajectories and report")
    args = parser.parse_args()
    report = validate(args.output)
    with (args.output / "report.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("PASS", args.output)
