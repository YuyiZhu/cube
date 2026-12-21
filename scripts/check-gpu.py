"""Run explicitly on an allocated GPU, never during installation."""
from importlib.metadata import version
import math

import cupy as cp
from gpu4pyscf.lib import cutensor
from gpu4pyscf.dft import rks
from pyscf import gto

def main():
    for name in ("cupy-cuda12x", "cutensor-cu12", "gpu4pyscf-cuda12x"):
        print(name, version(name))
    if not cp.cuda.runtime.getDeviceCount():
        raise SystemExit("No visible GPU. Run on an allocated NVIDIA GPU.")
    print("GPU:", cp.cuda.runtime.getDeviceProperties(0)["name"])
    if cp.cuda.runtime.runtimeGetVersion() // 1000 != 12:
        raise SystemExit("Expected CUDA 12 runtime. Source this installation's env.sh.")
    if cutensor.cutensor is None or cutensor.contract_engine is not None:
        raise SystemExit("cuTENSOR not active. Check library paths and CONTRACT_ENGINE.")
    x = cp.arange(24, dtype=cp.float64).reshape(2, 3, 4)
    cp.testing.assert_allclose(cutensor.contract("ijk,ljk->il", x, x), x.reshape(2, 12) @ x.reshape(2, 12).T)
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    mf = rks.RKS(mol, xc="b3lyp").density_fit()
    mf.grids.level = 1
    energy = float(mf.kernel())
    if not mf.converged or not math.isfinite(energy) or not -1.3 < energy < -1.0:
        raise SystemExit(f"Unexpected H2 SCF result: {energy}, converged={mf.converged}")
    print(f"cuTENSOR OK, GPU4PySCF H2 B3LYP/STO-3G converged: {energy:.10f} Hartree")
