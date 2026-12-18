"""POD on the cofacial TTF dimer at 4 Å. See docs/site/transfer-methods.md.

Supply the author's monomer from
https://raw.githubusercontent.com/oziogos/pyAOMlite/main/single_molecules/TTF.xyz
Geometry protocol: https://doi.org/10.1063/5.0076010
"""
import argparse
import json
from pathlib import Path

import numpy as np

from cube.quantum.config import SCFConfig
from cube.quantum.geometry import read_xyz
from cube.quantum.pod2 import project_many


def dimer(path, distance=4.0):
    labels, coords = zip(*read_xyz(path))
    if sorted(labels) != sorted("C"*6 + "H"*4 + "S"*4):
        raise ValueError("expected one tetrathiafulvalene molecule")
    xyz = np.asarray(coords)
    weights = np.array([{"C": 12.011, "H": 1.008, "S": 32.06}[el] for el in labels])
    rel = xyz - np.average(xyz, axis=0, weights=weights)
    normal = np.linalg.eigh((rel.T * weights) @ rel)[1][:, 0]
    if normal[2] < 0:
        normal = -normal
    return list(zip(labels, xyz)) + list(zip(labels, xyz + normal * distance))


def project(mf, method='pod'):
    if not mf.converged:
        raise RuntimeError("TTF dimer SCF did not converge")
    mol = mf.mol
    n = mol.natm // 2
    blocks = (list(range(n)), list(range(n, 2*n)))
    return project_many(mol, blocks, mf.get_fock(dm=mf.make_rdm1()), mf.get_ovlp(),
                        ("hole", "electron"), SCFConfig(), None, np, methods=(method,))


def main():
    from pyscf import gto, lib
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("monomer", type=Path)
    parser.add_argument("--method", choices=("pod", "pod2", "pod2l", "pod2gs"), default="pod")
    args = parser.parse_args()
    lib.num_threads(1)
    mol = gto.M(atom=dimer(args.monomer), basis="gth-dzvp", pseudo="gth-pbe",
                unit="Angstrom", verbose=0, max_memory=1900)
    mf = mol.RKS(xc="pbe").density_fit(auxbasis="def2-universal-jkfit")
    mf.grids.level = 1
    mf.conv_tol = 1e-9
    mf.max_cycle = 100
    mf.kernel()
    print(json.dumps(dict(energy_hartree=mf.e_tot, results=project(mf, args.method)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
