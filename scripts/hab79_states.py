"""Make two cation doublet CASCI(3,2) states for the TTF scan. No NEVPT2."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import mcscf, scf, lib
from pyscf.data.nist import HARTREE2EV


def states(checkpoint):
    mol, data = scf.chkfile.load_scf(str(checkpoint))
    labels = [mol.atom_symbol(i) for i in range(mol.natm)]
    if (labels[:14] != labels[14:] or sorted(labels[:14]) != sorted('C'*6+'H'*4+'S'*4)
            or mol.charge or mol.spin):
        raise ValueError('neutral TTF dimer required')
    mol.charge, mol.spin = 1, 1
    mol.verbose = 0
    mo = data['mo_coeff']
    if mo.ndim != 2 or not np.allclose(mo.T @ mol.intor_symmetric('int1e_ovlp') @ mo,
                                      np.eye(mol.nao), atol=1e-7, rtol=0):
        raise ValueError('restricted orthonormal orbitals required')
    mf = scf.ROHF(mol).density_fit(auxbasis='def2-universal-jkfit')
    ci = mcscf.CASCI(mf, 2, (2,1))
    ci.fcisolver.nroots = 2
    ci.canonicalization = False
    energies, _, roots, _, _ = ci.kernel(mo)
    if not np.all(ci.converged) or not energies[1] > energies[0]:
        raise ValueError('two resolved roots required')
    # Use a common origin for all transition and permanent moments.
    s = mf.get_ovlp()
    r = mol.intor('int1e_r', comp=3, hermi=1)
    dip = np.zeros((3,2,2))
    charge = np.zeros((2,2))
    signs = np.ones(mol.nao)
    signs[mol.aoslice_by_atom()[14,2]:] = -1
    core = mo[:, :ci.ncore]
    active = mo[:, ci.ncore:ci.ncore+2]
    for i,j in np.ndindex(2,2):
        dm = ci.fcisolver.trans_rdm1(roots[i], roots[j], 2, (2,1))
        density = active @ dm @ active.T
        if i == j:
            density += 2*core @ core.T
            dip[:,i,j] = mol.atom_charges() @ mol.atom_coords()
        np.testing.assert_allclose(np.trace(density@s), mol.nelectron*(i==j), atol=1e-7)
        dip[:,i,j] -= np.einsum('xpq,qp->x', r, density)
        # Identical TTF molecules have equal nuclear charges.
        charge[i,j] = -np.sum(density * s * (signs[:,None] + signs[None,:])/2)
    gap = [0., float(energies[1]-energies[0])*HARTREE2EV]
    return dict(hole=dict(GMH=dict(energies_ev=gap, dipoles_au=dip.tolist()),
                          FCD=dict(energies_ev=gap, charge_difference_e=charge.tolist())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('neutral_dimer', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    lib.num_threads(2)
    payload = states(args.neutral_dimer)
    with args.output.open('x') as out:
        json.dump(payload, out, indent=2, allow_nan=False)
