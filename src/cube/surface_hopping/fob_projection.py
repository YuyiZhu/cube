"""Project one real PySCF checkpoint orbital onto a fragment's oriented Slater 2p basis."""
import argparse
import json
from pathlib import Path

from .control import sha256


def project(checkpoint, orbital, axes, zeta, *, spin=None, level=3):
    import numpy as np
    from pyscf import dft
    from pyscf.scf.chkfile import load_scf
    from .fob import slater_2p

    path = Path(checkpoint).resolve()
    digest = sha256(path)
    mol, record = load_scf(str(path))
    if sha256(path) != digest:
        raise ValueError('checkpoint changed during read')
    matrix = np.asarray(record['mo_coeff'])
    occupations = np.asarray(record['mo_occ'])
    if matrix.ndim == 3:
        if spin not in ('alpha', 'beta') or matrix.shape[0] != 2:
            raise ValueError('unrestricted checkpoint needs --spin alpha or beta')
        idx = int(spin == 'beta')
        matrix, occupations = matrix[idx], occupations[idx]
    if (matrix.ndim != 2 or np.iscomplexobj(matrix) or type(orbital) is not int
            or not 1 <= orbital <= matrix.shape[1] or spin is not None and np.ndim(record['mo_coeff']) != 3):
        raise ValueError('require a valid 1-based real MO and spin only for unrestricted checkpoints')
    if not np.isfinite(zeta) or zeta <= 0 or type(level) is not int or not 0 <= level <= 9:
        raise ValueError('positive Slater exponent and grid level 0 to 9 required')
    mo = matrix[:,orbital-1]
    if not np.isclose(mo @ mol.intor_symmetric('int1e_ovlp') @ mo, 1., atol=1e-6, rtol=0):
        raise ValueError('checkpoint MO is not normalized')
    if (not axes or any(len(row) != 3 or len(set(row)) != 3 or
                        any(type(i) is not int or not 1 <= i <= mol.natm for i in row) for row in axes)
            or len(set(row[0] for row in axes)) != len(axes)):
        raise ValueError('supply unique 1-based centers, each with two distinct anchor atoms')
    a,b,c = (np.array(axes)-1).T
    xyz = mol.atom_coords()
    centers = xyz[a]
    normals = np.cross(xyz[b]-centers, xyz[c]-centers)
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths < 1e-8):
        raise ValueError('collinear pi anchors')
    normals /= lengths[:,None]
    gram = slater_2p(zeta*(centers[None,:,:]-centers[:,None,:]),
                     normals[:,None,:], normals[None,:,:])[0]
    if np.linalg.eigvalsh(gram)[0] <= 1e-8:
        raise ValueError('linearly dependent Slater orbitals')
    grid = dft.gen_grid.Grids(mol)
    grid.level = level
    grid.build()
    rhs = np.zeros(len(axes))
    for start in range(0, len(grid.weights), 2048):
        block = slice(start, start+2048)
        points = grid.coords[block]
        values = mol.eval_gto('GTOval_cart' if mol.cart else 'GTOval_sph', points) @ mo
        delta = points[:,None,:]-centers
        p = (np.sqrt(zeta**5/np.pi)*np.einsum('bij,ij->bi',delta,normals)
             * np.exp(-zeta*np.linalg.norm(delta,axis=2)))
        rhs += p.T @ (values*grid.weights[block])
    coeff = np.linalg.solve(gram, rhs)
    weight = float(rhs @ coeff)
    if not np.isfinite(weight) or not 1e-12 < weight <= 1.0001:
        raise ValueError('unresolved projection; check orbital, grid and pi axes')
    # Fix the global sign by the largest coefficient. Use a common reference
    # across equivalent fragments, never refit this gauge during propagation.
    coeff /= np.copysign(np.sqrt(weight), coeff[np.argmax(abs(coeff))])
    return dict(checkpoint_sha256=digest, orbital_1based=orbital, spin=spin,
                occupation=float(occupations[orbital-1]), zeta_bohr_inv=zeta,
                grid_level=level, projected_norm_squared=weight,
                pi=[[*row,float(v)] for row,v in zip(axes,coeff) if v != 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--orbital', type=int, required=True, help='one-based MO index')
    parser.add_argument('--spin', choices=['alpha','beta'])
    parser.add_argument('--zeta', type=float, required=True, help='common Slater exponent in inverse Bohr')
    parser.add_argument('--axis', type=int, nargs=3, action='append', metavar=('CENTER','B','C'), required=True)
    parser.add_argument('--grid-level', type=int, default=3)
    args = parser.parse_args()
    try:
        result = project(args.checkpoint, args.orbital, args.axis, args.zeta, spin=args.spin, level=args.grid_level)
    except (ImportError, OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
