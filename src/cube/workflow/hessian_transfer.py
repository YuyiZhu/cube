"""Transport approximate TRIC curvature between two surfaces at one geometry.

geomeTRIC's Cartesian/internal Hessian transformations depend on the gradient.
See https://geometric.readthedocs.io/en/latest/transition.html#hessian-transformation
This only prepares an optimizer seed. No frequency or energy uses this matrix.
"""
import numpy as np


def reproject(mol, matrix, source_gradient, target_gradient):
    from pyscf.geomopt import geometric_solver  # synchronize geomeTRIC's Bohr conversion
    from geometric.internal import DelocalizedInternalCoordinates
    from geometric.molecule import Molecule

    x = mol.atom_coords().ravel()
    low = np.asarray(source_gradient, dtype=float).ravel()
    high = np.asarray(target_gradient, dtype=float).ravel()
    if low.shape != x.shape or high.shape != x.shape or not np.isfinite([low, high]).all():
        raise ValueError('invalid gradients for Hessian transfer')
    # Reproduce the unconstrained TRIC coordinates used by geometric_solver.kernel.
    geom = Molecule()
    geom.elem = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    geom.xyzs = [x.reshape(-1, 3) * geometric_solver.lib.param.BOHR]
    ic = DelocalizedInternalCoordinates(geom, build=True, connect=False, addcart=False)
    # geomeTRIC's default reset threshold for minimization (OptParams.epsilon).
    threshold = 1.e-5

    def smallest(h):
        return float(np.linalg.eigvalsh((h+h.T)*.5)[0])

    direct_min = smallest(ic.calcHess(x, high, matrix))
    info = dict(action='unchanged', reset_threshold=threshold, direct_min=direct_min)
    if direct_min > threshold:
        return matrix, info

    # Decode the xTB Cartesian seed with its own gradient, then express the
    # same internal curvature with the target gradient. Never flip eigenvalues
    # or disable the optimizer's normal Hessian reset.
    source = ic.calcHess(x, low, matrix)
    info['source_min'] = smallest(source)
    if info['source_min'] <= threshold:
        info['action'] = 'source_not_positive'
        return matrix, info
    cart = ic.calcHessCart(x, ic.calcGrad(x, high), source)
    cart = (cart+cart.T)*.5
    check = ic.calcHess(x, high, cart)
    info['roundtrip_max_abs'] = float(np.max(np.abs(check-source)))
    if not np.allclose(check, source, rtol=1.e-6, atol=1.e-7) or smallest(check) <= threshold:
        info['action'] = 'roundtrip_failed'
        return matrix, info
    info['action'] = 'reprojected'
    return cart, info


def prepare_step(mol, evaluate, matrix, source_gradient):
    """Use exactly one target gradient for both the projection and the first step."""
    xyz = mol.atom_coords().copy()
    first = evaluate(mol.copy())
    seed, info = reproject(mol, matrix, source_gradient, first[1])

    def sample(geom):
        nonlocal first
        if first is None:
            return evaluate(geom)
        if not np.allclose(xyz, geom.atom_coords(), rtol=0, atol=1.e-9):
            raise RuntimeError('Hessian projection and initial target geometry differ')
        result, first = first, None
        return result

    return seed, sample, info
