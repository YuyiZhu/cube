"""Finite, real, single-pair fragment couplings in an external AO basis.

DFTB2/3 can also iterate the charges given geometry-dependent H0, S and
charge kernels. Second- and third-order terms follow Gaus et al., Eq. 15
https://pmc.ncbi.nlm.nih.gov/articles/PMC3509502/. No SKF interpolation.
See docs/research/semiempirical.md for conventions and external formats.
"""
import json
from pathlib import Path

import numpy as np

from .coupling import lowdin

_DFTB = ('scc_dftb', 'dftb3', 'dftb1')
_NDO = ('indo_s', 'zindo_s')
_HARTREE_EV = 27.211386245981


def _array(raw, name, ndim=2):
    try:
        a = np.asarray(raw)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'invalid {name}') from error
    if (a.dtype.kind not in 'iuf' or a.ndim != ndim or not a.size or not np.isfinite(a).all()
            or isinstance(raw, list) and any(isinstance(x, bool) for x in np.asarray(raw, dtype=object).flat)):
        raise ValueError(f'{name} must contain finite real numbers with rank {ndim}')
    return np.asarray(a, float)


def _symmetric(raw, name, n=None):
    a = _array(raw, name)
    if (a.shape[0] != a.shape[1] or n is not None and len(a) != n
            or not np.allclose(a, a.T, rtol=1e-9, atol=1e-11)):
        raise ValueError(f'{name} must be symmetric with matching dimensions')
    return (a + a.T) * 0.5


def _read(path):
    if not isinstance(path, (str, Path)) or not str(path):
        raise ValueError('matrix file path required')
    try:
        return Path(path).read_text(encoding='utf-8')
    except OSError as error:
        raise ValueError(f'cannot read {path}: {error}') from error


def _dftb_square(path):
    """DFTB+ WriteHS, a real matrix for a single nonperiodic k-point."""
    rows = [s.split() for line in _read(path).splitlines() if (s := line.partition('#')[0].strip())]
    if len(rows) < 3 or len(rows[0]) != 3:
        raise ValueError(f'{path}: missing DFTB+ WriteHS header')
    real, size, kpoints = rows[0]
    if real.upper() not in ('T', '.TRUE.', 'TRUE') or int(kpoints) != 1 or rows[1] != ['1']:
        raise ValueError(f'{path}: only one real DFTB+ k-point is supported')
    n = int(size)
    if n <= 0 or len(rows) != n + 2 or any(len(row) != n for row in rows[2:]):
        raise ValueError(f'{path}: incomplete or extra DFTB+ matrix data')
    return [[float(x.replace('D', 'E').replace('d', 'e')) for x in row] for row in rows[2:]]


def _external(data, model, suffix):
    if model in _DFTB:
        h = _symmetric(_dftb_square(data.get('h' + suffix + '_file')), 'H')
        s = _dftb_square(data.get('s' + suffix + '_file'))
    else:
        # OPI Fock matrix diagonalization example uses H plus the F correction.
        path = data.get('orca' + suffix + '_file')
        try:
            mol = json.loads(_read(path))['Molecule']
            h = _symmetric(mol['H-Matrix'], 'ORCA H-Matrix')
            f, = mol['F-Matrix']
            h += _symmetric(f, 'ORCA F-Matrix', len(h))
            s = mol['S-Matrix']
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'{path}: expected restricted ORCA OPI H-Matrix, F-Matrix[0], S-Matrix') from exc
    return h * _HARTREE_EV, _symmetric(s, 'S', len(h))


def _transform(s):
    values, u = np.linalg.eigh(s)
    if values[0] <= 1e-8 * values[-1]:
        raise ValueError('AO overlap is singular, indefinite or ill-conditioned')
    return u / np.sqrt(values)


def _eigensystem(h, x):
    energies, c = np.linalg.eigh(x.T @ h @ x)
    return energies, x @ c


def _orbital(h, s, index):
    if type(index) is not int or not 1 <= index <= len(h):
        raise ValueError('orbital index must be a one-based integer within the monomer spectrum')
    energies, c = _eigensystem(h, _transform(s))
    if np.count_nonzero(abs(energies - energies[index-1]) < 1e-8) > 1:
        raise ValueError('degenerate fragment orbital requires a resolved coefficient vector')
    col = c[:, index-1]
    return col * np.sign(col[np.argmax(abs(col))])


def _maps(data, n, sizes=None):
    if sizes is not None and 'ao_a' not in data and 'ao_b' not in data:
        if sum(sizes) != n:
            raise ValueError('fragment dimensions must sum to the dimer basis size')
        return np.arange(sizes[0]), np.arange(sizes[0], n)
    a, b = data.get('ao_a'), data.get('ao_b')
    if (not isinstance(a, list) or not a or not isinstance(b, list) or not b
            or any(type(i) is not int for i in a+b) or sorted(a+b) != list(range(1, n+1))
            or sizes is not None and (len(a), len(b)) != sizes):
        raise ValueError('ao_a and ao_b must partition the one-based AO indices in monomer order')
    return np.array(a)-1, np.array(b)-1


def _charge_potential(q, gamma, derivative):
    """Gradient of 1/2 q^T gamma q + 1/3 (q*q)^T Gamma q, in electron excess."""
    v = gamma @ q
    if derivative is not None:
        v += (2*q*(derivative @ q) + derivative.T @ (q*q))/3
    return v


def _scc(h0, s, owners, reference, gamma, derivative, tolerance, mixing, max_cycles):
    nocc, odd = divmod(int(sum(reference)), 2)
    if odd or not 0 < nocc <= len(h0):
        raise ValueError('SCC requires an even neutral valence electron count within basis capacity')
    x = _transform(s)
    q = np.zeros(len(reference))
    for step in range(1, max_cycles+1):
        potential = _charge_potential(q, gamma, derivative)[owners]
        h = h0 + s * (potential[:, None] + potential[None, :]) / 2
        levels, coeff = _eigensystem(h, x)
        if nocc < len(h0) and levels[nocc]-levels[nocc-1] < 1e-8:
            raise ValueError('zero-temperature SCC occupations are ambiguous across a vanishing gap')
        p = 2 * coeff[:, :nocc] @ coeff[:, :nocc].T
        population = np.bincount(owners, weights=np.sum(p*s, axis=1), minlength=len(reference))
        residual = population - reference - q
        error = float(np.max(abs(residual)))
        if error <= tolerance:
            return h, dict(iterations=step, residual_e=error, electron_excess=q.tolist())
        q += mixing * residual
    raise ValueError(f'SCC failed to converge after {max_cycles} steps (residual {error:g})')


def _ndo_fock(core, p, owners, reference, gamma, eri):
    """Restricted INDO Fock operator. Two-center ERIs retain only (ii|jj)."""
    population = np.bincount(owners, weights=np.diag(p), minlength=len(reference))
    fock = core + np.diag((gamma @ (population-reference))[owners])
    fock -= 0.5 * p * gamma[np.ix_(owners, owners)]
    for atom, tensor in enumerate(eri):
        ids = np.flatnonzero(owners == atom)
        ix = np.ix_(ids, ids)
        fock[ix] += (np.einsum('ijkl,kl->ij', tensor, p[ix])
                     - 0.5*np.einsum('ikjl,kl->ij', tensor, p[ix]))
    return fock


def _ndo(core, owners, reference, gamma, eri, tolerance, mixing, max_cycles):
    nocc, odd = divmod(int(sum(reference)), 2)
    if odd or not 0 < nocc <= len(core):
        raise ValueError('INDO requires an even neutral valence electron count within basis capacity')
    p = np.diag((reference / np.bincount(owners))[owners])
    for step in range(1, max_cycles+1):
        f = _ndo_fock(core, p, owners, reference, gamma, eri)
        levels, coeff = np.linalg.eigh(f)
        if nocc < len(f) and levels[nocc]-levels[nocc-1] < 1e-8:
            raise ValueError('INDO occupations are ambiguous across a vanishing gap')
        delta = 2 * coeff[:, :nocc] @ coeff[:, :nocc].T - p
        error = float(np.max(abs(delta)))
        if error <= tolerance:
            return f, dict(iterations=step, density_residual=error)
        p += mixing * delta
    raise ValueError(f'INDO failed to converge after {max_cycles} steps (residual {error:g})')


def _solve(data, model, factor):
    ndo = model in _NDO
    key = 'ndo_core' if ndo else 'h0'
    h0 = _symmetric(data.get(key), key) * factor
    s = np.eye(len(h0)) if ndo else _symmetric(data.get('overlap'), 'overlap', len(h0))
    a, b = _maps(data, len(h0))
    ref = _array(data.get('valence'), 'valence', 1)
    owners = data.get('ao_atoms')
    if np.any(ref < 0) or np.any(ref != np.rint(ref)) or sum(ref) > 2*len(h0):
        raise ValueError('valence must list integral nonnegative neutral atom populations')
    if (not isinstance(owners, list) or len(owners) != len(h0)
            or any(type(i) is not int for i in owners) or set(owners) != set(range(1, len(ref)+1))):
        raise ValueError('ao_atoms must assign every AO to a one-based atom in valence')
    owners = np.array(owners)-1
    if set(owners[a]) & set(owners[b]):
        raise ValueError('fragments must contain complete atoms')
    gamma = _symmetric(data.get('gamma'), 'gamma', len(ref)) * factor
    if ndo:
        entries = data.get('one_center_eri')
        if not isinstance(entries, list) or len(entries) != len(ref) or np.any(np.diag(gamma)):
            raise ValueError('INDO needs one ERI tensor per atom and a zero diagonal for interatomic gamma')
        tensors = []
        for n, raw in zip(np.bincount(owners), entries):
            t = _array(raw, 'one_center_eri', 4) * factor
            if t.shape != (n,)*4 or not (np.allclose(t, t.swapaxes(0, 1), rtol=1e-9, atol=1e-11) and
                                        np.allclose(t, t.transpose(2, 3, 0, 1), rtol=1e-9, atol=1e-11)):
                raise ValueError('incorrect dimensions or permutation symmetry in one_center_eri')
            tensors.append(t)
    derivative = None
    if model == 'dftb3':
        derivative = _array(data.get('gamma_derivative'), 'gamma_derivative') * factor
        if derivative.shape != gamma.shape:
            raise ValueError('gamma_derivative must have the shape of gamma')
    mixing = data.get('mixing', 0.2)
    tol = data.get('density_tolerance' if ndo else 'charge_tolerance', 1e-10)
    limit = data.get('max_cycles', 500)
    if (type(mixing) not in (float, int) or not 0 < mixing <= 1
            or type(tol) not in (float, int) or not 0 < tol <= 1e-4 or type(limit) is not int or limit < 1):
        raise ValueError('invalid mixing, convergence tolerance or max_cycles')
    diagnostics, orbitals = {}, []
    for label, ids in [('a', a), ('b', b), ('ab', np.arange(len(h0)))]:
        atoms, local = np.unique(owners[ids], return_inverse=True)
        ix, jx = np.ix_(ids, ids), np.ix_(atoms, atoms)
        if ndo:
            if any(np.any(np.diff(ids[local == i]) < 0) for i in range(len(atoms))):
                raise ValueError('INDO requires the same within-atom AO order in every fragment')
            h, diagnostics[label] = _ndo(h0[ix], local, ref[atoms], gamma[jx],
                                         [tensors[i] for i in atoms], tol, mixing, limit)
        else:
            h, diagnostics[label] = _scc(h0[ix], s[ix], local, ref[atoms], gamma[jx],
                                         None if derivative is None else derivative[jx], tol, mixing, limit)
        diagnostics[label]['atoms'] = (atoms+1).tolist()
        if label != 'ab':
            orbitals.append(_orbital(h, s[ix], data.get('orbital_'+label)))
    return h, s, (a, b), orbitals, diagnostics


def evaluate(method, data):
    """Return a signed two-orbital Löwdin coupling and the raw fragment matrices."""
    if method not in _DFTB + _NDO + ('fo_dftb',) or not isinstance(data, dict):
        raise ValueError('invalid semiempirical method or data')
    model = data.get('electronic_model', method)
    if (method == 'fo_dftb' and model not in _DFTB) or (method != 'fo_dftb' and method != model):
        raise ValueError('declare a matching electronic_model (dftb1, scc_dftb or dftb3 for fo_dftb)')
    fields = {'electronic_model', 'ao_a', 'ao_b'}
    scc = {}
    if {'h0', 'hamiltonian', 'ndo_core'} & data.keys():
        fields.add('energy_unit')
        unit = data.get('energy_unit')
        if unit not in ('eV', 'hartree'):
            raise ValueError('energy_unit must be eV or hartree')
        factor = _HARTREE_EV if unit == 'hartree' else 1.0
    if model == 'dftb1':
        # HAB79 uses the first-order Hamiltonian with an external MIO
        # parameterization. No electrostatic SCC potential in this route.
        fields |= {'orbital_a', 'orbital_b'}
        if 'h0' in data:
            fields |= {'h0', 'overlap'}
            h = _symmetric(data['h0'], 'h0') * factor
            s = _symmetric(data.get('overlap'), 'overlap', len(h))
            source = 'non_scc_h0'
        else:
            fields |= {'h_file', 's_file'}
            h, s = _external(data, model, '')
            source = 'non_scc_dftbplus_writehs'
        maps = _maps(data, len(h))
        orbitals = [_orbital(h[np.ix_(ids, ids)], s[np.ix_(ids, ids)], data.get('orbital_'+side))
                    for ids, side in zip(maps, 'ab')]
    elif 'h0' in data or 'ndo_core' in data:
        fields |= {'gamma', 'ao_atoms', 'valence', 'orbital_a', 'orbital_b', 'mixing', 'max_cycles'}
        if model in _NDO:
            fields |= {'ndo_core', 'one_center_eri', 'density_tolerance'}
        else:
            fields |= {'h0', 'overlap', 'charge_tolerance'}
        if model == 'dftb3':
            fields.add('gamma_derivative')
        h, s, maps, orbitals, scc = _solve(data, model, factor)
        source = 'ndo_rhf' if model in _NDO else 'mulliken_scc'
    else:
        fields.add('converged')
        if data.get('converged') is not True:
            raise ValueError('external operators require confirmed SCF convergence (converged=true)')
        if 'hamiltonian' in data:
            fields.add('hamiltonian')
            h = _symmetric(data['hamiltonian'], 'hamiltonian') * factor
            if model in _NDO and data.get('orthogonal_ao') is True:
                fields.add('orthogonal_ao')
                s = np.eye(len(h))
            else:
                fields.add('overlap')
                s = _symmetric(data.get('overlap'), 'overlap', len(h))
            source = 'external_ao_matrices'
        else:
            fields |= {'h_file', 's_file'} if model in _DFTB else {'orca_file'}
            h, s = _external(data, model, '')
            source = 'dftbplus_writehs' if model in _DFTB else 'orca_opi_h_plus_f'
        if 'coefficients_a' in data or 'coefficients_b' in data:
            fields |= {'coefficients_a', 'coefficients_b'}
            orbitals = [_array(data.get('coefficients_'+side), 'coefficients_'+side, 1) for side in 'ab']
            maps = _maps(data, len(h), tuple(map(len, orbitals)))
        else:
            orbitals, metrics = [], []
            for side in 'ab':
                fields.add('orbital_'+side)
                fields |= {f'{key}_{side}_file' for key in (('h', 's') if model in _DFTB else ('orca',))}
                mono, metric = _external(data, model, '_'+side)
                orbitals.append(_orbital(mono, metric, data.get('orbital_'+side)))
                metrics.append(metric)
            maps = _maps(data, len(h), tuple(map(len, orbitals)))
            for ids, metric in zip(maps, metrics):
                if not np.allclose(s[np.ix_(ids, ids)], metric, rtol=1e-8, atol=1e-9):
                    raise ValueError('monomer and dimer overlap blocks differ; check AO order and geometry')
    if set(data)-fields:
        raise ValueError(f'unexpected semiempirical fields: {sorted(set(data)-fields)}')
    _transform(s)
    c = np.zeros((len(h), 2))
    for side, (ids, col) in enumerate(zip(maps, orbitals)):
        norm = float(col @ s[np.ix_(ids, ids)] @ col)
        if not np.isfinite(norm) or norm <= 1e-14:
            raise ValueError('invalid fragment orbital norm')
        c[ids, side] = col / np.sqrt(norm)
    h2, s2 = c.T @ h @ c, c.T @ s @ c
    effective, _, _ = lowdin(h2, s2)
    j = float(effective[0, 1])
    if not np.isfinite(j*1000):
        raise ValueError('nonfinite transfer integral')
    return dict(status='ok', electronic_model=model, source=source, orthogonalization='pairwise_lowdin',
                coupling_ev=[[j]], coupling_mev=[[1000*j]], scalar_magnitude_ev=abs(j),
                scalar_magnitude_mev=1000*abs(j), raw_hamiltonian_ev=h2.tolist(),
                fragment_overlap=s2.tolist(), orthogonal_hamiltonian_ev=effective.tolist(),
                **({('scf' if model in _NDO else 'scc'): scc} if scc else {}))
