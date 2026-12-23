"""Check curvature on the optimized degrees of freedom and follow negative modes."""
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.constants import c, physical_constants

from cube.quantum.cli import _write_result
from .dimers import file_hash, fingerprint

BOHR_M = physical_constants['Bohr radius'][0]
BOHR_ANGSTROM = BOHR_M * 1e10
WAVENUMBER = np.sqrt(physical_constants['Hartree energy'][0] /
                     (BOHR_M**2 * physical_constants['atomic mass constant'][0])) / (2*np.pi*c*100)


class MinimumNeedsReview(RuntimeError):
    """A completed geometry could not be validated as a minimum."""


def exclusive_frequency_output(calculate):
    """An interrupted process releases the directory lock, including on Slurm cancellation."""
    @wraps(calculate)
    def run(atoms, settings, directory, **kwargs):
        if settings.get('frequency-mode', 'off') == 'off':
            return calculate(atoms, settings, directory, **kwargs)
        import fcntl
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        fd = os.open(directory, os.O_RDONLY)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f'frequency calculation is already active in {directory}') from exc
            return calculate(atoms, settings, directory, **kwargs)
        finally:
            os.close(fd)
    return run


def frequency_options(settings):
    mode = settings.get('frequency-mode', 'off')
    if mode == 'off':
        return None
    if mode not in ('check', 'repair'):
        raise ValueError('frequency-mode must be off, check or repair')
    options = dict(mode=mode, step_bohr=settings.get('frequency-step-bohr', 0.002),
                   displacement_angstrom=settings.get('imaginary-step-angstrom', 0.05),
                   max_rounds=settings.get('imaginary-max-rounds', 3),
                   soft_cm=20., implementation=file_hash(__file__))
    if not all(np.isfinite(x) and x > 0 for x in (options['step_bohr'], options['displacement_angstrom'])):
        raise ValueError('frequency and imaginary displacement steps must be finite and positive')
    if type(options['max_rounds']) is not int or options['max_rounds'] < 1:
        raise ValueError('imaginary-max-rounds must be a positive integer')
    return options


def normal_modes(hessian, xyz, masses, frozen_mm):
    """Return signed cm^-1 and the lowest Cartesian mode, max atom norm one."""
    weights = np.sqrt(masses)
    scale = np.repeat(weights, 3)
    matrix = (hessian + hessian.T) / (2 * scale[:, None] * scale)
    basis = np.eye(len(scale))
    if not frozen_mm:
        centered = xyz - np.average(xyz, axis=0, weights=masses)
        translations = np.broadcast_to(np.eye(3)[:, None, :], (3, len(xyz), 3))
        rotations = np.cross(np.eye(3)[:, None, :], centered)
        rigid = (np.concatenate((translations, rotations))*weights[None, :, None]).reshape(6, -1)
        _, singular, vectors = np.linalg.svd(rigid, full_matrices=True)
        rank = np.count_nonzero(singular > 1e-9*singular[0])
        basis = vectors[rank:].T
    values, vectors = np.linalg.eigh(basis.T @ matrix @ basis)
    frequencies = np.sign(values)*np.sqrt(np.abs(values))*WAVENUMBER
    direction = None
    if values.size and values[0] < 0:
        direction = ((basis @ vectors[:, 0]) / scale).reshape(-1, 3)
        direction /= np.linalg.norm(direction, axis=1).max()
    return frequencies, direction


def numerical_hessian(coords_bohr, gradient, step, cache, identity):
    """Central differences of the total gradient; commit each completed column."""
    key = fingerprint([identity, coords_bohr.tolist(), step])
    n = coords_bohr.size
    columns = np.zeros((n, n))
    start = 0
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            saved = data['columns']
            if str(data['key']) == key:
                if (saved.ndim != 2 or saved.shape[0] != n or saved.shape[1] > n
                        or str(data['digest']) != hashlib.sha256(saved.tobytes()).hexdigest()
                        or not np.isfinite(saved).all()):
                    raise ValueError(f'damaged frequency checkpoint {cache}')
                start = saved.shape[1]
                columns[:, :start] = saved
    for i in range(start, n):
        offset = np.zeros_like(coords_bohr)
        offset.flat[i] = step
        plus = gradient(coords_bohr+offset)
        minus = gradient(coords_bohr-offset)
        columns[:, i] = ((plus-minus)/(2*step)).ravel()
        partial = columns[:, :i+1]
        if not np.isfinite(columns[:, i]).all():
            raise ValueError('nonfinite finite-difference Hessian')
        with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                np.savez(f, key=key, columns=partial, digest=hashlib.sha256(partial.tobytes()).hexdigest())
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        os.replace(tmp, cache)
    return columns


def conformer_change(reference, candidate, charges):
    """Flag changed inferred bonds and large, well-defined heavy-atom torsions."""
    from itertools import combinations
    from scipy.spatial.distance import cdist
    from pyscf.data.radii import COVALENT
    radii = COVALENT[np.asarray(charges, dtype=int)] * BOHR_ANGSTROM
    cutoff = radii[:, None] + radii
    initial = cdist(reference, reference) / cutoff
    final = cdist(candidate, candidate) / cutoff
    changed = np.triu(((initial < 1.2) & (final > 1.5)) | ((initial > 1.5) & (final < 1.2)), 1)
    if np.any(changed):
        i, j = np.argwhere(changed)[0]
        return f'possible connectivity change at atoms {i+1},{j+1}'
    heavy = np.asarray(charges) > 1
    bonds = (initial > 0) & (initial < 1.2) & heavy[:, None] & heavy
    for i, j in combinations(np.flatnonzero(heavy), 2):
        if not bonds[i, j]:
            continue
        for a in np.flatnonzero(bonds[i]):
            for b in np.flatnonzero(bonds[j]):
                if len({a, i, j, b}) != 4:
                    continue
                angles = []
                for coords in (reference, candidate):
                    u, v, w = np.diff(coords[[a, i, j, b]], axis=0)
                    u, v, w = (vec / np.linalg.norm(vec) for vec in (u, v, w))
                    p, q = np.cross(u, v), np.cross(v, w)
                    if min(np.linalg.norm(p), np.linalg.norm(q)) < 0.1:
                        break  # nearly linear torsion is undefined
                    angles.append(np.arctan2(np.dot(np.cross(p, q), v), p@q))
                if len(angles) == 2 and np.cos(angles[0]-angles[1]) < 0.5:
                    return f'heavy-atom torsion changed by over 60 degrees at {a+1},{i+1},{j+1},{b+1}'
    return None


def verify_minimum(initial, evaluate, relax, path, options, frozen_mm, identity, electronic_anchor=None):
    """evaluate(mol) -> energy, gradient in a.u.; relax(start, tag, tight) -> mol."""
    path = Path(path)
    cache_dir = path.with_suffix('.cache')
    cache_dir.mkdir(exist_ok=True)
    report = dict(status='running', options=options, frozen_mm=frozen_mm, attempts=[])
    reference = initial.atom_coords(unit='Angstrom')
    masses = initial.atom_mass_list(isotope_avg=True)
    charges = initial.atom_charges()
    if not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError('frequency analysis requires positive atomic masses')

    anchors = {}

    def assess(mol, tag, step):
        coords = mol.atom_coords(unit='Bohr')
        energy, _ = evaluate(mol)
        if electronic_anchor:
            anchors[tag] = electronic_anchor()

        def gradient(xyz):
            if electronic_anchor:
                anchors[tag]()
            displaced = mol.set_geom_(xyz, unit='Bohr', inplace=False)
            return evaluate(displaced)[1]
        h = numerical_hessian(coords, gradient, step, cache_dir/f'{tag}.npz', identity)
        if electronic_anchor:
            anchors[tag]()
        asymmetry = float(np.abs(h-h.T).max())
        if asymmetry > max(5e-5, 0.01*float(np.abs(h).max())):
            raise RuntimeError(f'{tag}: inconsistent gradient differences, Hessian asymmetry {asymmetry:g} Eh/bohr²')
        freq, direction = normal_modes(h, coords*BOHR_ANGSTROM, masses, frozen_mm)
        row = dict(tag=tag, step_bohr=step, energy_hartree=float(energy), frequencies_cm1=freq.tolist(),
                   coordinates_angstrom=mol.atom_coords(unit='Angstrom').tolist(),
                   negative_modes=int(np.sum(freq < 0)), hessian_asymmetry_Eh_bohr2=asymmetry,
                   lowest_mode_cartesian=None if direction is None else direction.tolist())
        report['attempts'].append(row)
        _write_result(path, report)
        return row, direction

    def inspect(mol, tag):
        step = options['step_bohr']
        row, direction = assess(mol, tag, step)
        freq = row['frequencies_cm1']
        if freq and -options['soft_cm'] <= freq[0] < 0:
            if options['mode'] == 'check':
                second, second_direction = assess(mol, tag+'-half-step', step/2)
                if not second['negative_modes']:
                    raise RuntimeError('soft-mode sign depends on the finite-difference step')
                return mol, second, second_direction
            # Keep the geometry thresholds tighter for the rest of this repair.
            tag += '-tight'
            mol = relax(mol, tag, True)
            row, direction = assess(mol, tag, step/2)
        return mol, row, direction

    try:
        current, row, direction = inspect(initial, 'initial')
        for cycle in range(options['max_rounds']+1):
            if not row['negative_modes']:
                change = conformer_change(reference, current.atom_coords(unit='Angstrom'), charges)
                if change:
                    raise RuntimeError('minimum requires conformer review: '+change)
                if electronic_anchor:
                    anchors[row['tag']]()
                report.update(status='verified', selected=row['tag'], repair_rounds=cycle)
                _write_result(path, report)
                return current, report
            if options['mode'] == 'check' or cycle == options['max_rounds']:
                raise RuntimeError(f"{row['negative_modes']} imaginary mode(s) remain, lowest {row['frequencies_cm1'][0]:.2f} cm^-1")
            candidates = []
            xyz = current.atom_coords(unit='Angstrom')
            for sign, side in ((1, 'plus'), (-1, 'minus')):
                tag = f'round{cycle+1}-{side}'
                start = current.set_geom_(xyz+sign*options['displacement_angstrom']*direction,
                                          unit='Angstrom', inplace=False)
                try:
                    # Restore the parent electronic solution before following this branch.
                    if electronic_anchor:
                        anchors[row['tag']]()
                    evaluate(current)
                    candidate = inspect(relax(start, tag, True), tag)
                    change = conformer_change(reference, candidate[0].atom_coords(unit='Angstrom'), charges)
                    if change:
                        candidate[1]['conformer_review'] = change
                    else:
                        candidates.append(candidate)
                except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                    report['attempts'].append(dict(tag=tag, error=str(exc)))
                _write_result(path, report)
            if not candidates:
                raise RuntimeError('neither displaced branch produced an eligible geometry')
            if len(candidates) == 2 and all(c[1]['negative_modes'] == 0 for c in candidates):
                change = conformer_change(*(c[0].atom_coords(unit='Angstrom') for c in candidates), charges)
                if change:
                    raise RuntimeError('verified branches require conformer review: '+change)
            current, row, direction = min(candidates, key=lambda c: (c[1]['negative_modes'], c[1]['energy_hartree']))
    except Exception as exc:
        report.update(status='needs_review', reason=str(exc))
        _write_result(path, report)
        raise MinimumNeedsReview(f'frequency verification failed: {exc}; see {path}') from exc


def optimize_with_checks(mol, sample, directory, label, maxsteps, frozen_mm, options, identity,
                         electronic_anchor=None, *, initial_hessian=None, driver=None):
    """Drive geomeTRIC and keep displaced Hessian samples out of the optimization trace."""
    from pyscf.geomopt import as_pyscf_method, geometric_solver

    def trace_path(tag):
        prefix = f'{label}.{tag}' if options else label
        return directory/f'{prefix}.trace.json'

    def relax(start, tag, tight):
        trace = []

        def callback(geom):
            energy, gradient, details = sample(geom)
            trace.append(details)
            _write_result(trace_path(tag), trace)
            return energy, gradient

        kwargs = {'subfrctor': 0} if frozen_mm else {}
        # Only seed the first relaxation. Frequency checks and displaced
        # mode repairs must use the target surface at their own coordinates.
        if tag == 'initial' and initial_hessian is not None:
            kwargs.update(hess_data=initial_hessian.tolist(), frequency=False)
        if tight:
            kwargs['convergence_set'] = 'GAU_TIGHT'
        method = as_pyscf_method(start, callback)
        if driver is None:
            converged, optimized = geometric_solver.kernel(method, maxsteps=maxsteps, assert_convergence=True, **kwargs)
        else:
            converged, optimized = driver.relax(method, tag, maxsteps, **kwargs)
        if not converged or not trace:
            raise RuntimeError(f'{label} geometry optimization did not converge in {maxsteps} steps')
        return optimized

    geom = relax(mol, 'initial', False)
    selected = 'initial'
    verification = None
    if options:
        path = directory/f'{label}.frequencies.json'
        geom, report = verify_minimum(geom, lambda g: sample(g)[:2], relax, path, options, frozen_mm, identity, electronic_anchor)
        selected = report['selected']
        verification = dict(status='verified', report=path.name, selected=selected,
                            repair_rounds=report['repair_rounds'])
    trace = json.loads(trace_path(selected).read_text())
    if options:
        _write_result(directory/f'{label}.trace.json', trace)
    return geom, trace, verification
