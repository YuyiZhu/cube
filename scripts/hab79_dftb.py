"""One FO-DFTB variant per run. See docs/site/transfer-methods.md."""
import argparse
import csv
from pathlib import Path

import numpy as np
import scine_sparrow  # Register the calculator modules.
import scine_utilities as su

from cube.quantum.config import canonical
from cube.quantum.geometry import read_xyz
from cube.quantum.semiempirical import evaluate
from validate_hab79_ttf import dimer


MODELS = {'fo_dftb': ('DFTB0', 'mio-1-1'), 'scc_dftb': ('DFTB2', 'mio-1-1'),
          'dftb3': ('DFTB3', '3ob-3-1')}


def orbitals(atoms, method):
    engine, params = MODELS[method]
    calc = su.core.get_calculator(engine, 'Sparrow')
    calc.settings['method_parameters'] = params
    if engine != 'DFTB0':
        calc.settings['self_consistence_criterion'] = 1e-10
        calc.settings['density_rmsd_criterion'] = 1e-8
    elements, points = zip(*atoms)
    calc.structure = su.AtomCollection([su.ElementInfo.element_from_symbol(el) for el in elements],
                                       np.asarray(points)*su.BOHR_PER_ANGSTROM)
    calc.set_required_properties([su.Property.OverlapMatrix, su.Property.CoefficientMatrix,
                                  su.Property.OrbitalEnergies, su.Property.ElectronicOccupation])
    result = calc.calculate()
    if not result.successful_calculation or calc.settings['method_parameters'] != params:
        raise RuntimeError(f'{engine} failed using {params}')
    s = result.overlap_matrix
    c = result.coefficient_matrix.restricted_matrix
    e = np.asarray(result.orbital_energies.restricted_energies)
    n = result.electronic_occupation.n_occupied_restricted_orbitals
    if c.shape != s.shape or not np.allclose(c.T@s@c, np.eye(len(s)), atol=1e-7, rtol=0):
        raise ValueError('complete orthonormal restricted MOs required')
    return s, c, e, n


def run(atoms, carrier, method):
    half = len(atoms)//2
    a, b = atoms[:half], atoms[half:]
    if [x[0] for x in a] != [x[0] for x in b] or carrier not in ('hole', 'electron'):
        raise ValueError('expected a HOMO or LUMO channel on an ordered homodimer')
    s, c, e, n = orbitals(atoms, method)
    sc = s@c
    h = (sc*e) @ sc.T
    monomers = [orbitals(part, method) for part in (a,b)]
    if n != sum(m[3] for m in monomers):
        raise ValueError('occupation mismatch')
    k = len(monomers[0][0])
    payload = dict(overlap=s, energy_unit='hartree')
    for label, group, (sm, cm, em, occ) in zip('ab', (slice(0,k), slice(k,None)), monomers):
        np.testing.assert_allclose(s[group, group], sm, atol=1e-8, rtol=0)
        orbital = occ-1 if carrier == 'hole' else occ
        if np.count_nonzero(abs(em-em[orbital]) < 1e-8) != 1:
            raise ValueError('degenerate frontier requires explicit state resolution')
        if method == 'fo_dftb':
            np.testing.assert_allclose(h[group, group], ((sm@cm)*em) @ (sm@cm).T, atol=1e-7, rtol=0)
            payload['orbital_'+label] = orbital + 1
        else:
            payload['coefficients_'+label] = cm[:, orbital]
    if method == 'fo_dftb':
        payload.update(h0=h, electronic_model='dftb1',
                       ao_a=list(range(1,k+1)), ao_b=list(range(k+1,len(s)+1)))
    else:
        payload.update(hamiltonian=h, converged=True)
    return evaluate(method, payload)['scalar_magnitude_mev']


def records(args):
    if args.ttf:
        for distance in (3.5, 4., 4.5, 5.):
            yield f'TTF-{distance}', dimer(args.ttf, distance), 'hole', (249.2 if distance == 4 else None)
    else:
        with args.index.open(newline='') as stream:
            for row in csv.DictReader(stream):
                yield (row['id'], read_xyz(args.index.parent/row['xyz']), row['carrier'],
                       float(row['reference_meV']) if row['reference_meV'] else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--ttf', type=Path)
    source.add_argument('--index', type=Path)
    parser.add_argument('method', type=canonical, choices=MODELS)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    seen, failed = set(), 0
    with args.output.open('x', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['id','carrier','method','parameters','abs_meV','reference_meV','delta_meV','error'])
        for key, atoms, carrier, ref in records(args):
            if (key,carrier) in seen or ref is not None and (not np.isfinite(ref) or ref < 0):
                raise ValueError(f'check case or reference for {key}')
            seen.add((key,carrier))
            try:
                value = run(atoms, carrier, args.method)
                fields = [value, ref, value-ref if ref is not None else None, '']
            except (ValueError, RuntimeError, AssertionError) as exc:
                fields = [None, ref, None, str(exc)]
                failed += 1
            writer.writerow([key, carrier, args.method, MODELS[args.method][1], *fields])
            out.flush()
    if failed or not seen:
        raise SystemExit(f'{failed} failed cases out of {len(seen)}')


if __name__ == '__main__':
    main()
