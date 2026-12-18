"""Single-method TTF scan with reusable neutral PySCF checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import gto, lib, scf

from cube.quantum.config import METHODS, SCFConfig, canonical
from cube.quantum.transfer import _evaluate_transfer, fo_density
from validate_hab79_ttf import dimer


def model(xc):
    return dict(basis='gth-dzvp', pseudo='gth-pbe') if xc == 'pbe' else dict(basis='6-311g(d)')


def scf_case(atoms, args, mono=None):
    spec = dict(atoms=[(s, list(map(float, r))) for s, r in atoms], xc=args.xc,
                grid=1, tol=1e-9, auxbasis='def2-universal-jkfit', **model(args.xc))
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    chk = args.cache / (key + '.chk')
    meta = chk.with_suffix('.json')
    mol = gto.M(atom=atoms, verbose=0, max_memory=3500, unit='Angstrom', **model(args.xc))
    mf = mol.RKS(xc=args.xc).density_fit(auxbasis=spec['auxbasis'])
    mf.grids.level, mf.conv_tol = spec['grid'], spec['tol']
    mf.max_cycle = 80
    if meta.exists():
        record = json.loads(meta.read_text())
        if not record['converged'] or record['sha256'] != hashlib.sha256(chk.read_bytes()).hexdigest():
            raise ValueError('invalid checkpoint cache')
        saved, data = scf.chkfile.load_scf(str(chk))
        if saved.basis != mol.basis or saved.pseudo != mol.pseudo or saved.nelectron != mol.nelectron:
            raise ValueError('basis or electron count mismatch')
        np.testing.assert_allclose(saved.atom_coords(), mol.atom_coords(), rtol=0, atol=1e-9)
        mf.mo_coeff, mf.mo_occ = data['mo_coeff'], data['mo_occ']
        mf.mo_energy, mf.e_tot = data['mo_energy'], data['e_tot']
    else:
        mf.chkfile = str(chk)
        mf.kernel(dm0=None if mono is None else np.kron(np.eye(2), mono.make_rdm1()))
        if not mf.converged:
            raise RuntimeError('SCF failed to converge')
        record = dict(converged=True, sha256=hashlib.sha256(chk.read_bytes()).hexdigest())
        meta.write_text(json.dumps(record))
    s = mf.get_ovlp()
    c = mf.mo_coeff
    np.testing.assert_allclose(c.T @ s @ c, np.eye(len(s)), rtol=0, atol=1e-7)
    return mf, dict(energy_hartree=float(mf.e_tot), **record)


def calculate(args):
    started = perf_counter()
    atoms = dimer(args.monomer, args.distance)
    a, b = atoms[:14], atoms[14:]
    # Restricted to two identical fragments related by a pure translation.
    mono, mono_info = scf_case(a, args)
    pair, pair_info = scf_case(atoms, args, mono)
    s = pair.get_ovlp()
    n = mono.mol.nao_nr()
    for off in (0, n):
        np.testing.assert_allclose(s[off:off+n, off:off+n], mono.get_ovlp(), atol=1e-9, rtol=0)
    method = args.method
    if method in ('fo_dft', 'frozen_density'):
        dm = (fo_density(mono, mono, s, np) if method == 'fo_dft'
              else np.kron(np.eye(2), mono.make_rdm1()))
        operators = {method: pair.get_fock(dm=dm)}
    else:
        sc = s @ pair.mo_coeff
        operators = {'dipro': (sc * pair.mo_energy) @ sc.T}
    config = SCFConfig(xc=args.xc, basis=model(args.xc)['basis'], grid_level=1, conv_tol=1e-9,
                       threads=args.threads, max_memory_mb=3500, max_cycle=80)
    result = _evaluate_transfer(mono, mono, pair, operators, s, config=config, methods=(method,),
        carriers=('hole',), assume_equivalent=True, orbital_indices=None, xp=np,
        scf_records=dict(monomer=mono_info, dimer=pair_info), timings={}, started=started,
        device=None, gpu_runtime=None, a=[(e, r.tolist()) for e,r in a], b=[(e, r.tolist()) for e,r in b])
    result.update(distance_angstrom=args.distance, pseudo=model(args.xc).get('pseudo'),
                  operator_source='new_fock' if method in ('fo_dft','frozen_density') else 'MO_eigenoperator')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('monomer', type=Path)
    parser.add_argument('method', type=canonical, choices=[m for m in METHODS if m != 'moo'])
    parser.add_argument('--xc', choices=['pbe', 'b3lyp'], required=True)
    parser.add_argument('--distance', type=float, choices=[3.5, 4., 4.5, 5.], default=4.)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.threads < 1:
        parser.error('choose a new output and positive thread count')
    lib.num_threads(args.threads)
    args.cache.mkdir(exist_ok=True, parents=True)
    result = calculate(args)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
    if result['status'] != 'completed':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
