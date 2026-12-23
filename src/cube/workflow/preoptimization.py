"""Isolate xTB/Fortran from the parent CUDA process. Only coordinates and a
geomeTRIC quasi-Newton Hessian may enter the subsequent target optimization.
"""
from dataclasses import asdict
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from cube._files import file_hash, fingerprint, write_result
from . import hessian_transfer, xtb_engine
from .resources import THREAD_VARS


def options(settings, embedding):
    method = settings.get('preopt-method', 'off')
    if method == 'off':
        return None
    if method != 'gfn2-xtb':
        raise ValueError('unsupported preopt-method')
    opts = dict(method=method, hessian=settings.get('preopt-hessian', True),
                maxsteps=settings.get('preopt-maxsteps', 100), accuracy=settings.get('preopt-accuracy', .001),
                max_cycle=settings.get('preopt-max-cycle', 300),
                threads=settings.get('preopt-threads', settings.get('threads', 4)),
                backend=xtb_engine.backend(), geometric=metadata.version('geometric'),
                implementation_sha256=file_hash(__file__), engine_sha256=file_hash(xtb_engine.__file__))
    if settings.get('preopt-reproject', False):
        if not opts['hessian']:
            raise ValueError('preopt-reproject requires preopt-hessian')
        opts.update(reproject=True, projection_sha256=file_hash(hessian_transfer.__file__))
    if embedding is not None:
        opts.update(embedding_fingerprint=embedding.fingerprint, mm_elements_sha256=fingerprint(embedding.elements),
                    mm_hardness='element' if embedding.elements else 'hydrogen',
                    qm_mm_vdw_included=embedding.vdw is not None)
    return opts


def _worker(request, work):
    from pyscf import gto, lib
    from pyscf.geomopt import as_pyscf_method, geometric_solver
    from .embedding import FrozenMM
    from .lj import LennardJones

    params = request['options']
    atoms = request['atoms']
    environment = request['environment']
    embedding = None
    if environment is not None:
        if environment['vdw'] is not None:
            environment['vdw'] = LennardJones(**environment['vdw'])
        embedding = FrozenMM(**environment)
        if (embedding.fingerprint != params['embedding_fingerprint']
                or fingerprint(embedding.elements) != params['mm_elements_sha256']):
            raise RuntimeError('MM environment changed before xTB preoptimization')
    lib.num_threads(params['threads'])
    # The PySCF Mole provides a coordinate container for geomeTRIC only.
    mol = gto.M(atom=atoms, basis=request['basis'], charge=request['charge'], spin=request['spin'],
                unit='Angstrom', verbose=0)
    sample = xtb_engine.evaluator([s for s, _ in atoms], mol.charge, mol.spin, embedding, params)
    trace = []
    last = None

    def evaluate(geom):
        nonlocal last
        energy, gradient, cycles, lj = sample(geom.atom_coords())
        if params.get('reproject'):
            last = geom.atom_coords().copy(), gradient.copy()
        trace.append(dict(evaluation=len(trace)+1, scc_cycles=cycles, energy_hartree=energy,
                          qm_mm_vdw_energy_hartree=lj, gradient_rms=float(np.sqrt(np.mean(gradient**2))),
                          gradient_max=float(np.abs(gradient).max())))
        print('GFN2-xTB', trace[-1], flush=True)
        return energy, gradient

    kwargs = {'subfrctor': 0} if embedding is not None else {}
    if params['hessian']:
        kwargs['write_cart_hess'] = str(work/'hessian.dat')
    converged, optimized = geometric_solver.kernel(as_pyscf_method(mol, evaluate), maxsteps=params['maxsteps'],
                                                    assert_convergence=True, **kwargs)
    if not converged or not trace:
        raise RuntimeError(f"GFN2-xTB preoptimization did not converge in {params['maxsteps']} steps")
    result = dict(coordinates_angstrom=optimized.atom_coords(unit='Angstrom').tolist(), trace=trace)
    if last is not None:
        if not np.allclose(last[0], optimized.atom_coords(), rtol=0, atol=1.e-8):
            raise RuntimeError('xTB gradient and preoptimized geometry differ')
        result['final_gradient_hartree_per_bohr'] = last[1].tolist()
    write_result(work/'result.json', result)


def _hessian(path, count):
    matrix = np.loadtxt(path, ndmin=2)
    if (matrix.shape != (3*count, 3*count) or not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.T, atol=1.e-6, rtol=0)):
        raise ValueError(f'invalid xTB approximate Hessian: {path}')
    return (matrix+matrix.T)*.5


def preoptimize(atoms, basis, charge, spin, directory, label, options, embedding, resume):
    """Return starting geometry, optional Cartesian curvature and a separate stage report."""
    from .dimers import xyz_text

    key = fingerprint(dict(atoms=atoms, basis=basis, charge=charge, spin=spin, options=options))
    prefix = f'{label}.preopt'
    report = directory/f'{prefix}.json'
    xyz = directory/f'{prefix}.xyz'
    log = directory/f'{prefix}.log'
    hess = directory/f'{prefix}.hessian.dat'
    files = [xyz, log] + ([hess] if options['hessian'] else [])
    if report.exists():
        old = json.loads(report.read_text())
        if not resume or old['fingerprint'] != key:
            raise ValueError(f'{label} preoptimization inputs changed; choose a different output directory')
        if old['status'] == 'completed':
            # During a partial restart the target optimization may not yet
            # have recorded a digest for this report. Check it independently.
            if old.pop('report_sha256', None) != fingerprint(old):
                raise ValueError(f'cannot resume changed {label} preoptimization report')
            if any(not p.is_file() or file_hash(p) != old['output_sha256'][p.name] for p in files):
                raise ValueError(f'cannot resume changed/missing {label} preoptimization output')
            return old['atoms'], _hessian(hess, len(atoms)) if options['hessian'] else None, old['optimization']
    record = dict(status='running', fingerprint=key, charge=charge, spin_2s=spin, settings=options)
    write_result(report, record)
    started = time.monotonic()
    try:
        # Set the Fortran buffering policy before loading any native libraries,
        # so every SCC can be checked in full before geomeTRIC accepts its forces.
        env = dict(os.environ, GFORTRAN_UNBUFFERED_ALL='1', CUDA_VISIBLE_DEVICES='')
        env.update(dict.fromkeys((*THREAD_VARS, 'OMP_THREAD_LIMIT'), str(options['threads'])))
        env.setdefault('OMP_STACKSIZE', '64M')
        env['PYTHONPATH'] = os.pathsep.join([str(Path(__file__).resolve().parents[2]), env.get('PYTHONPATH', '')])
        payload = dict(atoms=atoms, charge=charge, spin=spin, basis=basis, options=options,
                       environment=asdict(embedding) if embedding is not None else None)
        with tempfile.TemporaryDirectory(prefix='cube-preopt-') as tmp:
            work = Path(tmp)
            with log.open('w') as stream:
                run = subprocess.run([sys.executable, '-m', 'cube.workflow.preoptimization'], cwd=work, env=env,
                                     input=json.dumps(payload, allow_nan=False), text=True,
                                     stdout=stream, stderr=subprocess.STDOUT)
            if run.returncode:
                tail = log.read_text(errors='replace').strip().splitlines()
                detail = tail[-1] if tail else f'worker exit {run.returncode}'
                raise RuntimeError(f'{label} GFN2-xTB preoptimization failed: {detail} (see {log})')
            data = json.loads((work/'result.json').read_text())
            pos = np.asarray(data['coordinates_angstrom'])
            if pos.shape != (len(atoms), 3) or not np.isfinite(pos).all():
                raise RuntimeError('invalid xTB preoptimized coordinates')
            matrix = None
            if options['hessian']:
                matrix = _hessian(work/'hessian.dat', len(atoms))
                np.savetxt(hess, matrix, fmt='%.12e')
        symbols = [s for s, _ in atoms]
        xyz.write_text(xyz_text(symbols, pos, f'{label} GFN2-xTB preoptimization'))
        coords = list(zip(symbols, pos.tolist(), strict=True))
        summary = dict(method=options['method'], converged=True, evaluations=len(data['trace']),
                       scc_cycles=sum(v['scc_cycles'] for v in data['trace']),
                       elapsed_seconds=time.monotonic()-started, report=report.name,
                       initial_hessian=hess.name if matrix is not None else None)
        if options.get('reproject'):
            summary['final_gradient_hartree_per_bohr'] = data['final_gradient_hartree_per_bohr']
        record.update(status='completed', optimization=summary, atoms=coords, trace=data['trace'],
                      output_sha256={p.name: file_hash(p) for p in files})
        record['report_sha256'] = fingerprint(record)
        write_result(report, record)
        return coords, matrix, summary
    except Exception as exc:
        write_result(report, {**record, 'status': 'failed', 'error': str(exc)})
        raise


if __name__ == '__main__':
    _worker(json.load(sys.stdin), Path.cwd())
