"""GFN2-xTB energies and analytic gradients in atomic units, for preoptimization only."""
from functools import lru_cache
from importlib import metadata, util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from cube._files import file_hash


@lru_cache(maxsize=1)
def _binding_available():
    # Check actual linkage (including the Fortran runtime) in isolation. The
    # parent may already have different OpenMP/BLAS libraries loaded by PySCF.
    check = subprocess.run([sys.executable, '-c', 'from xtb.interface import Calculator, Param'],
                           env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'),
                           capture_output=True, text=True)
    return check.returncode == 0


def backend():
    """Prefer the binding shipped in the Linux ELF. Other Python versions can use xtb on PATH."""
    installed = util.find_spec('xtb') is not None
    if installed and _binding_available():
        return {'name': 'xtb-python', 'version': metadata.version('xtb')}
    if exe := shutil.which('xtb'):
        return {'name': 'xtb', 'path': str(Path(exe).resolve()), 'sha256': file_hash(exe)}
    detail = 'xtb-python could not be loaded' if installed else 'xtb-python is missing'
    raise ImportError(f'GFN2-xTB preoptimization: {detail}. Rebuild with scripts/install.sh '
                      'on Linux x86_64 or provide an xtb executable on PATH')


def _binding(z, xyz, charge, spin, mm, options, log):
    from xtb.interface import Calculator, Param

    calc = Calculator(Param.GFN2xTB, z, xyz, charge=float(charge), uhf=spin)
    calc.set_verbosity('full')
    calc.set_output(str(log))
    try:
        calc.set_accuracy(options['accuracy'])
        calc.set_max_iterations(options['max_cycle'])
        calc.set_electronic_temperature(300.)
        if mm is not None:
            calc.set_external_charges(*mm)
        result = calc.singlepoint()
        if abs(float(result.get_charges().sum()) - charge) > 1.e-5:
            raise RuntimeError('xTB returned inconsistent QM charge')
        return float(result.get_energy()), result.get_gradient()
    finally:
        calc.release_output()


def _command(z, xyz, charge, spin, mm, options, log):
    """One step in a private scratch directory, without implicitly restarting an old SCC."""
    from pyscf.data.elements import ELEMENTS

    root = log.parent
    (root/'coord').write_text('$coord\n' + ''.join(
        f'{x:.16g} {y:.16g} {w:.16g} {ELEMENTS[i]}\n' for i, (x,y,w) in zip(z, xyz, strict=True)) + '$end\n')
    control = f"$scc\n maxiterations={options['max_cycle']}\n"
    if mm is not None:
        numbers, q, centers = mm
        (root/'charges').write_text(f'{len(q)}\n' + ''.join(
            f'{v:.16g} {x:.16g} {y:.16g} {w:.16g} {ELEMENTS[i]}\n'
            for i,v,(x,y,w) in zip(numbers,q,centers,strict=True)))
        control += '$embedding\n input=charges\n'
    (root/'xcontrol').write_text(control + '$end\n')
    cmd = [options['backend']['path'], 'coord', '--gfn', '2', '--grad', '--norestart', '--etemp', '300',
           '--chrg', str(charge), '--uhf', str(spin), '--acc', str(options['accuracy']), '--input', 'xcontrol']
    with log.open('w') as stream:
        run = subprocess.run(cmd, cwd=root, stdout=stream, stderr=subprocess.STDOUT)
    if run.returncode or not (root/'coord.engrad').exists():
        raise RuntimeError(f'xTB gradient failed: {log.read_text(errors="replace")[-900:]}')
    rows = [line.strip() for line in (root/'coord.engrad').read_text().splitlines()
            if line.strip() and not line.lstrip().startswith('#')]
    if int(rows[0]) != len(z) or len(rows) != 2 + len(z)*4:
        raise RuntimeError('malformed xTB engrad file')
    centers = np.array([line.split() for line in rows[2+len(z)*3:]], dtype=float)
    if not np.array_equal(centers[:,0], z) or not np.allclose(centers[:,1:], xyz, atol=1e-6, rtol=0):
        raise RuntimeError('xTB returned a gradient for a different geometry')
    return float(rows[1]), np.asarray(rows[2:2+len(z)*3],dtype=float).reshape(-1,3)


def _atomic_numbers(symbols):
    from pyscf import gto
    z = np.asarray([gto.charge(s) for s in symbols], dtype=np.int32)
    if np.any((z < 1) | (z > 86)):
        raise ValueError('GFN2-xTB requires elements H through Rn')
    return z


def evaluator(symbols, charge, spin, embedding, options):
    """Return a callable of QM positions in bohr. MM sites never follow QM displacement."""
    from pyscf.lib import param
    from scipy.spatial.transform import Rotation

    z = _atomic_numbers(symbols)
    electrons = int(z.sum()) - charge
    if electrons < 1 or spin < 0 or electrons < spin or (electrons-spin) % 2:
        raise ValueError('incompatible electron count and spin for xTB preoptimization')
    # A shared rigid rotation avoids coincident Cartesian components in rounded
    # MD frames (grimme-lab/xtb#986). Rotate the gradient back before adding LJ.
    rotation = Rotation.from_rotvec([0.4217, -0.7361, 1.2387]).as_matrix()
    mm = None
    if embedding is not None:
        q = np.asarray(embedding.charges_e)
        numbers = _atomic_numbers(embedding.elements or ('H',)*len(q))
        mm = numbers, q, (np.asarray(embedding.coordinates_angstrom)/param.BOHR) @ rotation.T
    engine = _binding if options['backend']['name'] == 'xtb-python' else _command

    def sample(positions):
        if embedding is not None:
            atoms = list(zip(symbols, positions*param.BOHR, strict=True))
            embedding.validate_qm(atoms)
        with tempfile.TemporaryDirectory(prefix='xtb-') as tmp:
            log = Path(tmp)/'scc.log'
            energy, rotated = engine(z, positions @ rotation.T, charge, spin, mm, options, log)
            output = log.read_text(errors='replace')
        converged = re.search(r'convergence criteria satisfied after\s+(\d+)\s+iteration', output, re.I)
        if not converged or int(converged[1]) > options['max_cycle']:
            raise RuntimeError(f'xTB SCC convergence not confirmed: {output[-500:]}')
        if mm is not None:
            count = re.search(r'# point charges\s+(\d+)', output)
            if not count or int(count[1]) != len(q):
                raise RuntimeError('xTB external charge field missing or incomplete')
        grad = rotated @ rotation
        lj = 0.
        if embedding is not None:
            lj, lj_grad = embedding.classical(atoms)
            grad += lj_grad
        if not np.isfinite(energy+lj) or grad.shape != positions.shape or not np.isfinite(grad).all():
            raise RuntimeError('invalid xTB energy or gradient')
        return energy+lj, grad, int(converged[1]), lj

    return sample
