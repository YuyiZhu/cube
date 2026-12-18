"""POD variants tested against independent matrix transformations."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


QUANTUM = find_spec('pyscf') and find_spec('scipy')
if QUANTUM:
    import numpy as np
    from pyscf import gto, lib, scf
    from pyscf.data.nist import HARTREE2EV
    from scipy.linalg import eigh, fractional_matrix_power

    from cube.quantum.config import SCFConfig
    from cube.quantum.geometry import read_xyz
    from cube.quantum.pod2 import project, project_many


def separate(*args, methods, **kwargs):
    return {method: project(*args, method=method, **kwargs) for method in methods}


VARIANTS = ('pod', 'pod2', 'pod2l', 'pod2gs')


@unittest.skipUnless(QUANTUM, 'quantum extra required')
class PodVariants(unittest.TestCase):
    def test_asymmetric_gram_schmidt_preserves_the_first_orbital(self):
        # A single AO per atom gives known, unequal local orbital energies.
        mol = gto.M(atom='He 0 0 0; He 2 0 0', basis='sto-3g', verbose=0)
        f = np.array([[-.5, -.11], [-.11, -.3]])
        s = np.array([[1., .25], [.25, 1.]])
        gs = []
        for a, b in [(0, 1), (1, 0)]:
            args = (mol, ([a], [b]), f, s, ['hole'], SCFConfig(), None, np)
            results = separate(*args, methods=VARIANTS)
            self.assertEqual(results['pod2'], project(*args))
            self.assertEqual(results['pod2l'], results['pod2'])
            left, right = np.eye(2)[[a, b]]
            right -= (left @ s @ right)*left
            right /= np.sqrt(right @ s @ right)
            expected = left @ f @ right
            trial = results['pod2gs']['hole']
            self.assertEqual(trial['orthogonalization'], 'pairwise_gram_schmidt_keep_a')
            self.assertAlmostEqual(trial['coupling_ev'][0][0], expected*HARTREE2EV)
            self.assertEqual(trial['raw_hamiltonian_hartree'], [[-.11]])
            gs.append(trial['scalar_magnitude_ev'])
            for method in VARIANTS:
                shifted = project(mol, ([a], [b]), f + .37*s, s, ['hole'], SCFConfig(),
                                  None, np, method=method)
                self.assertAlmostEqual(shifted['hole']['coupling_ev'][0][0],
                                       results[method]['hole']['coupling_ev'][0][0])
        self.assertNotAlmostEqual(gs[0], gs[1])

    def test_bridge_in_global_lowdin_and_reordered_aos(self):
        mol = gto.M(atom='H 0 0 0; H 1 0 0; He 1 1 0; H 0 0 .8; H 1 0 .8',
                    basis='sto-3g', verbose=0)
        a, b = [0, 3], [1, 4]
        s = mol.intor('int1e_ovlp')
        f = scf.hf.get_hcore(mol)
        # The He basis is included in the full symmetric orthogonalization.
        x = fractional_matrix_power(s, -.5)
        transformed = x.T @ f @ x
        _, left = eigh(transformed[np.ix_(a, a)])
        _, right = eigh(transformed[np.ix_(b, b)])
        expected = left.T @ transformed[np.ix_(a, b)] @ right
        order = [3, 4, 0, 2, 1]
        shuffled = np.ix_(order, order)
        args = (['hole', 'electron'], SCFConfig(), None, np)
        ref = separate(mol, (a, b), f, s, *args, methods=VARIANTS)
        permuted = separate(mol, (a, b), f[shuffled], s[shuffled], *args,
                                ao_order=order, methods=VARIANTS)
        for i, carrier in enumerate(('hole', 'electron')):
            r = ref['pod'][carrier]
            self.assertEqual(r['pair_overlap'], [[0.]])
            self.assertAlmostEqual(r['scalar_magnitude_ev'], abs(expected[i, i])*HARTREE2EV, places=10)
            for method in VARIANTS:
                self.assertAlmostEqual(ref[method][carrier]['scalar_magnitude_ev'],
                                       permuted[method][carrier]['scalar_magnitude_ev'], places=10)

    def test_ethene_dimer(self):
        from cube.quantum.checkpoints import calculate_from_checkpoints, save_transfer_checkpoint
        from cube.quantum.control import load_control

        xyz = Path(__file__).resolve().parents[1]/'examples/surface-hopping/ethene-dimer.xyz'
        with lib.with_omp_threads(1):
            mol = gto.M(atom=read_xyz(xyz), basis='sto-3g', verbose=0)
            mf = scf.RHF(mol).run(conv_tol=1e-12)
            self.assertTrue(mf.converged)
            s, f = mf.get_ovlp(), mf.get_fock(dm=mf.make_rdm1())
        groups = (list(range(6)), list(range(6, 12)))
        args = (mol, groups, f, s, ['hole', 'electron'], SCFConfig())
        result = separate(*args, None, np, methods=VARIANTS)
        with TemporaryDirectory() as directory, lib.with_omp_threads(1):
            root = Path(directory)
            save_transfer_checkpoint(mf, root/'ethene.chk')
            inp = root/'transfer.toml'
            inp.write_text('schema_version=1\n[input]\ndimer="ethene.chk"\n'
                           '[calculation]\nmethods=["POD","POD2","POD2L","POD2GS"]\nthreads=1\n'
                           '[fragments]\na_atoms="1-6"\nb_atoms="7-12"\n[output]\nfile="result.json"\n')
            with self.assertRaisesRegex(ValueError, "exactly one"):
                load_control(inp)
            with self.assertRaisesRegex(ValueError, "exactly one"):
                project_many(*args, None, np, methods=VARIANTS)
            original = inp.read_text()
            for method in VARIANTS:
                inp.write_text(original.replace('["POD","POD2","POD2L","POD2GS"]', f'["{method}"]'))
                report = calculate_from_checkpoints(load_control(inp))
                self.assertFalse(report['scf_executed'])
                for carrier in ('hole', 'electron'):
                    self.assertAlmostEqual(
                        report['results'][carrier]['methods'][method]['scalar_magnitude_ev'],
                        result[method][carrier]['scalar_magnitude_ev'], places=9)
        a, b = slice(0, 14), slice(14, 28)
        ca = eigh(f[a, a], s[a, a])[1]
        cb = eigh(f[b, b], s[b, b])[1]
        for i, carrier in [(7, 'hole'), (8, 'electron')]:
            c = np.zeros((28, 2))
            c[a, 0], c[b, 1] = ca[:, i], cb[:, i]
            x = fractional_matrix_power(c.T @ s @ c, -.5)
            cfgs = c.copy()
            cfgs[:, 1] -= (c[:, 0] @ s @ c[:, 1])*c[:, 0]
            cfgs[:, 1] /= np.sqrt(cfgs[:, 1] @ s @ cfgs[:, 1])
            for method, pair in [('pod2l', c @ x), ('pod2gs', cfgs)]:
                expected = abs((pair.T @ f @ pair)[0, 1])*HARTREE2EV
                self.assertAlmostEqual(result[method][carrier]['scalar_magnitude_ev'], expected, places=10)
        # Multi-orbital matrices must remain matrices rather than a selected scalar.
        selection = {'hole': ([6, 7], [7]), 'electron': ([8], [8, 9])}
        blocks = separate(*args, selection, np, methods=VARIANTS)
        for method in VARIANTS:
            for carrier, shape in [('hole', (2, 1)), ('electron', (1, 2))]:
                block = blocks[method][carrier]
                self.assertIsNone(block['scalar_magnitude_ev'])
                self.assertEqual(np.shape(block['coupling_ev']), shape)
                self.assertAlmostEqual(abs(block['coupling_ev'][-1][0]),
                                       result[method][carrier]['scalar_magnitude_ev'])

    def test_singular_pair_and_bad_ao_order(self):
        mol = gto.M(atom='He 0 0 0; He 2 0 0', basis='sto-3g', verbose=0)
        args = (mol, ([0], [1]), np.eye(2), np.ones((2, 2)), ['hole'], SCFConfig(), None, np)
        for method in VARIANTS:
            with self.assertRaisesRegex(ValueError, 'singular'):
                project(*args, method=method)
        with self.assertRaisesRegex(ValueError, 'permutation'):
            project(*args, ao_order=[1, 1])
