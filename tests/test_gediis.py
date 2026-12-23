"""TRIC/GEDIIS selection, energy interpolation, step acceptance and restart."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cube.workflow.control import load_input


QC = all(find_spec(name) for name in ('geometric', 'pyscf', 'numpy', 'scipy'))
WATER = [('O', (0., 0., 0.)), ('H', (.72, .66, 0.)), ('H', (-.79, .63, 0.))]


def control(root, extra):
    (root/'water.xyz').write_text('3\nwater\nO 0 0 0\nH .72 .66 0\nH -.79 .63 0\n')
    path = root/'input'
    path.write_text(f'$reorganization-energy\ndo = 1\nxyz = water.xyz\n{extra}\n$end\n')
    return load_input(path).sections['reorganization-energy']


class Controls(unittest.TestCase):
    def test_defaults_and_restrictions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(control(root, ''), control(root, 'optimizer = TRIC'))
            prefix = 'optimizer = TRIC-GEDIIS\n'
            opts = control(root, prefix + 'preopt-method = gfn2-xtb\npreopt-reproject = true')
            self.assertEqual((opts['optimizer'], opts['gediis-history']), ('tric-gediis', 6))
            self.assertTrue(opts['preopt-hessian'] and opts['preopt-reproject'])
            for value in (2, 8):
                self.assertEqual(control(root, prefix + f'gediis-history = {value}')['gediis-history'], value)
            for case in ('optimizer = guess', 'gediis-history = 4', prefix + 'gediis-history = 1',
                         prefix + 'gediis-history = 9', prefix + 'gediis-history = 3.5',
                         prefix + 'state-a = S0\nstate-b = S1\nauxbasis = none',
                         prefix + 'energy-source = external'):
                with self.subTest(case=case), self.assertRaisesRegex(ValueError, 'optimizer|gediis'):
                    control(root, case)


@unittest.skipUnless(QC, 'requires the workflow extra')
class Interpolation(unittest.TestCase):
    def test_weights_on_faces_and_singular_histories(self):
        import numpy as np
        from cube.workflow.gediis import coefficients
        # For c=(t,1-t), minimize 0.5*t - t*(1-t). The stationary point is 1/4.
        for offset in (0., -1.e5):
            c = coefficients([offset+.5, offset], [[1.], [0.]], [[1.], [0.]])
            np.testing.assert_allclose(c, [.25, .75], atol=1.e-13)
        # An equilateral triangle with radial gradients has an interior minimum.
        q = np.array([[1., 0.], [-.5, np.sqrt(.75)], [-.5, -np.sqrt(.75)]])
        np.testing.assert_allclose(coefficients([1., 1., 1.], q, q), np.full(3, 1/3))
        c = coefficients([0., 0., 20.], [[0.], [1.], [3.]], [[0.], [1.], [3.]])
        np.testing.assert_allclose(c, [.5, .5, 0.])
        np.testing.assert_array_equal(coefficients([0., 0.], [[0.], [0.]], [[0.], [0.]]), [0., 1.])
        np.testing.assert_array_equal(coefficients([0., .1], [[0.], [1.]], [[0.], [-1.]]), [1., 0.])
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            coefficients([np.nan, 1.], [[0.], [1.]], [[0.], [1.]])

    def test_mixed_proposals_and_no_extra_gradients(self):
        import numpy as np
        from pyscf import gto
        from pyscf.geomopt import as_pyscf_method
        from cube.workflow.gediis import Driver
        from cube.workflow.minimum_modes import optimize_with_checks
        # An anisotropic smooth Cartesian well with a fixed external reference.
        # This tests translations, rotations and internal modes simultaneously.
        mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
        initial = mol.atom_coords()
        ref = initial + np.random.default_rng(6).normal(size=(3, 3))*.10
        weights = np.geomspace(.04, .56, 9).reshape(3, 3)
        sampled = []

        def evaluate(g):
            d = g.atom_coords() - ref
            e = np.sum(weights*(.5*d**2 + .25*d**4))
            sampled.append(e)
            return e, weights*(d + d**3), {'energy': e}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            driver = Driver(6, root/'state.gediis.json')
            end, trace, _ = optimize_with_checks(mol, evaluate, root, 'state', 60, True, None, 'id',
                                                 initial_hessian=.2*np.eye(9), driver=driver)
            summary = driver.summary()
            self.assertEqual(len(sampled), len(trace))
            self.assertEqual(len(trace), summary['steps'] + 1)
            self.assertGreater(summary['accepted_mixed_steps'], 0)
            np.testing.assert_allclose(end.atom_coords(), ref, atol=4.e-3)
            np.testing.assert_array_equal(initial, mol.atom_coords())
            report = json.loads((root/summary['report']).read_text())['initial']
            self.assertTrue(report['converged'])
            self.assertEqual((report['initial_hessian'], report['subfrctor']), ('provided', 0))
            for step in report['steps']:
                if step['method'] == 'gediis':
                    self.assertLessEqual(len(step['weights']), 6)
                    self.assertAlmostEqual(sum(step['weights']), 1.)
                    self.assertGreaterEqual(min(step['weights']), 0.)
                    self.assertLess(step['predicted_delta_hartree'], 0.)
                    self.assertLessEqual(step['step_angstrom'], step['trust_angstrom'])
            method = as_pyscf_method(mol, lambda g: evaluate(g)[:2])
            ok, _ = driver.relax(method, 'restart', 1, subfrctor=0)
            self.assertFalse(ok)
            self.assertEqual(driver.runs['restart']['initial_hessian'], 'default')
            self.assertEqual(driver.runs['restart']['steps'][0]['reason'], 'no_tric_history')

    def test_rejected_steps_and_basis_rebuilds_reset_history(self):
        import numpy as np
        from cube.workflow.gediis import GEDIISOptimizer, Optimizer
        solver = GEDIISOptimizer.__new__(GEDIISOptimizer)
        solver.X, solver.E, solver.Eprev = np.ones(2), 1., 0.
        solver.steps = [{}]
        solver.history = [object()]
        with patch.object(Optimizer, 'evaluateStep', side_effect=lambda: setattr(solver, 'X', np.zeros(2))):
            solver.evaluateStep()
        self.assertFalse(solver.steps[-1]['accepted'])
        self.assertFalse(solver.history)
        solver.history.append(object())
        with patch.object(Optimizer, 'rebuild_hessian'):
            solver.rebuild_hessian()
        self.assertFalse(solver.history)

    def test_trust_radius_descent_and_indefinite_hessian(self):
        import numpy as np
        from unittest.mock import Mock
        from cube.workflow.gediis import GEDIISOptimizer, Optimizer, DelocalizedInternalCoordinates
        solver = GEDIISOptimizer.__new__(GEDIISOptimizer)
        solver.IC = Mock(spec=DelocalizedInternalCoordinates)
        solver.IC.bork = False
        solver.IC.calcDiff.side_effect = lambda a, b: a - b
        solver.get_cartesian_norm = np.linalg.norm
        solver.X = np.array([0.])
        solver.G, solver.E = np.array([.5]), 0.
        solver.Iteration, solver.steps = 2, []
        for h, trust, reason in ((2., .1, 'backtransform_or_trust'), (4., .2, 'insufficient_descent'),
                                  (-1., .2, 'numerical_fallback'), (2., .2, None)):
            with self.subTest(h=h, trust=trust):
                solver.H = np.array([[h]])
                solver.trust = trust
                solver.history = [(np.array([1.]), .5, np.array([1.5]))]
                native = np.array([-.25])
                with patch.object(Optimizer, 'optimize_step', return_value=native):
                    proposal = solver.optimize_step()
                self.assertEqual(solver.steps[-1].get('reason'), reason)
                if reason:
                    self.assertIs(proposal, native)
                else:
                    np.testing.assert_allclose(proposal, [-.125])

    def test_restart_identity_covers_optimizer_and_history(self):
        from cube.workflow import reorganization as reorg
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/'task'
            options = control(root, 'optimizer = tric-gediis')
            with patch.object(reorg, '_optimize', side_effect=RuntimeError('stop before QC')) as opt:
                with self.assertRaisesRegex(RuntimeError, 'stop before QC'):
                    reorg.calculate_reorganization(WATER, options, out)
                self.assertEqual(opt.call_args.kwargs['optimizer']['history'], 6)
                for config in ('optimizer = tric', 'optimizer = tric-gediis\ngediis-history = 4'):
                    with self.assertRaisesRegex(ValueError, 'identical inputs'):
                        reorg.calculate_reorganization(WATER, control(root, config), out, resume=True)
                self.assertEqual(opt.call_count, 1)
