"""Transport convergence and conditioning regressions on small periodic graphs."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'install the transport extra')
class TransportDiagnosticsTests(unittest.TestCase):
    def test_zero_signal_and_flat_tail_are_not_convergence(self):
        import numpy as np
        from cube.transport.simulation import analyze

        grid = np.linspace(0., 1e-16, 11)
        paths = np.zeros((16, len(grid), 3))
        ref = {'status': 'completed', 'diffusion_tensor_m2_s': np.diag([1e-7, 0., 0.])}
        for shift in (0., 1e-9):
            paths[0, 1:, 0] = shift
            estimate = analyze(grid, paths, 300., .5, .25, 1, reference=ref)
            self.assertEqual(estimate['status'], 'partial')
            self.assertEqual(estimate['reason'], 'no_diffusion_signal')
            self.assertIsNone(estimate['relative_95ci_norm'])
            self.assertIsNone(estimate['late_window_relative_change'])
            self.assertEqual(estimate['reference_relative_error'], 1.)
            json.dumps(estimate, allow_nan=False)
        bounded = analyze(grid, paths, 300., .5, .25, 0)
        self.assertEqual(bounded['status'], 'completed')
        np.testing.assert_array_equal(bounded['diffusion_tensor_m2_s'], np.zeros((3, 3)))

    def test_same_fit_window_does_not_pass_the_late_window_check(self):
        import numpy as np
        from cube.transport.simulation import analyze

        grid = np.arange(5.)
        paths = np.zeros((4, len(grid), 3))
        paths[:, :, 0] = np.array([-1., 1., -1., 1.])[:, None] * np.sqrt(grid)
        estimate = analyze(grid, paths, 300., .5, .25, 1)
        self.assertEqual(estimate['status'], 'partial')
        self.assertEqual(estimate['reason'], 'insufficient_samples_for_late_window')
        self.assertIsNone(estimate['late_window_relative_change'])
        with_late_window = analyze(grid, paths, 300., .25, .25, 1, reference={'status': 'skipped'})
        self.assertEqual(with_late_window['status'], 'completed')
        self.assertIsNone(with_late_window['reference_relative_error'])

    def test_drift_invariance_and_explicit_leave_one_out(self):
        import numpy as np
        from cube.transport.simulation import analyze

        grid = np.arange(11.)
        paths = np.random.default_rng(9).integers(-8, 9, size=(8, len(grid), 3))
        paths[:, 0] = 0
        # The added translation dwarfs the sample fluctuations even though
        # every coordinate is exactly representable in double precision.
        shifted = paths + grid[None, :, None] * 2.**36
        estimate = analyze(grid, shifted, 300., .5, .25, 1, einstein=False)

        def slope(data):
            cov = np.array([np.cov(frame.T) for frame in data.transpose(1, 0, 2)[5:]])
            return .5 * np.polyfit(grid[5:], cov.reshape(len(cov), -1), 1)[0].reshape(3, 3)

        jack = np.array([slope(np.delete(paths, i, axis=0)) for i in range(len(paths))])
        sem = np.sqrt(len(paths) - 1) * jack.std(axis=0)
        np.testing.assert_allclose(estimate['diffusion_tensor_m2_s'], slope(paths), atol=1e-13)
        np.testing.assert_allclose(estimate['diffusion_tensor_sem_m2_s'], sem, atol=1e-13)
        self.assertNotIn('einstein_mobility_tensor_cm2_Vs', estimate)

    def test_repeated_local_hops_fail_the_exact_reference_check(self):
        from cube.transport.config import normalize
        from cube.transport.runner import run_network

        # Local hops dominate this short observation. Both sampling checks
        # can pass even though the weak periodic link sets the true D.
        data = {
            'schema': 'cube-charge-network-1',
            'lattice_angstrom': [[10., 0, 0], [0, 10., 0], [0, 0, 10.]],
            'sites': [{'id': str(i), 'position_angstrom': [5*i, 0, 0], 'free_energy_ev': {'hole': 0.}}
                      for i in range(2)],
            'pairs': [{'id': str(i), 'source': str(i), 'target': str(1-i), 'image': [i, 0, 0],
                       'coupling_ev': {'hole': coupling}, 'reorganization_ev': {'hole': .3}}
                      for i, coupling in enumerate((.01, 1e-5))],
        }
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            settings = normalize({'duration': '1e-12', 'trajectories': '4096', 'samples': '21',
                                  'carriers': 'hole', 'seed': '42', 'relative-tolerance': '.25'}, Path(folder))
            report = run_network(data, settings, folder, {})
        estimate = report['carriers']['hole']['estimate']
        self.assertLess(estimate['relative_95ci_norm'], .25)
        self.assertLess(estimate['late_window_relative_change'], .25)
        self.assertEqual(report['status'], 'partial')
        self.assertEqual(estimate['reason'], 'reference_mismatch')
        self.assertGreater(estimate['reference_relative_error'], 1e5)

    def test_fast_self_images_do_not_rescale_the_site_generator(self):
        import numpy as np
        from cube.models import Edge
        from cube.transport.network import exact_diffusion

        edges = [Edge(0, 1, 1e-6, (1e-10, 0., 0.)), Edge(1, 0, 1e-6, (-1e-10, 0., 0.)),
                 Edge(0, 0, 1e12, (0., 1e-9, 0.)), Edge(0, 0, 1e12, (0., -1e-9, 0.))]
        reference = exact_diffusion(2, edges, np.array([.5, .5]))
        self.assertEqual(reference['status'], 'completed')
        np.testing.assert_allclose(reference['diffusion_tensor_m2_s'], np.diag([0., 5e-7, 0.]), atol=1e-34)

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'install the transport extra')
    def test_weak_bridge_invalidates_apparently_balanced_stationary_solution(self):
        from cube.models import Edge
        from cube.transport.response import stationary_response

        # Two rapidly mixing pairs joined by one unresolved bridge.
        # Every edge is symmetric, so a trustworthy solve would give pi=1/4.
        edges = [Edge(i, j, rate, (0., 0., 0.))
                 for a, b, rate in [(0, 1, 1.), (1, 2, 1e-16), (2, 3, 1.)]
                 for i, j in [(a, b), (b, a)]]
        with self.assertRaisesRegex(ValueError, 'ill-conditioned stationary system'):
            stationary_response(4, edges, [], .025, rank=0)
