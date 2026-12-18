"""Closed forms and numerical limits for first capture on a jump network."""
import json
import math
import sys
import unittest
from importlib.util import find_spec
from unittest.mock import patch

from cube.models import Edge


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class ReferenceAvailabilityTests(unittest.TestCase):
    def test_total_site_limit_and_optional_scipy(self):
        from cube.transport.passage_reference import first_passage_reference

        args = (['A', 'T'], [Edge(0, 1, 1.)], [1., 0.], [False, True], [0., 1.])
        with patch.dict(sys.modules, {'scipy.linalg': None}):
            small = first_passage_reference(*args, 1)
            missing = first_passage_reference(*args, 2)
        self.assertEqual(small['status'], 'skipped')
        self.assertEqual(small['reason'], 'dense_reference_site_limit')
        self.assertEqual(missing['status'], 'skipped')
        self.assertEqual(missing['reason'], 'scipy_unavailable')


@unittest.skipUnless(find_spec('numpy') and find_spec('scipy'), 'install the transport extra')
class PassageReferenceTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        self.grid = np.linspace(0., 1., 21)

    def reference(self, ids, edges, initial, mask, status='completed'):
        from cube.transport.passage_reference import first_passage_reference

        result = first_passage_reference(ids, edges, self.np.array(initial), mask, self.grid, len(ids))
        self.assertEqual(result['status'], status, result)
        json.dumps(result, allow_nan=False)
        if status == 'completed':
            self.assertEqual(result['cdf'][0], 0.)
            self.assertTrue((self.np.diff(result['cdf']) >= 0.).all())
            self.assertLessEqual(result['cdf'][-1], 1.)
            self.assertAlmostEqual(result['cdf'][-1], sum(result['by_site'].values()))
        return result

    def test_parallel_capture_is_exponential_ignoring_self_images_and_release(self):
        edges = [Edge(0, 0, 1e200, (1e-9, 0., 0.)), Edge(0, 1, 2.), Edge(0, 1, 3.),
                 Edge(1, 0, 1e70), Edge(1, 2, 1e70)]
        out = self.reference(['A', 'Na1', 'Na2'], edges, [1., 0., 0.], [False, True, True])
        cdf = -self.np.expm1(-5 * self.grid)
        self.np.testing.assert_allclose(out['cdf'], cdf, rtol=1e-13)
        self.assertAlmostEqual(out['mean_first_passage_s'], .2)
        self.assertAlmostEqual(out['restricted_mean_s'], cdf[-1] / 5)
        self.assertAlmostEqual(out['by_site']['Na1'], cdf[-1])
        self.assertEqual(out['by_site']['Na2'], 0.)

    def test_asymmetric_mixed_injection_with_two_competing_targets(self):
        # Transient block [[-3, 3], [1, -3]]. The survival function is
        # a mixture of two exponentials. Only B can reach either target.
        edges = [Edge(0, 2, 3.), Edge(2, 0, 1.), Edge(2, 1, .5), Edge(2, 3, 1.5)]
        out = self.reference(['A', 'T', 'B', 'U', 'unused'], edges, [.25, 0., .75, 0., 0.],
                             [False, True, False, True, False])
        w = .5 * (1 + 1.5 / math.sqrt(3))
        modes = [(w, 3 - math.sqrt(3)), (1 - w, 3 + math.sqrt(3))]
        cdf = sum(-p * self.np.expm1(-k * self.grid) for p, k in modes)
        self.np.testing.assert_allclose(out['cdf'], cdf, rtol=1e-13)
        self.assertAlmostEqual(out['mean_first_passage_s'], sum(p / k for p, k in modes))
        self.assertAlmostEqual(out['restricted_mean_s'], sum(-p * math.expm1(-k) / k for p, k in modes))
        self.assertAlmostEqual(out['by_site']['T'], .25 * cdf[-1])
        self.assertAlmostEqual(out['by_site']['U'], .75 * cdf[-1])

    def test_rare_two_step_event_survives_subtraction_precision(self):
        rate = 1e-12
        out = self.reference(['A', 'B', 'T'], [Edge(0, 1, rate), Edge(1, 2, rate)],
                             [1., 0., 0.], [False, False, True])
        # Erlang(2): 1 - (1+x) exp(-x), expanded at the origin.
        x = rate * self.grid
        self.np.testing.assert_allclose(out['cdf'], x*x*(.5 - x/3), rtol=1e-13, atol=0.)
        self.assertAlmostEqual(out['mean_first_passage_s'] * rate, 2.)
        self.assertAlmostEqual(out['restricted_mean_s'], 1.)

    def test_stiff_noninteracting_capture_channels(self):
        out = self.reference(['A', 'B', 'T', 'U'], [Edge(0, 2, 1e20), Edge(1, 3, 1.)],
                             [.5, .5, 0., 0.], [False, False, True, True])
        self.assertAlmostEqual(out['by_site']['T'], .5)
        self.assertAlmostEqual(out['by_site']['U'], -.5 * math.expm1(-1.))
        self.assertAlmostEqual(out['mean_first_passage_s'], .5)
        self.assertAlmostEqual(out['restricted_mean_s'], -.5 * math.expm1(-1.))

    def test_unresolved_escape_or_nonabsorbing_class_is_skipped(self):
        for edges in ([Edge(0, 1, 1e20), Edge(1, 0, 1e20), Edge(1, 2, 1.)],
                      [Edge(0, 1, 1.), Edge(0, 2, 1.), Edge(1, 1, 1.)],
                      [Edge(0, 2, 1e-310)]):
            out = self.reference(['A', 'B', 'T'], edges, [1., 0., 0.],
                                 [False, False, True], status='skipped')
            self.assertIn('reason', out)
            self.assertNotIn('mean_first_passage_s', out)
