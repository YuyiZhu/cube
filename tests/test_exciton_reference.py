"""Independent checks on eventual decay and unwrapped displacement."""
from dataclasses import replace
from importlib.util import find_spec
import math
from pathlib import Path
import unittest
from unittest.mock import patch

from cube.exciton.control import Hop, Site, load_control
from cube.exciton.reference import decay_reference


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples' / 'exciton'


class DecayReferenceTests(unittest.TestCase):
    def setUp(self):
        self.chain = load_control(EXAMPLES / 'chain.toml')

    def test_missing_numpy_only_disables_the_reference(self):
        with patch.dict('sys.modules', {'numpy': None}):
            self.assertEqual(decay_reference(self.chain)['reason'], 'numpy_unavailable')

    @unittest.skipUnless(find_spec('numpy'), 'NumPy optional')
    def test_symmetric_chain_has_diffusion_and_no_drift(self):
        result = decay_reference(self.chain)
        self.assertEqual(result['mean_displacement_angstrom'], [0., 0., 0.])
        self.assertAlmostEqual(result['mean_lifetime_s'] * 1e9, 1.)
        self.assertAlmostEqual(result['decay_rms_angstrom'], 20 * math.sqrt(2 * 1.5**6))

    @unittest.skipUnless(find_spec('numpy'), 'NumPy optional')
    def test_one_way_self_hop_count_is_geometric(self):
        hop = Hop('A', 'A', (3., -4., 0.), 2e9)
        result = decay_reference(replace(self.chain, hops=(hop,)))
        # E[N]=2, Var(N)=6, E[N^2]=10. Dropping the drift would give 6 here.
        self.assertEqual(result['mean_displacement_angstrom'], [6., -8., 0.])
        self.assertAlmostEqual(result['decay_rms_angstrom']**2, 250.)

    @unittest.skipUnless(find_spec('numpy'), 'NumPy optional')
    def test_directed_quenching_ignores_unreachable_lossless_component(self):
        config = load_control(EXAMPLES / 'quenching.toml')
        config = replace(config, sites=(*config.sites, Site('X', 0., 0., 0.)))
        result = decay_reference(config)
        self.assertEqual(result['reachable_sites'], 2)
        self.assertEqual(result['yields'], dict(radiative=.375, nonradiative=.25, quenching=.375))
        self.assertAlmostEqual(result['mean_lifetime_s'] * 1e9, .75)
        self.assertAlmostEqual(result['decay_rms_angstrom'], 25 / math.sqrt(2))

    @unittest.skipUnless(find_spec('numpy'), 'NumPy optional')
    def test_opposite_recurrent_hops_cancel(self):
        # Equal competition with decay at either site. Odd hop count has
        # probability 1/4 + 1/16 + ... = 1/3, giving a bounded endpoint.
        config = replace(self.chain, sites=(Site('A', 1, 0, 0), Site('B', 0, 1, 0)),
                         hops=(Hop('A', 'B', (3., 0., 0.), 1), Hop('B', 'A', (-3., 0., 0.), 1)))
        result = decay_reference(config)
        self.assertAlmostEqual(result['yields']['nonradiative'], 1/3)
        self.assertAlmostEqual(result['mean_displacement_angstrom'][0], 1.)
        self.assertAlmostEqual(result['decay_rms_angstrom']**2, 3.)

    @unittest.skipUnless(find_spec('numpy'), 'NumPy optional')
    def test_nondecaying_and_oversize_networks_skip_reference(self):
        sites = tuple(Site(str(i), 0., 0., 0.) for i in range(129))
        hops = tuple(Hop(str(i), str((i+1) % 129), (1., 0., 0.), 1) for i in range(129))
        config = replace(self.chain, initial_site='0', sites=sites, hops=hops)
        self.assertEqual(decay_reference(config)['reason'], 'more_than_128_reachable_sites')
        loop = replace(config, hops=(hops[0], replace(hops[1], target='0')))
        self.assertEqual(decay_reference(loop)['status'], 'skipped')
        self.assertEqual(decay_reference(replace(loop, hops=()))['status'], 'skipped')
