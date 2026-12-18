"""Explicit trap sites on a static network. All example parameters are synthetic."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
import math
from pathlib import Path
import runpy
import tempfile
import unittest

from cube._files import fingerprint
from cube.models import Edge
from cube.transport.config import normalize, preflight
from cube.transport.runner import run_network


DEMO = Path(__file__).resolve().parents[1] / 'examples/charge-carrier/traps'


class TrapInput(unittest.TestCase):
    def test_selection_is_case_sensitive_and_leaves_a_complement(self):
        for ids in ('A,Na1', 'Na1,', 'Na1,Na1', 'na1', 'Na1, ,A'):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, 'trap-sites'):
                settings = normalize({'input': 'chain-with-trap.json', 'trap-sites': ids}, DEMO)
                preflight(settings, [])


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class TrapTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.cfg = normalize({'carriers': 'electron', 'trap-sites': 'Na1', 'trajectories': '256',
                              'duration': '2e-9', 'samples': '31', 'trace-trajectories': '0'}, self.work)
        self.data = json.loads((DEMO / 'chain-with-trap.json').read_text())

    def run_job(self, resume=False):
        with redirect_stdout(io.StringIO()):
            return run_network(self.data, self.cfg, self.work, {}, resume=resume)

    def test_one_side_trap_lifetime_diffusion_and_trajectory_totals(self):
        import numpy as np
        from cube.rates import KB
        from cube.transport.network import prepare_rates
        report = self.run_job()['carriers']['electron']
        stats = report['trap_statistics']
        steady, sampled = stats['stationary'], stats['sampled']
        self.assertEqual(stats['exchange_sampling'], 'both_directions_observed')
        p = 1 / (1 + math.exp(-.05 / (KB * 300.)))
        _, edges, *_ = prepare_rates(self.data, 'electron', 300.)
        k, _, c, r = [e.rate for e in edges]
        self.assertAlmostEqual(steady['trapped_fraction'], p)
        self.assertAlmostEqual(steady['mean_trapped_sojourn_s'] * r, 1)
        self.assertAlmostEqual(steady['mean_outside_sojourn_s'] * c, 1)
        self.assertAlmostEqual(steady['release_flux_s_1'] / (p * r), 1)
        exact = report['exact_reference']['diffusion_tensor_m2_s'][0][0]
        self.assertAlmostEqual(exact / (k * 1e-18), 1 - p)
        self.assertLess(abs(sampled['trapped_fraction'] - p), 5 * sampled['trapped_fraction_sem'])
        self.assertEqual(json.loads((self.work / 'electron_traces.json').read_text()), [])
        with np.load(self.work / 'electron_samples.npz') as arrays:
            np.testing.assert_array_equal(arrays['captures'] - arrays['releases'],
                                          arrays['ended_trapped'] - arrays['started_trapped'])
            self.assertAlmostEqual(arrays['trapped_time_s'].sum() / arrays['observed_time_s'].sum(),
                                   sampled['trapped_fraction'])
        self.assertTrue(self.run_job(True)['reused'])
        path = self.work / 'result.json'
        old = json.loads(path.read_text())
        old['carriers']['electron'].pop('trap_statistics')
        old.pop('result_sha256')
        old['result_sha256'] = fingerprint(old)
        path.write_text(json.dumps(old))
        with self.assertRaisesRegex(ValueError, 'missing/changed'):
            self.run_job(True)

    def test_internal_edges_do_not_interrupt_visit_and_paths_do_not_change(self):
        import numpy as np
        from cube.transport.simulation import simulate
        from cube.transport.traps import TrapMonitor
        ids = ['A', 'T', 'U']
        edges = [Edge(0, 1, 1.), Edge(1, 0, 1.), Edge(1, 2, 5.), Edge(2, 1, 5.),
                 Edge(2, 2, 3., (0., 1., 0.))]
        pi = np.full(3, 1 / 3)
        cfg = dict(self.cfg, duration=3., trajectories=40, **{'trace-trajectories': 40})
        monitor = TrapMonitor(ids, ['T', 'U'], 40)
        with redirect_stdout(io.StringIO()):
            plain = simulate(3, edges, pi, cfg, 'hole')
            marked = simulate(3, edges, pi, cfg, 'hole', monitor=monitor)
        np.testing.assert_array_equal(plain[1], marked[1])
        self.assertEqual(plain[2:], marked[2:])
        for i, trace in enumerate(plain[2]):
            records = trace['records']
            trapped = sum(b['time_s'] - a['time_s'] for a, b in zip(records, records[1:]) if a['site'])
            self.assertAlmostEqual(trapped, monitor.times[i, 1])
            self.assertEqual(sum(r['event'] == 0 for r in records), monitor.counts[i, 0])
            self.assertEqual(sum(r['event'] == 1 for r in records), monitor.counts[i, 1])
        self.assertAlmostEqual(monitor.report(pi, edges, [])['stationary']['mean_trapped_sojourn_s'], 2.)

    def test_event_cap_uses_actual_exposure_and_no_full_duration_estimate(self):
        self.cfg['max-events'] = 1
        report = self.run_job()['carriers']['electron']
        sample = report['trap_statistics']['sampled']
        self.assertLess(sample['observed_time_s'], self.cfg['trajectories'] * self.cfg['duration'])
        self.assertIsNone(sample['trapped_fraction'])
        self.assertIsNone(sample['release_flux_s_1'])
        self.assertEqual(report['status'], 'partial')

    def test_comparison_checks_network_and_temperature(self):
        compare = runpy.run_path(str(DEMO / 'compare.py'))['compare']
        self.cfg['relative-tolerance'] = 1.
        host = json.loads((DEMO.parent / 'chain.json').read_text())
        bare = dict(self.cfg)
        bare.pop('trap-sites')
        self.run_job()
        with redirect_stdout(io.StringIO()) as stdout:
            run_network(host, bare, self.work / 'bare', {})
            compare(self.work / 'bare', self.work)
        self.assertIn('12.6299%', stdout.getvalue())
        path = self.work / 'bare' / 'result.json'
        original = path.read_text()
        for section in ('temperature', 'coupling'):
            record = json.loads(original)
            if section == 'temperature':
                record['input']['settings']['temperature'] = 310
            else:
                record['input']['network']['pairs'][0]['coupling_ev']['electron'] = .01
            record.pop('result_sha256')
            record['result_sha256'] = fingerprint(record)
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'network differs'):
                compare(self.work / 'bare', self.work)

    @unittest.skipUnless(find_spec('scipy'), 'requires SciPy')
    def test_finite_field_requires_residence_fluctuation_term(self):
        from cube.transport.network import prepare_rates
        from cube.transport.traps import TrapMonitor
        ids, edges, _, pi, _, mobility, reference = prepare_rates(
            self.data, 'electron', 300., field_v_m=[1e7, 0., 0.])
        forward, backward, c, r = [e.rate for e in edges]
        p = r / (c + r)
        stats = TrapMonitor(ids, ['Na1'], 2)
        stats.times[:, 0] = 1.
        stationary = stats.report(pi, edges, [])['stationary']
        self.assertAlmostEqual(stationary['outside_fraction'], p)
        velocity = (forward - backward) * 1e-9
        self.assertAlmostEqual(mobility['drift_m_s'][0], p * velocity)
        expected = p * .5 * (forward + backward) * 1e-18 + p * (1 - p) * velocity**2 / (c + r)
        self.assertAlmostEqual(reference['diffusion_tensor_m2_s'][0][0] / expected, 1., places=12)

    def test_rare_short_residences_accumulate_physical_waits(self):
        from cube.transport.network import prepare_rates
        self.data['sites'][1]['free_energy_ev']['electron'] = 1.2
        self.data['pairs'] = self.data['pairs'][1:]
        pair = self.data['pairs'][0]
        pair['coupling_ev']['electron'] = .01
        pair['reorganization_ev']['electron'] = 1.2
        _, edges, *_ = prepare_rates(self.data, 'electron', 300.)
        self.cfg.update(duration=100 / edges[0].rate, trajectories=16)
        stats = self.run_job()['carriers']['electron']['trap_statistics']
        self.assertGreater(stats['sampled']['captures'], 1400)
        ratio = stats['sampled']['trapped_fraction'] / stats['stationary']['trapped_fraction']
        self.assertTrue(.85 < ratio < 1.15, ratio)

    def test_no_exchange_does_not_erase_terminal_residence(self):
        self.cfg['duration'] = 1e-20
        stats = self.run_job()['carriers']['electron']['trap_statistics']
        self.assertEqual(stats['exchange_sampling'], 'incomplete_exchange_sampling')
        sample = stats['sampled']
        self.assertEqual(sample['captures'] + sample['releases'], 0)
        self.assertAlmostEqual(sample['trapped_fraction'], sample['started_trapped'] / self.cfg['trajectories'])
