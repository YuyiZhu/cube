"""Analytic limits, trajectory timing and audited I/O of the single-exciton SSA."""
import csv
import json
import math
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

from cube.exciton.runner import load_control, run_control


CHAIN = """schema="cube-exciton-1"
initial_site="A"
duration_s=10
trajectories=5000
samples=41
seed=42
output="out"
[[sites]]
id="A"
radiative_s_1=1
nonradiative_s_1=2
quenching_s_1=1
[[hops]]
source="A"
target="A"
displacement_angstrom=[10,0,0]
rate_s_1=3
[[hops]]
source="A"
target="A"
displacement_angstrom=[-10,0,0]
forster_radius_angstrom=10
"""

PAIR = """schema="cube-exciton-1"
initial_site="A"
duration_s=3
trajectories=1
samples=4
[[sites]]
id="A"
radiative_s_1=0
nonradiative_s_1=0
[[sites]]
id="B"
radiative_s_1=1
nonradiative_s_1=0
[[hops]]
source="A"
target="B"
displacement_angstrom=[3,4,0]
rate_s_1=1
"""


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


class ExcitonEngineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / 'network.toml'

    def test_symmetric_chain_lifetime_yields_survival_and_msd(self):
        self.path.write_text(CHAIN)
        cfg = load_control(self.path)
        self.assertEqual(cfg.output, self.root / 'out')
        # The intrinsic rate is 1+2. Quenching does not enter the Förster rate.
        self.assertEqual([h.rate_s_1 for h in cfg.hops], [3., 3.])
        report = run_control(self.path)
        summary = report['summary']
        self.assertEqual(report['status'], 'completed')
        self.assertEqual(summary['censored'], 0)
        self.assertAlmostEqual(summary['mean_lifetime_s'], .25, delta=.02)
        for channel, exact in [('radiative', .25), ('nonradiative', .5), ('quenching', .25)]:
            self.assertAlmostEqual(summary['yields'][channel], exact, delta=.035)
        # E[x^2 | alive at t] = 2 k a^2 t. At decay replace t by 1/gamma.
        self.assertAlmostEqual(summary['decay_rms_angstrom'], math.sqrt(150), delta=1.)
        curve = read_csv(report['observations'])
        self.assertAlmostEqual(float(curve[1]['survival']), math.exp(-1), delta=.035)
        self.assertAlmostEqual(float(curve[1]['survivor_msd_angstrom2']), 150., delta=25.)
        rows = read_csv(report['trajectories_file'])
        self.assertEqual(len(rows), cfg.trajectories)
        times = [float(row['observed_time_s']) for row in rows]
        squared = [float(row['dx_angstrom'])**2 for row in rows]
        self.assertAlmostEqual(summary['mean_lifetime_sem_s'], statistics.stdev(times) / math.sqrt(len(rows)))
        self.assertAlmostEqual(summary['decay_msd_angstrom2'], statistics.mean(squared))
        self.assertAlmostEqual(summary['decay_msd_sem_angstrom2'], statistics.stdev(squared) / math.sqrt(len(rows)))
        self.assertFalse({'settings', 'input', 'output_sha256'} & report.keys())
        self.assertEqual(json.loads(Path(report['output']).read_text())['summary'], summary)

    def test_post_hop_at_grid_point_and_loss_exactly_at_deadline(self):
        self.path.write_text(PAIR.replace('duration_s=3', 'duration_s=2').replace('samples=4', 'samples=3'))
        with patch('cube.exciton.engine._Stream') as rng:
            rng.return_value.uniform.side_effect = [math.exp(-1.), .5] * 2
            report = run_control(self.path)
        self.assertEqual(report['status'], 'completed')
        self.assertEqual(report['summary']['decay_rms_angstrom'], 5.)
        self.assertEqual(report['summary']['mean_lifetime_s'], 2.)
        self.assertIsNone(report['summary']['mean_lifetime_sem_s'])
        self.assertIsNone(report['summary']['decay_msd_sem_angstrom2'])
        path, = read_csv(report['trajectories_file'])
        self.assertEqual((path['final_site'], path['hops'], path['outcome']), ('B', '1', 'radiative'))
        curve = read_csv(report['observations'])
        self.assertEqual([row['survival'] for row in curve], ['1.0', '1.0', '0.0'])
        self.assertEqual([row['survivor_msd_angstrom2'] for row in curve], ['0.0', '25.0', ''])

    def test_time_limit_is_right_censoring_including_an_inert_site(self):
        self.path.write_text(PAIR.replace('rate_s_1=1', 'rate_s_1=0'))
        report = run_control(self.path)
        self.assertEqual(report['status'], 'partial')
        s = report['summary']
        self.assertEqual(s['counts']['time_limit'], 1)
        self.assertIsNone(s['yields'])
        self.assertIsNone(s['mean_lifetime_s'])
        self.assertIsNone(s['decay_rms_angstrom'])
        self.assertIsNone(s['mean_lifetime_sem_s'])
        self.assertIsNone(s['decay_msd_angstrom2'])
        self.assertIsNone(s['decay_msd_sem_angstrom2'])
        self.assertEqual(s['restricted_mean_lifetime_s'], 3.)
        self.assertEqual(s['yield_bounds']['radiative'], [0., 1.])
        self.assertEqual(s['yields_by_deadline']['radiative'], 0.)
        self.assertEqual(read_csv(report['observations'])[-1]['survival'], '1.0')
        self.assertTrue(run_control(self.path, resume=True)['reused'])

    def test_cap_marks_only_subsequent_samples_unknown(self):
        self.path.write_text('max_events=1\n' + PAIR)
        with patch('cube.exciton.engine._Stream') as rng:
            rng.return_value.uniform.side_effect = [math.exp(-1.), .5]
            report = run_control(self.path)
        s = report['summary']
        self.assertEqual(report['status'], 'partial')
        self.assertEqual(s['counts']['event_cap'], 1)
        self.assertEqual(s['restricted_mean_bounds_s'], [1., 3.])
        self.assertIsNone(s['restricted_mean_lifetime_s'])
        self.assertIsNone(s['yields_by_deadline'])
        curve = read_csv(report['observations'])
        self.assertEqual([row['unknown'] for row in curve], ['0', '0', '1', '1'])
        self.assertEqual(curve[1]['survivor_msd_angstrom2'], '25.0')
        self.assertEqual(curve[-1]['survival'], '')
        self.assertEqual(curve[-1]['survivor_msd_angstrom2'], '')
        self.assertEqual((curve[-1]['survival_min'], curve[-1]['survival_max']), ('0.0', '1.0'))

    def test_last_allowed_hop_to_an_immobile_site_has_a_known_tail(self):
        self.path.write_text('max_events=1\n' + PAIR.replace('radiative_s_1=1', 'radiative_s_1=0'))
        with patch('cube.exciton.engine._Stream') as rng:
            rng.return_value.uniform.side_effect = [math.exp(-1.), .5]
            report = run_control(self.path)
        self.assertEqual(report['reason'], 'survivors_at_deadline')
        self.assertEqual(report['summary']['restricted_mean_lifetime_s'], 3.)
        final = read_csv(report['observations'])[-1]
        self.assertEqual((final['unknown'], final['survivor_msd_angstrom2']), ('0', '25.0'))

    def test_rates_and_lifetime_sem_across_extreme_scales(self):
        # The unscaled sixth power would overflow. The final rate is finite.
        self.path.write_text(CHAIN.replace('radiative_s_1=1', 'radiative_s_1=1e-200')
                             .replace('nonradiative_s_1=2', 'nonradiative_s_1=0')
                             .replace('forster_radius_angstrom=10', 'forster_radius_angstrom=1e61'))
        self.assertAlmostEqual(load_control(self.path).hops[-1].rate_s_1 / 1e160, 1.)
        for exponent in (-200, 200):
            self.path.write_text(f'''schema="cube-exciton-1"
initial_site="A"
duration_s=1e{exponent+1}
trajectories=2
[[sites]]
id="A"
radiative_s_1=1e{-exponent}
nonradiative_s_1=0
''')
            with patch('cube.exciton.engine._Stream') as rng:
                rng.return_value.uniform.side_effect = [math.exp(-1.), .5, math.exp(-3.), .5]
                summary = run_control(self.path, self.root / str(exponent))['summary']
            self.assertAlmostEqual(summary['mean_lifetime_sem_s'] / 10.**exponent, 1.)

    def test_reproducibility_and_resume_integrity(self):
        self.path.write_text(PAIR.replace('trajectories=1', 'trajectories=50'))
        runs = [run_control(self.path, self.root / folder) for folder in ('one', 'two')]
        for name in ('observations', 'trajectories_file'):
            self.assertEqual(Path(runs[0][name]).read_bytes(), Path(runs[1][name]).read_bytes())
        folder = self.root / 'one'
        self.assertTrue(run_control(self.path, folder, resume=True)['reused'])
        with self.assertRaisesRegex(ValueError, 'existing'):
            run_control(self.path, folder)
        self.path.write_text(self.path.read_text() + '# changed\n')
        with self.assertRaisesRegex(ValueError, 'resume'):
            run_control(self.path, folder, resume=True)
        self.path.write_text(self.path.read_text().removesuffix('# changed\n'))
        for name in ('observations', 'trajectories_file', 'output'):
            artifact = Path(runs[0][name])
            original = artifact.read_bytes()
            artifact.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'resume'):
                run_control(self.path, folder, resume=True)
            artifact.write_bytes(original)

    def test_invalid_network_or_output_is_refused_before_simulation(self):
        for old, new in [('rate_s_1=3', 'rate_s_1=-1'),
                         ('rate_s_1=3', 'rate_s_1=1e-444'),
                         ('[10,0,0]', '[1e200,0,0]'),
                         ('[10,0,0]', '[1e-250,0,0]'),
                         ('radiative_s_1=1', 'radiative_s_1=nan'),
                         ('rate_s_1=3', 'rate_s_1=true'),
                         ('rate_s_1=3', 'rate_s_1=3\nforster_radius_angstrom=12'),
                         ('forster_radius_angstrom=10', 'forster_radius_angstrom=0'),
                         ('[10,0,0]', '[0,0,0]'), ('[10,0,0]', '[-10,0,0]'),
                         ('target="A"', 'target="B"'), ('initial_site="A"', 'initial_site="Z"'),
                         ('samples=41', 'samples=1'), ('seed=42', 'unknown=42')]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.path.write_text(CHAIN.replace(old, new))
                load_control(self.path)
        self.assertFalse((self.root / 'out').exists())
        self.path.write_text(PAIR.replace('rate_s_1=1', 'forster_radius_angstrom=10'))
        with self.assertRaisesRegex(ValueError, 'intrinsic'):
            load_control(self.path)
        collision = self.root / 'result.json'
        collision.write_text(PAIR)
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            load_control(collision, self.root)

    def test_output_appearing_during_run_is_not_replaced(self):
        self.path.write_text(PAIR)
        existing = self.root / 'observations.csv'

        def concurrent_run(config):
            existing.write_text('another job')
            return {'status': 'skipped'}

        with patch('cube.exciton.reference.decay_reference', side_effect=concurrent_run):
            with self.assertRaises(FileExistsError):
                run_control(self.path, self.root)
        self.assertEqual(existing.read_text(), 'another job')
        self.assertFalse((self.root / 'result.json').exists())
