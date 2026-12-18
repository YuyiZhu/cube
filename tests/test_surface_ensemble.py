"""Finite fragment transport observables and independently checked CSVs."""
from contextlib import redirect_stdout
import csv
from importlib.util import find_spec
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from cube.surface_hopping.runner import run_control

try:
    import numpy as np
except ImportError:
    np = None


EXAMPLES = Path(__file__).resolve().parents[1]/'examples/surface-hopping'


def rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


@unittest.skipIf(np is None, 'requires dynamics extra')
class FragmentEnsembleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.control = self.root/'run.toml'
        self.output = self.root/'out'
        model = EXAMPLES/'fragment-sites.json'
        control = (EXAMPLES/'fragment-sites.toml').read_text().replace('"fragment-sites.json"', json.dumps(str(model)))
        self.control.write_text(control.replace('max-steps = 200', 'max-steps = 19').replace('trajectories = 16', 'trajectories = 6'))

    def run_model(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return run_control(self.control, output=self.output, **kwargs)

    def test_time_series_matches_independent_trace_reduction(self):
        result = self.run_model()
        report = result['fragment_ensemble']
        self.assertEqual(report['fragments'], ['A', 'B', 'C'])
        self.assertEqual(report['msd_origin'], 'A')
        self.assertEqual(report['time_points'], 4)
        series = rows(self.output/report['series'])
        checks = rows(self.output/report['diagnostics'])
        trace = [json.loads(line) for line in (self.output/'trajectories.jsonl').read_text().splitlines()]
        self.assertEqual([int(row['step']) for row in checks], [0, 8, 16, 19])
        self.assertEqual(len(series), 12)
        centers = np.asarray(result['config']['coordinates']).reshape(-1, 3)
        for diagnostic in checks:
            records = [r for r in trace if r['step'] == int(diagnostic['step'])]
            sample = [r for r in series if r['step'] == diagnostic['step']]
            self.assertEqual([r['fragment'] for r in sample], report['fragments'])
            self.assertTrue(all(r['net_charge_e'] == r['net_charge_sem_e'] == '' for r in sample))
            p = np.array([r['diabatic_populations'] for r in records])
            np.testing.assert_allclose([float(r['population']) for r in sample], p.mean(axis=0), atol=1e-14)
            np.testing.assert_allclose([float(r['population_sem']) for r in sample], p.std(axis=0, ddof=1)/np.sqrt(6), atol=1e-14)
            pr = 1./np.sum(p**2, axis=1)
            msd = p @ np.sum((centers - centers[0])**2, axis=1)
            for key, value in [('mean_participation_ratio', pr.mean()),
                               ('mean_participation_ratio_sem', pr.std(ddof=1)/np.sqrt(6)),
                               ('mean_squared_displacement_bohr2', msd.mean()),
                               ('mean_squared_displacement_sem_bohr2', msd.std(ddof=1)/np.sqrt(6))]:
                self.assertAlmostEqual(float(diagnostic[key]), value, places=13)
            active = np.bincount([r['active_state'] for r in records], minlength=3)/6
            adiabatic = np.mean([r['adiabatic_populations'] for r in records], axis=0)
            self.assertAlmostEqual(float(diagnostic['active_population_tv']), .5*sum(abs(active-adiabatic)))
            self.assertLess(float(diagnostic['max_population_sum_error']), 1e-11)
        self.assertEqual(int(checks[-1]['accepted_hops']), result['hops']['accepted'])
        self.assertEqual(int(checks[-1]['frustrated_hops']), result['hops']['frustrated'])

    def test_moving_centers_do_not_create_transport_in_a_constant_dimer(self):
        # The electronic Hamiltonian is J sigma_x, giving p_B(t)=sin²(Jt).
        # Initial separation is 3 Bohr, different from both the equilibrium
        # geometry and the separation of the moving centers at later times.
        model = json.loads((EXAMPLES/'fragment-sites.json').read_text())
        model['sites'] = model['sites'][:2]
        for site in model['sites']:
            site.update(energy_hartree=0., mass_me=100.)
        model['pairs'] = [dict(sites=['A', 'B'], coupling_hartree=-.1,
                               decay_per_bohr=0., spring_hartree_per_bohr2=0.)]
        (self.root/'dimer.json').write_text(json.dumps(model))
        self.control.write_text('''[model]
type="fragment-sites"
file="dimer.json"
[initial]
fragment-site="A"
coordinates=[0,0,0,3,0,0]
momenta=[-1,0,0,1,0,0]
[dynamics]
trajectories=1
max-steps=16
dt-au=1
output-stride=5
''')
        self.run_model()
        series = rows(self.output/'fragment_ensemble.csv')
        for row in series:
            t = float(row['time_au'])
            population = math.sin(.1*t)**2 if row['fragment'] == 'B' else math.cos(.1*t)**2
            self.assertAlmostEqual(float(row['population']), population, places=12)
            self.assertEqual(row['population_sem'], '')
        for row in rows(self.output/'fragment_diagnostics.csv'):
            p = math.sin(.1*float(row['time_au']))**2
            self.assertAlmostEqual(float(row['mean_squared_displacement_bohr2']), 9*p, places=12)
            self.assertEqual(row['mean_squared_displacement_sem_bohr2'], '')
            self.assertEqual(row['mean_participation_ratio_sem'], '')

    def test_no_arbitrary_msd_origin_for_initial_adiabatic_state(self):
        self.control.write_text(self.control.read_text().replace('fragment-site = "A"', 'active-state = 0'))
        self.assertIsNone(self.run_model()['fragment_ensemble']['msd_origin'])
        self.assertTrue(all(r['mean_squared_displacement_bohr2'] == '' for r in rows(self.output/'fragment_diagnostics.csv')))

    def test_output_stride_changes_only_the_observation_grid(self):
        original = self.control.read_text().replace('max-steps = 19', 'max-steps = 6')
        for stride, steps in [(1, [0,1,2,3,4,5,6]), (3, [0,3,6]), (4, [0,4,6]), (100, [0,6])]:
            with self.subTest(stride=stride):
                self.control.write_text(original.replace('output-stride = 8', f'output-stride = {stride}'))
                self.output = self.root/f'run-{stride}'
                result = self.run_model()
                checks = rows(self.output/'fragment_diagnostics.csv')
                self.assertEqual([int(row['step']) for row in checks], steps)
                self.assertGreater(result['minimum_state_gap_hartree'], 0.)
                self.assertGreater(result['minimum_adjacent_state_overlap'], .99)
                if stride == 1:
                    reference = checks
                self.assertEqual(checks, [reference[step] for step in steps])

    def test_hops_between_samples_count_in_next_interval(self):
        from cube.surface_hopping.ensemble import FragmentEnsemble
        from cube.surface_hopping.control import load_control
        config, *_ = load_control(self.control)
        ensemble = FragmentEnsemble(config, ('A', 'B', 'C'), 3)
        for step in [1, 8, 16, 17, 19]:
            ensemble.hop(step, 'accepted')
        for step in [2, 9, 18]:
            ensemble.hop(step, 'frustrated')
        np.testing.assert_array_equal(ensemble.hops.cumsum(axis=0), [[0,0], [2,1], [3,2], [5,3]])

    def test_resume_validates_both_csvs_and_result(self):
        self.run_model()
        self.assertTrue(self.run_model(resume=True)['reused'])
        for filename in ('fragment_ensemble.csv', 'fragment_diagnostics.csv', 'result.json'):
            path = self.output/filename
            original = path.read_bytes()
            if filename.endswith('.json'):
                path.write_text(json.dumps({**json.loads(original), 'max_norm_error': 99.}))
            else:
                path.write_bytes(original+b'changed')
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.run_model(resume=True)
            path.write_bytes(original)
        self.assertTrue(self.run_model(resume=True)['reused'])

    def test_partial_table_preserved(self):
        self.output.mkdir()
        stale = self.output/'fragment_diagnostics.csv'
        stale.write_text('partial')
        with self.assertRaisesRegex(ValueError, 'partial'):
            self.run_model()
        self.assertEqual(stale.read_text(), 'partial')
        self.assertFalse((self.output/'result.json').exists())

    @unittest.skipUnless(find_spec('pyscf'), 'requires PySCF')
    def test_neutral_quantum_fragment_charges_are_not_probabilities(self):
        model = json.loads((EXAMPLES/'lih-casscf.json').read_text())
        model.update(xyz=str(EXAMPLES/'lih.xyz'), fragments={'Li': [1], 'H': [2]})
        (self.root/'lih-casscf.json').write_text(json.dumps(model))
        control = (EXAMPLES/'lih-casscf.toml').read_text().replace('max-steps = 16', 'max-steps = 1')
        self.control.write_text(control)
        result = self.run_model()
        self.assertEqual(result['fragment_ensemble']['observable'], 'lowdin_net_charge_e')
        series = rows(self.output/'fragment_ensemble.csv')
        self.assertEqual(len(series), 4)
        self.assertTrue(all(r['population'] == r['population_sem'] == '' for r in series))
        self.assertLess(min(float(r['net_charge_e']) for r in series), 0.)
        for row in series[-2:]:
            q = result['mean_final_fragment_net_charges_e'][row['fragment']]
            self.assertAlmostEqual(float(row['net_charge_e']), q)
        for row in rows(self.output/'fragment_diagnostics.csv'):
            self.assertLess(float(row['max_charge_sum_error_e']), 1e-8)
            self.assertEqual(row['mean_participation_ratio'], '')
            self.assertEqual(row['mean_squared_displacement_bohr2'], '')
