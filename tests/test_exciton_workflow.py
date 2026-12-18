"""Main and independent exciton routes share one validated TOML network."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cube.workflow.cli import main
from cube.workflow.control import load_input
from cube.workflow.runner import run_workflow


NETWORK = '''schema = "cube-exciton-1"
initial_site = "A"
duration_s = 1e-6
trajectories = 12
samples = 7
seed = 42
output = "inside"

[[sites]]
id = "A"
radiative_s_1 = 1e9
nonradiative_s_1 = 0.0

[[hops]]
source = "A"
target = "A"
displacement_angstrom = [10, 0, 0]
rate_s_1 = 1e8
'''
ENTRY = '$exciton\ndo=1\nget_dimers_monomers=0\nexciton-transport=1\n$end\n'
CHILD = '$exciton-transport\ninput=models/network.toml\noutput=results\n$end\n'
MODULE = 'exciton-transport'


class ExcitonWorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.input = self.root / 'input'
        self.network = self.root / 'models/network.toml'
        self.network.parent.mkdir()
        self.network.write_text(NETWORK)
        self.input.write_text(ENTRY + CHILD)

    def cli(self, *flags, code=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            actual = main([str(self.input), *flags])
        self.assertEqual(actual, code, err.getvalue())
        return err.getvalue() if code == 1 else out.getvalue()

    def report(self):
        return json.loads((self.root / 'cube-results/workflow.json').read_text())

    def test_plan_check_and_inactive_charge_settings(self):
        self.input.write_text(ENTRY + CHILD + '$kmc\ninput=missing.json\n$end\n')
        with patch('cube.exciton.runner.run_control') as run:
            plan = json.loads(self.cli('--plan'))
            self.assertEqual(plan['tasks'], [MODULE])
            self.assertEqual(plan['module_owners'], {MODULE: ['exciton']})
            self.assertEqual(plan['entry_points']['exciton']['required_modules'], [MODULE])
            self.assertEqual(plan['resource_requests'][MODULE]['gpu'], 0)
            info = json.loads(self.cli('--check', '--only', 'exciton'))['check'][MODULE]
            self.assertEqual(info, dict(site_count=1, hop_count=1, initial_site='A', samples=7,
                                        duration_s=1e-6, trajectories=12))
            run.assert_not_called()
        self.assertFalse((self.root / 'cube-results').exists())
        self.assertFalse((self.root / 'results').exists())

    def test_standalone_reuses_parent_results_and_respects_outer_output(self):
        self.cli('--only', 'exciton')
        report = self.report()
        self.assertEqual(report['calculations']['exciton']['status'], 'completed')
        task = report['tasks'][MODULE]
        self.assertEqual(Path(task['output']), self.root / 'results/result.json')
        self.assertFalse((self.network.parent / 'inside').exists())
        self.assertEqual(task['summary']['counts']['radiative'], 12)
        self.assertFalse(task['reused'])
        self.input.write_text('$exciton\ndo=0\n$end\n' + CHILD.replace('input=', 'do=1\ninput='))
        self.cli('--resume', '--only', MODULE)
        report = self.report()
        self.assertEqual(report['calculations']['exciton']['status'], 'disabled')
        self.assertEqual(report['module_owners'][MODULE], ['standalone'])
        self.assertTrue(report['tasks'][MODULE]['reused'])
        Path(task['observations']).write_text('changed')
        self.assertIn('cannot resume', self.cli('--resume', code=1))

    def test_independent_and_main_run_once_and_partial_is_propagated(self):
        self.network.write_text(NETWORK.replace('1e-6', '1e-30'))
        self.input.write_text(ENTRY + CHILD.replace('input=', 'do=1\ninput='))
        self.cli(code=2)
        report = self.report()
        self.assertEqual(report['task_order'], [MODULE])
        self.assertEqual(report['module_owners'][MODULE], ['exciton', 'standalone'])
        self.assertEqual(report['calculations']['exciton']['status'], 'partial')
        self.assertEqual(report['tasks'][MODULE]['reason'], 'survivors_at_deadline')
        self.cli('--resume', code=2)
        self.assertTrue(self.report()['tasks'][MODULE]['reused'])

    def test_selecting_only_the_child_keeps_toml_directory(self):
        self.input.write_text(ENTRY + CHILD.replace('output=results\n', ''))
        self.cli('--only', MODULE)
        report = self.report()
        self.assertEqual(report['calculations']['exciton']['status'], 'modules_completed')
        self.assertEqual(Path(report['tasks'][MODULE]['output']), self.network.parent / 'inside/result.json')

    def test_charge_cannot_claim_exciton_and_standalone_filter_is_preserved(self):
        charge = '$charge-carrier\ndo=1\n$end\n'
        self.input.write_text(charge + CHILD)
        self.assertEqual(load_input(self.input).plan()['tasks'], [])
        self.input.write_text(charge + ENTRY + CHILD)
        self.assertEqual(load_input(self.input).plan(['charge-carrier'])['tasks'], [])
        self.input.write_text(charge + ENTRY + CHILD.replace('input=', 'do=1\ninput='))
        plan = load_input(self.input).plan(['charge-carrier'])
        self.assertEqual(plan['module_owners'], {MODULE: ['standalone']})
        self.input.write_text(charge.replace('do=1', 'do=1\nexciton-transport=1') + CHILD)
        self.assertIn('unknown or duplicate key', self.cli('--plan', code=1))

    def test_only_filters_unrelated_main_inputs_before_plan_check_and_run(self):
        other = ('$charge-carrier\ndo=1\nkmc=1\n$end\n$kmc\ninput=absent.json\n$end\n'
                 '$surface-hopping\ndo=1\n$end\n$surface-hopping-dynamics\ninput=absent.toml\n$end\n')
        self.input.write_text(ENTRY + CHILD + other)
        for flag in ('--plan', '--check'):
            plan = json.loads(self.cli('--only', 'exciton', flag))
            self.assertEqual(plan['tasks'], [MODULE])
            self.assertEqual(set(plan['inactive_sections']), {'kmc', 'surface-hopping-dynamics'})
        self.cli('--only', 'exciton')
        self.assertEqual(self.report()['task_order'], [MODULE])
        self.cli('--only', MODULE, '--resume')
        self.assertTrue(self.report()['tasks'][MODULE]['reused'])
        self.assertIn('absent.json', self.cli('--check', code=1))
        self.assertIn('absent.toml', self.cli('--only', 'surface-hopping', '--check', code=1))

    def test_only_main_keeps_standalone_but_only_module_limits_the_union(self):
        other = '$charge-carrier\ndo=1\n$end\n$one-mol\ndo=1\nxyz=absent.xyz\n$end\n'
        self.input.write_text(ENTRY + CHILD + other)
        self.assertIn('absent.xyz', self.cli('--only', 'exciton', '--check', code=1))
        plan = json.loads(self.cli('--only', 'exciton', '--only', MODULE, '--check'))
        self.assertEqual(plan['tasks'], [MODULE])
        self.assertEqual(plan['calculation_tasks'], [])

    def test_only_charge_skips_implicit_exciton_network_but_validates_global_syntax(self):
        source = Path(__file__).resolve().parents[1] / 'examples/charge-carrier/chain.json'
        charge = f'$charge-carrier\ndo=1\nkmc=1\n$end\n$kmc\ninput={source}\ncarriers=hole\n$end\n'
        absent = CHILD.replace('models/network.toml', 'absent.toml')
        self.input.write_text(charge + ENTRY + absent)
        plan = json.loads(self.cli('--plan', '--only', 'charge-carrier'))
        self.assertEqual(plan['tasks'], ['kmc'])
        for field, expected in (('do=1', 'absent.toml'), ('do=2', 'do must be 0 or 1'),
                                ('typo=x', 'unknown or duplicate'), ('input=x', 'unknown or duplicate')):
            self.input.write_text(charge + ENTRY + absent.replace('input=', field + '\ninput='))
            self.assertIn(expected, self.cli('--only', 'charge-carrier', '--plan', code=1))
        self.input.write_text(charge + ENTRY.replace('exciton-transport=1', 'exciton-transport=2') + absent)
        self.assertIn('exciton-transport must be 0 or 1', self.cli('--only', 'charge-carrier', '--plan', code=1))

    def test_charge_and_exciton_can_share_the_selected_extraction(self):
        for name in ('g.tpr', 'g.gro', 'g.xtc', 'core.txt'):
            (self.root / name).touch()
        self.input.write_text(
            '$charge-carrier\ndo=1\nget_dimers_monomers=1\n$end\n'
            + ENTRY.replace('get_dimers_monomers=0', 'get_dimers_monomers=1') + CHILD +
            '$get_dimers_monomers_fragments\ntpr=g.tpr\ngro=g.gro\nxtc=g.xtc\nfragment-file=core.txt\n$end\n')
        plan = json.loads(self.cli('--check'))
        extraction = 'get_dimers_monomers_fragments'
        self.assertEqual(plan['tasks'], [extraction, MODULE])
        self.assertEqual(plan['module_owners'][extraction], ['charge-carrier', 'exciton'])
        self.assertEqual(plan['module_owners'][MODULE], ['exciton'])
        self.assertFalse((self.root / 'mol').exists())

    @unittest.skipUnless(find_spec('numpy'), 'requires transport extra')
    def test_charge_and_exciton_can_run_and_resume_together(self):
        source = Path(__file__).resolve().parents[1] / 'examples/charge-carrier/chain.json'
        self.input.write_text(
            '$charge-carrier\ndo=1\nkmc=1\n$end\n' + ENTRY + CHILD +
            f'$kmc\ninput={source}\noutput=charge\ncarriers=hole\nduration=1e-10\n'
            'trajectories=32\nsamples=11\nrelative-tolerance=10\n$end\n')
        plan = json.loads(self.cli('--check'))
        self.assertEqual(plan['module_owners'], {'kmc': ['charge-carrier'], MODULE: ['exciton']})
        self.assertIn('kmc', plan['check'])
        self.assertIn(MODULE, plan['check'])
        self.cli()
        self.cli('--resume')
        report = self.report()
        self.assertEqual(report['status'], 'completed')
        self.assertTrue(report['tasks']['kmc']['outputs']['network']['reused'])
        self.assertTrue(report['tasks'][MODULE]['reused'])

    def test_missing_and_disabled_inputs_are_distinct(self):
        self.input.write_text('$exciton\ndo=1\n$end\n')
        plan = json.loads(self.cli('--plan'))
        self.assertEqual(plan['entry_points']['exciton']['missing_required_modules'], [MODULE])
        self.assertIn('requires $exciton-transport', self.cli('--check', code=1))
        self.input.write_text(ENTRY + '$exciton-transport\ndo=0\ninput=absent.toml\n$end\n')
        self.assertIn('conflicting switches', self.cli('--check', code=1))
        self.assertEqual(json.loads(self.cli('--only', MODULE, '--plan'))['tasks'], [])
        self.input.write_text(ENTRY + '$exciton-transport\ninput=absent.toml\n$end\n')
        self.assertIn('not found', self.cli('--check', code=1))
        self.input.write_text(ENTRY + CHILD)
        self.network.write_text(NETWORK.replace('target = "A"', 'target = "missing"'))
        self.assertIn('known site IDs', self.cli('--check', code=1))
        self.assertFalse((self.root / 'cube-results').exists())

    def test_workflow_control_and_shared_result_paths_are_protected(self):
        self.input = self.root / 'result.json'
        original = ENTRY + CHILD.replace('output=results', 'output=.')
        self.input.write_text(original)
        self.assertIn('overwrite the workflow control', self.cli(code=1))
        self.assertEqual(self.input.read_text(), original)
        self.input = self.root / 'input'
        (self.root / 'network.json').write_text('{}')
        self.input.write_text(ENTRY + CHILD + '$kmc\ndo=1\ninput=network.json\noutput=results\n$end\n')
        self.assertIn('distinct output directories', self.cli('--check', code=1))
        self.assertFalse((self.root / 'results').exists())

    def test_toml_changed_after_validation_cannot_run(self):
        control = load_input(self.input)
        self.network.write_text(NETWORK.replace('seed = 42', 'seed = 43'))
        with self.assertRaisesRegex(ValueError, 'changed after workflow validation'):
            run_workflow(control)
        self.assertFalse((self.root / 'results').exists())

    def test_qc_cannot_replace_the_exciton_input(self):
        source = self.root / 'qc/transfer_integrals.csv'
        source.parent.mkdir()
        source.write_text(NETWORK)
        (self.root / 'manifest.json').write_text(json.dumps({
            'schema': 'cube-dimers-1', 'coordinate_unit': 'Angstrom', 'monomers': [], 'dimers': []}))
        self.input.write_text(ENTRY + CHILD.replace('models/network.toml', 'qc/transfer_integrals.csv')
                              + '$two-mol\ndo=1\ninput=manifest.json\noutput=qc\n$end\n')
        with patch('cube.workflow.molecular_jobs.dimer_points') as run:
            self.assertIn('overwrite $exciton-transport input', self.cli(code=1))
            run.assert_not_called()
        self.assertEqual(source.read_text(), NETWORK)
