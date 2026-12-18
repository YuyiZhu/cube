"""Public first-capture workflow, independent from stationary transport."""
from contextlib import redirect_stderr, redirect_stdout
import csv
from importlib.util import find_spec
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest

from cube.transport.config import normalize, preflight
from cube.workflow.control import load_input
from cube.workflow.cli import main
from cube.workflow.runner import run_workflow


EXAMPLE = Path(__file__).resolve().parents[1] / 'examples/charge-carrier/traps'


class CaptureControl(unittest.TestCase):
    def test_invalid_injection_caught_before_running(self):
        valid = {'input': 'chain-with-trap.json', 'trap-sites': 'Na1', 'capture-start': 'site:A'}
        for change in ({'capture-start': 'site:Na1'}, {'capture-start': 'site:a'},
                       {'capture-start': 'Na1'}, {'capture-duration': 'nan'},
                       {'capture-trajectories': '0'}, {'capture-trajectories': '2000001'}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'capture-'):
                preflight(normalize({**valid, **change}, EXAMPLE), [])
        for setting in ({'capture-duration': '1'}, {'capture-trajectories': '4'}, {'capture-start': 'outside'}):
            with self.subTest(setting=setting), self.assertRaisesRegex(ValueError, 'capture-'):
                normalize(setting, EXAMPLE)


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class CaptureWorkflow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        shutil.copy(EXAMPLE / 'chain-with-trap.json', self.root)
        self.control = self.root / 'input'
        self.output = self.root / 'out'
        self.text = (EXAMPLE / 'input-capture').read_text().replace(
            '../../../build/charge-carrier/traps/capture', 'out').replace(
            'trajectories = 2048', 'trajectories = 256').replace('samples = 51',
            'samples = 21\nrelative-tolerance = 1')
        self.control.write_text(self.text)

    def run_task(self, resume=False):
        control = load_input(self.control)
        self.assertEqual(control.plan()['tasks'], ['kmc'])
        with redirect_stdout(io.StringIO()):
            rc = run_workflow(control, resume=resume)
        result = json.loads((self.output / 'result.json').read_text())
        return rc, result['carriers']['electron']

    def test_check_validates_network_but_does_not_run_or_create_files(self):
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main([str(self.control), '--check']), 0)
        checked = json.loads(stdout.getvalue())['check']['kmc']['electron']
        self.assertEqual((checked['sites'], checked['positive_channels'], checked['periodic_transport_rank']),
                         (2, 4, 1))
        path = self.root / 'chain-with-trap.json'
        broken = json.loads(path.read_text())
        broken['pairs'][-1]['coupling_ev']['electron'] = 0.
        path.write_text(json.dumps(broken))
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(main([str(self.control), '--plan']), 0)
            self.assertEqual(main([str(self.control), '--check']), 1)
        self.assertIn('connect', errors.getvalue())
        self.assertFalse(self.output.exists())
        self.assertFalse((self.root / 'cube-results').exists())

    def test_first_capture_checks_deadline_reference_and_no_change_to_transport(self):
        import numpy as np
        rc, report = self.run_task()
        self.assertEqual(rc, 0)
        capture = report.pop('first_capture')
        self.assertEqual(capture['initial_probabilities'], [1., 0.])
        self.assertEqual(capture['trajectories'], 8192)
        self.assertEqual(capture['duration_s'], 2e-11)
        sampled, reference = capture['sampled'], capture['reference']
        c = json.loads((self.output / 'electron_rates.json').read_text())[2]['rate_s_1']
        expected = -math.expm1(-c * 2e-11)
        self.assertAlmostEqual(sampled['probability'], expected, delta=.025)
        self.assertAlmostEqual(sampled['restricted_mean_s'] * c, expected, delta=.025)
        self.assertEqual(sampled['hits'] + sampled['no_hit_by_deadline'], 8192)
        if find_spec('scipy'):
            self.assertAlmostEqual(reference['probability'], expected)
            self.assertAlmostEqual(reference['mean_first_passage_s'] * c, 1.)
            self.assertAlmostEqual(reference['restricted_mean_s'] * c, expected)
        with np.load(self.output / capture['samples']) as raw:
            self.assertEqual(int(raw['hit'].sum()), sampled['hits'])
            # Hops to the same ID in the adjacent cell are marginalized here only.
            np.testing.assert_array_equal(raw['events'], raw['hit'])
            self.assertTrue(np.all(raw['observed_time_s'][~raw['hit']] == 2e-11))
        with (self.output / capture['curve']).open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 21)
        self.assertEqual(float(rows[0]['probability']), 0)
        self.assertEqual(float(rows[-1]['probability']), sampled['probability'])
        self.assertEqual(self.run_task(True)[0], 0)
        (self.output / capture['curve']).unlink()
        with self.assertRaisesRegex(ValueError, 'missing/changed'):
            self.run_task(True)
        self.control.write_text('\n'.join(line for line in self.text.splitlines()
                                         if not line.startswith('capture-')).replace('output = out', 'output = base'))
        self.output = self.root / 'base'
        self.assertEqual(self.run_task()[1], report)

    def test_zero_hits_still_have_an_upper_confidence_bound_and_per_carrier_time(self):
        text = self.text.replace('site:A', 'outside').replace('capture-trajectories = 8192', 'capture-trajectories = 8')
        self.control.write_text(text.replace('capture-duration = 2e-11', 'electron-duration = 1e-25'))
        rc, report = self.run_task()
        self.assertEqual(rc, 2)  # no transport signal, but the deadline was reached
        capture = report['first_capture']
        self.assertEqual(capture['duration_s'], 1e-25)
        self.assertEqual(capture['status'], 'completed')
        self.assertEqual(capture['sampled']['probability'], 0.)
        self.assertGreater(capture['sampled']['wilson95'][1], 0.)
        self.assertEqual(capture['sampled']['no_hit_by_deadline'], 8)

    def test_unknowns_from_event_cap_have_bounds_not_false_negatives(self):
        import numpy as np
        from cube.transport.passage import _curve, _summary
        samples = dict(initial_site=np.zeros(4, int), final_site=np.array([0, 0, 1, 1]),
                       observed_time_s=np.array([.5, 1., .5, 1.]), events=np.ones(4, int),
                       hit=np.array([False, False, True, True]), capped=np.array([True, False, False, False]))
        summary = _summary(['A', 'T'], np.array([False, True]), samples, 1.)
        self.assertIsNone(summary['probability'])
        self.assertIsNone(summary['wilson95'])
        self.assertEqual(summary['fraction_bounds'], [.5, .75])
        self.assertEqual(summary['restricted_mean_bounds_s'], [.75, .875])
        middle, last = _curve([.5, 1.], samples, {})
        self.assertEqual(middle['probability'], .25)
        self.assertIsNone(last['probability'])
        self.assertEqual((last['fraction_min'], last['fraction_max']), (.5, .75))

    def test_conditioned_start_and_multiple_targets(self):
        import numpy as np
        from cube.transport.passage import _initial, _summary
        ids = ['A', 'B', 'T', 'U']
        mask = np.array([False, False, True, True])
        initial = _initial(ids, np.array([.01, .03, .45, .51]), mask, 'outside')
        np.testing.assert_allclose(initial, [.25, .75, 0., 0.])
        samples = dict(initial_site=np.array([0, 1, 1]), final_site=np.array([2, 1, 3]),
                       observed_time_s=np.array([.2, 1., .1]), events=np.ones(3, int),
                       hit=np.array([True, False, True]), capped=np.zeros(3, bool))
        summary = _summary(ids, mask, samples, 1.)
        self.assertEqual(summary['by_site']['T']['probability'], 1/3)
        self.assertEqual(summary['by_site']['U']['probability'], 1/3)
        self.assertEqual(summary['probability'], 2/3)
