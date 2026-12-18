"""Compare the programs produced by the current CMake build."""
import csv
import io
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from cube import Engine
from cube.rates import marcus, arrhenius, miller_abrahams

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get('CUBE_BIN_DIR', ROOT/'build/cmake/bin'))
COMMANDS = {
    'python': [sys.executable, '-m', 'cube.cli'],
    'cpp': [str(BIN/'ukmc-cpp')],
    'rust': [str(BIN/'ukmc-rust')],
    'fortran': [str(BIN/'ukmc-fortran')],
}


def run(command, *args):
    return subprocess.run([*command, *map(str, args)], cwd=ROOT, text=True, capture_output=True, timeout=30)


class ConformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = [command[0] for name, command in COMMANDS.items() if name != 'python' and not Path(command[0]).is_file()]
        if missing:
            raise RuntimeError('Build the CMake targets first (or set CUBE_BIN_DIR): ' + ', '.join(missing))

    def compare(self, model, steps, seed, until=None):
        outputs = {}
        args = [model, steps, seed] + ([] if until is None else [until])
        for name, command in COMMANDS.items():
            result = run(command, *args)
            self.assertEqual(result.returncode, 0, f'{name}: {result.stderr}')
            outputs[name] = list(csv.DictReader(io.StringIO(result.stdout)))
            self.assertIn('status=', result.stderr)
        reference = outputs['python']
        for name, rows in outputs.items():
            self.assertEqual(len(rows), len(reference), name)
            for actual, expected in zip(rows, reference):
                self.assertEqual(set(actual), set(expected))
                for key in expected:
                    if key in ('time', 'x', 'y', 'z'):
                        self.assertTrue(math.isclose(float(actual[key]), float(expected[key]), rel_tol=3e-13, abs_tol=1e-25), (name, key, actual, expected))
                    else:
                        self.assertEqual(int(actual[key]), int(expected[key]), (name, key))
        return reference

    def test_graph_and_reaction_trajectories(self):
        for filename in ['two_state', 'periodic_walk', 'birth_death', 'dimerization', 'absorption']:
            for seed in [0, 42, 987654321]:
                with self.subTest(model=filename, seed=seed):
                    self.compare(ROOT/f'examples/{filename}.kmc', 300, seed)
                    rows = self.compare(ROOT/f'examples/{filename}.kmc', 10000, seed, 10.0)
                    self.assertEqual(float(rows[-1]['time']), 10.0)

    def test_zero_events_zero_steps_zero_horizon(self):
        with tempfile.TemporaryDirectory() as tmp:
            model=Path(tmp)/'model.kmc'
            model.write_text('KMC1 graph 1 0 0')
            self.assertEqual(len(self.compare(model, 5, 42)),1)
            self.assertEqual(len(self.compare(model, 5, 42, 10)),2)
            self.assertEqual(len(self.compare(model, 0, 42, 10)),1)
            self.assertEqual(len(self.compare(model, 5, 42, 0)),1)

    def test_cutoff_at_and_immediately_before_an_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)/'clock.kmc'
            model.write_text('KMC1 graph 1 1 0 0 0 1 1 0 0')
            # Subtracting the current time from the cutoff used to miss the
            # event for seed 1 and overshoot the cutoff for seed 2076.
            for name, command in COMMANDS.items():
                for seed, step in [(1, 3), (2076, 2)]:
                    with self.subTest(language=name, seed=seed):
                        original = run(command, model, step, seed)
                        self.assertEqual(original.returncode, 0, original.stderr)
                        rows = list(csv.DictReader(io.StringIO(original.stdout)))
                        self.assertEqual(int(rows[-1]['step']), step)
                        # Use this implementation's timestamp to tolerate libm differences.
                        t = float(rows[-1]['time'])
                        for end, count, event in [(t, step, 0), (math.nextafter(t, -math.inf), step-1, -1)]:
                            result = run(command, model, step+1, seed, end)
                            self.assertEqual(result.returncode, 0, result.stderr)
                            self.assertIn(f'status=time_limit events={count} ', result.stderr)
                            cutoff = list(csv.DictReader(io.StringIO(result.stdout)))
                            self.assertEqual(cutoff[:-1], rows[:-1])
                            self.assertEqual(float(cutoff[-1]['time']), end)
                            self.assertEqual(int(cutoff[-1]['step']), count)
                            self.assertEqual(int(cutoff[-1]['event']), event)
                            self.assertEqual(float(cutoff[-1]['x']), count)

    def test_overflowed_wait_can_be_censored_by_a_finite_cutoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)/'slow.kmc'
            model.write_text('KMC1 graph 1 1 0 0 0 3e-308 1 0 0')
            for name, command in COMMANDS.items():
                with self.subTest(language=name):
                    result = run(command, model, 1, 1, 3)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('status=time_limit events=0 ', result.stderr)
                    rows = list(csv.DictReader(io.StringIO(result.stdout)))
                    self.assertEqual([(float(r['time']), int(r['event'])) for r in rows], [(0., -1), (3., -1)])
                    result = run(command, model, 1, 1)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('waiting time', result.stderr)

    def test_cli_accepts_only_portable_numeric_arguments(self):
        model = ROOT/'examples/two_state.kmc'
        self.compare(model, '002', '9007199254740991', '+.5e+1')
        for args in [('+1',), ('2 ',), ('1', '1_0'), ('1', '42#x'), ('1', '9007199254740992'),
                     ('1', '1', '1_0'), ('1', '1', '1#x'), ('1', '1', '1e309'), ('1', '1', '-1')]:
            for name, command in COMMANDS.items():
                with self.subTest(language=name, args=args):
                    result = run(command, model, *args)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertEqual(result.stdout, '')

    @unittest.skipUnless(Path('/dev/full').is_char_device(), 'requires a full device')
    def test_output_failure_is_not_reported_as_success(self):
        model = ROOT/'examples/two_state.kmc'
        with open('/dev/full', 'wb') as full:
            for name, command in COMMANDS.items():
                with self.subTest(language=name):
                    result = subprocess.run([*command, str(model), '2'], cwd=ROOT, text=True,
                                            stdout=full, stderr=subprocess.PIPE, timeout=30)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertNotIn('status=', result.stderr)

    def test_invalid_input_rejected_in_all_languages(self):
        invalid = [
            'KMC1 graph 1 1 0 0 0 -1 0 0 0',
            'KMC1 graph 1 1 0 0 0 NaN 0 0 0',
            'KMC1 graph 1 1 0 0 0 1e309 0 0 0',
            'KMC1 graph 1 1 0 0 1 1 0 0 0',
            'KMC1 graph 1 0 0 extra',
            'KMC1 reaction 0 0', 'KMC1 reaction 1 1 1 1 2',
            'KMC1 graph 1.0 0 0', 'KMC1 graph +1 0 0',
            'KMC1 graph 1 1 0 0 0 1d0 0 0 0',
            'KMC1 graph 1 2 0 0 0 1e308 0 0 0 0 0 1e308 0 0 0',
            'KMC1 reaction 1 1 9007199254740991 1 0 1',
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'invalid.kmc'
            for text in invalid:
                path.write_text(text)
                for name, command in COMMANDS.items():
                    with self.subTest(text=text, language=name):
                        result=run(command,path,2,1)
                        self.assertNotEqual(result.returncode,0,result.stdout)

    def test_generic_queue_all_languages(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('generic_example', ROOT/'examples/generic.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        model=module.queue_model()
        engine=Engine(model,42)
        list(engine.run(10000,100))
        expected=[len(model.data.jobs),model.data.completed,engine.steps]
        for binary in ['generic-cpp','generic-fortran','generic-rust']:
            result=run([str(BIN/binary)])
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual([int(n) for n in result.stdout.split()],expected,binary)

    def test_python_benchmark_uses_installed_package_and_current_io(self):
        model = ROOT/'examples/two_state.kmc'
        result = run([sys.executable, str(ROOT/'benchmarks/kernel.py')], model, 10, 42)
        self.assertEqual(result.returncode, 0, result.stderr)
        values = result.stdout.split()
        self.assertEqual(int(values[1]), 10)
        self.assertGreater(float(values[2]), 0.)

    def test_native_rate_laws_match_python(self):
        expected=[marcus(.01,.2,.05),arrhenius(1e12,.1),miller_abrahams(1e12,1,2,.1)]
        for binary in ['test-cpp','test-fortran']:
            result=run([str(BIN/binary)])
            self.assertEqual(result.returncode,0,result.stderr)
            actual=[float(x) for x in result.stdout.split()]
            for x,y in zip(actual,expected,strict=True):
                self.assertTrue(math.isclose(x,y,rel_tol=1e-13),(binary,x,y))


if __name__=='__main__':
    unittest.main()
