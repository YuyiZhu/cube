"""Check that the source manual's Python snippets read the actual example outputs."""
from importlib.util import find_spec
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class DocumentedExamplesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def python(self, *args):
        result = subprocess.run(
            [sys.executable, *args], cwd=self.work, text=True, capture_output=True,
            env=dict(os.environ, PYTHONPATH=str(ROOT/'src'), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def read_results(self, page):
        text = (ROOT / 'docs/site' / (page + '.md')).read_text(encoding='utf-8')
        blocks = re.findall(r'^```python\n(.*?)^```$', text, flags=re.M | re.S)
        self.assertTrue(blocks, page)
        return self.python('-c', '\n'.join(blocks))

    def example(self, folder, *files):
        origin = ROOT / 'examples' / folder
        target = self.work / 'examples' / folder
        target.mkdir(parents=True, exist_ok=True)
        for name in files:
            shutil.copyfile(origin / name, target / name)
        args = ('-m', 'cube', str(target / files[0]))
        self.python(*args, '--check')
        self.python(*args)
        self.python(*args, '--resume')

    def test_generic_kmc(self):
        fraction = float(self.read_results('kmc-core'))
        self.assertLess(abs(fraction - .8), .03)

    def test_exciton(self):
        self.example('exciton', 'input', 'chain.toml')
        self.example('exciton', 'input-quenching', 'quenching.toml')
        self.assertEqual(self.read_results('exciton').count('RMS (Å)'), 2)

    @unittest.skipUnless(find_spec('numpy'), 'dynamics extra required')
    def test_fragment_ensemble(self):
        self.example('surface-hopping', 'fragment-sites.input', 'fragment-sites.toml', 'fragment-sites.json')
        self.assertIn('MSD (bohr²)', self.read_results('fragment-hopping'))

    @unittest.skipUnless(find_spec('numpy'), 'dynamics extra required')
    def test_fob_sh(self):
        self.example('surface-hopping', 'fob-sh.input', 'fob-sh.toml', 'fob-sh.json', 'ethene-dimer.xyz')
        lines = self.read_results('fob-sh').splitlines()
        self.assertAlmostEqual(float(lines[0].split()[-1]), -.0018484446, places=9)
        self.assertAlmostEqual(float(lines[1].split()[2]), .258111, places=5)

    @unittest.skipUnless(find_spec('numpy') and find_spec('scipy'), 'transport extra required')
    def test_charge_and_capture(self):
        self.example('charge-carrier', 'input', 'chain.json')
        self.assertIn('rank 1', self.read_results('carrier-guide'))
        self.example('charge-carrier/traps', 'input-capture', 'chain-with-trap.json')
        self.assertIn('counts 5645 / 8192', self.read_results('first-capture'))
