"""Exercise the material KMC publication and reuse boundary on real files."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
import io
import json
import tempfile
import unittest

from cube._files import fingerprint
from cube.transport.config import normalize
from cube.transport.runner import run_network


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class TransportIntegrity(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name)
        self.data = json.loads((Path(__file__).resolve().parents[1] /
                                'examples/charge-carrier/chain.json').read_text())
        self.cfg = normalize({'duration': '1e-10', 'trajectories': '32', 'samples': '11',
                              'relative-tolerance': '10'}, self.path)

    def run_job(self, resume=False):
        with redirect_stdout(io.StringIO()):
            return run_network(self.data, self.cfg, self.path, {}, resume=resume)

    def test_missing_or_modified_result_rejected_even_with_artifacts_present(self):
        self.assertEqual(self.run_job()['status'], 'completed')
        self.assertTrue(self.run_job(True)['reused'])
        result = self.path / 'result.json'
        original = result.read_text()
        for field in ('carriers', 'output_sha256', 'status', 'input', 'schema', 'result_sha256'):
            with self.subTest(field=field):
                record = json.loads(original)
                record.pop(field)
                result.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, 'cannot resume'):
                    self.run_job(True)
        record = json.loads(original)
        record['carriers']['electron']['total_events'] += 1
        result.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'missing/changed'):
            self.run_job(True)

    def test_truncated_manifest_cannot_hide_missing_files(self):
        self.run_job()
        result = self.path / 'result.json'
        record = json.loads(result.read_text())
        record['output_sha256'].pop('electron.kmc')
        (self.path / 'electron.kmc').unlink()
        record.pop('result_sha256')
        record['result_sha256'] = fingerprint(record)
        result.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'missing/changed'):
            self.run_job(True)

    def test_partial_cap_can_be_reused_without_observations(self):
        self.cfg['max-events'] = 1
        self.assertEqual(self.run_job()['status'], 'partial')
        self.assertFalse((self.path / 'hole_observations.csv').exists())
        self.assertTrue(self.run_job(True)['reused'])

    def test_short_ensemble_can_be_reused_without_observations(self):
        self.cfg['trajectories'] = 2
        self.assertEqual(self.run_job()['status'], 'partial')
        self.assertTrue(self.run_job(True)['reused'])

    def test_dangling_symlink_cannot_redirect_artifacts(self):
        target = self.path / 'unrelated'
        (self.path / 'electron.kmc').symlink_to(target)
        with self.assertRaisesRegex(ValueError, 'symbolic links'):
            self.run_job()
        self.assertFalse(target.exists())
        self.assertFalse((self.path / 'result.json').exists())

    def test_network_rejects_json_null_and_boolean_site_ids(self):
        for bogus in (None, True, False):
            with self.subTest(bogus=bogus):
                self.data['sites'][0]['id'] = bogus
                self.data['pairs'][0].update(source=bogus, target=bogus)
                with self.assertRaisesRegex(ValueError, 'IDs'):
                    self.run_job()
                self.assertFalse((self.path / 'result.json').exists())
