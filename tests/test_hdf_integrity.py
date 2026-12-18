"""Verify geometry and neighbor tables together, before dispatching QM or KMC."""
from importlib.util import find_spec
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from cube.workflow.control import load_input
from cube.workflow.frame_geometry import ArchiveFrame, indexed_xyz, load_frame
from cube.workflow.runner import _dataset_sources, _load_dataset, run_workflow

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / 'runs/e006_9-32_0_transport/data'


@unittest.skipUnless(find_spec('h5py'), 'requires HDF5 support')
class ArchiveIntegrityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / 'geometry.h5'
        self.settings = {'input': str(self.path)}

    def copy_archive(self):
        shutil.copyfile(CASE / 'geometry.h5', self.path)

    def translate_first_molecule(self):
        import h5py
        with h5py.File(self.path, 'r+') as h:
            end = h['topology/molecule_offset'][1]
            self.assertEqual(end, 86)
            h['geometry/positions'][0, :end, 0] += 10

    def test_rigid_translation_keeps_internal_geometry_but_invalidates_contacts(self):
        self.copy_archive()
        selected, = _dataset_sources(self.settings, None)
        self.assertEqual(selected, ArchiveFrame(self.path, 2000))
        data = _load_dataset(self.settings, selected, self.root)
        self.assertEqual((data['frame'], len(data['monomers']), len(data['dimers'])), (2000, 100, 413))
        self.translate_first_molecule()
        with self.assertRaisesRegex(ValueError, 'changed after frame selection'):
            load_frame(selected)
        for reader in (lambda: _dataset_sources(self.settings, None),
                       lambda: load_frame(self.path),
                       lambda: load_frame(ArchiveFrame(self.path, 2000)),
                       lambda: indexed_xyz(self.path, 'frame2000.mol1')):
            with self.assertRaisesRegex(ValueError, 'content_sha256 mismatch'):
                reader()

    def test_unsigned_legacy_archive_remains_readable(self):
        import h5py
        self.copy_archive()
        with h5py.File(self.path, 'r+') as h:
            del h.attrs['content_sha256']
        selected, = _dataset_sources(self.settings, None)
        self.assertEqual(load_frame(selected)['frame'], 2000)
        self.assertEqual(load_frame(self.path)['molecule_count'], 100)

    @unittest.skipUnless(find_spec('MDAnalysis'), 'requires extraction extra')
    def test_new_archive_verified_once_for_all_frames_from_selection(self):
        from cube.workflow import hdf_archive
        from cube.workflow.dimers import extract_dimers_monomers
        example = load_input(ROOT / 'examples/lammps/input')
        options = dict(example.sections['get_dimers_monomers'], output=str(self.path))
        self.assertEqual(extract_dimers_monomers(options), self.path)
        for settings, extracted in ((self.settings, None), ({}, self.path)):
            with patch.object(hdf_archive, '_digest', wraps=hdf_archive._digest) as digest:
                sources = _dataset_sources(settings, extracted)
                self.assertEqual([load_frame(frame)['frame'] for frame in sources], [0, 1])
                digest.assert_called_once()
        self.assertEqual(extract_dimers_monomers(options, resume=True), self.path)

    @unittest.skipUnless(find_spec('scipy'), 'requires DOS extra')
    def test_gdma_thole_rejects_a_changed_archive_before_reusing_site_energies(self):
        self.copy_archive()
        self.translate_first_molecule()
        control = self.root / 'input'
        control.write_text('$dos\ndo=1\nmode=gdma-thole\ninput=geometry.h5\ncpu-cores=1\n'
                           f'site-energies={CASE / "site-energies.csv"}\noutput=results\n$end\n')
        with self.assertRaisesRegex(RuntimeError, 'content_sha256 mismatch'):
            run_workflow(load_input(control), resume=True)
        self.assertFalse((self.root / 'results').exists())
