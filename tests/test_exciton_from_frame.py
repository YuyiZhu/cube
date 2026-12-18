"""Real archive and triclinic image checks for the single-species converter."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import tomllib
import unittest

from cube.exciton.control import load_control
from cube.exciton.from_frame import network_text, prepare

ARCHIVE = Path(__file__).resolve().parents[1] / 'runs/e006_9-32_0_transport/data/geometry.h5'
PARAMS = dict(initial_site='1', duration=2e-8, trajectories=16, radius=10.,
              radiative=7.5e8, nonradiative=2.5e8)


@unittest.skipUnless(find_spec('numpy'), 'NumPy required for periodic geometry')
class ExcitonFrameTests(unittest.TestCase):
    def setUp(self):
        self.frame = {
            'frame': 7, 'cutoff_angstrom': 5.,
            'lattice_angstrom': [[20, 0, 0], [1, 30, 0], [4, 1, 40]],
            'monomers': [
                dict(id='1', transport_position_angstrom=[1, 1, 1], molecule_type='M'),
                dict(id='8', transport_position_angstrom=[4, 25, 1], molecule_type='M')],
            'dimers': [dict(mol_i='1', mol_j='8', image=[0, -1, 0], core_min_angstrom=3.)],
        }

    def test_triclinic_directed_pair_uses_unwrapped_centres(self):
        network = tomllib.loads(network_text(self.frame, **PARAMS))
        forward, reverse = network['hops']
        self.assertEqual(forward['displacement_angstrom'], [2, -6, 0])
        self.assertEqual(reverse['displacement_angstrom'], [-2, 6, 0])
        self.assertEqual((forward['source'], reverse['source']), ('1', '8'))

    def test_mixed_box_requires_a_species_and_preserves_isolated_molecules(self):
        self.frame['monomers'][1]['molecule_type'] = 'Na'
        with self.assertRaisesRegex(ValueError, 'mixed'):
            network_text(self.frame, **PARAMS)
        selected = tomllib.loads(network_text(self.frame, molecule_type='M', **PARAMS))
        self.assertEqual([s['id'] for s in selected['sites']], ['1'])
        self.assertNotIn('hops', selected)
        with self.assertRaisesRegex(ValueError, 'initial site'):
            network_text(self.frame, molecule_type='Na', **PARAMS)

    @unittest.skipUnless(find_spec('scipy'), 'SciPy required for contact search')
    def test_self_images_in_small_cells_use_the_strict_core_cutoff(self):
        self.frame.update(dimers=[], monomers=self.frame['monomers'][:1],
                          core_atom_numbers_one_based=[1], cutoff_angstrom=10.,
                          lattice_angstrom=[[8, 0, 0], [0, 10, 0], [0, 0, 30]])
        self.frame['monomers'][0]['coordinates_angstrom'] = [[0., 0., 0.]]
        network = tomllib.loads(network_text(self.frame, **PARAMS))
        self.assertEqual([h['displacement_angstrom'] for h in network['hops']],
                         [[8, 0, 0], [-8, 0, 0]])

    @unittest.skipUnless(find_spec('h5py') and find_spec('scipy'), 'HDF5 and SciPy required')
    def test_real_snapshot_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            job = Path(td) / 'example'
            report = prepare(ARCHIVE, job, frame=2000, **PARAMS)
            self.assertEqual((report['sites'], report['hops'], report['initial_neighbors']), (100, 826, 9))
            self.assertTrue((job / 'input').is_file())
            source = job / 'network.toml'
            config = load_control(source)
            self.assertEqual(len(config.hops), 826)
            for a, b in zip(config.hops[::2], config.hops[1::2], strict=True):
                self.assertEqual((a.source, a.target), (b.target, b.source))
                self.assertEqual(a.displacement_angstrom, tuple(-x for x in b.displacement_angstrom))
                self.assertAlmostEqual(a.rate_s_1, b.rate_s_1)
            with self.assertRaisesRegex(ValueError, 'new output directory'):
                prepare(ARCHIVE, job, frame=2000, **PARAMS)
            with self.assertRaisesRegex(ValueError, 'positive radius'):
                prepare(ARCHIVE, job / 'bad', **{**PARAMS, 'radius': -2.})
            self.assertFalse((job / 'bad').exists())
