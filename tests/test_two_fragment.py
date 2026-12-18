"""Capped fragment pairs through the same archive, CLI and SCF path used on materials."""

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import csv
from importlib.util import find_spec
import io
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cube.workflow.cli import main
from cube.workflow.control import load_input

EXAMPLE = Path(__file__).resolve().parents[1] / 'examples/two-fragment'
INTRA = 'f1_f2'
INTER = 'f1_f3_img_0_0_-1'


@unittest.skipUnless(
    all(find_spec(pkg) for pkg in ('pyscf', 'h5py', 'MDAnalysis')), 'workflow extra required'
)
class TwoFragmentTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.archive = self.root / 'geometry.h5'
        runpy.run_path(str(EXAMPLE / 'make_example.py'))['make_archive'](self.archive)
        self.input = self.root / 'input'
        self.template = (EXAMPLE / 'input').read_text()
        self.input.write_text(self.template)

    def run_cli(self, *options, expect=0):
        stderr = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            rc = main([str(self.input), *options])
        self.assertEqual(rc, expect, stderr.getvalue())
        return stderr.getvalue()

    def test_coupled_chain_and_periodic_contact_across_two_frames(self):
        import numpy as np

        self.run_cli('--only', 'two-fragment')
        for frame in (0, 1):
            directory = self.root / 'results' / f'frame{frame:04d}'
            with (directory / 'fragment_transfer_integrals.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r['pair'] for r in rows], [INTRA, INTER])
            for row in rows:
                bonded = row['pair'] == INTRA
                result = json.loads(Path(row['result_json']).read_text())
                self.assertEqual(set(result['scf']), {'dimer'})
                coupling = result['results']['electron']['methods']['pod2']['coupling_mev'][0][0]
                self.assertTrue(np.isfinite(coupling))
                self.assertAlmostEqual(float(row['VL_meV']), coupling)
                meta = result['control']['fragment_pair']
                self.assertEqual(meta['intramolecular'], bonded)
                self.assertEqual(meta['frame'], frame)
                self.assertEqual(meta['b_image'], [0, 0, 0 if bonded else -1])
                self.assertEqual(meta['direct_bonds_local_one_based'], [[2, 3]] if bonded else [])
                roles = Counter(a['role'] for a in meta['qm_atom_map'])
                self.assertEqual(
                    roles, Counter(fragment=4, retained_hydrogen=6, link_hydrogen=0 if bonded else 2)
                )
                count = len(meta['qm_atom_map'])
                size = int((directory / row['pair'] / 'capped.xyz').read_text().splitlines()[0])
                self.assertEqual(count, size)
                atoms = result['input']
                groups = atoms['postprocessing']['atom_indices_zero_based']
                self.assertEqual(groups[0] + groups[1], list(range(size)))
                self.assertTrue(
                    all(
                        meta['qm_atom_map'][i]['side'] == 'AB'[side]
                        for side, group in enumerate(groups)
                        for i in group
                    )
                )
                if not bonded:
                    a, b = atoms['fragment_a'], atoms['fragment_b']
                    self.assertAlmostEqual(b[0][1][2] - a[0][1][2], -4 + 0.2 * frame, places=5)
                    for side in ('A', 'B'):
                        records = [r for r in meta['qm_atom_map'] if r['side'] == side]
                        cap = next(r for r in records if r['role'] == 'link_hydrogen')
                        anchor = next(r for r in records if r.get('local_atom') == cap['anchor_local_atom'])
                        xyz = a + b
                        delta = np.subtract(xyz[cap['qm_atom'] - 1][1], xyz[anchor['qm_atom'] - 1][1])
                        self.assertAlmostEqual(np.linalg.norm(delta), cap['length_angstrom'])
                        self.assertEqual(cap['removed_local_atom'], 3)
        checkpoint = self.root / 'results/frame0000' / INTRA / 'ab.chk'
        timestamp = checkpoint.stat().st_mtime_ns
        self.run_cli('--resume')
        self.assertEqual(checkpoint.stat().st_mtime_ns, timestamp)
        report = json.loads((self.root / 'cube-results/workflow.json').read_text())
        frames = report['tasks']['two-fragment']['frames'].values()
        self.assertTrue(all(pair['reused'] for frame in frames for pair in frame['outputs'].values()))
        self.input.write_text(self.template.replace('carriers = electron', 'carriers = hole'))
        self.assertIn('identical inputs', self.run_cli('--resume', expect=1))
        self.assertEqual(checkpoint.stat().st_mtime_ns, timestamp)

    def test_fail_before_starting_any_scf_in_the_frame(self):
        import h5py
        from cube.workflow.hdf_archive import _digest

        # First archived pair is valid. Changing C to N on chain 2 makes the next pair odd.
        with h5py.File(self.archive, 'r+') as h:
            h['topology/element'][10] = b'N'
            h.attrs['content_sha256'] = _digest(h)
        with patch('cube.workflow.fragment_pairs._run_batch') as scf:
            error = self.run_cli(expect=1)
            self.assertIn(f'frame 0, {INTER}: capped pair has an odd electron count (33)', error)
            self.assertIn(
                "Cut bonds (anchor, removed), local atom numbers: {'A': [(2, 3)], 'B': [(2, 3)]}", error
            )
            scf.assert_not_called()
        report = json.loads((self.root / 'cube-results/workflow.json').read_text())
        self.assertEqual(report['status'], 'failed')
        self.assertFalse((self.root / 'results').exists())

    def test_standalone_and_main_routing_and_scope(self):
        body = self.template.replace('do = 1\n', '').replace('pair-scope = all', 'pair-scope = intra-chain')
        self.input.write_text('$charge-carrier\ndo = 1\ntwo-fragment = 1\n$end\n' + body)
        plan = load_input(self.input).plan(['two-fragment'])
        self.assertEqual(plan['tasks'], ['two-fragment'])
        self.assertEqual(plan['module_owners']['two-fragment'], ['charge-carrier'])
        self.assertIn(f'unknown fragment-pairs: {INTER}', self.run_cli('--only', 'two-fragment', expect=1))
        self.input.write_text(
            self.template.replace('pair-scope = all', 'pair-scope = inter-chain')
            .replace(f'{INTRA},{INTER}', INTER)
            .replace('threads = 1', 'threads = 1\ncap-bond-angstrom = 1.09')
        )
        self.run_cli()
        directory = self.root / 'results/frame0000'
        result = json.loads((directory / INTER / 'transfer.json').read_text())
        caps = [
            a for a in result['control']['fragment_pair']['qm_atom_map'] if a['role'] == 'link_hydrogen'
        ]
        self.assertEqual([a['length_angstrom'] for a in caps], [1.09, 1.09])
        self.assertFalse((directory / INTRA).exists())

    def test_self_image_is_distinct_and_rigid_hydrogen_constraint_is_not_a_cut_bond(self):
        import numpy as np
        from cube.workflow.fragment_pairs import _bond_neighbors, _capped_pair

        elements = ['C', 'C', 'H', 'H', 'H', 'H', 'H', 'H']
        covalent = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7)]
        neighbors = _bond_neighbors(covalent + [(2, 3)], elements)
        self.assertEqual(neighbors[2], [0])
        self.assertEqual(_bond_neighbors([(0, 1)], ['H', 'H']), [[1], [0]])
        xyz = np.array(
            [
                [0, 0, 0],
                [1.5, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [0, -1, 0],
                [1.5, 1, 0],
                [1.5, 0, 1],
                [1.5, -1, 0],
            ]
        )
        single = {1: dict(mol_id=1, number=1, local_atom_numbers_one_based=[1])}
        pair = dict(
            fragment_id=[1, 1],
            mol_id=[1, 1],
            b_image=[1, 0, 0],
            same_molecule=True,
            intramolecular=False,
            min_angstrom=8.0,
        )
        cell = np.array([[8.0, 1.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 10.0]])
        args = (single, {1: (0, len(xyz))}, neighbors, elements, xyz, cell, 1.09)
        atoms, n_a, meta = _capped_pair(pair, *args)
        self.assertEqual(meta['direct_bonds_local_one_based'], [])
        self.assertEqual(n_a, 5)
        self.assertTrue(np.allclose(np.subtract(atoms[n_a][1], atoms[0][1]), cell[0]))
        with self.assertRaisesRegex(ValueError, 'overlapping fragment'):
            _capped_pair(dict(pair, b_image=[0, 0, 0], intramolecular=True), *args)
        with self.assertRaisesRegex(ValueError, 'separate capped fragments have odd electron counts'):
            _capped_pair(pair, single, {1: (0, len(xyz))}, neighbors, ['N', *elements[1:]], xyz, cell, 1.09)


if __name__ == '__main__':
    unittest.main()
