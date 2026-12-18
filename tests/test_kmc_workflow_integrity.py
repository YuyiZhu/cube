"""Check the provenance of KMC inputs before using or overwriting data."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from cube._files import file_hash
from cube.workflow.control import load_input
from cube.workflow.runner import run_workflow


class KMCInputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.control = self.root / 'input'
        (self.root / 'manifest.json').write_text('{}')

    def entry(self, kmc, upstream=''):
        self.control.write_text(upstream + '$kmc\ndo=1\ncarriers=electron\n' + kmc + '\n$end\n')
        return load_input(self.control)

    def test_archived_site_energies_are_not_silently_overridden(self):
        for model in ('uniform', 'four-point-adiabatic', 'dos'):
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, 'remove site-energy-model'):
                self.entry(f'input=manifest.json\nsite-energy-model={model}')

    def test_check_only_carriers_of_automatically_consumed_tasks(self):
        for module, key, other in [('two-mol', 'couplings', 'reorganization'),
                                   ('reorganization-energy', 'reorganization', 'couplings')]:
            with self.subTest(module=module):
                upstream = f'${module}\ndo=1\ninput=manifest.json\ncarriers=hole\n$end\n'
                kmc = f'manifest=manifest.json\nsite-energy-model=uniform\n{other}=manifest.json'
                with self.assertRaisesRegex(ValueError, f'{module}.*carriers electron'):
                    self.entry(kmc, upstream).execution_plan()
                self.entry(kmc + f'\n{key}=manifest.json', upstream).execution_plan()
                self.entry('input=manifest.json', upstream).execution_plan()
                self.entry(kmc, upstream.replace('hole', 'hole,electron')).execution_plan()

    def test_report_collision_keeps_input_even_if_it_is_a_previous_report(self):
        report = self.root / 'cube-results/workflow.json'
        report.parent.mkdir()
        alias = self.root / 'network.json'
        alias.symlink_to(report)
        for original in ('{"schema":"cube-charge-network-1"}', '{"schema":"cube-workflow-1"}', 'broken'):
            report.write_text(original)
            with self.subTest(original=original), self.assertRaisesRegex(ValueError, 'must not overwrite'):
                run_workflow(self.entry('input=network.json'))
            self.assertEqual(report.read_text(), original)
        self.assertFalse((report.parent / 'charge-carrier').exists())

    def test_report_never_replaces_an_unrelated_file_on_failure(self):
        report = self.root / 'cube-results/workflow.json'
        report.parent.mkdir()
        report.write_text('{"schema":"other"}')
        with self.assertRaisesRegex(ValueError, 'unrelated file'):
            run_workflow(self.entry('input=manifest.json'))
        self.assertEqual(report.read_text(), '{"schema":"other"}')


@unittest.skipUnless(find_spec('numpy'), 'install transport extra')
class KMCGeometryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.snapshot = self.root / 'manifest.json'
        self.frame = {
            'schema': 'cube-dimers-1', 'coordinate_unit': 'Angstrom', 'frame': 3,
            'lattice_angstrom': [[10, 0, 0], [0, 10, 0], [0, 0, 10]],
            'monomers': [{'id': '1', 'elements': ['C', 'H'],
                          'coordinates_angstrom': [[-.5, 0, 0], [.5, 0, 0]],
                          'transport_position_angstrom': [1, 0, 0]}],
            'dimers': [{'id': '1_1_img_1_0_0', 'mol_i': '1', 'mol_j': '1', 'image': [1, 0, 0]}],
        }
        self.snapshot.write_text(json.dumps(self.frame))
        self.table = self.root / 'couplings.csv'
        self.table.write_text('dimer,mol_i,mol_j,VH_meV\n1_1_img_1_0_0,1,1,10\n')
        self.record = self.root / 'reorganization.json'
        self.quantum = {
            'schema': 'cube-reorganization-1', 'status': 'completed',
            'input': {'atoms': [['C', [7, 0, 0]], ['H', [8, 0, 0]]]},
            'results': {'hole': {'relaxation_ev': {'charged_relaxation': .18, 'neutral_relaxation': .12}}},
        }
        self.options = {'carriers': ['hole'], 'site-energy-model': 'uniform'}

    def assemble(self):
        from cube.transport.assembly import assemble
        self.record.write_text(json.dumps(self.quantum))
        return assemble(self.snapshot, self.table, {'1': str(self.record)}, self.options, {})

    def test_initial_qm_geometry_allows_translation_but_not_a_different_molecule(self):
        self.assertEqual(self.assemble()['provenance']['reorganization_geometries_checked'], 1)
        for atom in (['Na', [8, 0, 0]], ['H', [8.1, 0, 0]]):
            self.quantum['input']['atoms'][1] = atom
            with self.subTest(atom=atom), self.assertRaisesRegex(ValueError, 'geometry.*site 1'):
                self.assemble()
        del self.quantum['input']
        self.assertEqual(self.assemble()['provenance']['reorganization_geometries_checked'], 0)
        self.options['carriers'] = ['electron']
        with self.assertRaisesRegex(ValueError, 'missing electron.*site 1'):
            self.assemble()

    def test_xyz_archive_geometry_is_checked_against_the_starting_atoms(self):
        archive = self.root / 'monomers.zip'
        with ZipFile(archive, 'w') as output:
            output.writestr('a.xyz', '2\nmonomer\nC 0.5 0 0\nH 1.5 0 0\n')
        self.frame.update(schema='wren-dimers-2', output_sha256={'monomers.zip': file_hash(archive)})
        self.frame['monomers'] = [{'id': '1', 'xyz_member': 'a.xyz', 'transport_position_angstrom': [1, 0, 0]}]
        self.snapshot.write_text(json.dumps(self.frame))
        self.assertEqual(self.assemble()['provenance']['reorganization_geometries_checked'], 1)
        archive.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'archive changed'):
            self.assemble()

    def test_indexed_reorganization_rejected_before_publishing_kmc(self):
        config = self.root / 'input'
        config.write_text(
            '$kmc\ndo=1\nmanifest=manifest.json\ncouplings=couplings.csv\nreorganization=index.json\n'
            'site-energy-model=uniform\npair-reorganization-model=four-point-mean\ncarriers=hole\n'
            'output=transport\ntrajectories=32\nduration=1e-10\nsamples=11\nrelative-tolerance=10\n$end\n')
        (self.root / 'index.json').write_text('{"1":"reorganization.json"}')
        self.quantum['input']['atoms'][0][0] = 'Na'
        self.record.write_text(json.dumps(self.quantum))
        with self.assertRaisesRegex(ValueError, 'geometry.*site 1'):
            run_workflow(load_input(config))
        self.assertFalse((self.root / 'transport').exists())
        self.quantum['input']['atoms'][0][0] = 'C'
        self.record.write_text(json.dumps(self.quantum))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(run_workflow(load_input(config)), 0)
            self.assertEqual(run_workflow(load_input(config), resume=True), 0)
        network = json.loads((self.root / 'transport/network.json').read_text())
        self.assertEqual(network['provenance']['reorganization_geometries_checked'], 1)

    def test_default_pair_output_cannot_replace_an_explicit_kmc_source(self):
        table = self.root / 'qc/two-mol/transfer_integrals.csv'
        table.parent.mkdir(parents=True)
        table.write_bytes(self.table.read_bytes())
        (self.root / 'external.csv').symlink_to(table)
        (self.root / 'index.json').write_text('{"1":"reorganization.json"}')
        config = self.root / 'input'
        config.write_text('$two-mol\ndo=1\ninput=manifest.json\n$end\n'
                          '$kmc\ndo=1\nmanifest=manifest.json\ncouplings=external.csv\n'
                          'reorganization=index.json\nsite-energy-model=uniform\n$end\n')
        with patch('cube.workflow.molecular_jobs.dimer_points') as jobs:
            with self.assertRaisesRegex(ValueError, 'two-mol.*overwrite.*couplings'):
                run_workflow(load_input(config))
            jobs.assert_not_called()
        self.assertEqual(table.read_bytes(), self.table.read_bytes())

    def test_multiframe_target_is_resolved_before_publishing_pair_csv(self):
        entries = []
        for frame in (3, 8):
            path = self.root / f'{frame}.json'
            path.write_text(json.dumps({**self.frame, 'frame': frame}))
            entries.append({'frame': frame, 'manifest': path.name, 'sha256': file_hash(path)})
        (self.root / 'frames.json').write_text(json.dumps(
            {'schema': 'cube-frames-1', 'frame_count': 2, 'frames': entries}))
        (self.root / 'out').mkdir()
        (self.root / 'out/frame0003').symlink_to(self.root, target_is_directory=True)
        table = self.root / 'transfer_integrals.csv'
        table.write_bytes(self.table.read_bytes())
        (self.root / 'index.json').write_text('{"1":"reorganization.json"}')
        config = self.root / 'input'
        config.write_text('$two-mol\ndo=1\ninput=frames.json\noutput=out\n$end\n'
                          '$kmc\ndo=1\nmanifest=manifest.json\ncouplings=transfer_integrals.csv\n'
                          'reorganization=index.json\nsite-energy-model=uniform\n$end\n')
        with patch('cube.workflow.molecular_jobs.dimer_points') as jobs:
            with self.assertRaisesRegex(ValueError, 'two-mol.*overwrite.*couplings'):
                run_workflow(load_input(config), resume=True)
            jobs.assert_not_called()
        self.assertEqual(table.read_bytes(), self.table.read_bytes())

    def test_reorganization_cannot_replace_a_file_referenced_by_an_index(self):
        index = self.root / 'external/index.json'
        index.parent.mkdir()
        index.write_text('{"1":"../reorganization/1/reorganization.json"}')
        target = self.root / 'reorganization/1/reorganization.json'
        target.parent.mkdir(parents=True)
        stored = json.dumps(self.quantum)
        target.write_text(stored)
        config = self.root / 'input'
        config.write_text('$reorganization-energy\ndo=1\ninput=manifest.json\n$end\n'
                          '$kmc\ndo=1\nmanifest=manifest.json\ncouplings=couplings.csv\n'
                          'reorganization=external/index.json\nsite-energy-model=uniform\n$end\n')
        with patch('cube.workflow.reorganization_task.run_quantum_reorganization') as jobs:
            with self.assertRaisesRegex(ValueError, 'reorganization-energy.*overwrite.*reorganization'):
                run_workflow(load_input(config), resume=True)
            jobs.assert_not_called()
        self.assertEqual(target.read_text(), stored)

    def test_coupling_distances_must_match_when_available(self):
        self.frame['dimers'][0]['core_min_angstrom'] = 4.000123
        self.snapshot.write_text(json.dumps(self.frame))
        prefix = 'dimer,mol_i,mol_j,VH_meV,core_min_angstrom\n1_1_img_1_0_0,1,1,10,'
        self.table.write_text(prefix + '5\n')
        with self.assertRaisesRegex(ValueError, 'core_min_angstrom.*1_1_img'):
            self.assemble()
        for distance in ('4.000', ''):
            self.table.write_text(prefix + distance + '\n')
            self.assertEqual(len(self.assemble()['pairs']), 1)

    def test_automatic_sources_must_match_even_when_molecule_ids_match(self):
        control = self.root / 'input'
        self.record.write_text(json.dumps(self.quantum))
        other = self.root / 'other.json'
        control.write_text(
            '$two-mol\ndo=1\ninput=other.json\ncarriers=hole\n$end\n'
            '$reorganization-energy\ndo=1\ninput=manifest.json\ncarriers=hole\n$end\n'
            '$kmc\ndo=1\nmanifest=manifest.json\ncarriers=hole\nsite-energy-model=uniform\n$end\n')
        coupling = {'status': 'completed', 'csv': str(self.table)}
        reorg = {'status': 'completed', 'outputs': {'1': {'output': str(self.record)}}}
        with (patch('cube.workflow.molecular_jobs.dimer_points', return_value=coupling),
              patch('cube.workflow.reorganization_task.run_quantum_reorganization', return_value=reorg),
              patch('cube.transport.runner.run_network', return_value={'status': 'completed', 'output': 'test'}) as run,
              redirect_stdout(io.StringIO())):
            for changes in ({'frame': 4}, {'lattice_angstrom': [[11, 0, 0], [0, 10, 0], [0, 0, 10]]}):
                other.write_text(json.dumps({**self.frame, **changes}))
                with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, 'two-mol.*geometry source'):
                    run_workflow(load_input(control))
            run.assert_not_called()
            other.write_bytes(self.snapshot.read_bytes())
            self.assertEqual(run_workflow(load_input(control)), 0)
            run.assert_called_once()
            report = json.loads((self.root / 'cube-results/workflow.json').read_text())
            for task in ('two-mol', 'reorganization-energy'):
                self.assertEqual(report['tasks'][task]['geometry_source'],
                                 {'frame': 3, 'sha256': file_hash(self.snapshot)})

    def test_same_archive_hash_different_frame_is_rejected(self):
        from cube.transport.assembly import checked_task_output
        archive = self.root / 'geometry.h5'
        output = {'geometry_source': {'frame': 4, 'sha256': 'same'}}
        with self.assertRaisesRegex(ValueError, 'reorganization-energy.*frame'):
            checked_task_output('reorganization-energy', output, archive, self.frame, {str(archive): 'same'})
