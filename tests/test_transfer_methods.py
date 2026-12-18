"""End-to-end method selection, numerical conventions and independent inputs."""
from contextlib import redirect_stdout
import csv
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

from cube.quantum.config import canonical
from cube.quantum.control import load_control
from cube.workflow.control import load_input

try:
    import numpy as np
except ImportError:
    np = None


BASE = Path(__file__).resolve().parents[1] / 'examples/quantum/methods'


class Control(unittest.TestCase):
    def test_pair_partition(self):
        from cube.workflow.molecular_jobs import _check_pair_fragments
        packet = dict(pi_a=[[1, 2, 3, .1]], pi_b=[[4, 5, 6, .3]])
        _check_pair_fragments("aom", packet, 3, 6)
        with self.assertRaisesRegex(ValueError, "centers and anchors"):
            _check_pair_fragments("aom", dict(packet, pi_a=[[1, 2, 7, .1]]), 3, 7)
        _check_pair_fragments("almo", dict(fragments=[[2,1],[4,3]]), 2, 4)
        with self.assertRaisesRegex(ValueError, "complete A and B"):
            _check_pair_fragments("cdft", dict(fragments=[[1,3],[2,4]]), 2, 4)

    def test_cli_rejects_multiple_methods_before_computing(self):
        from contextlib import redirect_stderr
        from cube.quantum.cli import main
        message = io.StringIO()
        with redirect_stderr(message), self.assertRaises(SystemExit) as error:
            main(['--method', 'ET-FMO', '--method', 'DIPRO'])
        self.assertEqual(error.exception.code, 2)
        self.assertIn('only once', message.getvalue())

    def test_normalization(self):
        self.assertEqual(['et_fmo', 'pod2gs', 'esid', 'fo_dft', 'zindo_s'],
                         [canonical(n) for n in ['EF-FMO', 'POS2GS', 'ESD', 'FO-DFT', 'ZINDO/S']])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'input'
            common = f'$two-mol\ndo=1\ninput={BASE}/manifest.json\n'
            for text in ['DIPRO,dipro', 'ET-FMO,EF-FMO', 'POD2GS,POS2GS', 'GMH', 'MOO']:
                path.write_text(common+'transfer-integrals-method='+text+'\n$end\n')
                with self.assertRaises(ValueError):
                    load_input(path)
            path.write_text(common+'transfer-integrals-method=POD,POS2GS\n$end\n')
            with self.assertRaisesRegex(ValueError, 'exactly one'):
                load_input(path)
            path.write_text(common+'transfer-integrals-method=POS2GS\n$end\n')
            self.assertEqual(load_input(path).sections['two-mol']['transfer-integrals-method'], ['pod2gs'])

    def test_data_paths_and_check_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 't.toml'
            suffix = '[output]\nfile="out.json"\n'
            text = ('schema_version=1\n[input]\ndata="s.json"\n[calculation]\n'
                    'methods=["AOM"]\ncarriers=["hole"]\n'+suffix)
            (path.parent/'s.json').write_text('{"hole":{"aom":{"xyz_file":"geom.xyz"}}}')
            (path.parent/'geom.xyz').write_text('deliberately not parsed')
            path.write_text(text)
            job = load_control(path)
            self.assertEqual(job.inputs['hole']['aom']['xyz_file'], str(path.parent/'geom.xyz'))
            path.write_text(text.replace('out.json','geom.xyz'))
            with self.assertRaisesRegex(ValueError,'overwrite'):
                load_control(path)


@unittest.skipUnless(np is not None,'requires NumPy')
class Overlap(unittest.TestCase):
    def test_aom_and_moo(self):
        from cube.quantum.transfer_data import evaluate
        from cube.surface_hopping.fob_input import read_fob_model
        from cube.surface_hopping.fob import FOBModel
        packet = json.loads((BASE/'pairs/frame0000/1_2.json').read_text())['hole']['AOM']
        path = BASE.parents[1]/'surface-hopping'
        packet['xyz_file'] = str(path/'ethene-dimer.xyz')
        params, _ = read_fob_model(path/'fob-sh.json')
        _, _, _, _, _, info = FOBModel(params).evaluate_moving(np.asarray(params.coordinates), None)
        s = evaluate('aom', packet)['overlap']
        self.assertAlmostEqual(s, info['site_overlap'][0][1], places=12)
        for row in packet['pi_b']:
            row[-1] *= -3
        self.assertAlmostEqual(evaluate('AOM', packet)['overlap'], -s)
        self.assertAlmostEqual(evaluate('MOO', dict(scale_ev=-2, overlap=s))['coupling_ev'][0][0], -2*s)
        with self.assertRaises(ValueError):
            evaluate('AOM', dict(packet, pi_a=packet['pi_b']))

    def test_method_data_workflow_and_resume(self):
        from cube.workflow.runner import run_workflow
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            path = root/'input'
            path.write_text(f'$two-mol\ndo=1\ninput={BASE}/manifest.json\n'
                            'method-data-dir = pairs\ncarriers = hole\n'
                            'transfer-integrals-method = FCD\noutput=result\n$end\n')
            data = root/'pairs/frame0000/1_2.json'
            data.parent.mkdir(parents=True)
            q = [[0,1],[1,0]]
            packet = {'hole':{'fcd':dict(energies_ev=[0,.2],charge_difference_e=q),
                              'gmh':dict(energies_ev=[0,.4],dipoles_au=[q,q,q])}}
            data.write_text(json.dumps(packet))
            self.assertEqual(run_workflow(load_input(path)),0)
            with (root/'result/transfer_integrals.csv').open() as stream:
                row = next(csv.DictReader(stream))
            self.assertAlmostEqual(float(row['VH_meV']),100.)
            self.assertFalse(list(root.rglob('*.chk')))
            self.assertEqual(run_workflow(load_input(path),resume=True),0)
            data.write_text(json.dumps(packet,indent=2))
            with self.assertRaisesRegex(ValueError,'existing method-data'):
                run_workflow(load_input(path),resume=True)


@unittest.skipUnless(np is not None and importlib.util.find_spec('pyscf'),'requires PySCF')
class Electronic(unittest.TestCase):
    def test_checkpoint_and_live(self):
        from cube.quantum.checkpoints import calculate_from_checkpoints
        from cube.quantum.transfer import calculate_transfer, SCFConfig
        from cube.workflow.runner import run_workflow
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            path = root/'input'
            common = (f'input={BASE}/manifest.json\nmethod=hf\nbasis-set=sto-3g\nthreads=1\n')
            atoms = json.loads((BASE/'manifest.json').read_text())['dimers'][0]
            coords = list(zip(atoms['elements'], atoms['coordinates_angstrom']))
            with self.assertRaisesRegex(ValueError, 'exactly one'):
                calculate_transfer(coords[:6], coords[6:], methods=['DIPRO', 'ESD'])
            got = {}
            for alias in ('EF-FMO', 'DIPRO', 'POD', 'POD2L', 'POS2GS', 'FO-DFT', 'MOO', 'orbital_fcd'):
                method = canonical(alias)
                scales = {'hole': -1.2, 'electron': 2.} if method == 'moo' else {}
                lines = ''.join(f'moo-scale-{k}-ev={v}\n' for k, v in scales.items())
                path.write_text('$one-mol\ndo=1\n'+common+f'output=mono-{method}\n$end\n$two-mol\ndo=1\n'
                                +common+f'transfer-integrals-method={alias}\n{lines}output={method}\n$end\n')
                self.assertEqual(run_workflow(load_input(path)), 0)
                saved = json.loads((root/method/'1_2/transfer.json').read_text())
                got[method] = saved['results']
                live = calculate_transfer(coords[:6],coords[6:], config=SCFConfig(xc='hf',basis='sto-3g',threads=1),
                                          methods=[alias], moo_scale_ev=scales)
                for channel in ('hole','electron'):
                    methods = saved['results'][channel]['methods']
                    self.assertEqual(list(methods), [method])
                    self.assertAlmostEqual(methods[method]['scalar_magnitude_ev'],
                        live['results'][channel]['methods'][method]['scalar_magnitude_ev'],places=7)
            for channel in ('hole','electron'):
                v = got['et_fmo'][channel]['methods']['et_fmo']
                d = got['dipro'][channel]['methods']['dipro']
                h = np.array(d['orthogonal_hamiltonian_hartree'])*27.21138602
                for key, value in [('site_a_ev',h[0,0]),('site_b_ev',h[1,1]),('coupling_ev',h[0,1])]:
                    self.assertAlmostEqual(v[key][0][0], value, places=6)
            for method in ('pod','pod2l','pod2gs'):
                path.write_text('schema_version=1\n[input]\ndimer="dipro/1_2/ab.chk"\n'
                                f'[calculation]\nmethods=["{method}"]\nthreads=1\n'
                                '[fragments]\na_atoms="1-6"\nb_atoms="7-12"\n[output]\nfile="out.json"')
                r = calculate_from_checkpoints(load_control(path))
                self.assertEqual(set(r['scf']), {'dimer'})
                self.assertEqual(r['results']['hole']['methods'][method], got[method]['hole']['methods'][method])
