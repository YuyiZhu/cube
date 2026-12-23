"""Two-stage four-point controls, electronic consistency and restart integrity."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from cube.workflow.control import load_input

try:
    import geometric
    import numpy as np
    import pyscf
    from cube.workflow import preoptimization as pre, xtb_engine
    from cube.workflow.embedding import FrozenMM
    from cube.workflow.lj import LennardJones
except ImportError:
    pre = None


WATER = [('O', (0., 0., 0.)), ('H', (.72, .66, 0.)), ('H', (-.79, .63, 0.))]


class ControlTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root/'water.xyz').write_text('3\nwater\nO 0 0 0\nH .72 .66 0\nH -.79 .63 0\n')

    def load(self, extra='', section='reorganization-energy'):
        path = self.root/'input'
        path.write_text(f'${section}\ndo = 1\nxyz = water.xyz\nthreads = 3\n' + extra + '\n$end\n')
        return load_input(path).sections[section]

    def test_old_input_stays_direct_and_defaults_have_independent_limits(self):
        legacy = self.load()
        self.assertNotIn('preopt-method', legacy)
        self.assertEqual(legacy, self.load('preopt-method = off'))
        opts = self.load('preopt-method = GFN2-xTB\nopt-maxsteps = 21\nmax-cycle = 45')
        self.assertEqual({k: v for k, v in opts.items() if k.startswith('preopt-')}, {
            'preopt-method': 'gfn2-xtb', 'preopt-maxsteps': 100, 'preopt-hessian': True,
            'preopt-threads': 3, 'preopt-accuracy': .001, 'preopt-max-cycle': 300, 'preopt-reproject': False})
        self.assertEqual((opts['opt-maxsteps'], opts['max-cycle']), (21, 45))

    def test_override_and_gpu_target(self):
        opts = self.load('''qc-engine = gpu-pyscf
method = b3lyp
preopt-method = gfn2-xtb
preopt-hessian = false
preopt-threads = 2
preopt-maxsteps = 18
preopt-accuracy = 0.02
preopt-max-cycle = 79''')
        self.assertEqual((opts['preopt-hessian'], opts['preopt-threads'], opts['preopt-maxsteps'],
                          opts['preopt-accuracy'], opts['preopt-max-cycle']), (False, 2, 18, .02, 79))
        self.assertEqual((opts['qc-engine'], opts['method'], opts['threads']), ('gpu-pyscf', 'b3lyp', 3))

    def test_reject_unsupported_and_ignored_settings(self):
        enable = 'preopt-method = gfn2-xtb\n'
        for case in ('preopt-method = hf', 'preopt-method = off\npreopt-hessian = false',
                     'preopt-threads = 2', enable + 'preopt-threads = 4', enable + 'preopt-threads = 0',
                     enable + 'preopt-accuracy = nan', enable + 'preopt-accuracy = 1e-6',
                     enable + 'preopt-accuracy = 1001', enable + 'preopt-maxsteps = 0',
                     enable + 'preopt-hessian = false\npreopt-reproject = true', enable + 'preopt-reproject = 1',
                     enable + 'preopt-max-cycle = 1.2', enable + 'preopt-hessian = maybe',
                     enable + 'state-a = S0\nstate-b = S1\nauxbasis = none',
                     enable + 'energy-source = external'):
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, 'preopt'):
                self.load(case)
        with self.assertRaisesRegex(ValueError, 'preopt'):
            self.load(enable, 'one-mol')


@unittest.skipIf(pre is None, 'requires workflow dependencies')
class PreoptimizationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = {'preopt-method': 'gfn2-xtb', 'threads': 1}

    def actual_options(self, field=None):
        try:
            return pre.options(self.settings, field)
        except ImportError as exc:
            self.skipTest(str(exc))

    @staticmethod
    def field():
        lj = LennardJones((0, 0, 0), (0, 0), ((.0015,),), ((1.e-6,),), {})
        return FrozenMM(((0., -2.44, 0.), (4.1, 0., 0.)), (.4, -.1), {}, lj, ('Na', 'Cl'))

    def test_no_silent_fallback(self):
        with patch.object(xtb_engine.util, 'find_spec', return_value=None), \
             patch.object(xtb_engine.shutil, 'which', return_value=None):
            self.assertIsNone(pre.options({}, None))
            with self.assertRaisesRegex(ImportError, 'GFN2-xTB'):
                pre.options(self.settings, None)

    def test_frozen_element_sources_and_charge_only_fallback(self):
        from cube.workflow.separated_embedding import read_separated_embedding
        example = Path(__file__).resolve().parents[1]/'examples/reorganization'
        s = load_input(example/'preopt.input').sections['reorganization-energy']
        _, field, _ = read_separated_embedding(s['coordinates'], s['topology'], s['forcefield'])
        self.assertEqual(field.elements, ('Na',))
        charges_only = FrozenMM(field.coordinates_angstrom, field.charges_e, field.provenance, field.vdw)
        self.assertEqual(charges_only.fingerprint, field.fingerprint)
        with patch.object(xtb_engine, 'backend', return_value={'name': 'xtb-python'}):
            by_element = pre.options(s, field)
            fallback = pre.options(s, charges_only)
        self.assertEqual(by_element['mm_hardness'], 'element')
        self.assertEqual(fallback['mm_hardness'], 'hydrogen')
        self.assertNotEqual(by_element['mm_elements_sha256'], fallback['mm_elements_sha256'])
        with self.assertRaisesRegex(ValueError, 'element count'):
            FrozenMM(field.coordinates_angstrom, field.charges_e, {}, elements=('Na', 'H'))

    def test_bad_scc_or_missing_point_charges_abort(self):
        field = self.field()
        mock_options = {'backend': {'name': 'xtb-python'}, 'max_cycle': 30}
        for line, issue in [('# point charges 2', 'convergence'),
                            ('convergence criteria satisfied after 4 iterations\n# point charges 1', 'field')]:
            def bad_result(z, xyz, charge, spin, mm, params, log):
                log.write_text(line)
                return 0., np.zeros_like(xyz)
            with self.subTest(issue=issue), patch.object(xtb_engine, '_binding', bad_result), \
                    self.assertRaisesRegex(RuntimeError, issue):
                evaluate = xtb_engine.evaluator(['O', 'H', 'H'], 0, 0, field, mock_options)
                evaluate(np.array([p for _, p in WATER]))

    def test_validate_approximate_hessian(self):
        path = self.root/'test.dat'
        for matrix in (np.eye(2), np.full((3, 3), np.nan), np.tril(np.ones((3, 3)))):
            np.savetxt(path, matrix)
            with self.assertRaisesRegex(ValueError, 'invalid xTB approximate Hessian'):
                pre._hessian(path, 1)

    def test_distinguish_temporary_and_persistent_connectivity_changes(self):
        from cube.workflow.reorganization import _conformer_review
        start = np.array([p for _, p in WATER])
        stretched = start.copy()
        stretched[2] *= 2.
        self.assertEqual(_conformer_review(start, start, start, [8, 1, 1]), {})
        temporary = _conformer_review(start, stretched, start, [8, 1, 1])
        self.assertEqual(set(temporary), {'preoptimization'})
        self.assertIn('atoms 1,3', temporary['preoptimization'])
        both = _conformer_review(start, stretched, stretched, [8, 1, 1])
        self.assertEqual(set(both), {'preoptimization', 'target'})

    def test_reproject_only_when_internal_seed_needs_it(self):
        from cube.workflow.hessian_transfer import prepare_step, reproject
        mol = pyscf.gto.M(atom=WATER, basis='6-31G(d)', verbose=0)
        h = np.eye(9)*.01
        low = np.zeros((3, 3))
        high = low.copy()
        high[:, 1] = [-.04, .02, .02]
        same, info = reproject(mol, h, low, low)
        self.assertIs(same, h)
        self.assertEqual(info['action'], 'unchanged')
        fallback, info = reproject(mol, h, high, high)
        self.assertIs(fallback, h)
        self.assertEqual(info['action'], 'source_not_positive')

        evaluations = []

        def sample(geom):
            evaluations.append(geom.atom_coords())
            return -3., high, {'evaluation': len(evaluations)}

        corrected, evaluate, info = prepare_step(mol, sample, h, low)
        self.assertEqual(info['action'], 'reprojected')
        self.assertLess(info['direct_min'], 0.)
        self.assertGreater(info['source_min'], 1.e-5)
        self.assertLess(info['roundtrip_max_abs'], 1.e-10)
        np.testing.assert_allclose(corrected, corrected.T)
        self.assertEqual(evaluate(mol)[2]['evaluation'], 1)
        self.assertEqual(evaluate(mol)[2]['evaluation'], 2)
        self.assertEqual(len(evaluations), 2)
        _, first, _ = prepare_step(mol, sample, h, low)
        moved = mol.set_geom_(mol.atom_coords()+.01, unit='Bohr', inplace=False)
        with self.assertRaisesRegex(RuntimeError, 'geometry differ'):
            first(moved)

    def test_no_preopt_curvature_for_frequency_repair(self):
        from cube.workflow import minimum_modes as modes
        from pyscf.geomopt import geometric_solver
        calls = []

        def kernel(callback, **opts):
            calls.append(opts)
            callback('geometry')
            return True, 'geometry'

        def repair(geom, sample, relax, *args):
            return relax(geom, 'repair', True), {'selected': 'repair', 'repair_rounds': 1}

        with patch('pyscf.geomopt.as_pyscf_method', side_effect=lambda _, fn: fn), \
             patch.object(geometric_solver, 'kernel', side_effect=kernel), \
             patch.object(modes, 'verify_minimum', side_effect=repair):
            modes.optimize_with_checks('geometry', lambda _: (0., None, {}), self.root, 'mol', 23,
                                       True, {'mode': 'repair'}, 'key', initial_hessian=np.eye(9))
        self.assertEqual(calls[0]['hess_data'], np.eye(9).tolist())
        self.assertFalse(calls[0]['frequency'])
        self.assertNotIn('hess_data', calls[1])
        self.assertTrue(all(x['subfrctor'] == 0 and x['maxsteps'] == 23 for x in calls))

    def test_frozen_embedding_and_lj_gradient(self):
        # The MM sites share Cartesian components with QM atoms, so this also
        # checks the rigid rotation and transformation of the gradients back.
        from pyscf.lib import param
        field = self.field()
        original = field.fingerprint
        params = self.actual_options(field)
        self.assertEqual(params['mm_hardness'], 'element')
        self.assertTrue(params['qm_mm_vdw_included'])
        x = np.array([p for _, p in WATER])/param.BOHR
        evaluate = xtb_engine.evaluator(['O', 'H', 'H'], 0, 0, field, params)
        _, grad, _, lj = evaluate(x)
        self.assertAlmostEqual(lj, field.classical(WATER)[0], places=12)
        self.assertNotEqual(lj, 0.)
        for i, j in ((0, 1), (1, 0), (2, 1)):
            h = np.zeros_like(x)
            h[i, j] = 2.e-4
            numeric = (evaluate(x+h)[0] - evaluate(x-h)[0])/(2*h[i, j])
            self.assertAlmostEqual(grad[i, j], numeric, delta=2.e-6)
        self.assertEqual(field.fingerprint, original)

    def test_coordinate_only_restart_uses_verified_geometry(self):
        self.settings['preopt-hessian'] = False
        opts = self.actual_options()
        args = (WATER, '6-31G(d)', 0, 0, self.root, 'neutral', opts, None)
        coords, matrix, summary = pre.preoptimize(*args, resume=False)
        self.assertIsNone(matrix)
        self.assertIsNone(summary['initial_hessian'])
        self.assertFalse((self.root/'neutral.preopt.hessian.dat').exists())
        with patch.object(pre.subprocess, 'run', side_effect=AssertionError('unexpected repeat')):
            cached, _, _ = pre.preoptimize(*args, resume=True)
        np.testing.assert_equal([p for _, p in coords], [p for _, p in cached])
        with self.assertRaisesRegex(ValueError, 'inputs changed'):
            pre.preoptimize(*args[:6], {**opts, 'hessian': True}, None, resume=True)
        report = self.root/'neutral.preopt.json'
        damaged = json.loads(report.read_text())
        damaged['atoms'][0][1][0] += .02
        report.write_text(json.dumps(damaged))
        with self.assertRaisesRegex(ValueError, 'changed'):
            pre.preoptimize(*args, resume=True)

    def test_incomplete_preopt_stops_before_target(self):
        from cube.workflow import reorganization
        from cube.workflow.control import scf_config
        config = scf_config(dict(self.settings, **{'qc-engine': 'pyscf', 'method': 'b3lyp',
            'basis-set': '6-31G(d)', 'auxbasis': 'none', 'grid-level': 2, 'conv-tol': 1.e-8,
            'max-cycle': 80, 'max-memory-mb': 2000}))
        with patch.object(pre.subprocess, 'run', return_value=subprocess.CompletedProcess([], 1)), \
             patch.object(reorganization, 'make_mean_field') as target:
            with self.assertRaisesRegex(RuntimeError, 'preoptimization failed'):
                reorganization._optimize(WATER, config, 0, self.root, 10,
                                         preopt={'threads': 1, 'hessian': True})
            target.assert_not_called()
        for name in ('preopt', 'optimization'):
            self.assertEqual(json.loads((self.root/f'neutral.{name}.json').read_text())['status'], 'failed')

    def test_seven_single_points_all_use_target_method(self):
        self.actual_options()
        (self.root/'water.xyz').write_text('3\nwater\nO 0 0 0\nH .72 .66 0\nH -.79 .63 0\n')
        (self.root/'input').write_text("""$reorganization-energy
do = 1
xyz = water.xyz
qc-engine = pyscf
method = b3lyp
basis-set = 6-31G(d)
threads = 1
grid-level = 1
conv-tol = 1e-8
max-cycle = 150
preopt-method = gfn2-xtb
preopt-reproject = true
carriers = hole,electron
output = result
$end
""")

        def run(*flags, expect=0):
            search = os.pathsep.join([str(Path(pre.__file__).resolve().parents[2]),
                                      os.environ.get('PYTHONPATH', '')])
            call = subprocess.run([sys.executable, '-m', 'cube.workflow.cli', 'input', *flags],
                                  cwd=self.root, capture_output=True, text=True,
                                  env=dict(os.environ, PYTHONPATH=search))
            self.assertEqual(call.returncode, expect, call.stderr[-1200:])
            return call

        self.assertIn('preoptimization', json.loads(run('--check').stdout)['check'])
        run()
        folder = self.root/'result/water'
        result = json.loads((folder/'reorganization.json').read_text())
        self.assertEqual(result['status'], 'completed')
        for label, charge in [('neutral', 0), ('cation', 1), ('anion', -1)]:
            stage = json.loads((folder/f'{label}.preopt.json').read_text())
            self.assertEqual((stage['charge'], stage['spin_2s']), (charge, abs(charge)))
            self.assertEqual(stage['status'], 'completed')
            self.assertEqual(np.shape(stage['optimization']['final_gradient_hartree_per_bohr']), (3, 3))
            opt = json.loads((folder/f'{label}.optimization.json').read_text())['optimization']
            self.assertIn('hessian_projection', opt['preoptimization'])
            self.assertGreater(opt['target_elapsed_seconds'], 0.)
            trace = json.loads((folder/f'{label}.trace.json').read_text())
            np.testing.assert_allclose(trace[0]['coordinates_angstrom'],
                                       [p for _, p in stage['atoms']], rtol=0, atol=1.e-8)
            pre._hessian(folder/f'{label}.preopt.hessian.dat', len(WATER))
        jobs = set()
        for carrier in ('hole', 'electron'):
            record = result['results'][carrier]
            for tag, point in record['single_points'].items():
                jobs.add(point['checkpoint'])
                config = point['request']['settings']
                self.assertEqual((config['xc'], config['basis']), ('b3lyp', '6-31G(d)'))
                self.assertTrue(point['converged'])
                self.assertEqual(record['energies_hartree'][tag], point['energy_hartree'])
        self.assertEqual(len(jobs), 7)
        run('--resume')
        with (folder/'cation.preopt.hessian.dat').open('a') as out:
            out.write('\n')
        self.assertIn('changed/missing', run('--resume', expect=1).stderr)
