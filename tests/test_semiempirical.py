"""Reference checks for fragment transfer and supplied-parameter electronic models."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from cube.quantum.semiempirical import evaluate, _charge_potential, _ndo_fock


def bonded():
    return dict(energy_unit='eV', ao_a=[1, 2], ao_b=[3, 4], ao_atoms=[1, 2, 3, 4],
                orbital_a=1, orbital_b=1, valence=[1]*4,
                h0=[[-5, -1, -.14, 0], [-1, -4, 0, -.08], [-.14, 0, -5, -1], [0, -.08, -1, -4]],
                overlap=np.eye(4).tolist(), gamma=(1.6*np.eye(4)+.4).tolist())


@unittest.skipIf(np is None, 'requires numpy')
class SemiempiricalTests(unittest.TestCase):
    def test_first_order_non_scc(self):
        args = dict(h0=[[-5., -.45], [-.45, -5.]], overlap=[[1., .1], [.1, 1.]],
                    orbital_a=1, orbital_b=1, ao_a=[1], ao_b=[2], energy_unit='eV')
        direct = evaluate('dftb1', args)
        via_fo = evaluate('fo_dftb', dict(args, electronic_model='dftb1'))
        self.assertEqual(direct, via_fo)
        self.assertAlmostEqual(via_fo['coupling_ev'][0][0], .05/.99)
        with self.assertRaises(ValueError):
            evaluate('dftb1', dict(args, gamma=[[1,1],[1,1]]))

    def test_control_dispatch(self):
        from cube.quantum.control import load_control
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'input.toml').write_text(
                'schema_version=1\n[input]\ndata="models.json"\n[calculation]\n'
                'methods=["SCC-DFTB","DFTB3","FO-DFTB","INDO/S","ZINDO/S"]\n'
                'carriers=["hole"]\n[output]\nfile="out.json"\n')
            ndo = dict(converged=True, coefficients_a=[1], coefficients_b=[1],
                       hamiltonian=[[0, .012], [.012, 0]], orthogonal_ao=True, energy_unit='eV')
            third = dict(bonded(), gamma_derivative=np.diag([-.15, -.32]*2).tolist())
            entries = dict(scc_dftb=bonded(), dftb3=third, indo_s=ndo, zindo_s=ndo,
                           fo_dftb=dict(third, electronic_model='dftb3'))
            (root/'models.json').write_text(json.dumps(dict(hole=entries)))
            path = root/'input.toml'
            with self.assertRaisesRegex(ValueError, 'exactly one'):
                load_control(path)
            template = path.read_text()
            results = {}
            for method in entries:
                path.write_text(template.replace('["SCC-DFTB","DFTB3","FO-DFTB","INDO/S","ZINDO/S"]',
                                                 f'["{method}"]'))
                output = load_control(path).calculate()['results']['hole']['methods']
                self.assertEqual(list(output), [method])
                results.update(output)
            self.assertAlmostEqual(results['indo_s']['scalar_magnitude_mev'], 12.)
            self.assertEqual(results['dftb3'], results['fo_dftb'])

    def test_external_pair_corrects_nonorthogonality(self):
        data = dict(electronic_model='scc_dftb', converged=True, energy_unit='eV',
                    hamiltonian=[[-5, -.45], [-.45, -5]], overlap=[[1, .1], [.1, 1]],
                    coefficients_a=[2], coefficients_b=[-1])
        for method in ['fo_dftb', 'scc_dftb']:
            r = evaluate(method, data)
            self.assertAlmostEqual(r['coupling_ev'][0][0], -.05/.99, 13)
            self.assertAlmostEqual(r['scalar_magnitude_ev'], .05/.99, 13)
        for change in [dict(electronic_model='dftb3'), dict(converged=False), dict(energy_unit=''),
                       dict(ao_a=[0], ao_b=[1]), dict(ao_a=[1], ao_b=[1]), dict(coefficients_a=[0]),
                       dict(overlap=[[1, 1], [1, 1]]), dict(hamiltonian=[[1, 2], [3, 4]])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate('scc_dftb', dict(data, **change))

    def test_dftbplus_rows_and_fragment_indexing(self):
        with TemporaryDirectory() as tmp:
            def file(name, body):
                path = Path(tmp)/name
                path.write_text('# REAL NALLORB NKPOINT\n'+body)
                return str(path)
            data = dict(converged=True, orbital_a=2, orbital_b=1, ao_a=[3, 1], ao_b=[2],
                        h_file=file('h', 'T 3 1\n1\n-1 1.D-2 0\n.01 -3 0\n0 0 -2\n'),
                        s_file=file('s', 'T 3 1\n1\n1 0 0\n0 1 0\n0 0 1\n'),
                        h_a_file=file('ha', 'T 2 1\n1\n-2 0\n0 -1\n'),
                        s_a_file=file('sa', 'T 2 1\n1\n1 0\n0 1\n'),
                        h_b_file=file('hb', 'T 1 1\n1\n-3\n'),
                        s_b_file=file('sb', 'T 1 1\n1\n1\n'))
            r = evaluate('dftb3', data)
            self.assertAlmostEqual(r['scalar_magnitude_ev'], .27211386245981, 12)
            first = {key: data[key] for key in ('orbital_a', 'orbital_b', 'ao_a', 'ao_b', 'h_file', 's_file')}
            first['electronic_model'] = 'dftb1'
            self.assertEqual(evaluate('fo_dftb', first)['coupling_ev'], r['coupling_ev'])
            with self.assertRaises(ValueError):
                evaluate('fo_dftb', dict(first, converged=True))
            for change in [dict(orbital_a=0), dict(orbital_a=3), dict(orbital_a=True),
                           dict(s_a_file=file('badS', 'T 2 1\n1\n1 0\n0 2\n')),
                           dict(h_a_file=file('badH', 'T 2 1\n1\n1 0\n0 1\n'))]:
                with self.assertRaises(ValueError):
                    evaluate('dftb3', dict(data, **change))
            for broken in ['F 1 1\n1\n1 0', 'T 1 2\n1\n1', 'T 2 1\n1\n1', 'T 1 1\n1\nNaN']:
                with self.assertRaises(ValueError):
                    evaluate('dftb3', dict(data, h_b_file=file('bad', broken)))

    def test_opi_h_plus_f_and_generic_orthogonal(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'pair.json'
            p.write_text(json.dumps({'Molecule': {'H-Matrix': [[0, .002], [.002, 0]],
                                                 'S-Matrix': [[1, 0], [0, 1]],
                                                 'F-Matrix': [[[0, -.001], [-.001, 0]]]}}))
            data = dict(converged=True, coefficients_a=[1], coefficients_b=[1])
            for method in ['indo_s', 'zindo_s']:
                r = evaluate(method, dict(data, orca_file=p))
                self.assertAlmostEqual(r['scalar_magnitude_ev'], .027211386245981)
                data2 = dict(data, hamiltonian=[[0, .001], [.001, 0]], orthogonal_ao=True, energy_unit='hartree')
                self.assertEqual(evaluate(method, data2)['coupling_ev'], r['coupling_ev'])
            with self.assertRaises(ValueError):
                evaluate('scc_dftb', data2)

    def test_dftb3_potential_is_derivative_including_asymmetric_gamma(self):
        q = np.array([.3, -.18, -.12])
        gamma = np.eye(3) + .2
        g = np.arange(9).reshape(3, 3)*.03

        def energy(p):
            return p @ gamma @ p / 2 + (p*p) @ g @ p / 3

        numeric = [(energy(q+t)-energy(q-t))/2e-5 for t in 1e-5*np.eye(3)]
        np.testing.assert_allclose(_charge_potential(q, gamma, g), numeric, atol=1e-10)

    def test_scc_models(self):
        data = bonded()
        ref = evaluate('scc_dftb', data)
        q = ref['scc']['a']['electron_excess'][0]
        # Independently diagonalize the two-level fragment analytically.
        half_diff = .5 - 1.6*q
        self.assertAlmostEqual(q, half_diff / np.hypot(1., half_diff), 9)
        self.assertAlmostEqual(ref['coupling_ev'][0][0], -.11 - .03*q, 9)
        data['gamma_derivative'] = np.diag([-.15, -.32]*2).tolist()
        result = evaluate('dftb3', data)
        q = result['scc']['a']['electron_excess'][0]
        half_diff = .5 - 1.6*q - .085*q**2
        self.assertAlmostEqual(q, half_diff / np.hypot(1., half_diff), 9)
        self.assertAlmostEqual(result['coupling_ev'][0][0], -.11 - .03*q, 9)
        for run in result['scc'].values():
            self.assertLessEqual(run['residual_e'], 1e-10)
            self.assertAlmostEqual(sum(run['electron_excess']), 0., 10)
        self.assertEqual(evaluate('fo_dftb', dict(data, electronic_model='dftb3')), result)
        for method, bad in [('scc_dftb', data), ('dftb3', bonded()),
                            ('scc_dftb', dict(bonded(), max_cycles=1)),
                            ('scc_dftb', dict(bonded(), valence=[1, 2, 1, 1]))]:
            with self.assertRaises(ValueError):
                evaluate(method, bad)

    def test_indo_block_fock_vs_full_rhf_tensor(self):
        owners = np.array([0, 0, 1])
        gamma = np.array([[0., .5], [.5, 0.]])
        reference = np.array([1., 1.])
        p = np.array([[.7, .2, .1], [.2, .8, .05], [.1, .05, .5]])
        core = np.diag([-1., 0., -1.])
        eri = np.zeros((3,)*4)
        for i in range(2):
            eri[i, i, 2, 2] = eri[2, 2, i, i] = .5
            eri[i, i, i, i] = 1.3
        eri[2, 2, 2, 2] = 1.2
        eri[0, 0, 1, 1] = eri[1, 1, 0, 0] = 1.
        eri[0, 1, 0, 1] = eri[1, 0, 1, 0] = eri[0, 1, 1, 0] = eri[1, 0, 0, 1] = .15
        expected = core - .5*np.eye(3)
        for i, j, k, l in np.ndindex(eri.shape):
            expected[i, j] += p[k, l]*(eri[i, j, k, l] - .5*eri[i, k, j, l])
        calculated = _ndo_fock(core, p, owners, reference, gamma, [eri[:2,:2,:2,:2], eri[2:,2:,2:,2:]])
        np.testing.assert_allclose(calculated, expected, atol=1e-14)

    def test_indo_scf_and_errors(self):
        data = bonded()
        data['ndo_core'] = data.pop('h0')
        data.pop('overlap')
        data.update(gamma=(.4*(1-np.eye(4))).tolist(), one_center_eri=[[[[[1.6]]]]]*4)
        for method in ['indo_s', 'zindo_s']:
            r = evaluate(method, data)
            self.assertAlmostEqual(r['coupling_ev'][0][0], -.11909495891186805, 9)
            self.assertLess(r['scf']['ab']['density_residual'], 1e-10)
            for change in [dict(one_center_eri=[]), dict(max_cycles=1), dict(gamma=np.eye(4).tolist())]:
                with self.assertRaises(ValueError):
                    evaluate(method, dict(data, **change))
