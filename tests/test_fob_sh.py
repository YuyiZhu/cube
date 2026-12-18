"""Independent checks on the moving orbital basis and the coupled dynamics."""
from dataclasses import replace
from importlib.util import find_spec
import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from cube.surface_hopping.control import load_control
from cube.surface_hopping.fob_input import read_fob_model
from cube.surface_hopping.runner import run_control

try:
    import numpy as np
except ImportError:
    np = None
if np is not None:
    from cube.surface_hopping.engine import adiabatic_frame, electronic_step
    from cube.surface_hopping.fob import FOBModel, slater_2p, lowdin


EX = Path(__file__).resolve().parents[1]/'examples/surface-hopping'


@unittest.skipIf(np is None, 'dynamics extra required')
class OrbitalTests(unittest.TestCase):
    def setUp(self):
        self.params, _ = read_fob_model(EX/'fob-sh.json')
        self.model = FOBModel(self.params)
        self.q = np.array(self.params.coordinates)
        # Break all symmetry for the derivative tests.
        self.q += np.random.default_rng(36).normal(0, .055, self.q.shape)

    def test_slater_overlap_by_prolate_quadrature(self):
        # Direct integral of two normalized Cartesian STO 2ps. Internuclear
        # direction z. azimuthal integration gives pi (xx) and 2pi (zz).
        from numpy.polynomial.legendre import leggauss
        from numpy.polynomial.laguerre import laggauss
        x, w = laggauss(12)
        y, v = leggauss(10)
        for d in (.01, 1.7, 8., 13.5):
            mu = 1+x[:,None]/d
            rho2 = (d/2)**2*(mu**2-1)*(1-y*y)
            z = d/2*mu*y
            weight = np.exp(-d)*w[:,None]*v*(d/2)**3*(mu**2-y*y)/d
            expected = [(weight*rho2).sum(), (2*weight*(z*z-d*d/4)).sum()]
            axes = np.eye(3)[[0,2]]
            got = slater_2p(np.array([0.,0.,d]), axes, axes)[0]
            np.testing.assert_allclose(got, expected, atol=2e-13, rtol=0)

    def test_gradients_and_full_nac_from_displaced_wavefunctions(self):
        q, model = self.q, self.model
        ref = adiabatic_frame(model, q)
        h, dh, conn, _, orbitals, _ = model.evaluate_moving(q, None)
        np.testing.assert_allclose(model.cross_overlap(orbitals, orbitals), np.eye(2), atol=1e-14)
        self.assertGreater(abs(conn).max(), 1e-5)
        def displaced(point):
            frame = adiabatic_frame(model, point, ref)
            sites = model.cross_overlap(ref.wavefunctions, frame.wavefunctions)
            wave = ref.vectors.T @ sites @ frame.vectors
            return np.concatenate([np.ravel(frame.diagnostics['site_hamiltonian_hartree']),
                                   frame.energies, sites.ravel(), wave.ravel()])
        dx = 2e-6
        numerical = np.array([(displaced(q+v)-displaced(q-v))/(2*dx) for v in np.eye(len(q))*dx]).T
        analytic = np.vstack([dh.reshape(4,-1), ref.gradients, conn.reshape(4,-1), ref.nac.reshape(4,-1)])
        np.testing.assert_allclose(analytic, numerical, rtol=3e-6, atol=1e-8)
        np.testing.assert_allclose(ref.nac+ref.nac.swapaxes(0,1), 0., atol=2e-14)
        np.testing.assert_allclose(ref.nac.reshape(2,2,-1,3).sum(axis=2), 0., atol=1e-12)

    def test_rotation_translation_and_fragment_sign(self):
        q = self.q.reshape(-1,3)
        rot, _ = np.linalg.qr(np.random.default_rng(13).normal(size=(3,3)))
        h, dh, *_ = self.model.evaluate_moving(q.ravel(), None)
        h1, dh1, *_ = self.model.evaluate_moving((q@rot + 5).ravel(), None)
        np.testing.assert_allclose(h, h1, atol=1e-13)
        np.testing.assert_allclose(dh.reshape(-1,3)@rot, dh1.reshape(-1,3), atol=1e-13)
        # A whole-fragment gauge flip must not change observable dynamics.
        flipped = tuple((i,j,k,-c if self.params.owners[i] == 1 else c)
                        for i,j,k,c in self.params.orbitals)
        other = FOBModel(replace(self.params, orbitals=flipped))
        a, b = [adiabatic_frame(m, self.q) for m in (self.model, other)]
        self.assertAlmostEqual(h[0,1], -b.diagnostics['site_hamiltonian_hartree'][0][1])
        np.testing.assert_allclose(a.energies, b.energies, atol=1e-13)
        np.testing.assert_allclose(a.gradients, b.gradients, atol=1e-13)
        np.testing.assert_allclose(abs(a.nac), abs(b.nac), atol=1e-13)

    def test_frozen_geometry_transfer(self):
        model = FOBModel(replace(self.params, offsets=(0.,0.), nonbonded=()))
        frame = adiabatic_frame(model, self.params.coordinates)
        j = frame.diagnostics['site_hamiltonian_hartree'][0][1]
        for t in (35., 200., 740.):
            c, hops = electronic_step(frame.vectors[0], frame, frame, self.q*0, 0, t, 4)
            self.assertAlmostEqual(abs((frame.vectors @ c)[1])**2, np.sin(j*t)**2, places=12)
            np.testing.assert_array_equal(hops, 0.)

    def test_repeated_overlap_eigenvalues_and_singular_basis(self):
        ket = np.arange(27.).reshape(3,3,3)
        x, d = lowdin(np.eye(3), ket)
        np.testing.assert_allclose(x, np.eye(3))
        np.testing.assert_allclose(d, (ket-ket.swapaxes(0,1))/2)
        with self.assertRaisesRegex(ValueError, 'dependent'):
            lowdin(np.ones((3,3)), ket)

    def test_three_sites_and_all_pairs(self):
        p = self.params
        xyz = np.vstack((self.q.reshape(-1,3), self.q[:18].reshape(-1,3)+[4.,3.,12.]))
        model = FOBModel(replace(p, symbols=p.symbols+p.symbols[:6], names=(*p.names,'C'),
                                 owners=p.owners+(2,)*6, offsets=(*p.offsets, .002),
                                 masses=p.masses+p.masses[:18], coordinates=tuple(xyz.ravel()),
                                 nonbonded=p.nonbonded+p.nonbonded[:6],
                                 springs=p.springs+tuple((i+12,j+12,*v) for i,j,*v in p.springs if i < 6),
                                 orbitals=p.orbitals+((12,13,14,1.), (13,12,17,-1.))))
        frame = adiabatic_frame(model, xyz.ravel())
        self.assertEqual(frame.nac.shape, (3,3,54))
        np.testing.assert_allclose(model.cross_overlap(frame.wavefunctions,frame.wavefunctions),
                                   np.eye(3), atol=1e-13)
        np.testing.assert_allclose(frame.gradients.reshape(3,-1,3).sum(axis=1), 0., atol=1e-13)
        self.assertGreater(abs(frame.nac[0,2]).max(), 1e-8)

    @unittest.skipUnless(find_spec('pyscf'), 'quantum extra required')
    def test_ethene_somo_projection(self):
        from pyscf import gto, lib, scf
        from cube.surface_hopping.fob_projection import project
        with tempfile.TemporaryDirectory() as tmp, lib.with_omp_threads(1):
            monomer = ';'.join((EX/'ethene-dimer.xyz').read_text().splitlines()[2:8])
            mol = gto.M(atom=monomer, charge=1, spin=1, basis='sto-3g', verbose=0)
            mf = scf.ROHF(mol)
            mf.chkfile = str(Path(tmp)/'ethene.chk')
            mf.kernel()
            self.assertTrue(mf.converged)
            projection = project(mf.chkfile, 8, [[1,2,3],[2,1,6]], 1.55, level=1)
            self.assertEqual(projection['occupation'], 1.)
            self.assertAlmostEqual(projection['projected_norm_squared'], .98686, places=4)
            np.testing.assert_allclose([row[3] for row in projection['pi']], [.61944318]*2, atol=1e-6)
            with self.assertRaisesRegex(ValueError, 'MO'):
                project(mf.chkfile, 8, [[1,2,3]], 1.55, spin='alpha')


class ControlTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ['fob-sh.toml','fob-sh.json','ethene-dimer.xyz']:
            shutil.copy2(EX/name, self.root/name)
        self.model = self.root/'fob-sh.json'
        self.file = self.root/'fob-sh.toml'
        self.text = self.file.read_text().replace('max-steps = 200','max-steps = 12').replace('trajectories = 8','trajectories = 3')
        self.file.write_text(self.text)
        self.output = self.root/'out'

    def test_invalid_models(self):
        data = json.loads(self.model.read_text())
        for bad in [dict(carrier='electron'), dict(zeta_bohr_inv=0), dict(springs=[[1,7,.5,2,3]]),
                    dict(masses_u=[1]), dict(unknown=0), dict(nonbonded=[])]:
            self.model.write_text(json.dumps({**data, **bad}))
            with self.assertRaises(ValueError):
                load_control(self.file, self.output)
        for pi in [[[1,2,7,1]], [[1,1,2,1]], [[0,1,2,1]], [[1,2,3,0]], []]:
            data['fragments']['A']['pi'] = pi
            self.model.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_control(self.file, self.output)

    def test_invalid_initial_conditions(self):
        for s in ('temperature-k = 0','temperature-k = 5\nmomenta = [1]', 'momenta = [1]',
                  'temperature-k = 5\nactive-state = 0','temperature-k = 5\nmasses = [1]'):
            self.file.write_text(self.text.replace('temperature-k = 300.0', s))
            with self.assertRaises(ValueError):
                load_control(self.file, self.output)

    @unittest.skipIf(np is None, 'dynamics extra required')
    def test_electron_ensemble_and_provenance(self):
        data = json.loads(self.model.read_text())
        data['carrier'] = 'electron'
        for row in data['nonbonded']:
            row[3] *= -1
        self.model.write_text(json.dumps(data))
        r = run_control(self.file, output=self.output)
        self.assertEqual(r['carrier'], 'electron')
        self.assertEqual(r['basis'], 'moving_lowdin_fragment_orbitals')
        self.assertLess(r['max_norm_error'], 1e-12)
        self.assertLess(r['max_energy_drift_hartree'], 1e-5)
        trace = [json.loads(line) for line in (self.output/'trajectories.jsonl').read_text().splitlines()]
        initial = [row for row in trace if not row['step']]
        self.assertEqual(len(initial),3)
        self.assertNotEqual(initial[0]['p_au'], initial[1]['p_au'])
        for row in initial:
            np.testing.assert_allclose(np.reshape(row['p_au'],(-1,3)).sum(axis=0), 0, atol=1e-13)
            np.testing.assert_allclose(row['diabatic_populations'], [1,0], atol=1e-13)
        centers = np.array(initial[0]['fob']['centers_bohr'])
        msd = np.sum((centers[1]-centers[0])**2)*r['mean_final_diabatic_populations'][1]
        with (self.output/'fragment_diagnostics.csv').open() as stream:
            self.assertAlmostEqual(float(list(csv.DictReader(stream))[-1]['mean_squared_displacement_bohr2']), msd)
        again = run_control(self.file, output=self.root/'again')
        self.assertEqual(r['trajectory_sha256'], again['trajectory_sha256'])
        self.assertTrue(run_control(self.file, output=self.output, resume=True)['reused'])
        with (self.root/'ethene-dimer.xyz').open('a') as out:
            out.write('\n')
        with self.assertRaisesRegex(ValueError, 'identical'):
            run_control(self.file, output=self.output, resume=True)
