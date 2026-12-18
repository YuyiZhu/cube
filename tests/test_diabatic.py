"""Two-state transfer tests, including exact few-orbital Hamiltonians."""
import importlib.util
import json
import unittest

try:
    import numpy as np
    from cube.quantum.diabatic import evaluate
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires NumPy")
class TwoStateTests(unittest.TestCase):
    def test_gmh_and_fcd_recover_diabatic_coupling(self):
        energies, u = np.linalg.eigh([[-.3, .04], [.04, .22]])
        q = u.T @ np.diag([-1., 1.]) @ u
        data = {"energies_ev": energies.tolist()}
        for name, prop in [("gmh", dict(dipoles_au=[q.tolist(), (2*q).tolist(), (0*q).tolist()])),
                           ("fcd", dict(charge_difference_e=(q + [[0., .03], [-.03, 0.]]).tolist()))]:
            result = evaluate(name, {**data, **prop})
            self.assertAlmostEqual(.04, result["scalar_magnitude_ev"], places=13)
            self.assertTrue(result["magnitude_only"])
            json.dumps(result, allow_nan=False)

    def test_invalid_contrasts_and_shapes(self):
        for name, prop in [("gmh", dict(dipoles_au=[0, 1, 2])),
                           ("fcd", dict(charge_difference_e=np.eye(2))),
                           ("fcd", dict(charge_difference_e=[[1, np.inf], [1, 2]]))]:
            with self.assertRaises(ValueError):
                evaluate(name, {"energies_ev": [1, 2], **prop})

    def test_cdft_ci_average_and_energy_origin(self):
        a = dict(multiplier_ev=.1, target=1, transition=.03)
        b = dict(multiplier_ev=-.05, target=-1, transition=.02)
        x = .5 * (.1 * (.2-.03) - .05 * (-.2-.02)) / (1 - .2**2)
        for shift in [0., -1000.]:
            args = dict(energies_ev=[shift, shift+2], overlap=.2, constraints=[[a], [b]])
            self.assertAlmostEqual(x, evaluate("cdft", args)["coupling_ev"][0][0], places=11)
        with self.assertRaises(ValueError):
            evaluate("cdft", dict(args, overlap=1.))

    def test_bad_fragments_or_occupations(self):
        data = dict(atoms=[["H", [0, 0, 0]], ["H", [0, 0, 2]]], basis="sto-3g", xc="pbe",
                    fragments=[[1], [2]], occupations=[[[1, 0], [0, 0]], [[0, 0], [0, 1]]])
        for change in [{}, {"fragments": [[1], [1]]}, {"occupations": [[[1, 0], [0, 0]]]*2}]:
            with self.assertRaises(ValueError):
                evaluate("msdft2", {**data, **change})


@unittest.skipUnless(np is not None and importlib.util.find_spec("pyscf"), "requires PySCF")
class ConstrainedQuantumTests(unittest.TestCase):
    def setUp(self):
        self.common = dict(atoms=[["H", [0, 0, 0]], ["H", [0, 0, 1.3]]], basis="sto-3g",
                           xc="hf", fragments=[[1], [2]], grid_level=0)
        self.almo = dict(self.common, occupations=[[[1, 0], [0, 0]], [[0, 0], [1, 0]]])
        self.cdft = dict(self.common, charge=1, spin=1, population_difference_targets=[.8, -.8])

    def test_single_electron_h2plus_exact_limit(self):
        from pyscf import gto, lib, scf
        from pyscf.data.nist import HARTREE2EV
        from scipy.linalg import eigvalsh
        with lib.with_omp_threads(1):
            m = gto.M(atom=self.common["atoms"], basis="sto-3g", charge=1, spin=1, verbose=0)
            exact = eigvalsh(scf.hf.get_hcore(m), m.intor("int1e_ovlp"))
        for name in ["almo", "msdft2", "cdft"]:
            r = evaluate(name, self.cdft if name == "cdft" else self.almo)
            self.assertAlmostEqual(r["scalar_magnitude_ev"], .5 * np.ptp(exact) * HARTREE2EV, places=7)
            json.dumps(r, allow_nan=False)
            if name == "cdft":
                np.testing.assert_allclose(r["population_differences"], [.8, -.8], atol=1.e-7)
                self.assertEqual(evaluate(name, r["ci_input"])["coupling_ev"], r["coupling_ev"])

    def test_he2plus_orthogonal_spectrum_matches_full_ci(self):
        from pyscf import ao2mo, fci, gto, lib, scf
        from pyscf.data.nist import HARTREE2EV
        from scipy.linalg import eigh
        # Two AOs, Nalpha=2 Nbeta=1. The ALMO determinants span the entire FCI space.
        data = dict(self.common, atoms=[["He", [0, 0, 0]], ["He", [0, 0, 1.3]]],
                    occupations=[[[1, 1], [1, 0]], [[1, 0], [1, 1]]])
        with lib.with_omp_threads(1):
            m = gto.M(atom=data["atoms"], basis="sto-3g", charge=1, spin=1, verbose=0)
            energies, c = eigh(scf.hf.get_hcore(m), m.intor("int1e_ovlp"))
            exact, _ = fci.direct_spin1.kernel(np.diag(energies), ao2mo.kernel(m, c), 2, (2, 1),
                                               nroots=2, ecore=m.energy_nuc())
        r = evaluate("msdft2", data)
        np.testing.assert_allclose(np.linalg.eigvalsh(r["orthogonal_hamiltonian_ev"]),
                                   exact * HARTREE2EV, atol=1e-9, rtol=0)

    def test_nontrivial_local_optimization_and_transition_xc(self):
        data = dict(self.almo, basis="6-31g", xc="pbe")
        r = evaluate("msdft2", data)
        self.assertTrue(all(info["iterations"] > 0 for info in r["optimizations"]))
        self.assertNotAlmostEqual(r["scalar_magnitude_ev"], evaluate("almo", data)["scalar_magnitude_ev"])
        with self.assertRaises(ValueError):
            evaluate("almo", dict(data, max_iterations=1))

    def test_infeasible_cdft(self):
        with self.assertRaises(ValueError):
            evaluate("cdft", dict(self.cdft, population_difference_targets=[3., -3.]))
