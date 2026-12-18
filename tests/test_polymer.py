"""A two-ring head-to-tail chain crossing the positive x box face."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from cube.workflow.control import load_input

@unittest.skipUnless(importlib.util.find_spec("scipy"), "requires the transport extra")
class PolymerTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.path = self.base / "input"
        self.path.write_text("""$polymer
do = 1
lammps-data = cg.data
lammps-dump = cg.dump
lammps-timestep = 4
output = aa
iterations = 240
$end
""")
        rows = [(10,1,29,15,15),(20,2,29,19,15),(30,3,29,23,15),
                (90,1,2.9,15,15),(70,2,2.9,11,15),(50,3,2.9,7,15)]
        data = "example\n\n6 atoms\n5 bonds\n\nMasses\n\n1 81\n2 42\n3 43\n\nAtoms # full\n\n"
        dump = ("ITEM: TIMESTEP\n75\nITEM: NUMBER OF ATOMS\n6\nITEM: BOX BOUNDS pp pp pp\n"
                "0 30\n0 30\n0 30\nITEM: ATOMS id mol type x y z\n")
        for i, kind, x, y, z in rows[::-1]:
            data += f"{i} 12 {kind} 0 {x} {y} {z}\n"
            dump += f"{i} 12 {kind} {x} {y} {z}\n"
        (self.base/"cg.dump").write_text(dump)
        (self.base/"cg.data").write_text(data+"\nBonds\n\n1 1 90 10\n2 2 20 10\n"
                                         "3 3 20 30\n4 2 90 70\n5 3 50 70\n")

    def test_angles(self):
        import numpy as np
        from cube.polymer.segments import split_chain, torsions
        phi = np.radians([0., -170., 90., 40.])
        points = [[[0,1,0],[0,0,0],[1,0,0],[1,np.cos(a),np.sin(a)]] for a in phi]
        np.testing.assert_allclose(torsions(points), np.degrees(phi), atol=1e-10)
        self.assertEqual([len(g) for g in split_chain([0,-170,45,135,-45,-180])],[3,1,1,2])
        with self.assertRaises(ValueError):
            split_chain([np.nan])

    def test_workflow_and_roundtrip(self):
        from cube.workflow.runner import run_workflow
        from cube.workflow.lammps import LammpsTrajectory
        from cube.workflow.fragments import bind_types, read_types
        control = load_input(self.path)
        self.assertEqual(control.plan()["tasks"], ["polymer"])
        self.assertEqual(run_workflow(control), 0)
        root = self.base/"aa"
        report = json.loads((root/"report.json").read_text())
        self.assertEqual(report["summary"]["atoms"], 52)
        self.assertEqual(report["summary"]["bonds"], 53)
        self.assertEqual(report["geometry"]["severe_contacts"], 0)
        self.assertEqual(report["time_ps"], .3)
        archive = load_input(root/"extract.input")
        t = LammpsTrajectory(archive.sections[archive.extraction_name])
        self.addCleanup(t.stream.close)
        mol, _, time, _ = t.read(0)
        self.assertEqual(time, .3)
        self.assertEqual(t.mol_ids, [12])
        layout = bind_types(read_types(root/"core.txt"), mol, t.mol_ids)
        self.assertEqual(len(layout.cores[0]), 10)
        self.assertEqual(run_workflow(control, resume=True), 0)
        (root/"core.txt").write_text("1")
        with self.assertRaisesRegex(ValueError, "changed"):
            run_workflow(control, resume=True)

    def test_gradient(self):
        import numpy as np
        from cube.polymer.runner import load
        from cube.polymer.relax import Fit
        model = load(load_input(self.path).sections["polymer"])
        f = Fit(model)
        rng = np.random.default_rng(555)
        x = model.initial.ravel() + rng.normal(0, .05, model.initial.size)
        v = rng.normal(size=x.shape)
        def energy(at):
            return f.objective(at, 7., 1.)
        diff = (energy(x+1e-6*v)[0] - energy(x-1e-6*v)[0])/2e-6
        self.assertAlmostEqual(energy(x)[1]@v, diff, places=4)

    def test_wrong_bead_and_cutoff(self):
        from cube.polymer.runner import load
        path = self.base/"cg.data"
        path.write_text(path.read_text().replace("3 3 20 30", "3 3 10 30"))
        with self.assertRaises(ValueError):
            load(load_input(self.path).sections["polymer"])
        self.path.write_text(self.path.read_text().replace("$end", "torsion-cutoff = 100\n$end"))
        with self.assertRaisesRegex(ValueError, "torsion-cutoff"):
            load_input(self.path)
