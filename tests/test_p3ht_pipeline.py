"""Economical checks of the P3HT assembly and independent periodic solver."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

EX = Path(__file__).resolve().parents[1]/"examples"/"p3ht"


@unittest.skipUnless(importlib.util.find_spec("scipy"), "transport dependencies needed")
class P3HTPipelineTests(unittest.TestCase):
    def setUp(self):
        with patch.object(sys,"path",[str(EX),*sys.path]):
            import segment_transport
        self.workflow = segment_transport

    def fixture(self):
        return dict(box=[10.,11.,12.],
                    sites=[dict(id=name,position=pos) for name,pos in
                           [("a",[2,2,2]),("b",[5,2,2]),("c",[5,4,6])]],
                    pairs=[dict(id=f"P{i}",source=a,target=b,image=img,kind="inter",d_A=4.)
                           for i,(a,b,img) in enumerate([("a","b",[0,0,0]),("b","c",[0,0,0]),
                                ("a","c",[0,0,1]),("a","b",[1,0,0]),("a","c",[0,1,0]),
                                ("a","a",[0,0,1])])])

    def test_equilibrium_variance_parallel_edges_and_self_images(self):
        import numpy as np
        m = self.workflow
        def fixture_result(item):
            if item["id"].startswith("P"):
                return dict(scalar_magnitude_ev=.02)
            k = "abc".index(item["id"])
            return dict(relaxation_ev=dict(charged_relaxation=.05+.01*k,
                                           neutral_relaxation=.04, total=.09+.01*k),
                        energies_hartree={},ip_ev=6.+.015*k,spin2=[0,.75,.75,0])
        with patch.object(m,"result",fixture_result), patch.object(m,"table"):
            net = m.assemble(self.fixture())
        self.assertAlmostEqual(net["pairs"][0]["reorganization_ev"]["hole"],.095)
        summary,(_,_,_,_,ref) = m.solve(net)
        self.assertEqual(summary["rank"],3)
        self.assertLess(ref["relative_difference"],1e-10)
        self.assertTrue(np.all(np.array(summary["principal"])>0))
        shifted = net["sites"][0]["position_angstrom"]
        shifted[0] += 10
        for e in net["pairs"]:
            e["image"][0] += int(e["source"]=="a") - int(e["target"]=="a")
        self.assertAlmostEqual(m.solve(net)[0]["mu_cm2_Vs"],summary["mu_cm2_Vs"],places=12)

    def test_incomplete_production_dataset_cannot_be_used(self):
        with patch.object(self.workflow,"result",side_effect=FileNotFoundError), \
                self.assertRaises(FileNotFoundError):
            self.workflow.assemble(self.fixture())
