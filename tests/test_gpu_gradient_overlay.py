"""Test the GPU4PySCF batching workaround without importing CUDA."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "prepare_gpu_gradient", Path(__file__).resolve().parents[1] / "scripts/prepare_gpu_gradient.py")
overlay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(overlay)

SAMPLE = b"""def choose(mem_free, naux, nocc, nao):
    mem_avail = mem_free - 2*naux*nocc**2*8 - nao**2*8
    return mem_avail
    j3c_full = cp.zeros((nao, nao, blksize))
"""


class GradientOverlayTests(unittest.TestCase):
    def test_workspace_after_fixed_costs(self):
        with patch.object(overlay, "SOURCE_SHA", overlay.digest(SAMPLE)):
            code = overlay.adapt(SAMPLE)
        ns = {}
        exec(code, ns)
        naux, nocc, nao = 6886, 247, 1206
        fixed = 2*naux*nocc**2*8 + nao**2*8
        for spare in (2**30, 20*2**30):
            self.assertEqual(ns["choose"](fixed + spare, naux, nocc, nao), min(spare, 4*2**30))
        with self.assertRaises(MemoryError):
            ns["choose"](fixed, naux, nocc, nao)

    def test_copy_isolated_and_version_guarded(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "site-packages/gpu4pyscf"
            target = Path(tmp) / "overlay"
            original = source / overlay.REL
            original.parent.mkdir(parents=True)
            original.write_bytes(SAMPLE)
            with self.assertRaises(RuntimeError):
                overlay.stage(source, target)
            self.assertFalse(target.exists())
            with patch.object(overlay, "SOURCE_SHA", overlay.digest(SAMPLE)):
                meta = overlay.stage(source, target)
                with self.assertRaises(ValueError):
                    overlay.stage(source, target)
                with self.assertRaises(ValueError):
                    overlay.stage(source, source / "overlay")
            self.assertEqual(SAMPLE, original.read_bytes())
            self.assertEqual(meta, json.loads((target / "provenance.json").read_text()))
            staged = (target / "gpu4pyscf" / overlay.REL).read_bytes()
            self.assertNotEqual(staged, SAMPLE)
            self.assertEqual(meta["staged_sha256"], overlay.digest(staged))
