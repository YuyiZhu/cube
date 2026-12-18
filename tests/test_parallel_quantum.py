"""Run parallel vacuum DIPRO from clean inputs and again with --resume."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from cube.workflow.control import load_input
from cube.workflow.runner import run_workflow
from cube.workflow.parallel import partition

ROOT = Path(__file__).resolve().parents[1]


class ConcurrentQuantumTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / 'input'
        shutil.copy(ROOT/'examples/quantum/methods/manifest.json', self.root)
        self.text = (ROOT/'examples/yy/parallel.input').read_text()

    def parse(self, text):
        self.path.write_text(text)
        return load_input(self.path)

    def test_combined_budget_and_partition(self):
        plan = self.parse(self.text).execution_plan()
        group = plan['parallel_group']
        self.assertEqual(group['total'], dict(cpu=6, gpu=3, mem_mb=12000))
        slots = partition(dict(modules=plan['resource_requests'], cpu_ids=list(range(10,16)),
                               gpu_devices=['2','5','7']), group['tasks'])
        self.assertEqual(slots['two-mol'], dict(cpu_ids=[12,13], gpu_devices=['5']))
        self.assertEqual(slots['reorganization-energy']['gpu_devices'], ['7'])
        for old, new in [('total_gpu = 3','total_gpu = 2'), ('total_cpu = 6','total_cpu = 5'),
                         ('24GiB','10GB'), ('executor = local','executor = slurm')]:
            with self.assertRaisesRegex(ValueError,'parallel_quantum'):
                self.parse(self.text.replace(old,new)).plan()
        serial = self.text.replace('parallel_quantum = 1','parallel_quantum = 0')
        self.assertNotIn('parallel_group',self.parse(serial.replace('total_gpu = 3','total_gpu = 1')).plan())

    @unittest.skipUnless(hasattr(os,'sched_getaffinity') and len(os.sched_getaffinity(0)) >= 3
                         and importlib.util.find_spec('pyscf') and importlib.util.find_spec('geometric'),
                         'requires 3 logical CPUs and PySCF/geomeTRIC')
    def test_real_parallel_and_resume(self):
        text = self.text.replace('gpu-pyscf','pyscf').replace('gpu-count = 1','gpu-count = 0')
        text = text.replace('threads = 2','threads = 1').replace('6-31G(d)','sto-3g')
        text = text.replace('b3lyp','hf').replace('total_gpu = 3','total_gpu = 0')
        control = self.parse(text)
        for resume in (False, True):
            self.assertEqual(run_workflow(control, resume=resume),0)
            record = json.loads((self.root/'cube-results/workflow.json').read_text())
            slots = record['resources']['parallel_group']['assignments'].values()
            self.assertLess(max(s['start_unix'] for s in slots),min(s['end_unix'] for s in slots))
            self.assertEqual(len({s['cpu_ids'][0] for s in slots}),3)
            for task in ('one-mol','two-mol','reorganization-energy'):
                self.assertEqual(record['tasks'][task]['status'],'completed')
            for entry in record['tasks']['two-mol']['outputs'].values():
                self.assertEqual(entry['reused'],resume)
        self.assertTrue((self.root/'qc/two-mol/transfer_integrals.csv').is_file())
