"""CUDA dispatch and numerical parity without requiring a GPU in ordinary CI."""
import io
import json
import tempfile
import unittest
from contextlib import contextmanager, nullcontext, redirect_stdout
from pathlib import Path
from threading import Barrier, local
from types import SimpleNamespace
from unittest.mock import patch

from cube.surface_hopping.control import load_control
from cube.surface_hopping.runner import run_control
from cube.workflow.control import load_input

try:
    import numpy as np
except ImportError:
    np = None
if np is not None:
    from cube.surface_hopping import batch

EX = Path(__file__).resolve().parents[1]/'examples/surface-hopping'


class Settings(unittest.TestCase):
    def test_limits_and_models(self):
        path = EX/'fob-sh.toml'
        cpu,_,_,old = load_control(path)
        cuda,_,_,new = load_control(path,backend='cuda')
        self.assertNotEqual(old,new)
        self.assertEqual((cpu.backend,cpu.gpu_count,cpu.batch_size),('cpu',0,1))
        self.assertEqual((cuda.gpu_count,cuda.batch_size),(1,32))
        for count,size in [(0,1),(-1,1),(9,2),(1,0),(True,1)]:
            with self.assertRaises(ValueError):
                load_control(path,backend='cuda',gpu_count=count,batch_size=size)
        with self.assertRaisesRegex(ValueError, 'requires backend=cpu'):
            load_control(EX/'ethene-hole.toml',backend='cuda')
        with self.assertRaises(ValueError):
            load_control(path,gpu_count=1)

    def test_nested_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            control = Path(tmp)/'dynamics.toml'
            model = (EX/'fob-sh.toml').read_text().replace('"fob-sh.json"',json.dumps(str(EX/'fob-sh.json')))
            control.write_text(model+'\n[execution]\nbackend="cuda"\ngpu-count=2\nbatch-size=4\n')
            cfg,*_ = load_control(control)
            self.assertEqual((cfg.backend,cfg.gpu_count,cfg.batch_size),('cuda',2,4))
            inp = Path(tmp)/'input'
            source = ('$device_source\ntotal_cpu=3\ntotal_gpu=2\n$end\n'
                      '$surface-hopping-dynamics\ndo=1\ninput=dynamics.toml\nbatch-size=2\n$end\n')
            inp.write_text(source)
            plan = load_input(inp).plan()
            name = 'surface-hopping-dynamics'
            self.assertEqual(plan['resource_requests'][name],dict(cpu=2,gpu=2,mem_mb=0))
            self.assertEqual(plan['sections'][name]['batch-size'],2)
            inp.write_text(source.replace('total_gpu=2','total_gpu=1'))
            with self.assertRaisesRegex(ValueError,'total_gpu'):
                load_input(inp).plan()


@unittest.skipIf(np is None,'requires dynamics extra')
class BatchTests(unittest.TestCase):
    def test_device_context_and_order(self):
        # Run the real worker pool even on CPU CI. The barrier forces two
        # concurrent contexts, and the last wave has only one trajectory.
        current = local()
        barrier = Barrier(2, timeout=10)

        @contextmanager
        def device(number):
            current.device = number
            try:
                yield
            finally:
                del current.device

        def simulate(xp, cfg, provider, initial, amp, seeds):
            if len(seeds) == 2:
                barrier.wait()
            return seeds, [current.device]*len(seeds), None

        cuda = SimpleNamespace(Device=device, get_current_stream=lambda: SimpleNamespace(synchronize=lambda: None))
        modules = {'cupy': SimpleNamespace(cuda=cuda), 'cupyx': SimpleNamespace(errstate=lambda **kw: nullcontext())}
        cfg = SimpleNamespace(gpu_count=2, batch_size=2)
        with patch.dict('sys.modules', modules), patch.object(batch, 'simulate', simulate):
            rows = list(batch.cuda_paths(cfg, None, None, None, list(range(9))))
        self.assertEqual([i for i, _, _ in rows], list(range(9)))
        self.assertEqual([dev for _, dev, _ in rows], [0,0,1,1,0,0,1,1,0])

    def test_waves(self):
        for n in range(1,31):
            seeds = list(range(n))
            schedule = list(batch.waves(seeds,3,4))
            self.assertEqual([i for wave in schedule for part in wave for i in part],seeds)
            self.assertTrue(all(len(wave)<=3 and all(0<len(part)<=4 for part in wave) for wave in schedule))

    def test_no_cpu_fallback(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ',{'SLURM_JOB_ID':'1','CUDA_VISIBLE_DEVICES':''}):
            with self.assertRaisesRegex(RuntimeError, 'Slurm'):
                run_control(EX/'fob-sh.toml',output=tmp,backend='cuda')
            self.assertFalse((Path(tmp)/'result.json').exists())

    def test_batched_equations_and_events_match_scalar(self):
        # Exercise exactly the array program under NumPy. The separate
        # validation script always requires physical CUDA devices.
        def array_paths(cfg,provider,initial,amp,seeds):
            for wave in batch.waves(seeds,cfg.gpu_count,cfg.batch_size):
                for group in wave:
                    starts,paths,metrics = batch.simulate(np,cfg,provider,initial,amp,group)
                    for state,steps in zip(starts,paths):
                        yield state,steps,metrics
        with tempfile.TemporaryDirectory() as tmp, patch.object(batch,'devices',return_value={}), \
                patch.object(batch,'cuda_paths',array_paths),redirect_stdout(io.StringIO()):
            root = Path(tmp)
            for kind in ['fob-sh','fragment-sites','lvc','tully-1','tully-2','tully-3']:
                with self.subTest(kind=kind):
                    base = 'tully1' if kind.startswith('tully') else kind
                    src = (EX/f'{base}.toml').read_text()
                    src = src.replace('"tully-1"',json.dumps(kind)).replace('"'+base+'.json"', json.dumps(str(EX/f'{base}.json')))
                    lines = []
                    overrides = {'max-steps':60,'output-stride':11,'trajectories':7,
                                 'coordinates':'[-0.25]', 'right':0.12}
                    for line in src.splitlines():
                        key = line.split('=')[0].strip()
                        if key in overrides and (key!='coordinates' or base=='tully1'):
                            line = f'{key} = {overrides[key]}'
                        lines.append(line)
                    path = root/f'{kind}.toml'
                    path.write_text('\n'.join(lines))
                    ref = run_control(path,output=root/kind/'ref')
                    kw = dict(output=root/kind/'batch',backend='cuda',gpu_count=2,batch_size=3)
                    got = run_control(path,**kw)
                    for field in ('active_counts','exits','scattering_counts','hops','status'):
                        self.assertEqual(ref[field],got[field])
                    for field in ('max_energy_drift_hartree','max_probability_sum','minimum_adjacent_state_overlap',
                                  'minimum_state_gap_hartree','mean_final_diabatic_populations'):
                        np.testing.assert_allclose(ref[field],got[field],atol=2e-10)
                    with open(ref['trajectories']) as left,open(got['trajectories']) as right:
                        for a,b in zip(left,right,strict=True):
                            x,y = json.loads(a),json.loads(b)
                            for key in ('step','trajectory','active_state'):
                                self.assertEqual(x[key],y[key])
                            for key in ('q_bohr','p_au','diabatic_populations','adiabatic_populations'):
                                np.testing.assert_allclose(x[key],y[key],atol=1e-10)
                    if got['status'] == 'completed':
                        self.assertTrue(run_control(path,resume=True,**kw)['reused'])
                        with self.assertRaisesRegex(ValueError,'identical'):
                            run_control(path,output=kw['output'],resume=True)
