"""Run actual CUDA/CPU surface-hopping comparisons on the same allocated node."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from cube.surface_hopping.runner import run_control

EXAMPLES = Path(__file__).resolve().parents[1]/'examples/surface-hopping'


def case(directory, kind, paths, steps):
    """Use the same geometry, model, RNG seeds and integration time on both backends."""
    base = 'tully1' if kind.startswith('tully') else kind
    template = (EXAMPLES/f'{base}.toml').read_text()
    source = directory/'model.toml'
    lines = []
    for line in template.splitlines():
        key = line.split('=')[0].strip()
        if key == 'type':
            line = f'type = "{kind}"'
        elif key == 'file':
            line = 'file = '+json.dumps(str(EXAMPLES/f'{base}.json'))
        elif key == 'trajectories':
            line = f'trajectories = {paths}'
        elif key == 'max-steps':
            line = f'max-steps = {steps}'
        elif key == 'output-stride':
            line = 'output-stride = 10'
        elif key == 'coordinates' and base == 'tully1':
            line = 'coordinates = [-0.45]'
        elif key == 'right' and base == 'tully1':
            line = 'right = 0.3'
        lines.append(line)
    source.write_text('\n'.join(lines)+'\n')
    return source


def compare(cpu, gpu):
    for key in ('status','hops','active_counts','exits','scattering_counts'):
        if cpu[key] != gpu[key]:
            raise AssertionError((key, cpu[key],gpu[key]))
    errors = {}
    def record(key, a, b):
        diff = float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        errors[key] = max(errors.get(key,0.),diff)
        np.testing.assert_allclose(a,b,atol=2e-9,rtol=2e-10,err_msg=key)
    for key in ('max_norm_error','max_energy_drift_hartree','max_probability_sum',
                'minimum_state_gap_hartree','minimum_adjacent_state_overlap'):
        record(key,cpu[key],gpu[key])
    for a,b in zip(cpu['final_states'],gpu['final_states'],strict=True):
        if a['termination'] != b['termination'] or a['active_state'] != b['active_state']:
            raise AssertionError('terminal state mismatch')
    with open(cpu['trajectories']) as a, open(gpu['trajectories']) as b:
        for x,y in zip(a,b,strict=True):
            ref, got = json.loads(x),json.loads(y)
            for key in ('trajectory','step','active_state'):
                if ref[key] != got[key]:
                    raise AssertionError((key,ref[key],got[key]))
            for key in ('event','from','to'):
                if ref.get('hop',{}).get(key) != got.get('hop',{}).get(key):
                    raise AssertionError('hop mismatch')
            for key in ('q_bohr','p_au','energy_hartree','adiabatic_populations','diabatic_populations',
                        'site_amplitudes_real','site_amplitudes_imag','active_force_hartree_per_bohr'):
                if key in ref:
                    record(key,ref[key],got[key])
            if 'fob' in ref:
                for key in ('site_overlap','site_hamiltonian_hartree','max_site_connection_per_bohr'):
                    record(key,ref['fob'][key],got['fob'][key])
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New output directory')
    parser.add_argument('--gpu-count',type=int,default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
        os.environ.setdefault(var,'1')
    trials = [('fob-sh',8,200),('fragment-sites',7,100), ('lvc',7,60)]
    trials += [(f'tully-{i}',7,110) for i in (1,2,3)]
    trials += [('fob-sh',128,200)]
    results = []
    for i,(kind,paths,steps) in enumerate(trials):
        folder = args.output/f'{kind}-{paths}'
        folder.mkdir()
        control = case(folder,kind,paths,steps)
        batch_size = 128 if kind == 'fob-sh' else 5
        def run(name, **kw):
            start = time.perf_counter()
            r = run_control(control,output=folder/name,**kw)
            return r, time.perf_counter()-start
        warm = case(args.output,kind,paths,2)
        run_control(warm,output=folder/'warmup',backend='cuda',gpu_count=args.gpu_count,batch_size=batch_size)
        cpu, tc = run('cpu')
        gpu, tg = run('cuda',backend='cuda',gpu_count=args.gpu_count,batch_size=batch_size)
        errors = compare(cpu,gpu)
        entry = dict(model=kind,trajectories=paths,steps=steps,batch_size=batch_size,devices=gpu['cuda'],
                     cpu_s=tc,cuda_s=tg,speedup=tc/tg,errors=errors,hops=gpu['hops'],exits=gpu['exits'])
        results.append(entry)
        print('PASS',kind,paths,f'cpu={tc:.4f} cuda={tg:.4f} speedup={tc/tg:.2f}',
              'pop_err',errors['diabatic_populations'],'hops',gpu['hops'],flush=True)
        (args.output/'comparison.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
