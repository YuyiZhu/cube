"""cube input: interpret section controls and dispatch the requested tasks."""
import argparse
import json
import sys

from .control import load_input
from cube import __version__
from .calculations import EXCITON_TRANSPORT, EXTRACTION_ALIASES, section_names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', action='version', version=f'Cube {__version__}')
    parser.add_argument('input', nargs='?', default='input', help='section control file; default: input')
    parser.add_argument('--plan', action='store_true', help='inspect routing, including incomplete calculations')
    parser.add_argument('--check', action='store_true',
                        help='validate execution dependencies and imported KMC or exciton networks without running trajectories or QC')
    parser.add_argument('--only', action='append', choices=(*section_names(), *EXTRACTION_ALIASES), help='select main workflows or submodule subsets (repeatable); submodule do=1 runs independently; respects explicit do=0')
    parser.add_argument('--resume', action='store_true', help='reuse matching verified tasks, including finished partial KMC results')
    args = parser.parse_args(argv)
    try:
        control = load_input(args.input, only=args.only)
        if args.plan or args.check:
            plan = control.execution_plan() if args.check else control.plan()
            if args.check:
                plan['check'] = {'status': 'passed', 'scope': 'task_dependencies'}
                if ('reorganization-energy' in plan['tasks'] and
                        control.sections['reorganization-energy'].get('preopt-method') == 'gfn2-xtb'):
                    from .xtb_engine import backend
                    plan['check']['preoptimization'] = backend()
                if 'polymer' in plan['tasks']:
                    from cube.polymer.runner import load
                    polymer = load(control.sections['polymer'])
                    plan['check']['polymer'] = dict(step=polymer.step, chains=len(polymer.chains),
                                                    atoms=len(polymer.elements))
                if 'kmc' in plan['tasks'] and 'input' in control.sections['kmc']:
                    from cube.transport.runner import check_archive
                    plan['check']['kmc'] = check_archive(control.sections['kmc'])
                if EXCITON_TRANSPORT in plan['tasks']:
                    plan['check'][EXCITON_TRANSPORT] = control.sections[EXCITON_TRANSPORT]['network']
                plan['note'] = 'No MD extraction, quantum jobs, GPU probe, trajectories or output writes performed'
            print(json.dumps(plan, indent=2, allow_nan=False))
            return 0
        from .runner import run_workflow
        return run_workflow(control, resume=args.resume)
    except (ImportError, ValueError, RuntimeError, OSError, KeyError, TypeError, ArithmeticError) as exc:
        print(f'cube: {type(exc).__name__}: {exc}', file=sys.stderr)
        if isinstance(exc, ImportError):
            print('Install optional dependencies: uv sync --extra transport (KMC only), or --extra workflow [--extra quantum-cuda13]', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
