"""Dispatch input sections to extraction, single-point, coupling and RE tasks."""
import json
from pathlib import Path
import re

from cube._files import file_hash, write_result
from cube.quantum.geometry import normalize_atoms, read_xyz
from .frame_geometry import ArchiveFrame, archive_version, is_archive, load_frame
from .calculations import CALCULATIONS, KMC, DOS, EXCITON_TRANSPORT, SURFACE_DYNAMICS


def _atoms(record):
    if len(record['elements']) != len(record['coordinates_angstrom']):
        raise ValueError('manifest atom/coordinate counts differ')
    return normalize_atoms(zip(record['elements'], record['coordinates_angstrom']))


def _select(records, selection, label):
    by_id = {str(r['id']): r for r in records}
    if len(by_id) != len(records) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', key) for key in by_id):
        raise ValueError('manifest IDs must be unique safe names')
    if selection is None:
        return list(records)
    missing = set(selection)-by_id.keys()
    if missing:
        raise ValueError(f'unknown {label}: {", ".join(sorted(missing))}')
    return [by_id[key] for key in selection]


def _load_dataset(settings, extracted, control_dir):
    if 'coordinates' in settings:
        from .separated_embedding import read_separated_embedding
        atoms, environment, identity = read_separated_embedding(
            settings['coordinates'], settings['topology'], settings.get('forcefield'))
        records = [{'id': str(identity), 'elements': [a[0] for a in atoms], 'coordinates_angstrom': [a[1] for a in atoms]}]
        _select(records, None, 'molecules')
        return {'monomers': records, 'dimers': [], 'frozen_environment': environment, 'root': control_dir/'cube-results'}
    if 'xyz' in settings:
        monomers = []
        for name in settings['xyz']:
            atoms = read_xyz(name)
            identity = re.sub('[^A-Za-z0-9_-]', '_', Path(name).stem)
            monomers.append({'id': identity, 'elements': [a[0] for a in atoms],
                             'coordinates_angstrom': [a[1] for a in atoms]})
        _select(monomers, None, 'molecules')
        return {'monomers': monomers, 'dimers': [], 'root': control_dir/'cube-results'}
    source = Path(settings['input']) if 'input' in settings else extracted
    if source is None:
        raise ValueError('a quantum task needs an extraction manifest or xyz inputs')
    if isinstance(extracted, ArchiveFrame):
        source = extracted
    data = load_frame(source)
    _select(data['monomers'], None, 'molecules')
    _select(data['dimers'], None, 'dimers')
    data['root'] = (source.path.parent/f'frame{source.frame:04d}' if isinstance(source, ArchiveFrame) else source.parent)
    return data


def _dataset_sources(settings, extracted):
    if 'xyz' in settings or 'coordinates' in settings:
        return [None]
    source = Path(settings['input']) if 'input' in settings else extracted
    if source is None:
        raise ValueError('a quantum task needs an extraction manifest or xyz inputs')
    if is_archive(source):
        from .hdf_archive import frame_summary
        version = archive_version(source)
        return [ArchiveFrame(source, r['frame'], version) for r in frame_summary(source)]
    index = json.loads(source.read_text())
    if index.get('schema') != 'cube-frames-1':
        return [source]
    entries = index.get('frames', [])
    if not entries or index.get('frame_count') != len(entries):
        raise ValueError('empty or inconsistent frame collection')
    sources, seen = [], set()
    for entry in entries:
        frame = entry.get('frame')
        if type(frame) is not int or frame < 0 or frame in seen:
            raise ValueError('frame collection needs unique nonnegative frame indices')
        seen.add(frame)
        relative = Path(entry['manifest'])
        path = (source.parent/relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(source.parent.resolve()):
            raise ValueError('frame manifest must be within its collection directory')
        if not path.is_file() or file_hash(path) != entry['sha256']:
            raise ValueError('frame collection manifest missing/changed')
        if json.loads(path.read_text()).get('frame') != frame:
            raise ValueError('frame collection index and manifest disagree')
        sources.append(path)
    return sources


def run_workflow(control, *, only=None, resume=False):
    plan = control.execution_plan(only)
    from . import resources
    if resources.SECTION in control.sections:
        return resources.launch(control, only, resume, plan)
    return _run_workflow(control, plan, resume)


def _report_path(directory, control):
    """Only a previous Cube workflow report can be replaced at this location."""
    path = directory / 'workflow.json'
    if not path.exists() and not path.is_symlink():
        return path
    # Settings are normalized to absolute paths. Protect direct inputs even
    # when their contents happen to be a workflow report.
    target = str(path.resolve())
    if (path.is_symlink() or path == control.path or
            any(target == item for section in control.sections.values()
                for value in section.values() for item in (value if isinstance(value, list) else [value]))):
        raise ValueError(f'workflow report must not overwrite an input or symbolic link: {path}')
    try:
        previous = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f'cannot overwrite an unrecognized workflow report: {path}') from exc
    if not isinstance(previous, dict) or previous.get('schema') != 'cube-workflow-1':
        raise ValueError(f'workflow report must not overwrite an unrelated file: {path}')
    return path


def _transport_inputs(sections, tasks):
    """Protect both parameter networks and all externally indexed results."""
    settings = sections[KMC] if KMC in tasks else {}
    inputs = {Path(settings[key]).resolve(): (KMC, key)
              for key in ('input', 'manifest', 'couplings', 'reorganization', 'site-energies')
              if key in settings}
    if 'reorganization' in settings:
        from .reorganization_task import resolve_reorganization_index
        path = Path(settings['reorganization'])
        sites = resolve_reorganization_index(path, json.loads(path.read_bytes()))
        inputs.update((Path(value), (KMC, 'reorganization')) for value in sites.values())
    if EXCITON_TRANSPORT in tasks:
        inputs[Path(sections[EXCITON_TRANSPORT]['input'])] = (EXCITON_TRANSPORT, 'input')
    return inputs


def _protect_transport_input(inputs, task, output):
    if inputs and (conflict := inputs.get(output.resolve())):
        consumer, key = conflict
        hint = (f' or remove {key} to use automatic assembly'
                if (task, key) in (('two-mol', 'couplings'), ('reorganization-energy', 'reorganization'))
                else '')
        raise ValueError(f'${task} output would overwrite ${consumer} {key}: {output}. '
                         f'Choose another output directory{hint}.')


def _quantum_stage(control, tasks, task, extracted, resume, protected, monomer_cache,
                   publish, *, slurm=None, shared=None, dispatch=None):
    sections = control.sections
    kmc = sections.get(KMC, {})
    original_settings = sections[task]
    sources = _dataset_sources(original_settings, extracted)
    multi = len(sources) > 1
    results = {}
    source_hashes = {}
    parameter = {'two-mol': 'couplings', 'reorganization-energy': 'reorganization'}.get(task)
    feeds_kmc = parameter and KMC in tasks and 'input' not in kmc and parameter not in kmc
    for source in sources:
        settings = dict(original_settings)
        if source is not None:
            settings['input'] = str(Path(source))
            if feeds_kmc and settings['input'] not in source_hashes:
                source_hashes[settings['input']] = file_hash(source)
        if task == 'two-fragment':
            if not isinstance(source, ArchiveFrame):
                raise ValueError('$two-fragment needs a fragment HDF5 archive')
            data = {'frame': source.frame, 'root': source.path.parent / f'frame{source.frame:04d}'}
        else:
            data = _load_dataset(settings, source, control.path.parent)
        frame_label = f"frame{data['frame']:04d}" if 'frame' in data else 'dataset'
        if multi and 'output' in settings:
            settings['output'] = str(Path(settings['output'])/frame_label)
        if task == 'two-fragment':
            from .fragment_pairs import fragment_points
            directory = Path(settings.get('output', data['root'] / 'qc/two-fragment'))
            task_result = fragment_points(source, settings, directory, control.path, control.sha256, resume, slurm=slurm)
        elif task in ('one-mol', 'two-mol'):
            from .molecular_jobs import monomer_points, dimer_points
            if task == 'one-mol':
                directory = Path(settings.get('output', data['root']/'qc/one-mol'))
                records = _select(data['monomers'], settings.get('molecules'), 'molecules')
                outputs = monomer_points(records, settings, directory, monomer_cache, resume, data=data, slurm=slurm)
                if shared is not None:
                    from .parallel import publish_monomers
                    publish_monomers(shared, directory, monomer_cache)
                    monomer_cache.clear()
                task_result = {'status': 'completed', 'count': len(outputs), 'outputs': outputs}
            else:
                mono_settings = dict(sections.get('one-mol', settings))
                if multi and 'one-mol' in sections and 'output' in mono_settings:
                    mono_settings['output'] = str(Path(mono_settings['output'])/frame_label)
                pairs = _select(data['dimers'], settings.get('dimers'), 'dimers')
                if protected:
                    directory = Path(settings.get('output', data['root']/'qc/two-mol'))
                    _protect_transport_input(protected, task, directory/'transfer_integrals.csv')
                    for pair in pairs:
                        _protect_transport_input(protected, task, directory/pair['id']/'transfer.json')
                task_result = dimer_points(data, pairs, settings, mono_settings, monomer_cache,
                                           control.path, control.sha256, resume, slurm=slurm, shared=shared,
                                           dispatch=dispatch)
        else:
            from .reorganization_task import run_quantum_reorganization
            records = _select(data['monomers'], settings.get('molecules'), 'molecules')
            if protected:
                directory = Path(settings.get('output', data['root']/'reorganization'))
                for carrier in settings.get('carriers', ()):
                    _protect_transport_input(protected, task, directory/f'{carrier}.csv')
                for record in records:
                    _protect_transport_input(protected, task, directory/record['id']/'reorganization.json')
            if settings.get('gpu-count', 0) and (slurm or dispatch or settings['gpu-count'] > 1):
                from .reorganization_task import parallel_reorganization
                task_result = parallel_reorganization(settings, data, records, source,
                                                      control.path.parent, resume, slurm, dispatch=dispatch)
            else:
                task_result = run_quantum_reorganization(settings, data, records, _atoms, resume=resume)
        if feeds_kmc:
            # A whole HDF5 archive has one digest but many frames.
            task_result['geometry_source'] = {
                'sha256': source_hashes[settings['input']], 'frame': data.get('frame')}
        results[frame_label] = task_result
        result = (task_result if not multi else {
            'status': ('running' if len(results) < len(sources) else
                       'completed' if all(r['status'] == 'completed' for r in results.values()) else 'partial'),
            'frame_count': len(results), 'count': sum(r['count'] for r in results.values()), 'frames': results})
        publish(result)


def _run_workflow(control, plan, resume, resource_info=None):
    tasks = plan['tasks']
    extraction = control.extraction_name
    sections = control.sections
    slurm = (resource_info or {}).get('slurm')
    extracted = None
    report = {'schema': 'cube-workflow-1', 'status': 'running', 'control': str(control.path),
              'control_sha256': control.sha256,
              'tasks': {}, 'task_order': tasks, 'routing': plan['routing'],
              'requested_modules': plan['requested_modules'], 'module_switches': plan['module_switches'],
              'module_owners': plan['module_owners'], 'skipped_modules': plan['skipped_modules'],
              'calculations': {name: {'status': 'disabled' if entry['do'] == 0 else
                                     'preparing' if entry['selected'] else 'not_selected'}
                               for name, entry in plan['entry_points'].items()}}
    if resource_info is not None:
        report['resources'] = resource_info
    # Never publish an exception report to a path that failed validation.
    summary_path = None if extraction in tasks else _report_path(control.path.parent/'cube-results', control)
    monomer_cache = {}

    try:
        protected = _transport_inputs(sections, tasks) if {'two-mol', 'reorganization-energy'}.intersection(tasks) else {}
        if extraction in tasks:
            from .dimers import extract_dimers_monomers
            print('cube: extracting complete molecules/dimers', flush=True)
            extracted = extract_dimers_monomers(sections[extraction], resume=resume)
            summary_path = _report_path(extracted.parent, control)
            task_report = {'status': 'completed', 'manifest': str(extracted)}
            if is_archive(extracted):
                from .hdf_archive import archive_schema, frame_summary
                frames = frame_summary(extracted)
                task_report.update(archive=str(extracted), schema=archive_schema(extracted),
                                   frame_count=len(frames), frames=frames)
                if len(frames) == 1:
                    task_report.update(frames[0])
            else:
                manifest = json.loads(extracted.read_text())
                fields = ('frame_count', 'frames') if manifest['schema'] == 'cube-frames-1' else (
                    'frame', 'molecule_count', 'dimer_count')
                task_report.update({name: manifest[name] for name in fields})
            report['tasks'][extraction] = task_report
            write_result(summary_path, report)
        group = plan.get('parallel_group', {}).get('tasks', [])
        for task in tasks:
            if task == extraction:
                continue
            if task in group:
                if task == group[0]:
                    from .parallel import run_group
                    run_group(control, plan, extracted, resume, protected, report, summary_path, monomer_cache)
                continue
            original_settings = sections[task]
            if task == 'reorganization-energy' and original_settings.get('energy-source') == 'external':
                from .reorganization_task import analyze_existing
                _protect_transport_input(protected, task, Path(original_settings['output'])/'reorganization.json')
                report['tasks'][task] = analyze_existing(original_settings, resume=resume)
                write_result(summary_path, report)
                continue
            if task == 'polymer':
                from cube.polymer.runner import run as run_polymer
                report['tasks'][task] = run_polymer(original_settings, resume=resume)
                continue

            if task == DOS:
                from cube.dos.runner import run as run_dos
                settings = dict(original_settings)
                if 'checkpoint-dirs' in settings:
                    roots = list(settings['checkpoint-dirs'])
                    mono = sections.get('one-mol', {})
                    if 'output' in mono:
                        roots.append(mono['output'])
                    # Also covers a previous one-mol stage using a different input archive.
                    completed = report['tasks'].get('one-mol', {})
                    for frame in completed.get('frames', {'single': completed}).values():
                        first = next(iter(frame.get('outputs', {}).values()), {})
                        if 'checkpoint' in first:
                            roots.append(str(Path(first['checkpoint']).parent))
                    settings['checkpoint-dirs'] = list(dict.fromkeys(roots))
                result = run_dos(settings, resume=resume)
                report['tasks'][task] = {'status': result['status'], 'output': result['output'],
                                        'scope': result['scope'], 'count': result.get('voltage_count', result.get('frame_count')), 'reused': result['reused']}
                if 'scf_checkpoints' in result:
                    report['tasks'][task]['scf_checkpoints'] = result['scf_checkpoints']
                write_result(summary_path, report)
                continue
            if task == EXCITON_TRANSPORT:
                from cube.exciton.runner import run_control
                if file_hash(original_settings['input']) != original_settings['input_sha256']:
                    raise ValueError('$exciton-transport input changed after workflow validation')
                result = run_control(
                    Path(original_settings['input']), output=Path(original_settings['output']), resume=resume)
                report['tasks'][task] = {key: result[key] for key in (
                    'status', 'reason', 'scope', 'output', 'observations', 'trajectories_file', 'summary', 'reused')}
                write_result(summary_path, report)
                continue
            if task == SURFACE_DYNAMICS:
                from cube.surface_hopping.runner import run_control
                result = run_control(original_settings['input'], output=original_settings['output'], resume=resume,
                                     backend=original_settings['backend'], gpu_count=original_settings['gpu-count'],
                                     batch_size=original_settings['batch-size'])
                report['tasks'][task] = {'status': result['status'], 'output': result['output'],
                                        'scope': result['scope'], 'reused': result['reused']}
                write_result(summary_path, report)
                continue
            if (task == KMC and not {'input', 'reorganization'}.intersection(original_settings)
                    and report['tasks'].get('reorganization-energy', {}).get('status') == 'partial'):
                report['tasks'][task] = {'status': 'partial', 'reason': 'incomplete_reorganization'}
                write_result(summary_path, report)
                continue
            if task == KMC:
                from cube.transport.runner import run_task
                report['tasks'][task]=run_task(original_settings,report,extracted,resume=resume)
                write_result(summary_path,report)
                continue
            def publish(value):
                report['tasks'][task] = value
                write_result(summary_path, report)

            _quantum_stage(control, tasks, task, extracted, resume, protected,
                           monomer_cache, publish, slurm=slurm)
        complete = all(t['status'] == 'completed' for t in report['tasks'].values())
        for name in plan['enabled_calculations']:
            modules = [task for task in tasks if name in plan['module_owners'].get(task, [])]
            if any(report['tasks'][task]['status'] != 'completed' for task in modules):
                result = {'status': 'partial', 'reason': 'module_incomplete', 'modules': modules}
            elif name not in plan['calculation_tasks']:
                result = {'status': 'modules_completed' if modules else 'not_selected', 'modules': modules}
            elif CALCULATIONS[name].solver is None:
                result = {'status': 'prepared', 'reason': 'solver_not_implemented', 'modules': modules}
            else:
                report['calculations'][name] = {'status': 'running', 'modules': modules}
                write_result(summary_path, report)
                result = CALCULATIONS[name].solver(control, report, resume=resume)
                if not isinstance(result, dict) or result.get('status') not in ('completed', 'partial', 'prepared'):
                    raise ValueError(f'${name} solver must return status=completed, partial or prepared')
            report['calculations'][name] = result
        statuses = [report['calculations'][name]['status'] for name in plan['calculation_tasks']]
        report['status'] = ('partial' if not complete or 'partial' in statuses else
                            'prepared' if 'prepared' in statuses else 'completed')
        write_result(summary_path, report)
        print(f'cube: {report["status"]}; report: {summary_path}', flush=True)
        return 0 if report['status'] == 'completed' else 2
    except Exception as exc:
        if summary_path is not None:
            for calculation in report['calculations'].values():
                if calculation['status'] in ('preparing', 'running'):
                    calculation.update(status='failed', error={'type': type(exc).__name__, 'message': str(exc)})
            report.update(status='failed', error={'type': type(exc).__name__, 'message': str(exc)})
            write_result(summary_path, report)
        raise
