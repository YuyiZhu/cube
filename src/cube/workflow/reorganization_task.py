"""Route reusable reorganization algorithms and project their results into workflow reports."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from cube.quantum.cli import _write_result
from cube.reorganization import ElectronicState


def resolve_reorganization_index(path, index):
    """Resolve site results relative to the index, both for routing and KMC."""
    if not isinstance(index, dict):
        raise ValueError('KMC reorganization index must map molecule IDs to paths')
    paths = {}
    for identity, value in index.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'invalid reorganization path for site {identity}')
        paths[str(identity)] = str((Path(path).parent / value).resolve())
    return paths


def analyze_existing(settings, *, resume=False):
    from cube import reorganization
    from .reorganization_methods import ANALYSIS_METHODS
    method, record = ANALYSIS_METHODS[settings['re-method']].analyze(settings)
    count = len(record['pairs']) if 'pairs' in record else 1
    record['implementation_sha256'] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in map(Path, (method.__file__, reorganization.__file__))
    }
    directory = Path(settings['output'])
    output = directory/'reorganization.json'
    directory.mkdir(parents=True, exist_ok=True)
    # The entire analysis is deterministic and cheap enough to regenerate. An
    # equality check covers the source hashes, numerical values and code version.
    reused = output.exists()
    if reused:
        if not resume or json.loads(output.read_bytes()) != record:
            raise ValueError(f'existing analysis differs or --resume missing: {output}')
    else:
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            temporary = Path(scratch)/output.name
            _write_result(temporary, record)
            os.link(temporary, output)
    return {'status': 'completed', 'method': settings['re-method'], 'energy_source': 'external',
            'environment': record['environment'], 'output': str(output), 'count': count, 'reused': reused}


def _environment_cutoff(settings, data, record):
    if 'mm-cutoff' in settings:
        return settings['mm-cutoff']
    extracted = data.get('provenance', {}).get('settings', {}).get('monomers-qmmm-cutoff', 12.)
    value = record.get('cluster', {}).get('cutoff_angstrom', extracted)
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError('invalid stored monomer environment cutoff; specify mm-cutoff in Angstrom')
    return value


def parallel_reorganization(settings, data, records, source, control_dir, resume, slurm, *, dispatch=None):
    from .frame_geometry import ArchiveFrame
    from .molecular_jobs import _run_batch
    from .reorganization_csv import write_reorganization_csv, UNITS

    ids = [r['id'] for r in records]
    if not ids:
        raise ValueError('no monomers selected for reorganization energy')
    directory = Path(settings.get('output', data['root']/'reorganization'))
    context = dict(control_dir=str(control_dir), frame=source.frame if isinstance(source, ArchiveFrame) else None)
    if isinstance(source, ArchiveFrame) and source.verified_version is not None:
        context['archive_version'] = source.verified_version
    entries = (dispatch('reorganization', ids, settings, resume, context=context) if dispatch else
               _run_batch('reorganization', ids, settings, resume, slurm=slurm, context=context))
    outputs, review = {}, {}
    for identity, entry in zip(ids, entries, strict=True):
        destination = review if 'reason' in entry else outputs
        destination[identity] = entry
    report = dict(status='partial' if review else 'completed', environment=settings['environment'],
                  count=len(ids), outputs=outputs)
    if review:
        report['needs_review'] = review
    if not settings.get('adapter'):
        results = {key: json.loads(Path(entry['output']).read_text()) for key, entry in outputs.items()}
        report.update(csv=write_reorganization_csv(results, directory, settings['carriers']), csv_units=UNITS)
    return report


def reorganization_shard(request, *, cache=None):
    from .frame_geometry import ArchiveFrame
    from .runner import _atoms, _load_dataset, _select

    settings, context = request['settings'], request['context']
    version = tuple(context['archive_version']) if 'archive_version' in context else None
    source = (ArchiveFrame(Path(settings['input']), context['frame'], version)
              if context['frame'] is not None else None)
    # The dynamic worker gets a fresh cache for each frame/batch. Keep a
    # single verified frame and TPR dump per worker, not one per molecule.
    if cache is None:
        data = _load_dataset(settings, source, Path(context['control_dir']))
    else:
        if 'data' not in cache:
            cache['data'] = _load_dataset(settings, source, Path(context['control_dir']))
            cache['environment'] = _prepare_environment(settings, cache['data'])
        data = cache['data']
    records = _select(data['monomers'], request['items'], 'molecules')
    kwargs = {} if cache is None else {'prepared': cache['environment']}
    report = run_quantum_reorganization(settings, data, records, _atoms, resume=request['resume'],
                                        publish_csv=False, **kwargs)
    entries = {**report.get('needs_review', {}), **report['outputs']}
    return [entries[identity] for identity in request['items']]


def _prepare_environment(settings, data):
    frame = fixed_environment = pair_parameters = None
    if settings['environment'] == 'qmmm':
        from .embedding import read_charges, load_manifest_environment
        if settings['mm-source'] == 'separated':
            fixed_environment = data['frozen_environment']
        elif settings['mm-source'] == 'file':
            fixed_environment = read_charges(settings['mm-charges'])
        else:
            if settings.get('mm-vdw') == 'tpr' and 'lammps-data' in data.get('provenance', {}).get('settings', {}):
                raise ValueError('mm-vdw=tpr requires a GROMACS TPR; LAMMPS force-field coefficients are not imported')
            frame = load_manifest_environment(data)
        if settings.get('mm-vdw') == 'tpr':
            from .lj import read_gromacs_lj
            pair_parameters = read_gromacs_lj(data['provenance']['settings']['tpr'], settings['gmx-executable'])
    return frame, fixed_environment, pair_parameters


def run_quantum_reorganization(settings, data, records, atoms_of, *, resume=False, publish_csv=True, prepared=None):
    from .reorganization_csv import write_reorganization_csv, UNITS
    from .minimum_modes import MinimumNeedsReview
    directory = Path(settings.get('output', data['root']/'reorganization'))
    frame, fixed_environment, pair_parameters = prepared or _prepare_environment(settings, data)

    adapter = settings.get('adapter')
    if adapter:
        states = {name: ElectronicState(**settings[key]) for name, key in (
            ('state_a','state-a'), ('state_b','state-b'))}
        if adapter == 'tda':
            from .excited_reorganization import calculate_excited_reorganization as calculate
        else:
            from .scf_pair import calculate_scf_pair as calculate
    else:
        from .reorganization import calculate_reorganization as calculate
        states = {}

    outputs, csv_results = {}, {}
    report = {'status': 'completed', 'environment': settings['environment'], 'count': len(records),
              'outputs': outputs}
    for record in records:
        atoms = atoms_of(record)
        environment = fixed_environment
        if frame is not None:
            from .embedding import cluster_from_frame
            environment = cluster_from_frame(frame, record, _environment_cutoff(settings, data, record))
        if settings.get('mm-vdw') in ('tpr', 'file'):
            from dataclasses import replace
            from .lj import bind_gromacs_lj, read_lj_file
            vdw = (bind_gromacs_lj(pair_parameters, record, environment) if pair_parameters is not None else
                   read_lj_file(settings['mm-vdw-file'], atoms, environment))
            environment = replace(environment, vdw=vdw)
        identity = record['id']
        print(f'cube: {settings["environment"]} four-point reorganization {identity}', flush=True)
        kwargs = {} if adapter == 'tda' else {'embedding': environment}
        try:
            result = calculate(atoms, settings, directory/identity, resume=resume, **states, **kwargs)
        except MinimumNeedsReview as exc:
            report['status'] = 'partial'
            report.setdefault('needs_review', {})[identity] = {
                'output': str(directory/identity/'reorganization.json'), 'reason': str(exc)}
            continue
        item = {'output': str(directory/identity/'reorganization.json'), 'reused': result['reused']}
        if adapter:
            item['relaxation_ev'] = result['relaxation_ev']
        else:
            item['reorganization_ev'] = {c: v['reorganization_energy_ev'] for c, v in result['results'].items()}
            if publish_csv:
                csv_results[identity] = result
                report['csv'] = write_reorganization_csv(csv_results, directory, settings['carriers'])
                report['csv_units'] = UNITS
        outputs[identity] = item
    if publish_csv and report.get('needs_review') and not adapter:
        report['csv'] = write_reorganization_csv(csv_results, directory, settings['carriers'])
        report['csv_units'] = UNITS
    if not records:
        raise ValueError('no monomers selected for reorganization energy')
    return report
