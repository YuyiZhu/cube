"""KMC task dispatcher, source audit, independent snapshots and reusable artifacts."""
import csv
import hashlib
from itertools import chain
import json
from pathlib import Path
import platform
import time

from cube._files import file_hash as sha256, fingerprint, write_result as _write_result


def _verify_result(directory, old, key, settings, data):
    """Validate the result itself and the exact file set, including optional products."""
    error = 'cannot resume: KMC output missing/changed'
    if (not isinstance(old, dict) or old.get('schema') != 'cube-charge-transport-1'
            or old.get('status') not in ('completed', 'partial')
            or old.get('fingerprint') != key or fingerprint(old.get('input')) != key):
        raise ValueError('cannot resume: existing KMC task requires identical finished inputs and a valid result')
    if old.get('result_sha256') != fingerprint({k: v for k, v in old.items() if k != 'result_sha256'}):
        raise ValueError(error)
    reports = old.get('carriers')
    if not isinstance(reports, dict) or set(reports) != set(settings['carriers']):
        raise ValueError(error)
    provenance = data.get('provenance')
    xtp = (isinstance(provenance, dict) and 'site_four_point_relaxation_ev' in provenance and data['pairs'])
    expected = {'network.json'}
    marked = set(settings.get('trap-sites', []))
    expected_traps = [str(s['id']) for s in data['sites'] if str(s['id']) in marked]
    for carrier, report in reports.items():
        if not isinstance(report, dict) or report.get('status') not in ('completed', 'partial'):
            raise ValueError(error)
        estimate = report.get('estimate')
        if not isinstance(estimate, dict) or estimate.get('status') not in ('completed', 'partial'):
            raise ValueError(error)
        stages = [estimate['status']]
        if 'capture-start' in settings:
            capture = report.get('first_capture')
            curve, raw = (carrier + s for s in ('_first_capture.csv', '_first_capture.npz'))
            if (not isinstance(capture, dict) or capture.get('status') not in ('completed', 'partial')
                    or capture.get('curve') != curve or capture.get('samples') != raw
                    or capture.get('start') != settings['capture-start']
                    or capture.get('trajectories') != settings['capture-trajectories']):
                raise ValueError(error)
            expected.update([curve, raw])
            stages.append(capture['status'])
        if (report['status'] == 'partial') != ('partial' in stages):
            raise ValueError(error)
        if marked:
            stats = report.get('trap_statistics')
            if not isinstance(stats, dict) or stats.get('site_ids') != expected_traps:
                raise ValueError(error)
            sample = stats.get('sampled')
            if (not isinstance(stats.get('stationary'), dict) or not isinstance(sample, dict)
                    or any(type(sample.get(k)) is not int or sample[k] < 0 for k in
                           ('started_trapped', 'ended_trapped', 'captures', 'releases'))
                    or sample['ended_trapped'] - sample['started_trapped'] != sample['captures'] - sample['releases']):
                raise ValueError(error)
        expected.update(carrier + suffix for suffix in ('_rates.json', '.kmc', '_samples.npz', '_traces.json'))
        if xtp:
            expected.add(carrier + '_xtp_rates.csv')
        if settings['trajectories'] >= 4 and estimate.get('reason') != 'event_cap_reached':
            expected.add(carrier + '_observations.csv')
    hashes = old.get('output_sha256')
    complete = all(report['status'] == 'completed' for report in reports.values())
    if (complete != (old['status'] == 'completed')
            or not isinstance(hashes, dict) or set(hashes) != expected):
        raise ValueError(error)
    for name in expected:
        path = directory / name
        if path.is_symlink() or not path.is_file() or sha256(path) != hashes[name]:
            raise ValueError(error)


def read_source(path,sources,json_data=True):
    path=Path(path).resolve()
    if not json_data:
        sources[str(path)] = sha256(path)
        return None
    contents = path.read_bytes()
    sources[str(path)] = hashlib.sha256(contents).hexdigest()
    return json.loads(contents)


def run_network(data,settings,directory,sources,*,resume=False):
    import numpy as np
    from . import network,simulation,assembly,xtp_rates,response,traps,config
    from cube import core,rates
    from .network import prepare_rates,exact_diffusion,validate_network
    from .simulation import simulate,analyze
    ids = validate_network(data, settings['carriers'])[0]
    marked = settings.get('trap-sites')
    config.check_selection(settings, ids)
    directory=Path(directory);output=directory/'result.json'
    artifact_names=['network.json','result.json']+[carrier+suffix for carrier in settings['carriers']
        for suffix in ('_rates.json','_xtp_rates.csv','.kmc','_samples.npz','_traces.json','_observations.csv',
                       '_first_capture.csv','_first_capture.npz')]
    if any(str((directory/name).resolve()) in sources for name in artifact_names):
        raise ValueError('KMC output artifacts must not overwrite a source file; choose another output directory')
    request={'algorithm':'cube-static-single-carrier-1','settings':{k:v for k,v in settings.items() if k!='output'},
             'network':data,'sources':sources,'numpy_version':np.__version__,'python_version':platform.python_version(),
             'implementation_sha256':{Path(m.__file__).name:sha256(m.__file__) for m in (network,simulation,assembly,core,rates,xtp_rates,response)},
             'runner_sha256':sha256(__file__)}
    if marked:
        request['implementation_sha256']['traps.py'] = sha256(traps.__file__)
    if 'capture-start' in settings:
        from . import passage, passage_reference
        from importlib.metadata import PackageNotFoundError, version
        for module in (passage, passage_reference):
            request['implementation_sha256'][Path(module.__file__).name] = sha256(module.__file__)
        try:
            request['scipy_version'] = version('scipy')
        except PackageNotFoundError:
            request['scipy_version'] = None
    field = settings.get('electric-field-v-m', [0., 0., 0.])
    if any(field) or any(isinstance(p['reorganization_ev'][c], dict) for p in data['pairs'] for c in settings['carriers']):
        from importlib.metadata import version
        request['scipy_version'] = version('scipy')
    sampler = 'cube.Engine + outgoing edges + independent SHA256-seeded random.Random streams'
    backend = settings.get('backend', 'python')
    if backend not in ('python', 'gpu'):
        raise ValueError('material KMC backend must be python or gpu')
    if backend == 'gpu':
        from . import gpu
        request['gpu_runtime'] = gpu.device_info()
        request['implementation_sha256'].update({'gpu.py': sha256(gpu.__file__), 'walk.cu': sha256(gpu.KERNEL)})
        simulate = gpu.simulate
        sampler = 'CUDA direct SSA + CSR outgoing channels + independent SHA256-seeded Python MT19937 streams'
    key=fingerprint(request)
    if any((directory/name).is_symlink() for name in artifact_names):
        raise ValueError('KMC output artifacts must not be symbolic links')
    if output.exists():
        if not resume:
            raise ValueError('existing KMC task; use --resume with identical finished inputs or select a new output directory')
        old=json.loads(output.read_text())
        _verify_result(directory, old, key, settings, data)
        return {**old,'output':str(output),'reused':True}
    if any((directory/name).exists() for name in artifact_names):
        raise ValueError('untracked/partial KMC artifacts already exist; choose another output directory')
    directory.mkdir(parents=True,exist_ok=True)
    # Validate all rates/connectivity before writing scientific output.
    prepared={carrier:prepare_rates(data, carrier, settings['temperature'], settings['exact-max-sites'], field_v_m=field)
              for carrier in settings['carriers']}
    record={'schema':'cube-charge-transport-1','status':'running','fingerprint':key,
            'scope':('static_snapshot_finite_field_independent_single_carrier_Marcus' if any(field)
                     else 'static_snapshot_zero_field_independent_single_carrier_Marcus'),
            'input':request,'carriers':{},'limitations':['no exclusion or carrier-carrier interactions',
                'static snapshot, not a time-dependent trajectory network','no outer-sphere relaxation inferred']}
    _write_result(output,record);artifacts=[];started=time.perf_counter()
    try:
        _write_result(directory/'network.json',data);artifacts.append('network.json')
        for carrier,(ids,edges,rows,pi,rank,mobility,reference) in prepared.items():
            directional = any(isinstance(p['reorganization_ev'][carrier],dict) for p in data['pairs'])
            einstein = mobility is None
            name=f'{carrier}_rates.json';_write_result(directory/name,rows);artifacts.append(name)
            comparison = {'status': 'unavailable', 'reason': 'no_site_four_point_terms'}
            provenance = data.get('provenance')
            terms = provenance.get('site_four_point_relaxation_ev') if isinstance(provenance, dict) else None
            if terms is not None and rows:
                name = f'{carrier}_xtp_rates.csv'
                directions = xtp_rates.comparison_rows(terms, carrier, rows, settings['temperature'])
                first = next(directions)
                invalid = 0
                with (directory/name).open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=first.keys())
                    writer.writeheader()
                    for direction in chain((first,), directions):
                        writer.writerow(direction)
                        invalid += direction['xtp_rate_s_1'] is None
                artifacts.append(name)
                comparison = {'status': 'written', 'file': name, 'directed_channels': len(rows),
                              'invalid_directions': invalid, 'xtp_revision': xtp_rates.XTP_REVISION,
                              'used_for_trajectories': directional}
            name=f'{carrier}.kmc'
            with (directory/name).open('w') as stream:
                stream.write(f'KMC1 graph\n{len(ids)} {len(edges)} 0\n')
                for e in edges:stream.write(f'{e.source} {e.target} {e.rate:.17g} '+' '.join(f'{v:.17g}' for v in e.displacement)+'\n')
            artifacts.append(name)
            if reference is None:
                reference=exact_diffusion(len(ids),edges,pi,settings['exact-max-sites'])
            if einstein and reference['status']=='completed':
                reference['einstein_mobility_tensor_cm2_Vs']=(np.array(reference['diffusion_tensor_m2_s'])*1e4/rates.KB/settings['temperature']).tolist()
            duration = settings.get(f'{carrier}-duration', settings['duration'])
            trajectory_settings = dict(settings, duration=duration)
            monitor = traps.TrapMonitor(ids, marked, settings['trajectories']) if marked else None
            grid,positions,traces,counts,capped=simulate(len(ids),edges,pi,trajectory_settings,carrier,monitor=monitor)
            name=f'{carrier}_samples.npz'
            np.savez_compressed(directory/name, time_s=grid, displacement_m=positions,
                                **(monitor.samples() if monitor else {}))
            artifacts.append(name)
            name=f'{carrier}_traces.json';_write_result(directory/name,traces);artifacts.append(name)
            estimate=({'status':'partial','reason':'event_cap_reached','capped_trajectories':capped}
                      if capped else analyze(grid,positions,settings['temperature'],settings['fit-start'],settings['relative-tolerance'],rank,
                                             einstein=einstein,reference=reference))
            if 'covariance_m2' in estimate:
                name=f'{carrier}_observations.csv'
                with (directory/name).open('w',newline='') as f:
                    writer=csv.writer(f);writer.writerow(['time_s','mean_dx_m','mean_dy_m','mean_dz_m','cov_xx_m2','cov_yy_m2','cov_zz_m2','cov_xy_m2','cov_xz_m2','cov_yz_m2'])
                    for t,mean,cov in zip(grid,estimate.pop('mean_displacement_m'),estimate.pop('covariance_m2')):
                        writer.writerow([t,*mean,cov[0][0],cov[1][1],cov[2][2],cov[0][1],cov[0][2],cov[1][2]])
                artifacts.append(name)
            record['carriers'][carrier]={'status':estimate['status'],'site_ids':ids,'directed_channels':len(edges),
                'zero_coupling_channels':sum(r['zero_coupling'] for r in rows),'underflow_channels':sum(r['underflow'] for r in rows),
                'periodic_transport_rank':rank,'exact_reference':reference,'estimate':estimate,
                'xtp_rate_comparison':comparison,
                'trajectories':settings['trajectories'],'duration_s':duration,
                'total_events':sum(counts),'events_per_trajectory':counts,
                'sampler':sampler,
                'initial_distribution':('finite-field stationary distribution' if any(field) else
                                        'zero-field stationary distribution of directional rates' if directional
                                        else 'zero-field Boltzmann equilibrium over the connected network'),
                'stationary_probabilities':pi.tolist()}
            if mobility is not None:
                record['carriers'][carrier]['mobility'] = mobility
            if monitor:
                record['carriers'][carrier]['trap_statistics'] = monitor.report(pi, edges, capped)
            if 'capture-start' in settings:
                sample = gpu.first_passage if backend == 'gpu' else simulation.first_passage
                capture = passage.run_capture(ids, edges, pi, monitor.mask, trajectory_settings,
                                              carrier, directory, sample)
                artifacts.extend([capture['curve'], capture['samples']])
                record['carriers'][carrier]['first_capture'] = capture
                if capture['status'] == 'partial':
                    record['carriers'][carrier]['status'] = 'partial'
            _write_result(output,record)
        record.update(status='completed' if all(v['status']=='completed' for v in record['carriers'].values()) else 'partial',
                      elapsed_seconds=time.perf_counter()-started,reused=False,
                      output_sha256={name:sha256(directory/name) for name in artifacts})
        record['result_sha256'] = fingerprint(record)
        _write_result(output,record)
    except Exception as exc:
        record.update(status='failed',error={'type':type(exc).__name__,'message':str(exc)})
        _write_result(output,record);raise
    return {**record,'output':str(output)}


def _import_network(settings):
    from .network import select_archived_model
    from .config import check_selection
    sources = {}
    data = read_source(settings['input'], sources)
    select_archived_model(data, settings['carriers'], settings.get('pair-reorganization-model'))
    check_selection(settings, [str(site['id']) for site in data['sites']])
    return data, sources


def check_archive(settings):
    """Validate the same imported rates and connectivity used by run_network."""
    from .network import prepare_rates
    data, _ = _import_network(settings)
    summary = {}
    for carrier in settings['carriers']:
        ids, edges, rows, _, rank, _, _ = prepare_rates(
            data, carrier, settings['temperature'], 0, field_v_m=settings['electric-field-v-m'])
        summary[carrier] = dict(sites=len(ids), directed_channels=len(edges),
                                positive_channels=sum(e.rate > 0 for e in edges),
                                underflow_channels=sum(row['underflow'] for row in rows),
                                periodic_transport_rank=rank)
    return summary


def run_task(settings,preparation_report,extracted,*,resume=False):
    from .assembly import assemble, checked_task_output
    jobs=[]
    if 'input' in settings:
        data, sources = _import_network(settings)
        jobs.append(('network',data,sources))
    else:
        from cube.workflow.runner import _dataset_sources
        manifest=settings.get('manifest') or extracted
        if manifest is None:raise ValueError('KMC has no extraction manifest')
        paths=_dataset_sources({'input':str(manifest)},None)
        if len(paths)>1 and any(k in settings for k in ('couplings','reorganization')):
            raise ValueError('multiple frames need matching workflow outputs per frame; external source files must be run frame by frame')
        from cube.workflow.frame_geometry import is_archive, load_frame
        source_path = str(Path(manifest).resolve())
        source_digest = sha256(manifest)
        for path in paths:
            sources = {source_path: source_digest}
            data = load_frame(path) if is_archive(path) else read_source(path, sources)
            label=f"frame{data['frame']:04d}" if 'frame' in data else 'dataset'
            def task(name):
                result=preparation_report['tasks'].get(name,{})
                result=result.get('frames',{}).get(label,{}) if 'frames' in result else result
                return checked_task_output(name, result, path, data, sources)
            coupling=settings.get('couplings') or task('two-mol').get('csv')
            reorganization=settings.get('reorganization') or task('reorganization-energy').get('outputs')
            if not coupling or not reorganization:raise ValueError('KMC is missing completed couplings or reorganization results')
            network=assemble(path,coupling,reorganization,settings,sources, manifest=data)
            jobs.append((label,network,sources))
    if settings.get('trap-sites'):
        from .config import check_selection
        for _, data, _ in jobs:
            check_selection(settings, [str(site['id']) for site in data['sites']])
    results={}
    for label,data,sources in jobs:
        directory=Path(settings['output'])/(label if len(jobs)>1 else '')
        result=run_network(data,settings,directory,sources,resume=resume)
        results[label]={'status':result['status'],'output':result['output'],'reused':result.get('reused',False)}
    return {'status':'completed' if all(r['status']=='completed' for r in results.values()) else 'partial',
            'scope':'independent_static_snapshots','count':len(results),'outputs':results}
