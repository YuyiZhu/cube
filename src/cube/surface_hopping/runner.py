"""Model and molecular adiabatic ensembles, diagnostics and audited outputs."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from cube._files import fingerprint as digest_result, write_result as _write_result
from .control import load_control, sha256


def run_control(filename, *, output=None, resume=False, backend=None, gpu_count=None, batch_size=None):
    config, directory, provenance, fingerprint = load_control(
        filename, output, backend=backend, gpu_count=gpu_count, batch_size=batch_size)
    from .ensemble import FragmentEnsemble, SERIES, DIAGNOSTICS
    result_path = directory/'result.json'
    trace_path = directory/'trajectories.jsonl'
    tables = {'series': SERIES, 'diagnostics': DIAGNOSTICS}
    if result_path.exists():
        previous = json.loads(result_path.read_text())
        if (not resume or not isinstance(previous, dict) or previous.get('fingerprint') != fingerprint
                or previous.get('status') != 'completed'):
            raise ValueError('existing surface-hopping result; use --resume only with identical completed inputs')
        if (digest_result(previous.get('provenance')) != fingerprint or
                digest_result({k: v for k, v in previous.items() if k != 'result_sha256'}) != previous.get('result_sha256')):
            raise ValueError('cannot resume: surface-hopping result changed')
        if not trace_path.is_file() or sha256(trace_path) != previous.get('trajectory_sha256'):
            raise ValueError('cannot resume: trajectory output missing or changed')
        if 'fragment_ensemble' in previous:
            report = previous['fragment_ensemble']
            for key, name in tables.items():
                path = directory/name
                if report.get(key) != name or not path.is_file() or sha256(path) != report.get(key+'_sha256'):
                    raise ValueError(f'cannot resume: {name} missing or changed')
        return {**previous, 'reused': True, 'output': str(result_path)}
    if any(path.exists() or path.is_symlink() for path in (trace_path, directory/SERIES, directory/DIAGNOSTICS)):
        raise ValueError('partial trajectory or ensemble output exists; select a new output directory')
    import numpy as np
    from .engine import FSSH
    from .models import TullyModel, LinearVibronicModel, FragmentSitesModel
    quantum = config.model == 'pyscf-sa-casscf'
    fob = config.model == 'fob-sh'
    if quantum:
        from .casscf_input import read_casscf_model
        from .pyscf_casscf import SACASSCF
        settings, _, _, sources = read_casscf_model(config.model_file)
        if any(provenance['sources'][p] != digest for p, digest in sources.items()):
            raise ValueError('SA-CASSCF model or XYZ changed while preparing dynamics')
        provider = SACASSCF(settings)
    elif fob:
        from .fob import FOBModel
        from .fob_input import read_fob_model
        fragments, sources = read_fob_model(config.model_file)
        if any(provenance['sources'].get(p) != digest for p, digest in sources.items()):
            raise ValueError('FOB-SH model or XYZ changed while preparing dynamics')
        provider = FOBModel(fragments)
    elif config.model == 'lvc':
        model_bytes = Path(config.model_file).read_bytes()
        if hashlib.sha256(model_bytes).hexdigest() != provenance['sources'][config.model_file]:
            raise ValueError('LVC model changed while preparing dynamics')
        data = json.loads(model_bytes)
        if set(data) != {'schema', 'units', 'h0', 'linear', 'harmonic'} or data['schema'] != 'cube-lvc-1' or data['units'] != 'atomic':
            raise ValueError('LVC requires cube-lvc-1, atomic units, h0, linear and harmonic only')
        provider = LinearVibronicModel(data['h0'], data['linear'], data['harmonic'])
    elif config.model == 'fragment-sites':
        from .fragment_sites import read_fragment_model
        fragments, digest = read_fragment_model(config.model_file)
        if digest != provenance['sources'][config.model_file]:
            raise ValueError('fragment model changed while preparing dynamics')
        provider = FragmentSitesModel(fragments)
    else:
        provider = TullyModel(int(config.model[-1]))
    engine = FSSH(provider, config.masses, dt=config.dt, electronic_substeps=config.substeps,
                  decoherence=config.decoherence, edc_constant=config.edc_constant)
    result = {'schema': 'cube-surface-hopping-1', 'status': 'running', 'scope': 'model_hamiltonian',
              'fingerprint': fingerprint, 'provenance': provenance, 'config': asdict(config),
              'numpy_version': np.__version__, 'rng': 'PCG64 with SeedSequence.spawn per trajectory',
              'limitations': ['real fixed orthonormal diabatic basis', 'no atomistic QC or MD replay',
                              'frustrated hops keep momentum; no velocity reversal',
                              'completed-result reuse only; no interrupted-trajectory restart',
                              'FSSH is approximate; convergence and observable validation required']}
    initial_amplitudes = None
    if fob:
        result.update(scope='atomistic_fob_sh', carrier=fragments.carrier, atom_symbols=fragments.symbols,
                      basis='moving_lowdin_fragment_orbitals', atom_fragments=[fragments.names[i] for i in fragments.owners],
                      limitations=['finite nonperiodic cluster, single carrier',
                                   'equal-exponent Slater 2p orbitals, frozen relative coefficients, fitted AOM scale',
                                   'explicit distance springs and optional interfragment LJ and point charges',
                                   'same initial geometry, no thermostat or bulk mobility estimate',
                                   'near-degeneracies or loss of state identity stop propagation',
                                   'frustrated hops keep momentum; completed-result reuse only'])
    if quantum:
        result.update(scope='on_the_fly_molecular_sa_casscf', basis='moving_adiabatic_many_electron_states',
                      atom_symbols=settings['symbols'], quantum_settings=settings,
                      limitations=['isolated molecule or finite cluster, equal-weight same-spin states, real wavefunctions, CPU',
                                   'active-space choice and initialization determine the accessible states',
                                   'energy-ordered roots with overlap checks; near-degeneracies or swaps stop the trajectory',
                                   'frustrated hops keep momentum; completed-result reuse only'])
    result['backend'] = config.backend
    if config.backend == 'cuda':
        from .batch import devices
        result['cuda'] = devices(config.gpu_count)
    # Claim the output before initialization. Two processes must not replace
    # each other's result or spend time solving the same molecular frame.
    directory.mkdir(parents=True, exist_ok=True)
    with result_path.open('x') as initial_output:
        json.dump(result, initial_output, allow_nan=False)
    try:
        initial = engine.initialize(config.coordinates, config.momenta, config.active)
        if quantum and config.charge_localization:
            from .fragment_charges import localize_charge
            carrier, name = config.charge_localization
            initial_amplitudes, charge = localize_charge(initial.frame.diagnostics['fragment_charge_operators_e'], name, carrier)
            result.update(localization={'carrier': carrier, 'fragment': name, 'extremal_charge_e': charge,
                                        'amplitudes_adiabatic': initial_amplitudes.tolist()},
                          initial_active_probabilities=(abs(initial_amplitudes)**2).tolist())
    except Exception as exc:
        result.update(status='failed', error={'type': type(exc).__name__, 'message': str(exc)})
        _write_result(result_path, result)
        raise
    n = len(initial.c)
    children = np.random.SeedSequence(config.seed).spawn(config.trajectories)
    ensemble = None
    if fob or config.model == 'fragment-sites':
        centers = provider.centers(config.coordinates) if fob else None
        ensemble = FragmentEnsemble(config, fragments.names, n, site_centers=centers)
        result['site_ids'] = list(fragments.names)
        if not fob:
            result['basis'] = 'fixed_orthonormal_fragment_sites'
        if config.fragment_site is not None:
            initial_amplitudes = initial.frame.vectors[fragments.names.index(config.fragment_site), :].copy()
            result['initial_active_probabilities'] = (abs(initial_amplitudes)**2).tolist()
    elif quantum and 'fragments' in settings:
        ensemble = FragmentEnsemble(config, settings['fragments'], n, charge=settings['charge'])
    _write_result(result_path, result)
    counts = np.zeros(n, dtype=int)
    populations, diabatic = np.zeros(n), np.zeros(n)
    events = {'accepted': 0, 'frustrated': 0}
    exits = {'left': 0, 'right': 0, 'max_steps': 0}
    channels = {side: [0]*n for side in exits}
    max_drift = max_norm = max_jump = max_probability = 0.
    minimum_gap = initial.frame.diagnostics['minimum_gap_hartree']
    minimum_overlap = 1.
    finals = []
    started = time.perf_counter()
    def snapshot(index, step, state):
        data = {'trajectory': index, 'step': step, 'time_au': state.time, 'q_bohr': state.q.tolist(),
                'p_au': state.p.tolist(), 'active_state': state.active, 'energy_hartree': engine.energy(state),
                'adiabatic_populations': (abs(state.c)**2).tolist()}
        if quantum:
            data.update(energies_hartree=state.frame.energies.tolist(),
                        gradients_hartree_per_bohr=state.frame.gradients.tolist(),
                        derivative_couplings_per_bohr=state.frame.nac.tolist(), quantum=state.frame.diagnostics)
            if 'fragments' in settings:
                from .fragment_charges import fragment_observables
                obs = state.frame.diagnostics
                data.update(fragment_observables(state.c, obs['fragment_charge_operators_e'],
                                                 obs['fragment_nuclear_charges_e']))
                data.update(amplitudes_adiabatic_real=state.c.real.tolist(),
                            amplitudes_adiabatic_imag=state.c.imag.tolist())
        else:
            site = abs(state.frame.vectors @ state.c)**2
            data.update(diabatic_populations=site.tolist(), diabatic_ipr=float(1/np.sum(site**2)))
            if fob:
                amplitudes = state.frame.vectors @ state.c
                data.update(fob=state.frame.diagnostics, energies_hartree=state.frame.energies.tolist(),
                            site_amplitudes_real=amplitudes.real.tolist(), site_amplitudes_imag=amplitudes.imag.tolist(),
                            active_force_hartree_per_bohr=(-state.frame.gradients[state.active]).tolist())
        return data
    def cpu_steps(state, rng):
        for step in range(1, config.steps+1):
            state, event = engine.step(state, rng)
            yield step,state,event

    def paths():
        if config.backend == 'cuda':
            from .batch import cuda_paths
            yield from cuda_paths(config,provider,initial,initial_amplitudes,children)
        else:
            from .batch import start
            for child in children:
                state,rng = start(config,initial,initial_amplitudes,child)
                yield state,cpu_steps(state,rng),None

    try:
        with trace_path.open('x') as trace:
            for index, (state,steps,metrics) in enumerate(paths()):
                if metrics is not None:
                    # Include unsaved nuclear steps in global diagnostics.
                    drift,norm,jump,prob,gap,overlap = map(float,metrics)
                    max_drift,max_norm = max(max_drift,drift),max(max_norm,norm)
                    max_jump,max_probability = max(max_jump,jump),max(max_probability,prob)
                    minimum_gap,minimum_overlap = min(minimum_gap,gap),min(minimum_overlap,overlap)
                energy0 = engine.energy(state)
                row = snapshot(index, 0, state)
                trace.write(json.dumps(row, allow_nan=False)+'\n')
                if ensemble is not None:
                    ensemble.observe(row, energy0)
                reason = 'max_steps'
                for step,state,event in steps:
                    diagnostics = state.frame.diagnostics
                    overlap = (float(np.min(np.diag(diagnostics['adjacent_wavefunction_overlaps']))) if quantum
                               else diagnostics['minimum_adjacent_state_overlap'])
                    minimum_overlap = min(minimum_overlap, overlap)
                    minimum_gap = min(minimum_gap, diagnostics['minimum_gap_hartree'])
                    if event['event'] in events:
                        events[event['event']] += 1
                        if ensemble is not None:
                            ensemble.hop(step, event['event'])
                    max_drift = max(max_drift, abs(engine.energy(state)-energy0))
                    max_norm = max(max_norm, abs(float(np.vdot(state.c, state.c).real)-1))
                    max_jump = max(max_jump, abs(event['jump_energy_error']))
                    max_probability = max(max_probability, event['probability_sum'])
                    stop = False
                    if config.boundaries:
                        if state.q[0] <= config.boundaries[0]:
                            reason, stop = 'left', True
                        elif state.q[0] >= config.boundaries[1]:
                            reason, stop = 'right', True
                    sample = step % config.stride == 0 or step == config.steps
                    if sample or stop or ((quantum or fob) and event['event'] != 'none'):
                        row = snapshot(index, step, state)
                        if quantum or fob:
                            row['hop'] = event
                        trace.write(json.dumps(row, allow_nan=False)+'\n')
                        if sample and ensemble is not None:
                            ensemble.observe(row, energy0)
                    if stop:
                        break
                counts[state.active] += 1
                populations += abs(state.c)**2
                if not quantum:
                    diabatic += abs(state.frame.vectors @ state.c)**2
                exits[reason] += 1
                channels[reason][state.active] += 1
                finals.append({**snapshot(index, step, state), 'termination': reason})
                if (index+1) % max(1, config.trajectories//8) == 0:
                    print(f'cube: FSSH {index+1}/{config.trajectories} trajectories', flush=True)
        frequencies = counts/config.trajectories
        result.update(status='partial' if config.boundaries and exits['max_steps'] else 'completed', elapsed_seconds=time.perf_counter()-started,
                      active_counts=counts.tolist(), active_fractions=frequencies.tolist(),
                      active_fraction_standard_errors=np.sqrt(frequencies*(1-frequencies)/config.trajectories).tolist(),
                      mean_final_adiabatic_populations=(populations/config.trajectories).tolist(),
                      exits=exits, scattering_counts=channels, hops=events,
                      max_energy_drift_hartree=max_drift, max_norm_error=max_norm,
                      max_hop_energy_error_hartree=max_jump, max_probability_sum=max_probability,
                      final_states=finals, trajectories=str(trace_path), trajectory_sha256=sha256(trace_path))
        result.update(minimum_adjacent_state_overlap=minimum_overlap, minimum_state_gap_hartree=minimum_gap)
        if quantum:
            if 'fragments' in settings:
                result['mean_final_fragment_net_charges_e'] = {
                    name: float(np.mean([row['fragment_net_charges_e'][name] for row in finals]))
                    for name in settings['fragments']}
        else:
            result['mean_final_diabatic_populations'] = (diabatic/config.trajectories).tolist()
        if ensemble is not None:
            result['fragment_ensemble'] = ensemble.write(directory)
        result['result_sha256'] = digest_result(result)
        _write_result(result_path, result)
    except Exception as exc:
        result.update(status='failed', error={'type': type(exc).__name__, 'message': str(exc)})
        _write_result(result_path, result)
        raise
    return {**result, 'reused': False, 'output': str(result_path)}
