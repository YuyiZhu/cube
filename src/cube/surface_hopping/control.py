"""Dependency-free, strict TOML controls for surface-hopping model runs."""
from dataclasses import dataclass, asdict
import hashlib
import json
import math
from pathlib import Path
import tomllib

ALGORITHM_VERSION = 'cube-real-fssh-1'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _real(value, name, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f'{name} must be finite'+(' and positive' if positive else ''))
    return float(value)


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def _vector(value, name, *, positive=False):
    if not isinstance(value, list) or not value:
        raise ValueError(f'{name} must be a nonempty array')
    return tuple(_real(v, name, positive=positive) for v in value)


@dataclass(frozen=True)
class DynamicsConfig:
    model: str
    model_file: str | None
    coordinates: tuple[float, ...]
    momenta: tuple[float, ...]
    masses: tuple[float, ...]
    active: int
    dt: float
    substeps: int
    trajectories: int
    steps: int
    seed: int
    decoherence: str
    edc_constant: float
    stride: int
    boundaries: tuple[float, float] | None
    fragment_site: str | None = None
    charge_localization: tuple[str, str] | None = None
    temperature_k: float | None = None
    backend: str = 'cpu'
    gpu_count: int = 0
    batch_size: int = 1


def load_control(filename, output=None, *, backend=None, gpu_count=None, batch_size=None):
    path = Path(filename).expanduser().resolve()
    control_bytes = path.read_bytes()
    raw = tomllib.loads(control_bytes.decode('utf-8'))
    fields = {'model': {'type', 'file'}, 'initial': {'coordinates', 'momenta', 'masses', 'active-state', 'fragment-site',
                                                     'hole-fragment', 'electron-fragment', 'temperature-k'},
              'dynamics': {'dt-au', 'electronic-substeps', 'trajectories', 'max-steps', 'seed', 'decoherence', 'edc-constant-hartree', 'output-stride'},
              'execution': {'backend', 'gpu-count', 'batch-size'},
              'scattering': {'left', 'right'}, 'output': {'directory'}}
    if set(raw)-fields.keys():
        raise ValueError(f'unknown surface-hopping tables: {sorted(set(raw)-fields.keys())}')
    for table, allowed in fields.items():
        s = raw.get(table, {})
        if not isinstance(s, dict) or set(s)-allowed:
            raise ValueError(f'unknown/invalid fields in [{table}]')
    try:
        model, initial, dynamics = (raw[k] for k in ('model', 'initial', 'dynamics'))
        kind = model['type']
        if kind not in ('tully-1', 'tully-2', 'tully-3', 'lvc', 'fragment-sites', 'fob-sh', 'pyscf-sa-casscf'):
            raise ValueError('unknown surface-hopping model type')
        model_path = None
        if kind in ('lvc', 'fragment-sites', 'fob-sh', 'pyscf-sa-casscf'):
            model_path = (path.parent/model['file']).resolve()
            if not model_path.is_file():
                raise ValueError(f'{kind} model file missing')
        elif 'file' in model:
            raise ValueError('the selected model does not use model.file')
        site = initial.get('fragment-site')
        localization = None
        choices = {'hole-fragment', 'electron-fragment'} & initial.keys()
        if choices and (kind != 'pyscf-sa-casscf' or len(choices) != 1 or 'active-state' in initial):
            raise ValueError('choose one charge-localization request for SA-CASSCF, excluding active-state')
        if kind == 'pyscf-sa-casscf':
            from .casscf_input import read_casscf_model
            qc, q, m, qc_sources = read_casscf_model(model_path)
            if site is not None or 'coordinates' in initial or 'masses' in initial:
                raise ValueError('SA-CASSCF uses the XYZ and atomic masses in model.file; set initial.active-state')
            if choices:
                key = choices.pop()
                name = initial[key]
                if not isinstance(name, str) or name not in qc.get('fragments', {}):
                    raise ValueError('localized initial state requires a defined QM fragment name')
                carrier = key.split('-')[0]
                if (carrier == 'hole' and qc['charge'] <= 0) or (carrier == 'electron' and qc['charge'] >= 0):
                    raise ValueError('hole/electron initialization requires a positive/negative total charge')
                localization = (carrier, name)
        elif kind in ('fragment-sites', 'fob-sh'):
            if kind == 'fob-sh':
                from .fob_input import read_fob_model
                fragments, qc_sources = read_fob_model(model_path)
                if 'coordinates' in initial:
                    raise ValueError('FOB-SH uses the XYZ coordinates in model.file')
            else:
                from .fragment_sites import read_fragment_model
                fragments, model_hash = read_fragment_model(model_path)
            if 'masses' in initial:
                raise ValueError('fragment-site masses are defined once, in model.file')
            m = fragments.masses
            q = _vector(initial['coordinates'], 'initial.coordinates') if 'coordinates' in initial else fragments.coordinates
            if site is not None and (site not in fragments.names or 'active-state' in initial):
                raise ValueError('initial.fragment-site requires one known site ID and excludes active-state')
        else:
            if site is not None:
                raise ValueError('initial.fragment-site requires a fragment-sites model')
            m = _vector(initial['masses'], 'initial.masses', positive=True)
            q = _vector(initial['coordinates'], 'initial.coordinates')
        temperature = None
        if 'temperature-k' in initial:
            if kind != 'fob-sh' or 'momenta' in initial:
                raise ValueError('temperature-k is exclusive to FOB-SH and replaces momenta')
            temperature = _real(initial['temperature-k'], 'temperature-k', positive=True)
            p = (0.,)*len(q)  # Replaced for each trajectory before propagation.
        else:
            p = _vector(initial['momenta'], 'initial.momenta')
        if len(q) != len(p) or len(q) != len(m) or (kind.startswith('tully') and len(q) != 1):
            raise ValueError('initial vector lengths differ, or Tully model is not one dimensional')
        active = _integer(initial.get('active-state', 0), 'active-state', 0)
        if kind.startswith('tully') and active > 1:
            raise ValueError('Tully active-state must be 0 or 1')
        if kind in ('fragment-sites', 'fob-sh') and active >= len(fragments.names):
            raise ValueError('fragment active-state out of range')
        if kind == 'pyscf-sa-casscf' and active >= qc['states']:
            raise ValueError('active-state out of range for SA-CASSCF roots')
        dt = _real(dynamics.get('dt-au', .5), 'dt-au', positive=True)
        substeps = _integer(dynamics.get('electronic-substeps', 4), 'electronic-substeps')
        trajectories = _integer(dynamics.get('trajectories', 32), 'trajectories')
        execution = raw.get('execution', {})
        if backend is None:
            backend = execution.get('backend', 'cpu')
        if backend not in ('cpu', 'cuda'):
            raise ValueError('surface-hopping backend must be cpu or cuda')
        cuda = backend == 'cuda'
        if cuda and kind == 'pyscf-sa-casscf':
            raise ValueError('pyscf-sa-casscf dynamics currently requires backend=cpu')
        if gpu_count is None:
            gpu_count = execution.get('gpu-count', int(cuda))
        if batch_size is None:
            batch_size = execution.get('batch-size', 32 if cuda else 1)
        _integer(gpu_count, 'gpu-count', int(cuda))
        _integer(batch_size, 'batch-size')
        if gpu_count > trajectories or (not cuda and (gpu_count or batch_size != 1)):
            raise ValueError('gpu-count cannot exceed trajectories; cpu requires gpu-count=0 and batch-size=1')
        steps = _integer(dynamics.get('max-steps', 4000), 'max-steps')
        seed = _integer(dynamics.get('seed', 2026), 'seed', 0)
        decoherence = dynamics.get('decoherence', 'none')
        if decoherence not in ('none', 'edc'):
            raise ValueError('decoherence must be none or edc')
        constant = _real(dynamics.get('edc-constant-hartree', .1), 'edc-constant-hartree', positive=True)
        stride = _integer(dynamics.get('output-stride', 100), 'output-stride')
        boundaries = None
        if 'scattering' in raw:
            boundaries = tuple(_real(raw['scattering'][k], f'scattering.{k}') for k in ('left', 'right'))
            if len(q) != 1 or not boundaries[0] < q[0] < boundaries[1]:
                raise ValueError('scattering needs one coordinate with left < initial q < right')
        config = DynamicsConfig(kind, str(model_path) if model_path else None, q, p, m, active, dt,
                                substeps, trajectories, steps, seed, decoherence, constant, stride, boundaries, site,
                                localization, temperature, backend, gpu_count, batch_size)
        directory = Path(output).expanduser().resolve() if output is not None else (path.parent/raw.get('output', {}).get('directory', 'results')).resolve()
    except KeyError as exc:
        raise ValueError(f'missing required surface-hopping control field {exc}') from exc
    sources = {str(path): hashlib.sha256(control_bytes).hexdigest()}
    if kind in ('pyscf-sa-casscf', 'fob-sh'):
        sources.update(qc_sources)
    elif model_path:
        sources[str(model_path)] = model_hash if kind == 'fragment-sites' else sha256(model_path)
    if any(directory == Path(source) for source in sources):
        raise ValueError('output directory must not overwrite control or model file')
    normalized = asdict(config)
    if temperature is None:
        normalized.pop('temperature_k')
    if site is None:
        normalized.pop('fragment_site')
    if localization is None:
        normalized.pop('charge_localization')
    provenance = {'algorithm': ALGORITHM_VERSION, 'sources': sources, 'config': normalized, 'units': 'atomic'}
    from importlib.metadata import PackageNotFoundError, version
    implementation = ['control.py', 'engine.py', 'runner.py', 'batch.py']
    packages = ['numpy']
    if cuda:
        implementation.append('batch_models.py')
        packages.extend(['cupy', 'cupy-cuda12x', 'cupy-cuda13x'])
    if kind == 'fob-sh':
        implementation.extend(['fob.py', 'fob_input.py', 'ensemble.py', 'casscf_input.py', '../quantum/geometry.py'])
    elif kind == 'pyscf-sa-casscf':
        implementation.extend(['casscf_input.py', 'pyscf_casscf.py', 'fragment_charges.py', 'ensemble.py'])
        packages.extend(['scipy', 'pyscf'])
    else:
        implementation.append('models.py')
        if kind == 'fragment-sites':
            implementation.extend(['fragment_sites.py', 'ensemble.py'])
    origin = Path(__file__)
    provenance['implementation_sha256'] = {
        name: sha256((origin.parent / name).with_suffix(origin.suffix)) for name in implementation}
    provenance['versions'] = {}
    for package in packages:
        try:
            provenance['versions'][package] = version(package)
        except PackageNotFoundError:
            provenance['versions'][package] = None
    key = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    return config, directory, provenance, key
