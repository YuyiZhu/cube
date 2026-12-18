"""Validate a self-contained exciton network without optional dependencies."""
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import math
from pathlib import Path
import re
import tomllib

from cube.core import count


ARTIFACTS = ('result.json', 'observations.csv', 'trajectories.csv')


@dataclass(frozen=True)
class Site:
    id: str
    radiative_s_1: float
    nonradiative_s_1: float
    quenching_s_1: float


@dataclass(frozen=True)
class Hop:
    source: str
    target: str
    displacement_angstrom: tuple[float, float, float]
    rate_s_1: float
    forster_radius_angstrom: float | None = None


@dataclass(frozen=True)
class ExcitonConfig:
    path: Path
    input_sha256: str
    output: Path
    sites: tuple[Site, ...]
    hops: tuple[Hop, ...]
    initial_site: str
    duration_s: float
    trajectories: int
    samples: int
    max_events: int
    seed: int


def _check_keys(row, required, optional, name):
    if not isinstance(row, dict):
        raise ValueError(f'{name} must be a TOML table')
    missing = required - row.keys()
    unknown = row.keys() - required - optional
    if missing or unknown:
        raise ValueError(f'{name} missing keys {sorted(missing)}, unknown keys {sorted(unknown)}')


def _number(value, name, *, positive=False):
    if (type(value) not in (float, int) or not math.isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ValueError(f'{name} must be finite and ' + ('positive' if positive else 'nonnegative'))
    return float(value)


def _toml_float(literal):
    # An underflowed hop literal would otherwise silently disable the channel.
    value = float(literal)
    if not math.isfinite(value) or (value == 0 and Decimal(literal) != 0):
        raise ValueError('exciton input exceeds floating-point range')
    return value


def _hop(row, sites):
    _check_keys(row, {'source', 'target', 'displacement_angstrom'},
                {'rate_s_1', 'forster_radius_angstrom'}, 'hop')
    source, target = row['source'], row['target']
    if any(not isinstance(key, str) or key not in sites for key in (source, target)):
        raise ValueError('hop source and target must be known site IDs')
    d = row['displacement_angstrom']
    if (not isinstance(d, list) or len(d) != 3
            or any(type(v) not in (float, int) or not math.isfinite(v) for v in d)):
        raise ValueError('displacement_angstrom must contain three finite Cartesian components')
    distance = math.hypot(*d)
    if not math.isfinite(distance) or not distance:
        raise ValueError('each hop needs a finite, nonzero distance, including self-images')
    if not 0 < distance * distance < math.inf:
        raise ValueError('squared hop distance exceeds floating-point range')
    if ('rate_s_1' in row) == ('forster_radius_angstrom' in row):
        raise ValueError('choose exactly one of rate_s_1 and forster_radius_angstrom per directed hop')
    radius = None
    if 'rate_s_1' in row:
        rate = _number(row['rate_s_1'], 'rate_s_1')
    else:
        radius = _number(row['forster_radius_angstrom'], 'forster_radius_angstrom', positive=True)
        donor = sites[source]
        intrinsic = donor.radiative_s_1 + donor.nonradiative_s_1
        if not intrinsic:
            raise ValueError('Förster transfer requires a positive intrinsic decay rate on the donor')
        # Multiply into the intrinsic rate to avoid overflowing (R0 / R)^6
        # when the final rate itself is representable.
        rate = intrinsic
        ratio = radius / distance
        for _ in range(6):
            rate *= ratio
        _number(rate, 'Förster rate', positive=True)
    return Hop(source, target, tuple(map(float, d)), rate, radius)


def _network(data):
    rows = data['sites']
    if not isinstance(rows, list) or not rows or not isinstance(data.get('hops', []), list):
        raise ValueError('expected one or more [[sites]] and optional [[hops]] tables')
    sites = {}
    totals = {}
    for row in rows:
        _check_keys(row, {'id', 'radiative_s_1', 'nonradiative_s_1'}, {'quenching_s_1'}, 'site')
        key = row['id']
        if not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', key) or key in sites:
            raise ValueError('site IDs must be unique nonempty names using letters, digits, _ or -')
        site = Site(key, _number(row['radiative_s_1'], 'radiative_s_1'),
                    _number(row['nonradiative_s_1'], 'nonradiative_s_1'),
                    _number(row.get('quenching_s_1', 0), 'quenching_s_1'))
        sites[key] = site
        totals[key] = site.radiative_s_1 + site.nonradiative_s_1 + site.quenching_s_1
    if not isinstance(data['initial_site'], str) or data['initial_site'] not in sites:
        raise ValueError('initial_site must name a known site')
    hops = tuple(_hop(row, sites) for row in data.get('hops', []))
    if len({(h.source, h.target, h.displacement_angstrom) for h in hops}) != len(hops):
        raise ValueError('duplicate directed exciton hop')
    for hop in hops:
        totals[hop.source] += hop.rate_s_1
    if not all(map(math.isfinite, totals.values())):
        raise ValueError('total exciton event rate exceeds floating-point range')
    return tuple(sites.values()), hops


def load_control(path: Path, output: Path | None = None) -> ExcitonConfig:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f'exciton network file not found: {path}')
    raw = path.read_bytes()
    data = tomllib.loads(raw.decode('utf-8'), parse_float=_toml_float)
    _check_keys(data, {'schema', 'sites', 'initial_site', 'duration_s'},
                {'hops', 'output', 'trajectories', 'samples', 'max_events', 'seed'}, 'exciton network')
    if data['schema'] != 'cube-exciton-1':
        raise ValueError('expected schema = "cube-exciton-1"')
    folder = data.get('output', 'exciton-results')
    if not isinstance(folder, str) or not folder.strip():
        raise ValueError('exciton output must be a nonempty directory name')
    directory = (Path(output).expanduser() if output is not None else path.parent / Path(folder).expanduser()).resolve()
    if directory.exists() and not directory.is_dir():
        raise ValueError('exciton output must be a directory')
    for name in ARTIFACTS:
        artifact = directory / name
        if artifact.is_symlink() or artifact == path:
            raise ValueError('exciton output must not be a symlink or overwrite the input')
    try:
        sites, hops = _network(data)
        duration = _number(data['duration_s'], 'duration_s', positive=True)
    except OverflowError as exc:
        raise ValueError('exciton input exceeds floating-point range') from exc
    trajectories = count(data.get('trajectories', 1000), 'trajectories')
    samples = count(data.get('samples', 51), 'samples')
    max_events = count(data.get('max_events', 1_000_000), 'max_events')
    seed = count(data.get('seed', 42), 'seed')
    if trajectories < 1 or max_events < 1 or not 2 <= samples <= 10_000_000:
        raise ValueError('trajectories and max_events must be positive, samples must be in [2, 10000000]')
    if duration / (samples - 1) == 0:
        raise ValueError('duration_s is too small for distinct sample times')
    return ExcitonConfig(path, hashlib.sha256(raw).hexdigest(), directory, sites, hops, data['initial_site'],
                         duration, trajectories, samples, max_events, seed)
