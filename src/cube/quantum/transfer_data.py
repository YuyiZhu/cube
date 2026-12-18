"""Method-specific matrix, state or geometry inputs. No optional imports during parsing."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from cube._files import file_hash, fingerprint
from .config import DATA_METHODS, STATE_METHODS, EXTERNAL_METHODS, canonical, single_method
from .control import _path, _selection, _table, validate_output


def _unique(items):
    result = {}
    for k, v in items:
        if k in result:
            raise ValueError(f'duplicate method-data field {k}')
        result[k] = v
    return result


def _finite(value):
    raise ValueError(f'non-finite number in transfer data: {value}')


@dataclass(frozen=True)
class DataControl:
    methods: tuple
    carriers: tuple
    inputs: dict
    sources: dict
    output: Path
    provenance: dict

    def summary(self):
        return dict(validation='paths_and_method_selection_only', methods=self.methods,
                    carriers=self.carriers, sources=self.sources, control=self.provenance,
                    output=str(self.output))

    def calculate(self):
        method = single_method(self.methods)
        if any(set(entries) != {method} for entries in self.inputs.values()):
            raise ValueError('method data must match the one selected transfer method')
        results = {}
        for carrier, entries in self.inputs.items():
            methods = {}
            for name, payload in entries.items():
                try:
                    methods[name] = evaluate(name, payload)
                except (ValueError, KeyError, TypeError, IndexError) as exc:
                    raise ValueError(f'{carrier}.{name}: {exc}') from exc
            results[carrier] = {'methods': methods}
        for source, digest in self.sources.items():
            if file_hash(Path(source)) != digest:
                raise ValueError(f'input changed during coupling calculation: {source}')
        request = dict(methods=self.methods, carriers=self.carriers, sources=self.sources)
        return dict(schema='cube-transfer-1', status='completed', workflow='method_data',
                    input=request, input_sha256=fingerprint(request), control=self.provenance,
                    results=results)


def data_control(path, requested, carriers, output, provenance):
    raw = path.read_bytes()
    source = json.loads(raw, object_pairs_hook=_unique, parse_constant=_finite)
    _table(source, 'data', ('hole', 'electron'))
    methods = _selection([canonical(m) for m in requested], 'methods', DATA_METHODS)
    carriers = _selection(list(carriers), 'carriers', ('hole', 'electron'))
    hashes = {str(path): hashlib.sha256(raw).hexdigest()}
    payloads = {}
    for c in carriers:
        entries = source.get(c)
        if not isinstance(entries, dict):
            raise ValueError(f'data requires an object for {c}')
        entries = _unique((canonical(k), v) for k, v in entries.items())
        _table(entries, c, DATA_METHODS)
        payloads[c] = {}
        for name in methods:
            if not isinstance(entries.get(name), dict):
                raise ValueError(f'missing {c}.{name} input')
            payload = entries[name].copy()
            for key, value in payload.items():
                if key.endswith('_file'):
                    file = _path(value, path.parent, key)
                    hashes[str(file)] = file_hash(file)
                    payload[key] = str(file)
            payloads[c][name] = payload
    validate_output(output, [Path(provenance['path']), *map(Path, hashes)])
    return DataControl(methods, carriers, payloads, hashes, output, provenance)


def load_data_control(path, raw, toml):
    _table(toml, 'root', ('schema_version', 'input', 'calculation', 'output'))
    src = _table(toml['input'], 'input', ('data',))
    calc = _table(toml.get('calculation'), 'calculation', ('methods', 'carriers'))
    if not isinstance(calc.get('methods'), list):
        raise ValueError('calculation.methods must be an array')
    carriers = _selection(calc.get('carriers'), 'calculation.carriers', ('hole', 'electron'))
    output = _table(toml.get('output'), 'output', ('file',))
    meta = dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), schema_version=1)
    return data_control(_path(src['data'], path.parent, 'data'), calc['methods'], carriers,
                        _path(output.get('file'), path.parent, 'output.file'), meta)


def evaluate(method, data):
    """Evaluate one carrier and one selected method. No implicit model changes."""
    method = canonical(method)
    if not isinstance(data, dict):
        raise ValueError('expected method-specific input object')
    if method in STATE_METHODS:
        from .diabatic import evaluate as solve
    elif method in EXTERNAL_METHODS:
        from .semiempirical import evaluate as solve
    elif method in ('aom', 'moo'):
        from .overlap import evaluate as solve
    else:
        raise ValueError(f'method-data input must select from {DATA_METHODS}')
    out = solve(method, data)
    if out['status'] != 'ok':
        raise ValueError(f'{method} calculation did not finish')
    if out.get('scalar_magnitude_ev') is not None:
        v = out['scalar_magnitude_ev']
        if not math.isfinite(v) or v < 0:
            raise ValueError('invalid coupling magnitude')
        out['scalar_magnitude_mev'] = 1000*v
    if 'coupling_ev' in out:
        out['coupling_mev'] = [[1000*x for x in row] for row in out['coupling_ev']]
    return out
