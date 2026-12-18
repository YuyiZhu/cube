"""Validated exciton jobs, published CSVs, and content-checked result reuse."""
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import shutil
from tempfile import TemporaryDirectory

from cube import core
from cube._files import file_hash, fingerprint, write_result
from . import control, engine, reference
from .control import ARTIFACTS, load_control


def _request(config):
    try:
        numpy = version('numpy')
    except PackageNotFoundError:
        numpy = None
    sources = [Path(module.__file__) for module in (control, engine, reference, core)] + [Path(__file__)]
    return dict(network=str(config.path), input_sha256=config.input_sha256,
                python=platform.python_version(), numpy=numpy,
                implementation_sha256={p.name: file_hash(p) for p in sources})


def _resume(path, key):
    old = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(old, dict) or old.get('schema') != 'cube-exciton-result-1'
            or old.get('status') not in ('completed', 'partial') or old.get('fingerprint') != key
            or fingerprint(old.get('input')) != key
            or not isinstance(old.get('summary'), dict) or not isinstance(old.get('reference'), dict)
            or old.get('result_sha256') != fingerprint({k: v for k, v in old.items() if k != 'result_sha256'})):
        raise ValueError('cannot resume: exciton inputs or result changed')
    hashes = old.get('output_sha256')
    if not isinstance(hashes, dict) or set(hashes) != set(ARTIFACTS[1:]):
        raise ValueError('cannot resume: incomplete exciton artifact list')
    for name, digest in hashes.items():
        file = path.parent / name
        if not file.is_file() or file_hash(file) != digest:
            raise ValueError(f'cannot resume: exciton output missing or changed: {name}')
    return old


def _publish(source, target):
    """Do not replace outputs created by another job while we were running."""
    try:
        target.hardlink_to(source)
    except FileExistsError:
        raise
    except OSError:
        # Some removable drives and network filesystems lack hard links.
        with target.open('xb') as stream, source.open('rb') as staged:
            shutil.copyfileobj(staged, stream)


def run_control(path: Path, output: Path | None = None, *, resume=False):
    config = load_control(path, output)
    directory = config.output
    result, observations, trajectories = (directory / name for name in ARTIFACTS)
    request = _request(config)
    key = fingerprint(request)
    reused = result.exists()
    if reused:
        if not resume or not result.is_file():
            raise ValueError('existing exciton result: use --resume with identical inputs or a new output directory')
        record = _resume(result, key)
    else:
        if observations.exists() or trajectories.exists():
            raise ValueError('untracked or partial exciton outputs already exist, choose a new directory')
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as temp:
            stage = Path(temp)
            with (stage / trajectories.name).open('w', newline='', encoding='utf-8') as paths, \
                    (stage / observations.name).open('w', newline='', encoding='utf-8') as curve:
                summary = engine.simulate(config, paths, curve)
            reason = ('event_cap_reached' if summary['counts']['event_cap'] else
                      'survivors_at_deadline' if summary['censored'] else 'all_excitons_decayed')
            settings = asdict(config)
            for field in ('path', 'output', 'input_sha256'):
                settings.pop(field)
            record = dict(schema='cube-exciton-result-1', status='partial' if summary['censored'] else 'completed',
                          reason=reason, scope='independent_single_exciton_static_network',
                          rng='Python MT19937 seeded separately with cube-exciton:{seed}:{trajectory}',
                          fingerprint=key, input=request, settings=settings, summary=summary,
                          reference=reference.decay_reference(config),
                          output_sha256={name: file_hash(stage / name) for name in ARTIFACTS[1:]})
            record['result_sha256'] = fingerprint(record)
            write_result(stage / result.name, record)
            # Publish the result last so a partially written job cannot be reused.
            for artifact in (observations, trajectories, result):
                _publish(stage / artifact.name, artifact)
    concise = {name: record[name] for name in ('status', 'scope', 'reason', 'summary', 'reference')}
    return dict(concise, output=str(result), observations=str(observations),
                trajectories_file=str(trajectories), reused=reused)
