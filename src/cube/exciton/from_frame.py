"""Prepare a homogeneous Förster network and Cube input from one HDF5 frame."""

import argparse
from collections import Counter
from itertools import chain
import json
import math
from pathlib import Path
import sys
import tempfile

from cube._files import file_hash
from cube.workflow.frame_geometry import archive_version
from .control import load_control


def _self_images(data, sites, cell):
    """QM dimers omit i == j. Equivalent molecules in adjacent cells can transfer energy."""
    import numpy as np
    from cube.workflow.neighbors import contact_images

    for molecule in data['monomers']:
        key = str(molecule['id'])
        if key not in sites:
            continue
        numbers = (data['core_atom_numbers_by_type'][molecule['molecule_type']]
                   if 'core_atom_numbers_by_type' in data else data.get('core_atom_numbers_one_based'))
        if not numbers:
            continue
        coords = np.asarray(molecule['coordinates_angstrom'])
        if min(numbers) < 1 or max(numbers) > len(coords):
            raise ValueError(f'core index outside molecule {key}')
        core = coords[np.asarray(numbers) - 1]
        for _, _, image, _ in contact_images([core], cell, data['cutoff_angstrom'], include_self=True):
            yield dict(mol_i=key, mol_j=key, image=image)


def network_text(data, *, initial_site, radius, radiative, nonradiative,
                 duration, trajectories, molecule_type=None, seed=42):
    """One site per selected molecule and both directions per archived contact."""
    import numpy as np

    types = {m.get('molecule_type') for m in data['monomers']}
    if len(types) > 1 and molecule_type is None:
        raise ValueError('mixed molecule types: choose one with --molecule-type')
    sites = {}
    for m in data['monomers']:
        if molecule_type is not None and m.get('molecule_type') != molecule_type:
            continue
        key = str(m['id'])
        pos = np.asarray(m['transport_position_angstrom'], dtype=float)
        if key in sites or pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError(f'invalid site position or duplicate molecule ID {key}')
        sites[key] = pos
    if str(initial_site) not in sites:
        raise ValueError('initial site not present among the selected molecules')
    if (not all(map(math.isfinite, (radiative, nonradiative, radius)))
            or min(radiative, nonradiative) < 0 or radiative + nonradiative <= 0 or radius <= 0):
        raise ValueError('need a positive radius and positive total intrinsic decay rate')
    cell = np.asarray(data['lattice_angstrom'], dtype=float)
    if cell.shape != (3, 3) or not np.isfinite(cell).all() or np.linalg.matrix_rank(cell) < 3:
        raise ValueError('expected three independent cell vectors in Angstrom')
    lines = [
        '# Uniform Förster parameters on whole-molecule geometric centers.',
        f'# frame = {int(data["frame"])}, dimer core cutoff = {data["cutoff_angstrom"]} Angstrom',
        'schema = "cube-exciton-1"',
        f'initial_site = {json.dumps(str(initial_site))}',
        f'duration_s = {duration}', f'trajectories = {trajectories}', f'seed = {seed}',
    ]
    for key in sites:
        lines.extend(['', '[[sites]]', f'id = {json.dumps(key)}',
                      f'radiative_s_1 = {radiative}', f'nonradiative_s_1 = {nonradiative}'])
    for pair in chain(data['dimers'], _self_images(data, sites, cell)):
        a, b = str(pair['mol_i']), str(pair['mol_j'])
        if a not in sites or b not in sites:
            continue
        shift = np.asarray(pair['image'])
        if shift.shape != (3,) or shift.dtype.kind not in 'iu':
            raise ValueError('expected three integer image indices')
        delta = sites[b] - sites[a] + shift @ cell
        for source, target, d in ((a, b, delta), (b, a, -delta)):
            lines.extend(['', '[[hops]]', f'source = {json.dumps(source)}',
                          f'target = {json.dumps(target)}',
                          f'displacement_angstrom = {json.dumps(d.tolist(), allow_nan=False)}',
                          f'forster_radius_angstrom = {radius}'])
    return '\n'.join(lines) + '\n'


def prepare(archive, output, *, frame=None, **options):
    from cube.workflow.hdf_archive import read_frame

    archive, output = Path(archive), Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError(f'choose a new output directory: {output}')
    version = archive_version(archive)
    data = read_frame(archive, frame)
    digest = file_hash(archive)
    if archive_version(archive) != version:
        raise ValueError('geometry archive changed while preparing exciton network')
    text = f'# archive_sha256 = {digest}\n' + network_text(data, **options)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'job'
        stage.mkdir()
        path = stage / 'network.toml'
        path.write_text(text, encoding='utf-8')
        config = load_control(path)
        (stage / 'input').write_text(
            '$exciton\ndo = 1\nexciton-transport = 1\n$end\n\n'
            '$exciton-transport\ninput = network.toml\noutput = results\n$end\n',
            encoding='utf-8')
        stage.rename(output)
    counts = Counter(h.source for h in config.hops)
    return {'frame': data['frame'], 'sites': len(config.sites), 'hops': len(config.hops),
            'self_image_hops': sum(h.source == h.target for h in config.hops),
            'isolated_sites': [s.id for s in config.sites if not counts[s.id]],
            'initial_neighbors': counts[config.initial_site], 'input': str(output / 'input')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Cube geometry.h5')
    parser.add_argument('output', type=Path, help='new job directory')
    parser.add_argument('--frame', type=int, help='archived frame ID, required for multiple frames')
    parser.add_argument('--molecule-type', help='select a single molecule type in a mixed box')
    parser.add_argument('--initial-site', required=True, help='archived molecule ID')
    parser.add_argument('--radius', type=float, required=True, help='effective Förster radius in Angstrom')
    parser.add_argument('--radiative', type=float, required=True, help='radiative rate in s^-1')
    parser.add_argument('--nonradiative', type=float, required=True, help='intrinsic nonradiative rate in s^-1')
    parser.add_argument('--duration', type=float, required=True, help='observation time in seconds')
    parser.add_argument('--trajectories', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    try:
        result = prepare(**vars(parser.parse_args(argv)))
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, KeyError, OSError, ImportError, OverflowError) as exc:
        print(f'cube.exciton.from_frame: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
