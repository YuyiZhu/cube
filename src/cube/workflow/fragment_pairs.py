"""Build capped QM fragment pairs from a typed geometry archive and run POD2."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from cube._files import fingerprint, write_result
from .dimers import xyz_text
from .hdf_archive import read_fragment_frame
from .molecular_jobs import _run_batch


def _pair_id(pair):
    a, b = pair['fragment_id']
    shift = pair['b_image']
    return f'f{a}_f{b}' + ('_img_' + '_'.join(map(str, shift)) if any(shift) else '')


def _bond_neighbors(bonds, elements):
    """Recover covalent neighbors from archived bonds (TPR also lists rigid H–H constraints)."""
    neighbors = [set() for _ in elements]
    hydrogen_pairs = []
    for a, b in bonds:
        a, b = int(a), int(b)
        if not (0 <= a < len(elements) and 0 <= b < len(elements)) or a == b:
            raise ValueError('invalid HDF5 topology bond')
        neighbors[a].add(b)
        neighbors[b].add(a)
        if elements[a] == elements[b] == 'H':
            hydrogen_pairs.append((a, b))
    for a, b in hydrogen_pairs:
        if all(any(elements[j] != 'H' for j in neighbors[i]) for i in (a, b)):
            neighbors[a].discard(b)
            neighbors[b].discard(a)
    return [sorted(row) for row in neighbors]


def _capped_pair(pair, singles, slices, neighbors, elements, xyz, cell, fixed_length):
    from pyscf.data.elements import charge
    from pyscf.data.nist import BOHR
    from pyscf.data.radii import COVALENT

    zero = (0, 0, 0)
    image = tuple(pair['b_image'])
    images = (zero, image)
    if any(i not in singles for i in pair['fragment_id']):
        raise ValueError('pair references an unknown fragment')
    sides = [singles[i] for i in pair['fragment_id']]
    selected = {}
    for side, (frag, shift) in enumerate(zip(sides, images)):
        mol = frag['mol_id']
        if mol != pair['mol_id'][side]:
            raise ValueError('fragment owner does not match pair owner')
        indices = frag['local_atom_numbers_one_based']
        start, stop = slices[mol]
        if not indices or any(not 1 <= local <= stop - start for local in indices):
            raise ValueError('invalid local atom selection')
        for local in indices:
            i = start + local - 1
            if (i, shift) in selected:
                raise ValueError('overlapping fragment atoms on the same molecular image')
            if not neighbors[i] and stop - start > 1:
                raise ValueError('missing bond connectivity on a selected polyatomic molecule')
            selected[i, shift] = side

    atoms, mapping, cross_bonds = [], [], []
    sizes, electron_counts = [], []
    for side, (frag, shift) in enumerate(zip(sides, images)):
        offset = np.asarray(shift) @ cell
        start, stop = slices[frag['mol_id']]
        side_start = len(atoms)
        original = [start + x - 1 for x in frag['local_atom_numbers_one_based']]

        def add(symbol, position, **record):
            atoms.append((symbol, (position + offset).tolist()))
            mapping.append(dict(qm_atom=len(atoms), side='AB'[side], **record))

        for i in original:
            add(elements[i], xyz[i], role='fragment', local_atom=i - start + 1)
        for i in original:
            for j in neighbors[i]:
                if not start <= j < stop:
                    raise ValueError('topology bond crosses archived molecule boundaries')
                owner = selected.get((j, shift))
                if owner is not None:
                    if side == 0 and owner == 1:
                        cross_bonds.append([i - start + 1, j - start + 1])
                    continue
                if elements[j] == 'H':
                    if len(neighbors[j]) != 1:
                        raise ValueError('cannot assign a multiply bonded bridging hydrogen to a fragment')
                    add(
                        'H',
                        xyz[j],
                        role='retained_hydrogen',
                        local_atom=j - start + 1,
                        anchor_local_atom=i - start + 1,
                    )
                    continue
                if elements[i] == 'H':
                    raise ValueError(
                        f'selected H {i - start + 1} requires its bonded heavy atom {j - start + 1}'
                    )
                direction = xyz[j] - xyz[i]
                distance = float(np.linalg.norm(direction))
                if not np.isfinite(distance) or distance < 1e-6:
                    raise ValueError('zero or invalid cut-bond direction')
                length = fixed_length or float((COVALENT[charge(elements[i])] + COVALENT[1]) * BOHR)
                add(
                    'H',
                    xyz[i] + direction * (length / distance),
                    role='link_hydrogen',
                    anchor_local_atom=i - start + 1,
                    removed_local_atom=j - start + 1,
                    length_angstrom=length,
                )
        sizes.append(len(atoms) - side_start)
        electron_counts.append(sum(charge(el) for el, _ in atoms[side_start:]))
    if sum(electron_counts) % 2:
        cut_bonds = {
            side: [
                (atom['anchor_local_atom'], atom['removed_local_atom'])
                for atom in mapping
                if atom['side'] == side and atom['role'] == 'link_hydrogen'
            ]
            for side in 'AB'
        }
        raise ValueError(
            f'capped pair has an odd electron count ({sum(electron_counts)}). '
            f'Neutral counts by side: {electron_counts}. '
            f'Cut bonds (anchor, removed), local atom numbers: {cut_bonds}. '
            'Check the fragment definitions for neutral closed-shell POD2'
        )
    if not cross_bonds and any(n % 2 for n in electron_counts):
        raise ValueError(
            f'separate capped fragments have odd electron counts {electron_counts}; '
            'the neutral closed-shell fragment reference is inapplicable'
        )
    meta = dict(
        fragment_ids=pair['fragment_id'],
        fragment_numbers=[f['number'] for f in sides],
        molecule_ids=pair['mol_id'],
        b_image=list(image),
        min_angstrom=pair['min_angstrom'],
        neutral_fragment_electrons=electron_counts,
        same_molecule=pair['same_molecule'],
        intramolecular=pair['intramolecular'],
        direct_bonds_local_one_based=cross_bonds,
        qm_atom_map=mapping,
    )
    return atoms, sizes[0], meta


def fragment_points(source, settings, directory, control_path, control_sha256, resume, *, slurm=None):
    """Run the archived fragment contacts for one frame. Each capped pair has one SCF."""
    from cube.dos.checkpoint_pool import output_lock
    from .runner import _select

    tables = read_fragment_frame(source.path, source.frame)
    singles = {row['id']: row for row in tables['one_fragment']}
    scope = settings['pair-scope']
    pairs = [
        dict(row, id=_pair_id(row))
        for row in tables['two_fragment']
        if scope == 'all' or row['intramolecular'] == (scope == 'intra-chain')
    ]
    try:
        pairs = _select(pairs, settings.get('fragment-pairs'), 'fragment-pairs')
    except ValueError as exc:
        raise ValueError(f'frame {source.frame}: {exc}') from exc
    with h5py.File(source.path, 'r') as h:
        top = h['topology']
        ids, offsets = top['molecule_id'][:], top['molecule_offset'][:]
        slices = {int(i): (int(a), int(b)) for i, a, b in zip(ids, offsets[:-1], offsets[1:], strict=True)}
        elements = top['element'].asstr()[:].tolist()
        frame_row = h['frames/id'][:].tolist().index(source.frame)
        xyz = h['geometry/positions'][frame_row].astype(float)
        cell = h['frames/cell'][frame_row]
        neighbors = _bond_neighbors(top['bonds'][:], elements)
    items = []
    for pair in pairs:
        identity = pair['id']
        try:
            atoms, n_a, meta = _capped_pair(
                pair, singles, slices, neighbors, elements, xyz, cell, settings.get('cap-bond-angstrom')
            )
        except ValueError as exc:
            raise ValueError(f'frame {source.frame}, {identity}: {exc}') from exc
        meta['frame'] = source.frame
        items.append(
            dict(
                id=identity,
                atoms=atoms,
                n_a=n_a,
                fragment_pair=meta,
                mol_i=pair['mol_id'][0],
                mol_j=pair['mol_id'][1],
                distance=pair['min_angstrom'],
                directory=str(directory / identity),
                control_path=str(control_path),
                control_sha256=control_sha256,
            )
        )

    with output_lock(directory):
        # Bind the published table to its frame, selection, geometries and quantum settings.
        request = dict(
            frame=source.frame,
            archive=str(source.path),
            settings={k: v for k, v in settings.items() if k not in ('gpu-count', 'cpu-cores', 'output')},
            pairs={i['id']: fingerprint([i['atoms'], i['fragment_pair']]) for i in items},
        )
        manifest = directory / 'request.json'
        if manifest.exists():
            if not resume or json.loads(manifest.read_text()) != request:
                raise ValueError(
                    'existing two-fragment output; use --resume with identical inputs or a new directory'
                )
        elif any(directory.iterdir()):
            raise ValueError('choose an empty two-fragment output directory')
        else:
            write_result(manifest, request)
        with TemporaryDirectory(dir=directory) as tmp:
            geometry = Path(tmp) / 'capped.xyz'
            for item in items:
                dest = Path(item['directory'])
                dest.mkdir(exist_ok=True)
                symbols, positions = zip(*item['atoms'])
                geometry.write_text(xyz_text(symbols, positions, f'frame{source.frame} {item["id"]}'))
                geometry.replace(dest / 'capped.xyz')
        results = _run_batch('dimer', items, settings, resume, slurm=slurm)
        columns = [
            'frame',
            'pair',
            'fragment_a',
            'fragment_b',
            'number_a',
            'number_b',
            'mol_a',
            'mol_b',
            'image_x',
            'image_y',
            'image_z',
            'intramolecular',
            'direct_bond_count',
            'min_angstrom',
            'VH_meV',
            'VL_meV',
            'result_json',
        ]
        csv_path = directory / 'fragment_transfer_integrals.csv'
        with TemporaryDirectory(dir=directory) as tmp:
            table = Path(tmp) / csv_path.name
            with table.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(columns)
                for item, (_, row) in zip(items, results, strict=True):
                    m = item['fragment_pair']
                    writer.writerow(
                        [
                            source.frame,
                            item['id'],
                            *m['fragment_ids'],
                            *m['fragment_numbers'],
                            *m['molecule_ids'],
                            *m['b_image'],
                            m['intramolecular'],
                            len(m['direct_bonds_local_one_based']),
                            m['min_angstrom'],
                            row['VH_meV'],
                            row['VL_meV'],
                            row['result_json'],
                        ]
                    )
            table.replace(csv_path)
    outputs = {item['id']: outcome for item, (outcome, _) in zip(items, results, strict=True)}
    return dict(
        status='completed' if all(r['status'] == 'completed' for r in outputs.values()) else 'partial',
        count=len(items),
        csv=str(csv_path),
        outputs=outputs,
    )
