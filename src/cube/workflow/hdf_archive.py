"""Write and read the Cube fixed-topology HDF5 extraction schema."""
from contextlib import contextmanager
import errno
import hashlib
import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

from cube._files import fingerprint
from .fragments import read_core, validate_fragments
from .frame_geometry import ArchiveFrame, archive_version, selected_frames
from .neighbors import contact_images, dimer_shell, _mm_shells

SCHEMA = 'wren-geometry/1'
FRAGMENT_SCHEMA = 'wren-geometry/2'
FILENAME = 'geometry.cube.h5'


def archive_path(output):
    path = Path(output)
    if path.suffix.lower() in ('.h5', '.hdf5'):
        return path
    dest = path / FILENAME
    legacy = path / 'geometry.wren.h5'
    return legacy if not dest.exists() and legacy.is_file() else dest


def _topology(h, molecules, ids, atom_ids, bonds):
    top = h.create_group('topology')
    indices = np.concatenate([m.indices for m in molecules])
    offsets = np.cumsum([0, *map(len, molecules)])
    top['molecule_id'] = np.asarray(ids, dtype='i8')
    top['molecule_offset'] = offsets
    top['global_atom_index'] = indices
    top['atom_id'] = (np.asarray(atom_ids)[indices] if atom_ids is not None else
                      np.concatenate([getattr(m, 'ids', m.indices) for m in molecules]))
    for name, values in [('element', [m.elements for m in molecules]), ('atom_name', [m.names for m in molecules])]:
        top[name] = np.asarray([str(v).encode() for v in np.concatenate(values)])
    top['charge_e'] = np.concatenate([m.charges for m in molecules])
    original = np.asarray(bonds, dtype='i8').reshape(-1, 2)
    top['bonds'] = np.argsort(indices)[original]
    return offsets[-1]


def _array(group, name, shape, dtype, chunks=True):
    return group.create_dataset(name, (0, *shape), dtype=dtype, maxshape=(None, *shape),
                                chunks=chunks, compression='gzip', compression_opts=4, shuffle=True,
                                fletcher32=True)


def _append(ds, rows):
    array = np.asarray(rows, dtype=ds.dtype).reshape((-1, *ds.shape[1:]))
    if len(array):
        start = len(ds)
        ds.resize(start+len(array), axis=0)
        ds[start:] = array


def _neighbors(h, cutoff, mm_cutoff):
    group = h.create_group('neighbors')
    group['frame_id'] = h['frames/id']  # The same dataset: every saved frame has both tables.
    group.attrs.update(comparison='strictly_less_than', dimer_core_cutoff_angstrom=cutoff,
                       mm_all_atom_cutoff_angstrom=mm_cutoff)
    for name in ('monomer', 'dimer'):
        table = group.create_group(name)
        for key in ('frame_ptr', 'mm_ptr'):
            _append(_array(table, key, (), 'i8'), [0])
        _array(table, 'qm_mol_id', (2,) if name=='dimer' else (), 'i8')
        _array(table, 'mm_mol_id', (), 'i8')
        _array(table, 'mm_image', (3,), 'i4')
        _array(table, 'mm_min_angstrom', (), 'f8')
        if name=='dimer':
            _array(table, 'qm_b_image', (3,), 'i4')
            _array(table, 'core_min_angstrom', (), 'f8')
            _array(table, 'core_com_angstrom', (), 'f8')


def _write_rows(table, qm_ids, shells, molecule_ids):
    """Append CSR rows for one frame; offsets are absolute across the archive."""
    mm_ids, images, distances, ends = [], [], [], []
    offset = len(table['mm_mol_id'])
    for shell in shells:
        for (j, image), distance in sorted(shell.items()):
            mm_ids.append(molecule_ids[j])
            images.append(image)
            distances.append(distance)
        ends.append(offset+len(mm_ids))
    _append(table['qm_mol_id'], qm_ids)
    _append(table['mm_mol_id'], mm_ids)
    _append(table['mm_image'], images)
    _append(table['mm_min_angstrom'], distances)
    _append(table['mm_ptr'], ends)
    _append(table['frame_ptr'], [len(table['qm_mol_id'])])


def _fragment_tables(h, layout, ids, cutoff, dimer_mm):
    group = h['neighbors']
    group['cluster'] = group['monomer']
    group.attrs.update(fragments_cutoff_angstrom=cutoff, dimer_mm_all_atom_cutoff_angstrom=dimer_mm)
    group['cluster'].attrs['mm_cutoff_angstrom'] = group.attrs['mm_all_atom_cutoff_angstrom']
    group['dimer'].attrs['mm_cutoff_angstrom'] = dimer_mm
    # Fixed-width strings keep the archive content digest independent of memory addresses.
    def strings_array(names):
        encoded = [name.encode('utf-8') for name in names]
        dtype = h5py.string_dtype('utf-8', length=max(map(len, encoded)))
        return np.asarray(encoded, dtype=dtype)
    h['topology/molecule_type'] = strings_array(layout.molecule_types)
    names = [t.name for t in layout.types]
    group['core_type'] = strings_array(names)
    unions = [sorted({n+1 for atoms in t.fragments.values() for n in atoms}) for t in layout.types]
    group['core_type_ptr'] = np.cumsum([0, *map(len, unions)],dtype='i8')
    group['core_local_atom_numbers_one_based'] = np.asarray([n for union in unions for n in union],dtype='i8')
    one = group.create_group('one_fragment')
    fragments = layout.fragments
    one['id'] = np.arange(1,len(fragments)+1,dtype='i8')
    one['mol_id'] = np.array([ids[f.molecule] for f in fragments], dtype='i8')
    one['number'] = np.array([f.number for f in fragments], dtype='i8')
    one['atom_ptr'] = np.cumsum([0, *(len(f.atoms) for f in fragments)],dtype='i8')
    one['local_atom_numbers_one_based'] = np.array([n+1 for f in fragments for n in f.atoms],dtype='i8')
    two = group.create_group('two_fragment')
    for table in (one,two):
        _append(_array(table,'frame_ptr',(),'i8'),[0])
    _array(one,'fragment_id',(),'i8')
    for name,shape,dtype in [('fragment_id',(2,),'i8'),('mol_id',(2,),'i8'),('b_image',(3,),'i4'),
                             ('min_angstrom',(),'f8'),('same_molecule',(),'?'),('intramolecular',(),'?')]:
        _array(two,name,shape,dtype)


def _fragment_frame(h, layout, ids, positions, lattice, cutoff):
    one, two = h['neighbors/one_fragment'], h['neighbors/two_fragment']
    fragments = layout.fragments
    _append(one['fragment_id'], range(1,len(fragments)+1))
    _append(one['frame_ptr'], [len(one['fragment_id'])])
    points = [positions[f.molecule][f.atoms] for f in fragments]
    rows = list(contact_images(points, lattice, cutoff, include_self=True))
    owners = [(ids[fragments[i].molecule],ids[fragments[j].molecule]) for i,j,_,_ in rows]
    _append(two['fragment_id'], [(i+1,j+1) for i,j,_,_ in rows])
    _append(two['mol_id'], owners)
    _append(two['b_image'], [image for _,_,image,_ in rows])
    _append(two['min_angstrom'], [d for _,_,_,d in rows])
    _append(two['same_molecule'], [a==b for a,b in owners])
    _append(two['intramolecular'], [a==b and not any(img) for (a,b),(_,_,img,_) in zip(owners,rows)])
    _append(two['frame_ptr'], [len(two['fragment_id'])])


def _within(shells, cutoff, search_cutoff):
    if cutoff == search_cutoff:
        return shells
    return [{site:d for site,d in shell.items() if d < cutoff} for shell in shells]


def _write_frame(h, molecules, lattice, cores_local, ids, cutoff, mm_cutoff, dimer_mm, layout, frag_cutoff):
    xyz = np.concatenate([m.positions for m in molecules])
    _append(h['geometry/positions'], [xyz])
    positions = [np.asarray(m.positions, dtype=float) for m in molecules]
    search_cutoff = max(mm_cutoff,dimer_mm)
    shells = _mm_shells(positions, lattice, search_cutoff)
    _write_rows(h['neighbors/monomer'], ids, _within(shells,mm_cutoff,search_cutoff), ids)
    shells = _within(shells,dimer_mm,search_cutoff)
    active = [i for i,local in enumerate(cores_local) if len(local)]
    cores = [positions[i][cores_local[i]] for i in active]
    masses = [molecules[i].masses[cores_local[i]] for i in active]
    if any(not np.all(w > 0) for w in masses):
        raise ValueError('positive core masses are required for core COM reporting')
    centers = {i:np.average(p,axis=0,weights=w) for i,p,w in zip(active,cores,masses)}
    pairs = [(active[i],active[j],img,d) for i,j,img,d in contact_images(cores,lattice,cutoff)]
    groups = (dimer_shell(shells,i,j,tuple(map(int,img))) for i,j,img,_ in pairs)
    table = h['neighbors/dimer']
    _write_rows(table, [(ids[i],ids[j]) for i,j,_,_ in pairs], groups, ids)
    _append(table['qm_b_image'], [img for _,_,img,_ in pairs])
    _append(table['core_min_angstrom'], [d for _,_,_,d in pairs])
    _append(table['core_com_angstrom'], [np.linalg.norm(centers[j]+img@lattice-centers[i]) for i,j,img,_ in pairs])
    if layout is not None:
        _fragment_frame(h,layout,ids,positions,lattice,frag_cutoff)


def _digest(h):
    """Hash logical content, including attributes, in bounded batches."""
    sha = hashlib.sha256()
    def visit(name, obj):
        sha.update(name.encode()+b'\0')
        for key, value in sorted(obj.attrs.items()):
            if key != 'content_sha256':
                sha.update(key.encode()+b'\0'+str(value).encode()+b'\0')
        if isinstance(obj, h5py.Dataset):
            sha.update(str((obj.shape,obj.dtype.str)).encode())
            batch = max(1, (4<<20)//max(1, obj.dtype.itemsize*int(np.prod(obj.shape[1:]))))
            for i in range(0,len(obj),batch):
                sha.update(obj[i:i+batch].tobytes())
    visit('/', h)
    h.visititems(visit)
    return sha.hexdigest()


def verify_content(h):
    """Verify an open archive when it declares a Cube logical-content digest."""
    expected = h.attrs.get('content_sha256')
    if expected is None:  # Earlier archives and external GDMA/Thole inputs.
        return
    if isinstance(expected, bytes):
        expected = expected.decode('ascii')
    if not isinstance(expected, str) or expected != _digest(h):
        raise ValueError(f'geometry archive content changed (content_sha256 mismatch): {h.filename}')


def _publish(staged, dest):
    """Publish a closed archive without replacing another writer's result."""
    try:
        os.link(staged, dest)
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
            raise
        if os.name == 'nt':
            os.rename(staged, dest)  # On Windows this fails if dest exists.
            return
        # Linux removable filesystems can support exclusive rename without hard links.
        import ctypes
        rename = getattr(ctypes.CDLL(None, use_errno=True), 'renameat2', None)
        if rename is None:
            raise
        at_fdcwd, rename_noreplace = -100, 1
        if rename(at_fdcwd, os.fsencode(staged), at_fdcwd, os.fsencode(dest), rename_noreplace):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), dest) from exc


def write_archive(settings, provenance, trajectory, resume):
    count, read, labels, atom_ids, bonds = trajectory
    frames = selected_frames(settings['frame'], settings.get('frame_step',1), count)
    dest = archive_path(settings['output'])
    from .fragments import MoleculeType, bind_types, read_types
    types = read_types(settings['fragment-file'])
    extended = types is not None or any(k in settings for k in ('fragments_cutoff','dimers-qmmm-cutoff'))
    schema = FRAGMENT_SCHEMA if extended else SCHEMA
    key = fingerprint({'schema':schema, 'provenance':provenance, 'frames':frames})
    if dest.exists():
        if not resume:
            raise ValueError(f'output exists: {dest}; use --resume or choose another output')
        with h5py.File(dest) as h:
            if (h.attrs.get('fingerprint') != key or h.attrs.get('schema') != schema
                    or 'neighbors/frame_id' not in h or 'frames/id' not in h
                    or h['neighbors/frame_id'].id != h['frames/id'].id
                    or (extended and ('neighbors/cluster' not in h or 'neighbors/monomer' not in h
                                      or h['neighbors/cluster'].id != h['neighbors/monomer'].id))
                    or h.attrs.get('content_sha256') != _digest(h)):
                raise ValueError('cannot resume: archive or extraction inputs changed')
        return dest
    cutoff = settings.get('dimers_cutoff', settings.get('cutoff',6.))
    mm_cutoff = settings.get('monomers-qmmm-cutoff',12.)
    frag_cutoff = settings.get('fragments_cutoff',cutoff)
    dimer_mm = settings.get('dimers-qmmm-cutoff',mm_cutoff)
    if not all(np.isfinite(c) and c>0 for c in (cutoff,mm_cutoff,frag_cutoff,dimer_mm)):
        raise ValueError('extraction cutoffs must be positive and finite')
    local = read_core(settings['fragment-file']) if types is None else None
    layout = None
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.cube-hdf5-', dir=dest.parent) as tmp:
        staged = Path(tmp)/dest.name
        with h5py.File(staged, 'w') as h:
            h.attrs.update(schema=schema, coordinate_unit='angstrom', time_unit='ps', cell_vectors='rows',
                           image_rule='xyz + image @ cell', fingerprint=key, trajectory_frame_count=count,
                           provenance=json.dumps(provenance, sort_keys=True))
            f = h.create_group('frames')
            for name,shape,dtype in [('id',(),'i8'),('time_ps',(),'f8'),('cell',(3,3),'f8'),
                                     ('origin',(3,),'f8'),('pbc',(3,),'?')]:
                _array(f, name, shape, dtype)
            if labels is not None:
                _array(f, 'lammps_timestep', (), 'i8')
            for row, frame in enumerate(frames):
                print(f'cube: extracting HDF5 frame {frame}', flush=True)
                molecules, cell, time, details = read(frame)
                if row == 0:
                    ids = list(range(1,len(molecules)+1)) if labels is None else labels
                    n = _topology(h, molecules, ids, atom_ids, bonds())
                    _array(h.create_group('geometry'), 'positions', (n,3), molecules[0].positions.dtype,
                           chunks=(1,min(n,8*((n+len(ids)-1)//len(ids))),3))
                    _neighbors(h, cutoff, mm_cutoff)
                    if types is None:
                        validate_fragments(molecules, local)
                    if extended:
                        definitions = types or [MoleculeType('default', {1: local}, molecule_ids=tuple(range(i, i+1) for i in ids))]
                        layout = bind_types(definitions,molecules,ids)
                        cores_local = layout.cores
                        _fragment_tables(h,layout,ids,frag_cutoff,dimer_mm)
                    else:
                        h['neighbors/core_local_atom_numbers_one_based'] = np.asarray(local)+1
                        cores_local = [local]*len(ids)
                _append(f['id'], [frame])
                _append(f['time_ps'], [time])
                _append(f['cell'], [cell])
                _append(f['origin'], [details.get('lammps_box_origin_angstrom',(0.,0.,0.))])
                _append(f['pbc'], [[True]*3])
                if labels is not None:
                    _append(f['lammps_timestep'], [details['lammps_timestep']])
                _write_frame(h,molecules,cell,cores_local,ids,cutoff,mm_cutoff,dimer_mm,layout,frag_cutoff)
            h.attrs['content_sha256'] = _digest(h)
        # Publish only after the complete archive and its checksum are closed.
        _publish(staged, dest)
    return dest


@contextmanager
def _open(path, *, metadata_only=False):
    with h5py.File(Path(path), 'r') as h:
        if h.attrs.get('schema') not in (SCHEMA, FRAGMENT_SCHEMA) or h.attrs.get('coordinate_unit') != 'angstrom':
            raise ValueError(f'expected a Cube geometry Angstrom archive: {path}')
        # Workflow frame selections come from frame_summary, which checks
        # the whole archive once before dispatching individual frames.
        if isinstance(path, ArchiveFrame) and path.verified_version is not None:
            if path.verified_version != archive_version(path):
                raise ValueError(f'geometry archive changed after frame selection: {path.path}')
        elif not metadata_only:
            verify_content(h)
        yield h


def archive_schema(path):
    with _open(path, metadata_only=True) as h:
        return h.attrs['schema']


def frame_summary(path):
    with _open(path) as h:
        ids = h['frames/id'][:]
        counts = np.diff(h['neighbors/dimer/frame_ptr'][:])
        rows = [{'frame':int(f), 'time_ps':float(t), 'molecule_count':len(h['topology/molecule_id']),
                 'dimer_count':int(d)} for f,t,d in zip(ids,h['frames/time_ps'][:],counts,strict=True)]
        if h.attrs['schema'] == FRAGMENT_SCHEMA:
            for name in ('one_fragment','two_fragment'):
                for rec,n in zip(rows,np.diff(h[f'neighbors/{name}/frame_ptr'][:]),strict=True):
                    rec[name+'_count'] = int(n)
        return rows


def _row(values, wanted, label):
    found = np.flatnonzero(values[:] == wanted)
    if len(found) != 1:
        raise ValueError(f'unknown or duplicated {label} {wanted} in archive')
    return int(found[0])


def read_fragment_frame(path, frame):
    """Return the individual fragments and screened fragment pairs for one original frame ID."""
    with _open(path) as h:
        if h.attrs['schema'] != FRAGMENT_SCHEMA:
            raise ValueError('fragment tables require a wren-geometry/2 archive')
        k = _row(h['frames/id'], frame, 'frame')
        one = h['neighbors/one_fragment']
        lo, hi = one['frame_ptr'][k:k+2]
        identities = one['fragment_id'][lo:hi]
        owners, numbers = one['mol_id'][:], one['number'][:]
        atoms, ptr = one['local_atom_numbers_one_based'][:], one['atom_ptr'][:]
        singles = []
        for identity in identities:
            i = int(identity)-1
            singles.append({'id':int(identity), 'mol_id':int(owners[i]), 'number':int(numbers[i]),
                            'local_atom_numbers_one_based':atoms[ptr[i]:ptr[i+1]].tolist()})

        two = h['neighbors/two_fragment']
        lo, hi = two['frame_ptr'][k:k+2]
        keys = ('fragment_id','mol_id','b_image','min_angstrom','same_molecule','intramolecular')
        columns = [two[key][lo:hi].tolist() for key in keys]
        pairs = [dict(zip(keys,values)) for values in zip(*columns,strict=True)]
    return {'frame':int(frame), 'one_fragment':singles, 'two_fragment':pairs}


def monomer_xyz(path, frame, molecule):
    with _open(path) as h:
        row = _row(h['frames/id'],frame,'frame')
        idx = _row(h['topology/molecule_id'],molecule,'molecule')
        a,b = h['topology/molecule_offset'][idx:idx+2]
        xyz = h['geometry/positions'][row,a:b]
        elements = h['topology/element'].asstr()[a:b]
    lines = [str(len(xyz)), f'frame{frame}.mol{molecule}; Angstrom']
    lines.extend(f'{e} {float(x):.17g} {float(y):.17g} {float(z):.17g}' for e,(x,y,z) in zip(elements,xyz))
    return '\n'.join(lines)+'\n'


def read_frame(path, frame=None):
    """Expose one archived geometry to the existing QM, QM/MM, DOS and KMC interfaces."""
    with _open(path) as h:
        f, top = h['frames'], h['topology']
        if frame is None:
            if len(f['id']) != 1:
                raise ValueError('choose a frame from the multi-frame HDF5 archive')
            frame = int(f['id'][0])
        row = _row(f['id'],frame,'frame')
        xyz = h['geometry/positions'][row].astype(float)
        ids, offsets = top['molecule_id'][:], top['molecule_offset'][:]
        elements, indices = top['element'].asstr()[:], top['global_atom_index'][:]
        cutoff = float(h['neighbors'].attrs['mm_all_atom_cutoff_angstrom'])
        lammps = 'lammps_timestep' in f
        atom_ids = top['atom_id'][:] if lammps else None
        monomers = []
        for identity,a,b in zip(ids,offsets[:-1],offsets[1:],strict=True):
            center = xyz[a:b].mean(axis=0)
            record = {'id':str(identity),'elements':elements[a:b].tolist(),
                      'coordinates_angstrom':(xyz[a:b]-center).tolist(),
                      'transport_position_angstrom':center.tolist(), 'global_atom_indices_zero_based':indices[a:b].tolist(),
                      'cluster':{'cutoff_angstrom':cutoff}}
            if lammps:
                record.update(lammps_atom_ids=atom_ids[a:b].tolist(), lammps_molecule_id=int(identity))
            monomers.append(record)
        sizes = dict(zip(map(int,ids),map(int,np.diff(offsets))))
        pairs = []
        g = h['neighbors/dimer']
        a,b = g['frame_ptr'][row:row+2]
        for (i,j),shift,d,com in zip(g['qm_mol_id'][a:b],g['qm_b_image'][a:b],g['core_min_angstrom'][a:b],
                                    g['core_com_angstrom'][a:b],strict=True):
            name = f'{i}_{j}' + ('_img_'+'_'.join(map(str,shift)) if any(shift) else '')
            pairs.append({'id':name,'mol_i':str(i),'mol_j':str(j),'image':shift.tolist(),'atom_count_a':sizes[i],
                          'core_min_angstrom':float(d),'core_com_angstrom':float(com)})
        data = {'schema':h.attrs['schema'],'archive_path':str(Path(path).resolve()),'archive_frame_row':row,
                'coordinate_unit':'Angstrom','frame':frame,'time_ps':float(f['time_ps'][row]),
                'frame_count':int(h.attrs['trajectory_frame_count']),'lattice_angstrom':f['cell'][row].tolist(),
                'cutoff_angstrom':float(h['neighbors'].attrs['dimer_core_cutoff_angstrom']),
                'provenance':json.loads(h.attrs['provenance']), 'molecule_count':len(monomers),'dimer_count':len(pairs),
                'monomers':monomers,'dimers':pairs}
        for pair_row, pair in enumerate(pairs, int(a)):
            pair['archive_pair_row'] = pair_row
        group = h['neighbors']
        core = group['core_local_atom_numbers_one_based'][:]
        if h.attrs['schema'] == FRAGMENT_SCHEMA:
            ptr = group['core_type_ptr'][:]
            data['core_atom_numbers_by_type'] = {name:core[a:b].tolist() for name,a,b in
                zip(group['core_type'].asstr()[:],ptr[:-1],ptr[1:],strict=True)}
            for record,name in zip(monomers,top['molecule_type'].asstr()[:],strict=True):
                record['molecule_type'] = name
            data['fragments_cutoff_angstrom'] = float(group.attrs['fragments_cutoff_angstrom'])
            data['dimers_qmmm_cutoff_angstrom'] = float(group['dimer'].attrs['mm_cutoff_angstrom'])
        else:
            data['core_atom_numbers_one_based'] = core.tolist()
        if lammps:
            data.update(lammps_timestep=int(f['lammps_timestep'][row]),lammps_box_origin_angstrom=f['origin'][row].tolist())
        return data
