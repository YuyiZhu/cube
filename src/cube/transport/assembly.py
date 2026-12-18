"""Assemble one snapshot from transfer integrals, site energies and four-point results."""
import csv
import json
from pathlib import Path
import numpy as np
from .xtp_rates import DEFAULT_PAIR_MODEL, directional_inner_ev, pair_reorganization

HARTREE_EV=27.211386245981


def checked_task_output(name, result, path, manifest, sources):
    """Check the source used by a QC stage of this run before consuming it."""
    if not result:
        return {}
    expected = {'sha256': sources[str(Path(path).resolve())], 'frame': manifest.get('frame')}
    if result.get('geometry_source') != expected:
        raise ValueError(f'${name} geometry source or frame differs from the KMC snapshot '
                         f'{path} (frame {expected["frame"]})')
    return result


def _check_reorganization_geometry(monomer, result):
    """Compare the starting QM geometry, allowing translation and XYZ rounding."""
    from cube.quantum.geometry import normalize_atoms
    request = result.get('input', {})
    if not isinstance(request, dict) or 'atoms' not in request or not {'elements', 'coordinates_angstrom'} <= monomer.keys():
        return False  # Older results or manifests may carry only molecule IDs.
    expected = normalize_atoms(zip(monomer['elements'], monomer['coordinates_angstrom'], strict=True))
    actual = normalize_atoms(request['atoms'])
    elements, xyz = zip(*expected)
    symbols, positions = zip(*actual)
    if tuple(map(str.lower, elements)) == tuple(map(str.lower, symbols)):
        shift = np.asarray(positions) - np.asarray(xyz)
        if np.allclose(shift, shift.mean(axis=0), atol=1e-5, rtol=0):
            return True
    raise ValueError(f'reorganization input geometry differs from the KMC snapshot for site {monomer["id"]}')


def assemble(manifest_path,couplings_path,reorganization,settings,sources, *, manifest=None):
    from .runner import read_source
    if manifest is None:
        from cube.workflow.frame_geometry import is_archive, load_frame
        if is_archive(manifest_path):
            read_source(manifest_path, sources, json_data=False)
            manifest = load_frame(manifest_path)
        else:
            manifest = read_source(manifest_path, sources)
    if manifest.get('schema') not in ('cube-dimers-1','wren-dimers-2','wren-geometry/1','wren-geometry/2') or manifest.get('coordinate_unit')!='Angstrom':
        raise ValueError('KMC assembly requires one Angstrom extraction manifest per calculation')
    if manifest['schema'] == 'wren-dimers-2' and 'monomers.zip' in manifest.get('output_sha256', {}):
        # The XYZ manifest stores only member names. load_frame also checks
        # the zip digest before using its atom coordinates.
        from cube.workflow.frame_geometry import load_frame
        manifest = load_frame(manifest_path, manifest)
        sources[str((Path(manifest_path).parent/'monomers.zip').resolve())] = manifest['output_sha256']['monomers.zip']
    ids=[str(m['id']) for m in manifest['monomers']]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate monomer IDs in KMC manifest')
    positions={}
    for m in manifest['monomers']:
        if 'transport_position_angstrom' in m:positions[str(m['id'])]=m['transport_position_angstrom']
    if len(positions)!=len(ids):
        # Old extraction records store centered isolated monomers; their centers
        # are not material positions. Reconstruct from verified MD provenance.
        from cube.workflow.embedding import load_gromacs_environment
        frame=load_gromacs_environment(manifest)
        if len(frame['fragments'])!=len(ids):raise ValueError('MD/frame molecule count changed')
        positions={identity:np.asarray(fragment['coordinates']).mean(axis=0).tolist()
                   for identity,fragment in zip(ids,frame['fragments'])}
        sources.update({manifest['provenance']['settings'][key]:value
                        for key,value in manifest['provenance']['sha256'].items()})
    if isinstance(reorganization,(str,Path)):
        from cube.workflow.reorganization_task import resolve_reorganization_index
        index_path=Path(reorganization)
        reorganization=resolve_reorganization_index(index_path, read_source(index_path,sources))
    records={}
    geometry_checked = 0
    for identity, monomer in zip(ids, manifest['monomers'], strict=True):
        if identity not in reorganization:raise ValueError(f'missing reorganization result for site {identity}')
        path=reorganization[identity]
        if isinstance(path,dict):path=path['output']
        result=read_source(path,sources)
        if result.get('schema')!='cube-reorganization-1' or result.get('status')!='completed':
            raise ValueError('KMC requires completed cube four-point results')
        geometry_checked += _check_reorganization_geometry(monomer, result)
        for carrier in settings['carriers']:
            if carrier not in result.get('results', {}):
                raise ValueError(f'missing {carrier} reorganization result for site {identity}')
        records[identity]=result
    imported = {}
    if settings['site-energy-model'] == 'dos':
        from cube.dos.filling import read_site_energies
        path = settings['site-energies']
        read_source(path, sources, json_data=False)
        rows = read_site_energies(path, [(manifest['frame'], 0, manifest['time_ps'])],
                                  list(map(int, ids)), carriers=settings['carriers'])
        imported = {str(r['mol']):r for r in rows}
    sites=[]
    site_terms = {}
    for identity in ids:
        energy={}
        site_terms[identity] = {}
        for carrier in settings['carriers']:
            row=records[identity]['results'][carrier]
            terms = {k: float(row['relaxation_ev'][k]) for k in ('charged_relaxation', 'neutral_relaxation')}
            if any(not np.isfinite(value) or value < -1e-5 for value in terms.values()):
                raise ValueError(f'invalid computed relaxation energy for {carrier} at site {identity}')
            site_terms[identity][carrier] = terms
            if imported:
                energy[carrier] = (imported[identity]['IE_site_eV'] if carrier == 'hole'
                                   else -imported[identity]['EA_site_eV'])
            elif settings['site-energy-model'] == 'four-point-adiabatic':
                energy[carrier] = (row['energies_hartree']['Eq_Rq']-row['energies_hartree']['E0_R0'])*HARTREE_EV
            elif settings['site-energy-model'] == 'uniform':
                energy[carrier] = 0.
            else:
                raise ValueError('unknown site energy model')
        sites.append({'id':identity,'position_angstrom':positions[identity],'free_energy_ev':energy})
    read_source(couplings_path,sources,json_data=False)
    with Path(couplings_path).open(newline='') as f:table=list(csv.DictReader(f))
    by_pair={row['dimer']:row for row in table}
    if len(by_pair)!=len(table):raise ValueError('duplicate coupling CSV dimer IDs')
    pairs=[]
    pair_model = settings.get('pair-reorganization-model', DEFAULT_PAIR_MODEL)
    for pair in manifest['dimers']:
        identity=str(pair['id']);a,b=str(pair['mol_i']),str(pair['mol_j'])
        if identity not in by_pair:raise ValueError(f'missing coupling for dimer {identity}')
        row=by_pair[identity]
        if str(row['mol_i'])!=a or str(row['mol_j'])!=b:raise ValueError('coupling CSV and manifest molecule IDs disagree')
        if row.get('core_min_angstrom') and pair.get('core_min_angstrom') is not None:
            distance = float(row['core_min_angstrom'])
            if not np.isfinite(distance) or not np.isclose(distance, float(pair['core_min_angstrom']), rtol=0, atol=1e-3):
                raise ValueError(f'coupling CSV core_min_angstrom differs from the KMC snapshot for pair {identity}')
        coupling={};lambdas={}
        for carrier,column in (('hole','VH_meV'),('electron','VL_meV')):
            if carrier not in settings['carriers']:continue
            if not row.get(column):raise ValueError(f'missing {column} for {identity}; missing is not zero')
            coupling[carrier]=float(row[column])/1000.
            forward, reverse = directional_inner_ev(site_terms[a][carrier], site_terms[b][carrier])
            lambdas[carrier] = pair_reorganization(forward, reverse, pair_model, identity)
        pairs.append({'id':identity,'source':a,'target':b,'image':pair['image'],
                      'coupling_ev':coupling,'reorganization_ev':lambdas})
    if set(by_pair)!=set(str(p['id']) for p in manifest['dimers']):raise ValueError('coupling CSV contains pairs outside the extraction manifest')
    return {'schema':'cube-charge-network-1','lattice_angstrom':manifest['lattice_angstrom'],
            'sites':sites,'pairs':pairs,'provenance':{'scope':'static_snapshot_single_carrier',
            'frame':manifest.get('frame'),'position_definition':'whole_molecule_geometric_center_in_material',
            'site_energy_model':settings['site-energy-model'],
            'reorganization_geometries_checked':geometry_checked,
            'pair_reorganization_model':pair_model,
            'site_four_point_relaxation_ev':site_terms,
            'outer_sphere_relaxation':False,'source_sha256':dict(sources)}}
