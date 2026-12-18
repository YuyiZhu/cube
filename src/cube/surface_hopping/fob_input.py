"""Validate an atomistic, single-carrier FOB-SH model without importing NumPy."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from cube.quantum.geometry import parse_xyz
from .casscf_input import BOHR_ANGSTROM, U_TO_ELECTRON_MASS
from .control import _real, _vector


@dataclass(frozen=True)
class FOBParameters:
    carrier: str
    symbols: tuple
    names: tuple
    owners: tuple
    offsets: tuple
    orbitals: tuple
    zeta: float
    scale: float
    springs: tuple
    nonbonded: tuple
    masses: tuple
    coordinates: tuple


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate FOB-SH field {key}')
        result[key] = value
    return result


def read_fob_model(filename):
    path = Path(filename).resolve()
    raw = path.read_bytes()
    data = json.loads(raw, object_pairs_hook=_unique)
    required = {'schema', 'carrier', 'xyz', 'masses_u', 'fragments', 'zeta_bohr_inv',
                'coupling_scale_hartree', 'springs'}
    if (not isinstance(data, dict) or required - data.keys() or data.keys() - required - {'nonbonded'}
            or data['schema'] != 'cube-fob-sh-1'):
        raise ValueError('expected cube-fob-sh-1 and its required fields')
    carrier = data['carrier']
    if carrier not in ('hole', 'electron'):
        raise ValueError('FOB-SH carrier must be hole or electron')
    zeta = _real(data['zeta_bohr_inv'], 'zeta_bohr_inv', positive=True)
    scale = _real(data['coupling_scale_hartree'], 'coupling_scale_hartree')
    if not isinstance(data['xyz'], str) or not data['xyz'].strip():
        raise ValueError('FOB-SH requires an XYZ path')
    xyz = (path.parent/data['xyz']).resolve()
    xyz_bytes = xyz.read_bytes()
    atoms = parse_xyz(xyz_bytes.decode())
    mass = _vector(data['masses_u'], 'masses_u', positive=True)
    if len(mass) != len(atoms):
        raise ValueError('one mass in u per XYZ atom required')
    fragments = data['fragments']
    if not isinstance(fragments, dict) or len(fragments) < 2:
        raise ValueError('provide at least two named fragments')

    def index(value):
        if type(value) is not int or not 1 <= value <= len(atoms):
            raise ValueError('FOB-SH uses global, one-based XYZ atom indices')
        return value - 1

    owners = [-1]*len(atoms)
    orbitals, offsets = [], []
    for f, (name, spec) in enumerate(fragments.items()):
        if (not name.strip() or not isinstance(spec, dict) or set(spec) != {'atoms', 'energy_hartree', 'pi'}
                or not isinstance(spec['atoms'], list) or not isinstance(spec['pi'], list) or not spec['pi']):
            raise ValueError('each fragment needs atoms, energy_hartree and nonempty pi')
        offsets.append(_real(spec['energy_hartree'], 'energy_hartree'))
        for atom in spec['atoms']:
            i = index(atom)
            if owners[i] != -1:
                raise ValueError('duplicate fragment atom')
            owners[i] = f
        centers = set()
        for row in spec['pi']:
            if not isinstance(row, list) or len(row) != 4:
                raise ValueError('pi row requires center, two ordered anchors and signed coefficient')
            a, b, c = map(index, row[:3])
            if (len({a,b,c}) != 3 or a in centers or any(owners[i] != f for i in (a,b,c))):
                raise ValueError('pi centers must be unique, with two distinct same-fragment anchors')
            centers.add(a)
            coeff = _real(row[3], 'pi coefficient')
            if coeff == 0:
                raise ValueError('omit zero pi coefficients')
            u, v = ([x-y for x,y in zip(atoms[i][1], atoms[a][1])] for i in (b,c))
            cross = [u[k-2]*v[k-1] - u[k-1]*v[k-2] for k in range(3)]
            if math.hypot(*cross) <= 1e-8*math.hypot(*u)*math.hypot(*v):
                raise ValueError('collinear pi anchors')
            orbitals.append((a, b, c, coeff))
    if -1 in owners:
        raise ValueError('fragments must partition every XYZ atom')
    springs, pairs = [], set()
    if not isinstance(data['springs'], list) or not data['springs']:
        raise ValueError('provide a nonempty list of springs')
    for row in data['springs']:
        if not isinstance(row, list) or len(row) not in (4, 5):
            raise ValueError('spring requires i, j, k, r_neutral and optionally r_charged')
        i, j = sorted(map(index, row[:2]))
        if i == j or (i,j) in pairs or (len(row) == 5 and owners[i] != owners[j]):
            raise ValueError('invalid/duplicate spring or charged spring between fragments')
        pairs.add((i,j))
        k, r0, *rc = _vector(row[2:], 'spring parameters', positive=True)
        springs.append((i, j, k, r0/BOHR_ANGSTROM, (rc[0] if rc else r0)/BOHR_ANGSTROM))
    nonbonded = []
    if 'nonbonded' in data:
        rows = data['nonbonded']
        if not isinstance(rows, list) or len(rows) != len(atoms):
            raise ValueError('nonbonded needs one row per XYZ atom')
        for row in rows:
            values = _vector(row, 'nonbonded')
            if len(values) != 4 or values[0] <= 0 or values[1] < 0:
                raise ValueError('nonbonded requires positive sigma, nonnegative epsilon, q0, qc')
            nonbonded.append((values[0]/BOHR_ANGSTROM, *values[1:]))
        for f in range(len(fragments)):
            for column, expected in [(2, 0), (3, 1 if carrier == 'hole' else -1)]:
                if abs(sum(row[column] for row,o in zip(nonbonded,owners) if o == f)-expected) > 1e-5:
                    raise ValueError('nonbonded fragment charge inconsistent with carrier')
    q = tuple(x/BOHR_ANGSTROM for _, coords in atoms for x in coords)
    masses = tuple(m*U_TO_ELECTRON_MASS for m in mass for _ in range(3))
    params = FOBParameters(carrier, tuple(a[0] for a in atoms), tuple(fragments), tuple(owners),
                           tuple(offsets), tuple(orbitals), zeta, scale, tuple(springs),
                           tuple(nonbonded), masses, q)
    return params, {str(path): hashlib.sha256(raw).hexdigest(), str(xyz): hashlib.sha256(xyz_bytes).hexdigest()}
