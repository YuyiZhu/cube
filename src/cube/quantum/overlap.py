"""Overlap-proportional transfer integrals. User supplies signed calibration in eV."""
import math
import numpy as np

from .geometry import read_xyz


def _field(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{label} must be finite')
    return float(value)


def aom_overlap(data):
    from cube.surface_hopping.fob import slater_2p
    from cube.surface_hopping.casscf_input import BOHR_ANGSTROM
    if set(data) != {'xyz_file', 'pi_a', 'pi_b', 'zeta_bohr_inv', 'scale_ev'}:
        raise ValueError('AOM needs xyz_file, pi_a, pi_b, zeta_bohr_inv and scale_ev')
    xyz = np.asarray([r for _, r in read_xyz(data['xyz_file'])]) / BOHR_ANGSTROM
    zeta = _field(data['zeta_bohr_inv'], 'zeta_bohr_inv')
    if zeta <= 0:
        raise ValueError('zeta_bohr_inv must be positive')
    centers, axes, coefficients = [], [], []
    seen = set()
    for side in ('a', 'b'):
        rows = data['pi_'+side]
        if not isinstance(rows, list) or not rows:
            raise ValueError('provide at least one pi orbital per fragment')
        assigned = set()
        for row in rows:
            if not isinstance(row, list) or len(row) != 4:
                raise ValueError('pi rows must be [center, anchor1, anchor2, coefficient]')
            ids = row[:3]
            if (any(type(i) is not int or not 1 <= i <= len(xyz) for i in ids)
                    or len(set(ids)) != 3 or ids[0] in centers or seen.intersection(ids)):
                raise ValueError('use distinct 1-based local axes, unique centers and disjoint fragments')
            assigned.update(ids)
            a, b, c = xyz[np.array(ids)-1]
            normal = np.cross(b-a, c-a)
            if np.linalg.norm(normal) <= 1e-10:
                raise ValueError('collinear AOM anchor atoms')
            centers.append(ids[0])
            axes.append(normal / np.linalg.norm(normal))
            coefficients.append(_field(row[3], 'coefficient'))
        seen.update(assigned)
    r, axes = xyz[np.array(centers)-1], np.asarray(axes)
    metric = slater_2p(zeta*(r[None, :] - r[:, None]), axes[:, None], axes[None, :])[0]
    n = len(data['pi_a'])
    c = np.zeros((len(centers), 2))
    c[:n, 0], c[n:, 1] = coefficients[:n], coefficients[n:]
    gram = c.T @ metric @ c
    if np.min(np.diag(gram)) <= 1e-14:
        raise ValueError('vanishing fragment orbital')
    return float(gram[0, 1]/np.sqrt(gram[0, 0]*gram[1, 1]))


def evaluate(method, data):
    if method == 'aom':
        overlap = aom_overlap(data)
    elif method == 'moo' and set(data) == {'overlap', 'scale_ev'}:
        overlap = _field(data['overlap'], 'overlap')
    else:
        raise ValueError('MOO needs overlap and scale_ev')
    scale = _field(data['scale_ev'], 'scale_ev')
    if not scale or not math.isfinite(overlap) or abs(overlap) >= 1:
        raise ValueError('expected nonzero scale and independent normalized orbitals')
    value = scale * overlap
    return dict(status='ok', overlap=overlap, scale_ev=scale, coupling_ev=[[value]],
                scalar_magnitude_ev=abs(value))
