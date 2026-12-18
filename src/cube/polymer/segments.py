"""Geometric conjugation proxies for ordered open chains, angles in degrees."""
import numpy as np
from .p3ht import unit


def torsions(quartets):
    """Signed dihedrals for (n,4,3) unwrapped coordinates."""
    a, b, c, d = np.asarray(quartets, float).transpose(1, 0, 2)
    z = unit(c-b)
    left, right = unit(np.cross(z, a-b)), unit(np.cross(z, d-c))
    return np.degrees(np.arctan2((np.cross(left, right)*z).sum(1), (left*right).sum(1)))


def split_chain(angles, cutoff=45.):
    """Each angle corresponds to one link. Return zero-based repeat groups."""
    angles = np.asarray(angles, float)
    if angles.ndim != 1 or not np.isfinite(angles).all() or not 0 < cutoff <= 90:
        raise ValueError("expected a vector of finite angles and a cutoff in (0,90]")
    twist = np.abs((angles+90.) % 180. - 90.)
    return np.split(np.arange(len(angles)+1), np.flatnonzero(twist >= cutoff)+1)


def analyze(model, x, cutoff):
    segments, links = [], []
    for mol, rings in model.rings.items():
        beads = model.chains[mol]
        quartet = np.column_stack([rings[:-1, 0], rings[:-1, 4], rings[1:, 1], rings[1:, 0]])
        angles = torsions(x[quartet])
        cg = torsions(model.cg[np.column_stack([beads[:-1, 1], beads[:-1, 0],
                                               beads[1:, 0], beads[1:, 1]])])
        for j, (angle, proxy) in enumerate(zip(angles, cg), 1):
            twist, coarse = [abs((a+90.) % 180.-90.) for a in (angle, proxy)]
            links.append(dict(chain=mol, left=j, right=j+1, dihedral_deg=float(angle),
                              twist_deg=float(twist), cg_twist_deg=float(coarse),
                              split=int(twist >= cutoff), cg_split=int(coarse >= cutoff)))
        for n, group in enumerate(split_chain(angles, cutoff), 1):
            members = [a+1 for k in group for a in model.units[mol][k]]
            segments.append(dict(chain=mol, fragment=n, first=int(group[0])+1, last=int(group[-1])+1,
                                 length=len(group), p1_ids=[model.ids[k] for k in beads[group, 0]],
                                 ring_atoms=(rings[group].ravel()+1).tolist(), atoms=members))
    return segments, links
