"""Geometrical backmapping for three-bead, open head-to-tail P3HT chains."""
from itertools import combinations
import numpy as np

MASS = {"C": 12.011, "H": 1.008, "S": 32.06}


def unit(v):
    d = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(d < 1e-8):
        raise ValueError("degenerate direction in polymer geometry")
    return v / d


def chains(traj):
    """Walk each P1 path from its lower-ID terminus. Resolve P2 and P3 by bonds."""
    near = [set() for _ in traj.ids]
    for i, j in traj.bonds:
        if j in near[i]:
            raise ValueError("duplicate bead bond")
        near[i].add(j)
        near[j].add(i)
    labels = [traj.atoms[k][1] for k in traj.ids]
    for mol, group in zip(traj.mol_ids, traj.molecules):
        rings = {int(i) for i in group.indices if labels[i] == 1}
        ends = sorted(i for i in rings if len(near[i] & rings) == 1)
        if len(ends) != 2 or any(len(near[i] & rings) > 2 for i in rings):
            raise ValueError(f"chain {mol} requires one open P1 chain of at least two units")
        i, seen, rows = ends[0], set(), []
        while True:
            side = near[i] - rings
            if len(side) != 1:
                raise ValueError("expected one side chain per P1")
            j = next(iter(side))
            if labels[j] != 2 or len(near[j]) != 2:
                raise ValueError("expected P1-P2-P3")
            k = next(iter(near[j] - {i}))
            if labels[k] != 3 or near[k] != {j}:
                raise ValueError("expected terminal P3")
            rows.append([i, j, k])
            seen.add(i)
            todo = (near[i] & rings) - seen
            if not todo:
                break
            i = next(iter(todo))
        if seen != rings or 3*len(rows) != len(group):
            raise ValueError("unexpected chain topology")
        yield mol, np.array(rows)


# S, C2, C3, C4, C5. Local x points toward the next repeat.
RING = np.array([[0., -1.49], [-1.23, -.28], [-.71, .99], [.71, .99], [1.23, -.28]])
RING -= np.average(RING, weights=[MASS["S"]]+[MASS["C"]]*4, axis=0)
OUT = unit(unit(RING - np.roll(RING, 1, axis=0)) + unit(RING - np.roll(RING, -1, axis=0)))


class Model:
    def __init__(self, traj, frame):
        groups, cell, self.time, info = traj.read(frame)
        if not np.allclose(cell, np.diag(np.diag(cell))) or min(np.diag(cell)) < 10:
            raise ValueError("P3HT reconstruction requires an orthogonal cell of at least 10 Å")
        self.box = np.diag(cell)
        self.step = info["lammps_timestep"]
        self.cg = np.empty((len(traj.ids), 3))
        for g in groups:
            self.cg[g.indices] = g.positions
        a, b = np.array(traj.bonds).T
        lengths = np.linalg.norm(self.cg[a]-self.cg[b], axis=1)
        if np.any((lengths < 2) | (lengths > 6)):
            raise ValueError("expected P3HT bead spacing in Angstrom")
        self.ids = traj.ids
        self.chains = dict(chains(traj))
        self.elements, self.owner, self.initial = [], [], []
        self.bond_springs = []
        self.bonds, self.springs, self.rings, self.units = [], [], {}, {}
        self.planes = []
        for mol, rows in self.chains.items():
            self.add_chain(mol, rows)
        self.initial = np.asarray(self.initial)
        self.owner = np.asarray(self.owner)
        self.mass = np.array([MASS[e] for e in self.elements])
        self.w = self.mass / np.bincount(self.owner, weights=self.mass)[self.owner]

    def atom(self, element, bead, x):
        i = len(self.initial)
        self.initial.append(x)
        self.elements.append(element)
        self.owner.append(bead)
        return i

    def bond(self, i, j, length):
        self.bonds.append((i, j))
        self.bond_springs.append(len(self.springs))
        self.springs.append((i, j, length, 280.))

    def add_chain(self, mol, rows):
        p = self.cg[rows[:, 0]]
        tangents = unit(np.gradient(p, axis=0))
        side = self.cg[rows[:, 1]] - p
        normal = unit(np.cross(tangents, side))
        up = np.cross(normal, tangents)
        rings, substituents, units = [], [], []
        for r, (a, b, c) in enumerate(rows):
            start = len(self.initial)
            basis = np.array([tangents[r], up[r]])
            xyz = p[r] + RING @ basis
            ring = [self.atom(e, a, x) for e, x in zip("SCCCC", xyz)]
            rings.append(ring)
            for j in range(5):
                self.bond(ring[j-1], ring[j], np.linalg.norm(RING[j-1]-RING[j]))
            if r:
                self.bond(rings[r-1][4], ring[1], 1.45)
            exo = {}
            for j in [3] + ([1] if not r else []) + ([4] if r == len(rows)-1 else []):
                exo[j] = self.atom("H", a, xyz[j] + 1.08 * OUT[j] @ basis)
                self.bond(ring[j], exo[j], 1.08)
            # Extended staggered hexyl seed in the ring frame. Subsequent
            # minimization fits the P2/P3 centers and relieves periodic clashes.
            carbon = [ring[2]]
            for k in range(6):
                direction = (OUT[2] if k % 2 == 0 else OUT[3]) @ basis
                d = 1.51 if not k else 1.53
                x = self.initial[carbon[-1]] + d*direction
                i = self.atom("C", b if k < 3 else c, x)
                self.bond(carbon[-1], i, d)
                carbon.append(i)
            exo[2] = carbon[1]
            substituents.append(exo)
            for k, i in enumerate(carbon[1:], 1):
                x = self.initial[i]
                prev = unit(self.initial[carbon[k-1]] - x)
                nxt = unit(self.initial[carbon[k+1]] - x) if k < 6 else OUT[2] @ basis
                away = -unit(prev + nxt)
                dirs = [away/np.sqrt(3) + s*np.sqrt(2/3)*normal[r] for s in (-1, 1)]
                if k == 6:
                    dirs.append(nxt)
                neighbors = [carbon[k-1]] + ([carbon[k+1]] if k < 6 else [])
                for h in dirs:
                    j = self.atom("H", self.owner[i], x + 1.09*h)
                    self.bond(i, j, 1.09)
                    neighbors.append(j)
                for j, l in combinations(neighbors, 2):
                    heavy = int(self.elements[j]=="C") + int(self.elements[l]=="C")
                    angle = np.deg2rad([107.8, 109.3, 112.0][heavy])
                    u, v = [np.linalg.norm(self.initial[t]-x) for t in (j, l)]
                    self.springs.append((j, l, np.sqrt(u*u+v*v-2*u*v*np.cos(angle)), 42.))
            units.append(list(range(start, len(self.initial))))
        for r, ring in enumerate(rings):
            exo = substituents[r]
            if r:
                exo[1] = rings[r-1][4]
            if r+1 < len(rows):
                exo[4] = rings[r+1][1]
            self.planes.append(ring + [exo[j] for j in range(1, 5)])
            for j in range(5):
                self.springs.append((ring[j-1], ring[(j+1)%5],
                                     np.linalg.norm(RING[j-1]-RING[(j+1)%5]), 45.))
                if j:
                    d = 1.08 if self.elements[exo[j]] == "H" else (1.51 if j == 2 else 1.45)
                    ext = RING[j] + d*OUT[j]
                    for l in (j-1, (j+1)%5):
                        self.springs.append((ring[l], exo[j], np.linalg.norm(RING[l]-ext), 35.))
        self.rings[mol], self.units[mol] = np.array(rings), units

    def com(self, xyz):
        return np.stack([np.bincount(self.owner, self.w * col) for col in xyz.T], axis=1)
