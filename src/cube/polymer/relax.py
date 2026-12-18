"""Periodic restrained geometry fitting. No physical energy or MD force field."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from .segments import torsions


def norms(v):
    return np.sqrt(np.einsum("ij,ij->i", v, v))


def torsion_penalty(points, target, strength):
    """Smooth periodic restraint k(1-cos(phi-target)) and its Cartesian gradient."""
    a, b, c, d = points.transpose(1, 0, 2)
    u, v, w = a-b, c-b, d-c
    length = norms(v)[:, None]
    z = v/length
    left, right = np.cross(z, u), np.cross(z, w)
    angle = np.arctan2((np.cross(left, right)*z).sum(1), (left*right).sum(1))
    ga = -left/np.maximum((left*left).sum(1, keepdims=True), 1e-15)
    gd = right/np.maximum((right*right).sum(1, keepdims=True), 1e-15)
    gv = -(ga*(u*z).sum(1, keepdims=True) + gd*(w*z).sum(1, keepdims=True))/length
    gradient = np.stack([ga, -ga-gv, gv-gd, gd], axis=1)
    weight = strength*np.sin(angle-target)
    return strength*np.sum(1-np.cos(angle-target)), weight[:, None, None]*gradient


def plane_residual(x):
    # Least-squares plane; the normal is stationary at the optimum, so its
    # derivative drops out of the gradient of the minimum squared residual.
    local = x - x.mean(axis=1, keepdims=True)
    normal = np.linalg.eigh(local.transpose(0, 2, 1) @ local)[1][:, :, 0]
    return np.einsum("ijk,ik->ij", local, normal)[:, :, None] * normal[:, None]


class Fit:
    def __init__(self, model):
        self.model = model
        self.n = len(model.elements)
        self.planes = np.array(model.planes)
        self.links = np.vstack([np.column_stack([r[:-1, 0], r[:-1, 4], r[1:, 1], r[1:, 0]])
                                for r in model.rings.values()])
        cg_links = np.vstack([np.column_stack([p[:-1, 1], p[:-1, 0], p[1:, 0], p[1:, 1]])
                              for p in model.chains.values()])
        self.target = np.radians(torsions(model.cg[cg_links]))
        self.anchors = np.ones((len(model.ids), 1))
        self.anchors[np.vstack(list(model.chains.values()))[:, 0]] = 5.
        self.bond_mask = model.bond_springs
        self.radii = np.array([{"C": 1.67, "S": 1.78, "H": 1.08}[e] for e in model.elements])
        i, j, self.length, self.weight = np.array(model.springs).T
        self.a, self.b = i.astype(int), j.astype(int)
        self.exclude = np.unique(np.minimum(self.a, self.b)*self.n + np.maximum(self.a, self.b))
        i, j = np.asarray(model.bonds).T
        graph = csr_matrix((np.ones(len(i)), (i, j)), shape=(self.n, self.n))
        graph = graph + graph.T
        i, j = (graph @ graph @ graph).nonzero()
        self.one_four = np.unique(i.astype(np.int64)*self.n+j)
        self.cached = None

    def neighbors(self, x):
        skin = 1.
        if self.cached is None or norms(x-self.cached).max() > skin/2:
            box = self.model.box
            tree = cKDTree(np.mod(x, box).clip(max=np.nextafter(box, 0)), boxsize=box)
            i, j = tree.query_pairs(2*self.radii.max()+skin, output_type="ndarray").T
            codes = i*self.n + j
            idx = np.searchsorted(self.exclude, codes).clip(max=len(self.exclude)-1)
            d = x[i] - x[j]
            cutoff = self.radii[i]+self.radii[j]
            idx14 = np.searchsorted(self.one_four, codes).clip(max=len(self.one_four)-1)
            cutoff[self.one_four[idx14] == codes] *= .83
            mask = (self.exclude[idx] != codes) & (norms(d-box*np.rint(d/box)) < cutoff+skin)
            self.pairs = i[mask], j[mask], cutoff[mask]
            self.cached = x.copy()
        i, j, limit = self.pairs
        d = x[i] - x[j]
        d -= self.model.box*np.rint(d/self.model.box)
        return i, j, limit, d, norms(d)

    def accumulate(self, indices, vectors):
        return np.stack([np.bincount(indices, col, minlength=self.n) for col in vectors.T], axis=1)

    def objective(self, flat, repulsion, tether):
        x = flat.reshape(-1, 3)
        delta = self.model.com(x) - self.model.cg
        energy = tether * np.sum(self.anchors*delta**2)
        delta *= self.anchors
        g = tether * self.model.w[:, None]*delta[self.model.owner]
        penalty, gradients = torsion_penalty(x[self.links], self.target, 12.)
        energy += 2*penalty
        g += self.accumulate(self.links.ravel(), gradients.reshape(-1, 3))
        residual = plane_residual(x[self.planes])
        energy += 20*np.sum(residual**2)
        g += 20*self.accumulate(self.planes.ravel(), residual.reshape(-1, 3))
        internal = plane_residual(x[self.planes[:, :5]])
        energy += 100*np.sum(internal**2)
        g += 100*self.accumulate(self.planes[:, :5].ravel(), internal.reshape(-1, 3))
        v = x[self.a] - x[self.b]
        r = norms(v)
        offset = r-self.length
        energy += np.sum(self.weight*offset**2)
        f = v * (self.weight*offset/np.maximum(r, 1e-12))[:, None]
        g += self.accumulate(self.a, f) - self.accumulate(self.b, f)
        i, j, limit, v, r = self.neighbors(x)
        mask = r < limit
        offset = r[mask]-limit[mask]
        energy += repulsion*np.sum(offset**2)
        f = v[mask]*(repulsion*offset/np.maximum(r[mask], 1e-12))[:, None]
        g += self.accumulate(i[mask], f) - self.accumulate(j[mask], f)
        return .5*energy, g.ravel()

    def run(self, iterations=400):
        x = self.model.initial.ravel()
        stages = []
        for repulsion, tether, steps in [(1., 4., iterations//4), (6., 1.8, iterations//4),
                                         (16., 1.0, iterations-2*(iterations//4))]:
            result = minimize(self.objective, x, args=(repulsion, tether), method="L-BFGS-B",
                              jac=True, options={"maxiter": steps, "ftol": 1e-11, "gtol": 1e-5})
            if not np.all(np.isfinite(result.x)) or result.status not in (0, 1):
                raise RuntimeError(f"geometry fit failed: {result.message}")
            x = result.x
            stages.append(dict(iterations=result.nit, penalty=float(result.fun),
                               max_gradient=float(np.abs(result.jac).max()), stop=str(result.message)))
        return x.reshape(-1, 3), stages

    def quality(self, x):
        i, j, limit, _, distances = self.neighbors(x)
        m = self.model
        bond = norms(x[self.a]-x[self.b])[self.bond_mask]
        error = np.abs(bond-self.length[self.bond_mask])
        dev = norms(m.com(x)-m.cg)
        plane = plane_residual(x[np.vstack(list(m.rings.values()))])
        return dict(bead_rms_A=float(np.sqrt(np.mean(dev**2))), bead_max_A=float(dev.max()),
                    bond_max_error_A=float(error.max()), bond_rms_error_A=float(np.sqrt(np.mean(error**2))),
                    ring_max_out_of_plane_A=float(np.abs(norms(plane.reshape(-1, 3))).max()),
                    min_nonbonded_A=float(distances.min()), min_contact_ratio=float(np.min(distances/limit)),
                    severe_contacts=int(np.sum(distances < .7*limit)))
