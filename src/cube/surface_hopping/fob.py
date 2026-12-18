"""Atomistic fragment-orbital surface hopping, atomic units.

Spencer, Gajdos and Blumberger, JCP 145, 064102 (2016), esp. Eqs. 8,
29–33 and 37–44. Equal-exponent Slater 2p overlap and analytic derivatives
including the moving local axes, FO normalization and Löwdin connection.
"""
from dataclasses import dataclass

import numpy as np


def slater_2p(r, left, right, xp=np):
    """Pair overlaps and derivatives w.r.t. dimensionless ket minus bra and ket axis.

    The normalized AO is sqrt(zeta**5/pi) (n . x) exp(-zeta |x|).
    r = zeta*(R_right-R_left). Polynomial form is regular at r=0.
    """
    x = xp.linalg.norm(r, axis=-1)
    exp = xp.exp(-x)
    pi = exp*(1 + x + x*x*(6+x)/15)
    b = -exp*(3 + 3*x + x*x)/15
    db_over_x = exp*(1+x)/15
    uv = xp.sum(left*right, axis=-1)
    u = xp.sum(r*left, axis=-1)
    v = xp.sum(r*right, axis=-1)
    s = pi*uv + b*u*v
    dr = ((b*uv + db_over_x*u*v)[..., None]*r
          + b[..., None]*(left*v[..., None] + right*u[..., None]))
    dn = pi[..., None]*left + (b*u)[..., None]*r
    return s, dr, dn


@dataclass
class Orbitals:
    centers: np.ndarray
    normals: np.ndarray
    # Columns expand orthogonal site states in the moving 2p basis.
    expansion: np.ndarray


def lowdin(s, ket):
    """Return X=S^-1/2 and <phi|d phi> for phi=FO X, with ket=<FO|d FO>."""
    eig, u = np.linalg.eigh(s)
    if eig[0] <= 1e-8:
        raise ValueError('linearly dependent fragment orbitals')
    roots = np.sqrt(eig)
    x = (u/roots) @ u.T
    ds = ket + ket.swapaxes(0, 1)
    # Frechet derivative with the coincident-eigenvalue limit built in.
    a, b = roots[:, None], roots[None, :]
    ds_eigen = np.einsum('ai,abk,bj->ijk', u, ds, u, optimize=True)
    dx_eigen = -ds_eigen/(a*b*(a+b))[..., None]
    # X T X + S^1/2 dX
    connection = np.einsum('ai,abk,bj->ijk', x, ket, x, optimize=True)
    connection += np.einsum('ai,ijk,bj->abk', u*roots, dx_eigen, u, optimize=True)
    if not np.allclose(connection, -connection.swapaxes(0, 1), atol=1e-9, rtol=0):
        raise ValueError('unstable moving orbital connection')
    return x, .5*(connection - connection.swapaxes(0, 1))


class FOBModel:
    def __init__(self, params):
        self.params = params
        self.n = len(params.names)
        self.owners = np.array(params.owners)
        mass = np.asarray(params.masses)[::3]
        self.weights = mass/mass.sum()
        self.a, self.b, self.c, coeff = map(np.array, zip(*params.orbitals))
        self.site = self.owners[self.a]
        self.coeff = coeff
        self.expansion = np.eye(self.n)[self.site]*coeff[:, None]
        self.i, self.j, self.k, neutral, charged = map(np.array, zip(*params.springs))
        self.rest = np.where(self.owners[self.i] == np.arange(self.n)[:, None], charged, neutral)
        if params.nonbonded:
            i, j = np.triu_indices(len(self.owners), 1)
            mask = self.owners[i] != self.owners[j]
            self.ii, self.jj = i[mask], j[mask]
            sigma, epsilon, q0, qc = np.asarray(params.nonbonded).T
            self.sigma = .5*(sigma[self.ii]+sigma[self.jj])
            self.epsilon = np.sqrt(epsilon[self.ii]*epsilon[self.jj])
            charges = np.where(self.owners == np.arange(self.n)[:, None], qc, q0)
            self.products = charges[:, self.ii]*charges[:, self.jj]

    def centers(self, q):
        xyz = np.asarray(q).reshape(-1, 3)
        return np.array([np.average(xyz[self.owners == i], axis=0, weights=self.weights[self.owners == i])
                         for i in range(self.n)])

    def _sites(self, xyz):
        """All neutral springs except the occupied fragment's displaced minima."""
        energy = np.array(self.params.offsets, dtype=float)
        grad = np.zeros((self.n, *xyz.shape))
        def accumulate(i, j, pair_potential):
            delta = xyz[i] - xyz[j]
            d = np.linalg.norm(delta, axis=1)
            if np.any(d < 1e-8):
                raise ValueError('coincident force-field atoms')
            e, de = pair_potential(d)
            energy[:] += e.sum(axis=1)
            g = (de/d)[..., None]*delta
            np.add.at(grad, (slice(None), i), g)
            np.add.at(grad, (slice(None), j), -g)

        def elastic(d):
            displacement = d - self.rest
            return .5*self.k*displacement**2, self.k*displacement

        def nonbonded(d):
            t = (self.sigma/d)**6
            electrostatic = self.products/d
            return (4*self.epsilon*t*(t-1)+electrostatic,
                    (24*self.epsilon*t*(1-2*t)-electrostatic)/d)

        accumulate(self.i, self.j, elastic)
        if self.params.nonbonded:
            accumulate(self.ii, self.jj, nonbonded)
        return energy, grad.reshape(self.n, -1)

    def _orbitals(self, xyz):
        # Work in the nuclear COM frame so rigid translation cannot cause hops.
        centers = xyz[self.a] - self.weights @ xyz
        u, v = xyz[self.b]-xyz[self.a], xyz[self.c]-xyz[self.a]
        cross = np.cross(u, v)
        lengths = np.linalg.norm(cross, axis=1)
        if np.any(lengths <= 1e-8*np.linalg.norm(u, axis=1)*np.linalg.norm(v, axis=1)):
            raise ValueError('collinear pi anchors during propagation')
        normals = cross/lengths[:, None]
        zeta = self.params.zeta
        pair, dr, dn = slater_2p(zeta*(centers[None,:,:]-centers[:,None,:]),
                                 normals[:,None,:], normals[None,:,:])
        w = self.expansion
        raw = w.T @ pair @ w
        if np.any(raw.diagonal() < 1e-14):
            raise ValueError('vanishing fragment orbital norm')
        norm = np.sqrt(raw.diagonal())
        s = raw / np.outer(norm, norm)
        # First contract bra coefficients. Each ket axis contributes derivatives
        # on the center and both anchors, including the normalization of u x v.
        def contract(array):
            return np.einsum('if,ijc->fjc', w, array)*self.coeff[None,:,None]
        dg = contract(dn)
        dg = (dg - normals*np.sum(normals*dg, axis=2, keepdims=True))/lengths[:,None]
        gb, gc = np.cross(v, dg), np.cross(dg, u)
        ga = zeta*contract(dr)-gb-gc
        t = np.zeros((self.n, self.n, *xyz.shape))
        for idx, g in ((self.a, ga), (self.b, gb), (self.c, gc)):
            np.add.at(t, (slice(None), self.site, idx), g)
        t -= t.sum(axis=2, keepdims=True)*self.weights[:,None]
        t = t.reshape(self.n, self.n, -1)/np.outer(norm,norm)[...,None]
        diag = np.arange(self.n)
        t -= s[...,None]*t[diag,diag][None,:,:]
        x, connection = lowdin(s, t)
        return s, t+t.swapaxes(0,1), connection, Orbitals(centers, normals, (w/norm) @ x)

    def cross_overlap(self, left, right):
        r = self.params.zeta*(right.centers[None,:,:]-left.centers[:,None,:])
        pair, _, _ = slater_2p(r, left.normals[:,None,:], right.normals[None,:,:])
        return left.expansion.T @ pair @ right.expansion

    def evaluate_moving(self, q, previous):
        if np.iscomplexobj(q) or np.shape(q) != (len(self.params.masses),) or not np.isfinite(q).all():
            raise ValueError('FOB-SH requires finite Cartesian atom coordinates')
        xyz = np.asarray(q, dtype=float).reshape(-1,3)
        s, ds, connection, orbitals = self._orbitals(xyz)
        energy, gradient = self._sites(xyz)
        # C*S is already the coupling in the orthogonal site Hamiltonian.
        h, dh = self.params.scale*s, self.params.scale*ds
        diagonal = np.arange(self.n)
        h[diagonal, diagonal] = energy
        dh[diagonal, diagonal] = gradient
        overlap = None if previous is None else self.cross_overlap(previous.wavefunctions, orbitals)
        info = dict(site_overlap=s.tolist(), site_hamiltonian_hartree=h.tolist(),
                    max_site_connection_per_bohr=float(np.max(abs(connection))),
                    centers_bohr=self.centers(q).tolist())
        return h, dh, connection, overlap, orbitals, info
