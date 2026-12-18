"""Batched Hamiltonians. Leading index is trajectory, last derivative index is Cartesian."""
import numpy as np

from .fob import slater_2p


def transpose(a):
    return a.swapaxes(-1, -2)


def transform(u, dh):
    """U.T dH U without a four-index state contraction."""
    return (transpose(u)[:, None] @ dh.transpose(0, 3, 1, 2) @ u[:, None]).transpose(0, 2, 3, 1)


class Gather:
    """Deterministic segmented sum over repeated atom indices, also for CUDA float64."""
    def __init__(self, xp, indices, count):
        self.xp = xp
        self.order = xp.asarray(np.argsort(indices, kind='stable'))
        ends = np.bincount(indices, minlength=count).cumsum()
        self.ends = xp.asarray(np.r_[0,ends])

    def __call__(self, values):
        xp = self.xp
        prefix = xp.cumsum(values[..., self.order, :], axis=-2)
        zero = xp.zeros_like(prefix[..., :1, :])
        bounds = xp.concatenate((zero, prefix), axis=-2)[..., self.ends, :]
        return bounds[..., 1:, :] - bounds[..., :-1, :]


class MovingSites:
    def __init__(self, xp, model):
        self.xp, self.n, self.params = xp, model.n, model.params
        for name, value in vars(model).items():
            if isinstance(value, np.ndarray):
                setattr(self, name, xp.asarray(value))
        m = len(model.owners)
        self.offsets = xp.asarray(model.params.offsets)
        centers = np.eye(model.n)[model.owners].T * model.weights
        self.com = xp.asarray(centers / centers.sum(axis=1, keepdims=True))
        self.bonds = Gather(xp, np.r_[model.i, model.j], m)
        if model.params.nonbonded:
            self.inter = Gather(xp, np.r_[model.ii, model.jj], m)
        indices = np.concatenate([model.site*m+idx for idx in (model.a, model.b, model.c)])
        self.axis = Gather(xp, indices, model.n*m)

    def sites(self, xyz):
        xp = self.xp
        def distance(i, j):
            delta = xyz[:, i]-xyz[:, j]
            r = xp.linalg.norm(delta, axis=-1)
            if bool(xp.any(r < 1e-8)):
                raise ValueError('coincident force-field atoms')
            return r[:, None], (delta/r[..., None])[:, None]

        r, direction = distance(self.i, self.j)
        dr = r-self.rest
        energy = self.offsets + (.5*self.k*dr**2).sum(axis=2)
        g = (self.k*dr)[..., None]*direction
        grad = self.bonds(xp.concatenate((g, -g), axis=2))
        if self.params.nonbonded:
            r, direction = distance(self.ii, self.jj)
            t = (self.sigma/r)**6
            electrostatic = self.products/r
            energy += (4*self.epsilon*t*(t-1)+electrostatic).sum(axis=2)
            g = ((24*self.epsilon*t*(1-2*t)-electrostatic)/r)[..., None]*direction
            grad += self.inter(xp.concatenate((g, -g), axis=2))
        return energy, grad.reshape(len(xyz), self.n, -1)

    def lowdin(self, s, t):
        xp = self.xp
        eig, u = xp.linalg.eigh(s)
        if bool(xp.any(eig <= 1e-8)):
            raise ValueError('linearly dependent fragment orbitals')
        roots = xp.sqrt(eig)
        x = (u/roots[:, None]) @ transpose(u)
        ds = t + t.swapaxes(1,2)
        a, b = roots[:, :, None], roots[:, None, :]
        dx = -transform(u, ds)/(a*b*(a+b))[...,None]
        connection = transform(x,t)
        connection += transform(transpose(u), roots[:, :, None, None]*dx)
        if bool(xp.any(abs(connection+connection.swapaxes(1,2)) > 1e-9)):
            raise ValueError('unstable moving orbital connection')
        return x, ds, .5*(connection-connection.swapaxes(1,2))

    def __call__(self, q, previous):
        xp, n, size = self.xp, self.n, len(q)
        xyz = q.reshape(size, -1, 3)
        energy, gradient = self.sites(xyz)
        zeta = self.params.zeta
        centers = xyz[:,self.a] - self.weights[None,None,:] @ xyz
        u, v = xyz[:,self.b]-xyz[:,self.a], xyz[:,self.c]-xyz[:,self.a]
        cross = xp.cross(u,v)
        lengths = xp.linalg.norm(cross, axis=-1)
        if bool(xp.any(lengths <= 1e-8*xp.linalg.norm(u, axis=-1)*xp.linalg.norm(v, axis=-1))):
            raise ValueError('collinear pi anchors during propagation')
        normals = cross/lengths[...,None]
        pair, dr, dn = slater_2p(zeta*(centers[:,None]-centers[:,:,None]),
                                 normals[:,:,None], normals[:,None], xp)
        w = self.expansion
        raw = w.T @ pair @ w
        diag = xp.arange(n)
        norm2 = raw[:,diag,diag]
        if bool(xp.any(norm2 < 1e-14)):
            raise ValueError('vanishing fragment orbital norm')
        norm = xp.sqrt(norm2)
        denom = norm[:,None,:]*norm[:,:,None]
        s = raw/denom
        def contract(a):
            return (w.T @ a.reshape(size,len(w),-1)).reshape(size,n,-1,3)*self.coeff[:,None]
        dg = contract(dn)
        axes = normals[:,None]
        dg = (dg-axes*xp.sum(axes*dg,axis=-1,keepdims=True))/lengths[:,None,:,None]
        gb, gc = xp.cross(v[:,None],dg), xp.cross(dg,u[:,None])
        ga = zeta*contract(dr)-gb-gc
        t = self.axis(xp.concatenate((ga,gb,gc), axis=2)).reshape(size,n,n,-1,3)
        t -= t.sum(axis=3,keepdims=True)*self.weights[:,None]
        t = t.reshape(size,n,n,-1)/denom[...,None]
        t -= s[...,None]*t[:,diag,diag][:,None]
        x, ds, connection = self.lowdin(s,t)
        expansion = (w/norm[:,None,:]) @ x
        orbitals = centers, normals, expansion
        overlap = None
        if previous is not None:
            old_centers, old_normals, old_expansion = previous
            pair = slater_2p(zeta*(centers[:,None]-old_centers[:,:,None]),
                             old_normals[:,:,None], normals[:,None], xp)[0]
            overlap = transpose(old_expansion) @ pair @ expansion
        h, dh = self.params.scale*s, self.params.scale*ds
        h[:,diag,diag], dh[:,diag,diag] = energy, gradient
        info = dict(site_overlap=s, site_hamiltonian_hartree=h,
                    max_site_connection_per_bohr=abs(connection).reshape(size,-1).max(axis=1),
                    centers_bohr=self.com @ xyz)
        return h, dh, connection, overlap, orbitals, info


class FixedSites:
    def __init__(self, xp, model):
        self.xp, self.params = xp, model.parameters
        self.n = len(self.params.names)
        self.offsets = xp.asarray(self.params.energies)

    def __call__(self, q, previous):
        xp, n = self.xp, self.n
        h = xp.zeros((len(q),n,n))
        grad = xp.zeros((len(q),n,n,n,3))
        diag = xp.arange(n)
        h[:,diag,diag] = self.offsets
        xyz = q.reshape(-1,n,3)
        for edge in self.params.contacts:
            i,j = edge.i, edge.j
            delta = xyz[:,i] - xyz[:,j]
            r = xp.linalg.norm(delta, axis=1)
            if bool(xp.any(r == 0)):
                raise ValueError('coincident fragment centers')
            direction = delta/r[:,None]
            dr = r-edge.reference
            transfer = edge.coupling*xp.exp(-edge.decay*dr)
            h[:,i,j] = h[:,j,i] = transfer
            h[:,diag,diag] += (.5*edge.spring*dr**2)[:,None]
            g = (edge.spring*dr)[:,None,None]*direction[:,None,:]
            grad[:,diag,diag,i] += g
            grad[:,diag,diag,j] -= g
            g = -edge.decay*transfer[:,None]*direction
            grad[:,i,j,i] = grad[:,j,i,i] = g
            grad[:,i,j,j] = grad[:,j,i,j] = -g
            for site,slope in ((i,edge.slope_i),(j,edge.slope_j)):
                h[:,site,site] += slope*dr
                grad[:,site,site,i] += slope*direction
                grad[:,site,site,j] -= slope*direction
        return h, grad.reshape(len(q),n,n,-1), None, None, None, {}


def make_model(xp, kind, model):
    if kind == 'fob-sh':
        return MovingSites(xp, model)
    if kind == 'fragment-sites':
        return FixedSites(xp, model)
    if kind == 'lvc':
        h0, lin, k = map(xp.asarray,(model.h0,model.linear,model.harmonic))
        eye = xp.eye(len(h0))
        def lvc(q, previous):
            h = h0 + (q @ lin.reshape(-1,len(k)).T).reshape(len(q),len(h0),len(h0))
            h += .5*(k*q*q).sum(axis=1)[:,None,None]*eye
            dh = lin + eye[...,None]*(k*q)[:,None,None,:]
            return h, dh, None, None, None, {}
        return lvc
    if not kind.startswith('tully-'):
        raise ValueError('unsupported batched model')
    def tully(q, previous):
        x = q[:,0]
        zero = xp.zeros_like(x)
        if model.number == 1:
            a = -.01*xp.sign(x)*xp.expm1(-1.6*abs(x))
            da = .016*xp.exp(-1.6*abs(x))
            b = .005*xp.exp(-x*x)
            db, c, dc = -2*x*b, -a, -da
        elif model.number == 2:
            a = da = zero
            c = -.1*xp.exp(-.28*x*x)+.05
            dc = .056*x*xp.exp(-.28*x*x)
            b = .015*xp.exp(-.06*x*x)
            db = -.12*x*b
        else:
            a = zero+.0006
            c, da, dc = -a, zero, zero
            exp = xp.exp(-.9*abs(x))
            b, db = .1*xp.where(x<0,exp,2-exp), .09*exp
        def matrix(x,y,z):
            return xp.stack((x,y,y,z),axis=-1).reshape(-1,2,2)
        return matrix(a,b,c), matrix(da,db,dc)[...,None], None, None, None, {}
    return tully
