"""Guarded GEDIIS steps for geomeTRIC ground-state TRIC minimizations.

Energy interpolation and mixed-gradient correction after Li & Frisch,
JCTC 2, 835 (2006), https://doi.org/10.1021/ct050275a. geomeTRIC retains
control of the trust region, acceptance, BFGS updates and convergence.
"""
from collections import deque
from itertools import combinations
import tempfile

import numpy as np
from geometric.errors import GeomOptNotConvergedError
from geometric.internal import DelocalizedInternalCoordinates
from geometric.optimize import Optimizer
from geometric.params import OptParams
from pyscf import lib
from pyscf.geomopt.geometric_solver import PySCFEngine
from scipy.linalg import cho_factor, cho_solve

from cube.quantum.cli import _write_result


def coefficients(energies, displacements, gradients):
    """Minimize c·E - c·B·c/2 on the unit simplex over at most eight points.

    B_ij = (q_i-q_j)·(g_i-g_j). A global minimum on a simplex is stationary
    on its smallest containing face. Singular stationary faces attain the
    same minimum on their boundary, so testing all faces also handles
    coincident points and indefinite curvature without an iterative solver.
    """
    e = np.asarray(energies, dtype=float)
    q, g = np.asarray(displacements, dtype=float), np.asarray(gradients, dtype=float)
    n = len(e)
    if not 1 <= n <= 8 or e.shape != (n,) or q.ndim != 2 or q.shape != g.shape or len(q) != n:
        raise ValueError('invalid GEDIIS history')
    b = np.einsum('ijk,ijk->ij', q[:, None] - q, g[:, None] - g)
    if not np.isfinite(e).all() or not np.isfinite(b).all():
        raise ValueError('non-finite GEDIIS history')
    # Remove the large absolute electronic energy and scale the KKT system.
    e = e - e.min()
    scale = max(e.max(), np.abs(b).max(), 1.e-30)
    e, b = e / scale, b / scale
    best = np.zeros(n)
    best[np.flatnonzero(e == 0)[-1]] = 1.
    value = 0.
    for size in range(2, n + 1):
        kkt = np.ones((size + 1, size + 1))
        kkt[-1, -1] = 0.
        for face in combinations(range(n), size):
            idx = list(face)
            kkt[:-1, :-1] = b[np.ix_(idx, idx)]
            try:
                c = np.linalg.solve(kkt, np.append(e[idx], 1.))[:-1]
            except np.linalg.LinAlgError:
                continue
            if not np.isfinite(c).all() or c.min() <= 0. or abs(c.sum() - 1.) > 1.e-8:
                continue
            c /= c.sum()
            trial = c @ e[idx] - .5 * (c @ kkt[:-1, :-1] @ c)
            if trial < value - 1.e-13:
                best.fill(0.)
                best[idx] = c
                value = trial
    return best


class GEDIISOptimizer(Optimizer):
    """One independent accepted-point history per surface and relaxation."""

    def __init__(self, *args, history, **kwargs):
        self.history = deque(maxlen=history)
        self.steps = []
        super().__init__(*args, **kwargs)

    def rebuild_hessian(self):
        # A rotated/redefined coordinate basis invalidates stored IC gradients.
        self.history.clear()
        super().rebuild_hessian()

    def optimize_step(self):
        native = super().optimize_step()
        if native is None:  # geomeTRIC requested a coordinate rebuild and retry
            self.history.clear()
            return None
        info = dict(iteration=int(self.Iteration), trust_angstrom=float(self.trust), method='bfgs')
        self.steps.append(info)
        self.history.append((self.X.copy(), float(self.E), self.G.copy().ravel()))
        if len(self.history) < 2 or not isinstance(self.IC, DelocalizedInternalCoordinates):
            info['reason'] = 'no_tric_history'
            return native
        try:
            mixed = self._candidate(native, info)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            # A bad interpolation must never replace a valid native step.
            self.history.clear()
            info['reason'] = 'numerical_fallback'
            return native
        if mixed is None:
            return native
        info['method'] = 'gediis'
        return mixed

    def _candidate(self, native, info):
        # Express old TRIC coordinates relative to the current point. calcDiff
        # handles torsion wrapping and rotations; raw angle subtraction does not.
        xyz, energies, gradients = zip(*self.history)
        q = np.array([self.IC.calcDiff(x, self.X).ravel() for x in xyz])
        c = coefficients(energies, q, gradients)
        info['weights'] = c.tolist()
        if np.count_nonzero(c > 1.e-10) < 2:
            info['reason'] = 'vertex'
            return None
        # BFGS uses actual successive gradients, never the interpolated ones.
        # Skip rather than invert an indefinite Hessian. Native geomeTRIC
        # already handles level shifts and trust-radius truncation.
        correction = cho_solve(cho_factor(self.H), c @ gradients)
        dy = c @ q - correction
        if not np.isfinite(dy).all() or np.linalg.norm(dy - native) <= 1.e-7 * max(np.linalg.norm(native), 1.e-8):
            info['reason'] = 'no_change'
            return None
        slope = self.G @ dy
        predicted = slope + .5 * (dy @ self.H @ dy)
        reference = self.G @ native + .5 * (native @ self.H @ native)
        if slope >= 0. or predicted >= min(0., .5 * reference):
            info['reason'] = 'insufficient_descent'
            return None
        size = self.get_cartesian_norm(dy)
        if self.IC.bork or not np.isfinite(size) or size > self.trust:
            info['reason'] = 'backtransform_or_trust'
            return None
        info['predicted_delta_hartree'] = float(predicted)
        info['step_angstrom'] = float(size)
        return dy

    def evaluateStep(self):
        trial = self.X.copy()
        self.steps[-1]['actual_delta_hartree'] = float(self.E - self.Eprev)
        super().evaluateStep()
        accepted = np.array_equal(self.X, trial)
        self.steps[-1]['accepted'] = accepted
        if not accepted:
            # Do not reuse the rejected point or repeat the same interpolation.
            self.history.clear()


class Driver:
    """PySCF bridge, scoped to one optimized state, without global patching."""

    def __init__(self, history, path):
        self.history = history
        self.path = path
        self.runs = {}

    def relax(self, method, tag, maxsteps, **kwargs):
        scanner = method.nuc_grad_method().as_scanner()
        engine = PySCFEngine(scanner)
        engine.mol = scanner.mol.copy()
        engine.assert_convergence = True
        params = OptParams(maxiter=maxsteps, **kwargs)
        ic = DelocalizedInternalCoordinates(engine.M, build=True, connect=False, addcart=False)
        x = engine.M.xyzs[0].ravel() * (1. / lib.param.BOHR)
        with tempfile.TemporaryDirectory(dir=lib.param.TMPDIR) as tmp:
            solver = GEDIISOptimizer(x, engine.M, ic, engine, tmp, params, history=self.history)
            self.runs[tag] = dict(steps=solver.steps, initial_hessian='provided' if 'hess_data' in kwargs
                                  else 'default', maxsteps=maxsteps, subfrctor=params.subfrctor, converged=False)
            try:
                solver.optimizeGeometry()
                if not np.allclose(engine.mol.atom_coords().ravel(), solver.X, rtol=0, atol=1.e-8):
                    raise RuntimeError('GEDIIS final geometry differs from the last evaluated structure')
                self.runs[tag]['converged'] = True
            except GeomOptNotConvergedError:
                return False, engine.mol
            finally:
                _write_result(self.path, self.runs)
        return True, engine.mol

    def summary(self):
        steps = [step for run in self.runs.values() for step in run['steps']]
        mixed = [step for step in steps if step['method'] == 'gediis']
        return dict(history=self.history, report=self.path.name, steps=len(steps), mixed_steps=len(mixed),
                    accepted_mixed_steps=sum(s['accepted'] for s in mixed),
                    rejected_steps=sum(not s['accepted'] for s in steps))
