"""First-hit law of a finite continuous-time jump graph with absorbing targets."""
import math

import numpy as np


def _mean_times(rates, escape):
    # Solve (I - P_transient) tau = 1/escape. The jump-chain scaling
    # separates disparate holding times from an unresolved escape route.
    n = len(escape)
    jump = rates / escape[:, None]
    system = np.eye(n) - jump[:, :n]
    rhs = np.column_stack((1 / escape, np.ones(n), jump[:, n:].sum(axis=1)))
    times, visits, absorption = np.linalg.solve(system, rhs).T
    # (I-P)^-1 is nonnegative. Its row sums are expected visit counts.
    condition = np.linalg.norm(system, np.inf) * visits.max()
    if (not np.isfinite(times).all() or np.any(times <= 0) or np.any(visits <= 0)
            or not math.isfinite(condition) or condition > 1e12
            or not np.allclose(absorption, 1., rtol=1e-9, atol=0.)):
        raise ArithmeticError('unreliable absorbing jump chain')
    return times


def _interval(rates, escape, dt, expm):
    # Row-vector convention. Target columns accumulate probability directly,
    # preserving rare hits that would be lost in 1 - survival. The last
    # column integrates survival in units of dt, without time quadrature.
    n, size = rates.shape
    block = np.zeros((size + 1, size + 1))
    block[:n, :size] = rates * dt
    block[np.arange(n), np.arange(n)] = -escape * dt
    block[:n, -1] = 1.
    # Keep the exponential small and restore stochastic row sums at each
    # doubling. A stiff unrelated row must not erase a slow decay mode.
    halvings = max(0, math.frexp(float(escape.max() * dt))[1] - 1)
    step = expm(np.ldexp(block, -halvings))
    for level in range(halvings + 1):
        if level:
            step[:n] = step[:n] @ step
        mass = step[:n, :-1].sum(axis=1)
        if (not np.isfinite(step[:n]).all() or np.any(step[:n] < 0)
                or not np.allclose(mass, 1., rtol=1e-10, atol=0.)):
            raise ArithmeticError('invalid matrix exponential')
        step[:n, :-1] /= mass[:, None]
    return step


def first_passage_reference(ids, edges, initial, mask, grid, max_sites):
    """Compute the first-hit CDF, infinite mean, restricted mean and target yields.

    Only the injected, reachable part of the free network contributes. A target
    is absorbing on first entry, regardless of any physical release channels.
    """
    if len(ids) > max_sites:
        return dict(status='skipped', reason='dense_reference_site_limit', max_sites=int(max_sites))
    try:
        from scipy.linalg import expm
    except ImportError:
        return dict(status='skipped', reason='scipy_unavailable')

    initial = np.asarray(initial, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    grid = np.asarray(grid, dtype=float)
    if (initial.shape != (len(ids),) or mask.shape != initial.shape or not mask.any()
            or np.any(initial < 0) or np.any(initial[mask]) or not np.isclose(initial.sum(), 1., rtol=1e-12, atol=0.)
            or grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all() or grid[-1] <= 0
            or not np.allclose(grid, np.linspace(0., grid[-1], len(grid)), rtol=1e-12, atol=0.)):
        raise ValueError('first passage needs normalized outside injection and a uniform grid from zero')

    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            hops = np.zeros((len(ids), len(ids)))
            for edge in edges:
                if edge.source != edge.target and not mask[edge.source]:
                    hops[edge.source, edge.target] += edge.rate
            reached = initial > 0
            todo = list(np.flatnonzero(reached))
            while todo:
                new = (hops[todo.pop()] > 0) & ~reached
                reached |= new
                todo.extend(np.flatnonzero(new & ~mask))
            free = np.flatnonzero(reached & ~mask)
            targets = np.flatnonzero(mask)
            rates = hops[np.ix_(free, np.r_[free, targets])]
            escape = rates.sum(axis=1)
            if np.any(escape <= 0) or not reached[targets].any():
                return dict(status='skipped', reason='nonabsorbing_class')

            times = _mean_times(rates, escape)
            dt = grid[-1] / (len(grid) - 1)
            step = _interval(rates, escape, dt, expm)
            n = len(free)
            state = np.zeros(len(step))
            state[:n] = initial[free] / initial[free].sum()
            mean = float(state[:n] @ times)
            cdf = np.zeros(len(grid))
            for i in range(1, len(grid)):
                state = state @ step
                cdf[i] = state[n:-1].sum()
            restricted = float(state[-1] * dt)
            # Strong Markov identity at T: E[hit] = E[min(hit,T)] +
            # the remaining mean weighted by the unabsorbed distribution.
            if (not math.isclose(state[:-1].sum(), 1., rel_tol=1e-9)
                    or not math.isclose(restricted + state[:n] @ times, mean, rel_tol=1e-9)
                    or not 0 < restricted <= grid[-1] * (1 + 1e-9)
                    or np.any(state[n:-1][reached[targets]] <= 0)):
                raise ArithmeticError('first-passage checks failed')
    except (ArithmeticError, np.linalg.LinAlgError):
        return dict(status='skipped', reason='ill_conditioned_first_passage_reference')

    hits = state[n:-1] / max(1., cdf[-1])
    return dict(status='completed', cdf=np.minimum(cdf, 1.).tolist(),
                mean_first_passage_s=mean, restricted_mean_s=min(restricted, mean, float(grid[-1])),
                by_site={ids[j]: float(p) for j, p in zip(targets, hits)})
