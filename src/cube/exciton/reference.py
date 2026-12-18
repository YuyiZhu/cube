"""Eventual decay statistics for small networks, independent of the trajectory RNG."""

from collections import defaultdict
import math


def decay_reference(config):
    """Solve backward equations on sites reachable from the prepared excitation.

    For a reward accumulated at rate b, solve M x = b.  M is minus the
    transient generator, including the killing rates. A hop into an equivalent
    image affects displacement but cancels from M. Compute the variance via
    conditional variances, avoiding cancellation of two large raw moments.
    """
    try:
        import numpy as np
    except ImportError:
        return {"status": "skipped", "reason": "numpy_unavailable"}

    sites = {site.id: site for site in config.sites}
    outgoing = defaultdict(list)
    for hop in config.hops:
        if hop.rate_s_1 > 0:
            outgoing[hop.source].append(hop)
    index = {config.initial_site: 0}
    queue = [config.initial_site]
    for source in queue:
        for hop in outgoing[source]:
            if hop.target not in index:
                if len(queue) >= 128:
                    return {"status": "skipped", "reason": "more_than_128_reachable_sites"}
                index[hop.target] = len(queue)
                queue.append(hop.target)

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _moments(np, sites, index, outgoing)
    except (np.linalg.LinAlgError, ArithmeticError, ValueError):
        return {"status": "skipped", "reason": "singular_or_unreliable_solution"}


def _moments(np, sites, index, outgoing):
    n = len(index)
    matrix = np.zeros((n, n))
    # RHS columns give three decay probabilities, mean lifetime and 3D drift.
    rhs = np.zeros((n, 7))
    for source, i in index.items():
        site = sites[source]
        rhs[i, :4] = site.radiative_s_1, site.nonradiative_s_1, site.quenching_s_1, 1
        matrix[i, i] = math.fsum(rhs[i, :3])
        for hop in outgoing[source]:
            j = index[hop.target]
            if i != j:
                matrix[i, i] += hop.rate_s_1
                matrix[i, j] -= hop.rate_s_1
        for axis in range(3):
            rhs[i, 4 + axis] = math.fsum(
                h.rate_s_1 * h.displacement_angstrom[axis] for h in outgoing[source]
            )

    # Scale rows independently, so differences in local timescales alone
    # don't cause a rejection. Lossless closed classes make M singular.
    scale = matrix.diagonal().copy()
    if np.any(scale <= 0):
        raise ValueError("reachable absorbing site without decay")
    matrix /= scale[:, None]
    if not np.linalg.cond(matrix) < 1e10:
        raise ValueError("ill-conditioned generator")
    solution = np.linalg.solve(matrix, rhs / scale[:, None])
    if (not np.isfinite(solution).all() or np.any(solution[:, 3] <= 0)
            or np.any(solution[:, :3] < -1e-10)
            or not np.allclose(solution[:, :3].sum(axis=1), 1, atol=1e-8, rtol=0)):
        raise ValueError("invalid lifetime or branching fractions")
    mean = solution[:, 4:]
    noise = np.empty(n)
    for source, i in index.items():
        noise[i] = rhs[i, :3].sum() * (mean[i] @ mean[i])
        for hop in outgoing[source]:
            delta = (mean[index[hop.target]] - mean[i]) + hop.displacement_angstrom
            noise[i] += hop.rate_s_1 * (delta @ delta)
    variance = np.linalg.solve(matrix, noise / scale)
    if not np.isfinite(variance).all() or np.any(variance < 0):
        raise ValueError("invalid displacement variance")
    rms = math.sqrt(variance[0] + mean[0] @ mean[0])
    if not math.isfinite(rms):
        raise ValueError("nonfinite rms")
    channels = ("radiative", "nonradiative", "quenching")
    return {
        "status": "solved",
        "scope": "eventual_decay",
        "reachable_sites": n,
        "yields": dict(zip(channels, solution[0, :3].clip(0, 1).tolist())),
        "mean_lifetime_s": float(solution[0, 3]),
        "mean_displacement_angstrom": mean[0].tolist(),
        "decay_rms_angstrom": rms,
    }
