"""Stationary transport of a periodic, possibly nonreversible Marcus graph."""
import numpy as np


def _stationary_factor(anchored):
    """Reject an unresolved bottleneck even when local balance residuals are small."""
    from scipy.sparse.linalg import splu

    try:
        factor = splu(anchored)
    except RuntimeError as exc:
        raise ValueError('ill-conditioned stationary system: factorization failed') from exc
    # A = I - P_free for the chain killed on hitting the anchor. Thus
    # A^-1 = sum_k P_free^k is nonnegative, so its infinity norm is the
    # largest row sum. One solve suffices, with no dense inverse or SVD.
    row_sums = factor.solve(np.ones(anchored.shape[0]))
    condition = abs(anchored).sum(axis=1).max() * row_sums.max()
    if np.any(row_sums <= 0) or not np.isfinite(condition) or condition > 1e14:
        raise ValueError('ill-conditioned stationary system: cannot resolve rate network in double precision')
    return factor


def stationary_response(sites, edges, rows, kt, rank, *, diffusion=True):
    """Differentiate stationary drift with respect to field at fixed J and lambda.

    Q chi = v - b, b_i = sum_j k_ij d_ij. Differentiating pi Q = 0 gives
    dv/dF = sum pi_i (dk_ij/dF) (d_ij + chi_j - chi_i).
    The tensor is z times the particle-drift derivative for charge z e, in cm²/(V s).
    """
    from scipy.sparse import coo_matrix, diags, eye

    source = np.array([e.source for e in edges], dtype=int)
    target = np.array([e.target for e in edges], dtype=int)
    rate = np.array([e.rate for e in edges], dtype=float)
    displacement = np.array([e.displacement for e in edges], dtype=float).reshape(-1, 3)
    local_drift = np.zeros((sites, 3))
    np.add.at(local_drift, source, rate[:, None] * displacement)
    pi = np.ones(sites)
    chi = np.zeros_like(local_drift)
    if sites > 1:
        # Self-image hops move the carrier but cancel from the site generator.
        moving = source != target
        hops = coo_matrix((rate[moving], (source[moving], target[moving])), shape=(sites, sites)).tocsr()
        escape = np.asarray(hops.sum(axis=1)).ravel()
        if np.any(escape <= 0):
            raise ValueError('stationary response requires a connected positive-rate graph')
        transition = diags(1 / escape) @ hops
        laplacian = (eye(sites) - transition).tocsc()
        anchor = int(np.argmax(np.asarray(transition.sum(axis=0)).ravel()))
        free = np.arange(sites) != anchor
        factor = _stationary_factor(laplacian[free][:, free])
        flux = np.ones(sites)
        flux[free] = factor.solve(-laplacian[anchor, free].toarray().ravel(), trans='T')
        # A small absolute LU error can overwhelm a rarely visited site's flux.
        # Refine the anchored system, testing balance at every site including the anchor.
        residual = transition.T @ flux - flux
        for _ in range(3):
            if np.all(flux > 0) and np.all(np.abs(residual) <= 1e-8 * flux):
                break
            flux[free] += factor.solve(residual[free], trans='T')
            residual = transition.T @ flux - flux
        if not np.isfinite(flux).all() or np.any(flux <= 0):
            raise ValueError('stationary solve lost positive weights; rate network is numerically ill-conditioned')
        if not np.all(np.abs(residual) <= 1e-8 * flux):
            raise ValueError('stationary jump flux does not balance at every site')
        log_pi = np.log(flux) - np.log(escape)
        pi = np.exp(log_pi - log_pi.max())
        pi /= pi.sum()
        if np.any(pi == 0):
            raise ValueError('stationary probabilities underflow in double precision')
    drift = pi @ local_drift
    mobility = np.zeros((3, 3))
    tensor = np.zeros((3, 3))
    if rank:
        if sites > 1:
            rhs = (local_drift - drift) / escape[:, None]
            chi[free] = factor.solve(rhs[free])
            residual = laplacian @ chi - rhs
            scale = max(np.max(abs(rhs)), np.max(abs(chi)), np.finfo(float).tiny)
            if np.max(abs(residual)) > 1e-8 * scale:
                raise ValueError('stationary drift corrector failed its residual check')
        corrected = displacement + chi[target] - chi[source]
        activity = pi[source] * rate
        # delta_g(F) = delta_g(0) - z F.d in eV. z^2 = 1 for either carrier.
        sensitivity = np.array([(1 + r['delta_g_ev'] / r['reorganization_ev']) / (2 * kt) for r in rows])
        mobility = 1e4 * (corrected.T * (activity * sensitivity)) @ displacement
        if diffusion:
            tensor = .5 * (corrected.T * activity) @ corrected
    else:
        drift = np.zeros(3)  # All lattice cycles close. Long-time transport vanishes.
    response = {'method': 'stationary_drift_field_derivative', 'tensor_cm2_Vs': mobility.tolist(),
                'drift_m_s': drift.tolist()}
    reference = {'status': 'completed', 'diffusion_tensor_m2_s': tensor.tolist(),
                 'stationary_distribution': pi.tolist(), 'drift_velocity_m_s': drift.tolist()} if diffusion else None
    return pi, response, reference
