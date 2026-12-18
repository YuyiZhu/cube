"""Residence in an explicitly marked subset of an existing jump network."""
import math

import numpy as np

from .config import check_trap_sites


def _mean_sojourn(probability, outgoing_flux):
    # Occupation per visit in the stationary process, including internal hops.
    value = probability / outgoing_flux if outgoing_flux else None
    return value if value is not None and math.isfinite(value) else None


class TrapMonitor:
    """O(sites + trajectories) storage. Never alters rates, seeds or initial sites."""

    def __init__(self, ids, selected, trajectories):
        check_trap_sites(selected, ids)
        marked = set(selected)
        self.mask = tuple(site in marked for site in ids)
        self.sites = [site for site in ids if site in marked]
        self.times = np.zeros((trajectories, 2), dtype=np.float64)  # observed, trapped
        self.counts = np.zeros((trajectories, 4), dtype=np.int64)  # in, out, start, end

    def samples(self):
        return dict(observed_time_s=self.times[:, 0], trapped_time_s=self.times[:, 1],
                    captures=self.counts[:, 0], releases=self.counts[:, 1],
                    started_trapped=self.counts[:, 2], ended_trapped=self.counts[:, 3])

    def report(self, pi, edges, capped):
        mask = np.asarray(self.mask)
        occupied = math.fsum(pi[mask])
        mobile = math.fsum(pi[~mask])
        # At stationarity both boundary fluxes agree, even with internal currents.
        def flux(entering):
            return math.fsum(float(pi[e.source]) * e.rate for e in edges
                             if self.mask[e.target] == entering and self.mask[e.source] != entering)

        capture, release = flux(True), flux(False)
        if not math.isclose(capture, release, rel_tol=1e-7):
            raise ValueError('stationary trap entry and exit fluxes do not balance')
        stationary = dict(trapped_fraction=occupied, outside_fraction=mobile,
                          capture_flux_s_1=capture, release_flux_s_1=release,
                          mean_trapped_sojourn_s=_mean_sojourn(occupied, release),
                          mean_outside_sojourn_s=_mean_sojourn(mobile, capture))
        duration, residence = self.times.T
        captures, releases, initial, final = self.counts.T
        if (np.any(initial + captures - releases != final)
                or not np.isfinite(self.times).all() or np.any(duration <= 0)
                or np.any(residence < 0) or np.any(residence > duration * (1 + 1e-10))):
            raise RuntimeError('inconsistent KMC trap trajectory totals')
        observed = math.fsum(duration)
        trapped = math.fsum(residence)
        fractions = residence / duration
        # An event cap censors trajectories at different times. Publish the raw
        # counts and exposure but do not present a common-duration estimate.
        empirical = dict(observed_time_s=observed, trapped_time_s=trapped,
                         captures=int(captures.sum()), releases=int(releases.sum()),
                         started_trapped=int(initial.sum()), ended_trapped=int(final.sum()),
                         trajectories_with_capture=int(np.count_nonzero(captures)),
                         trajectories_with_release=int(np.count_nonzero(releases)),
                         capped_trajectories=len(capped), trapped_fraction=None,
                         trapped_fraction_sem=None, capture_flux_s_1=None, release_flux_s_1=None)
        if not capped:
            empirical.update(trapped_fraction=trapped / observed,
                             capture_flux_s_1=empirical['captures'] / observed,
                             release_flux_s_1=empirical['releases'] / observed)
            if len(duration) > 1:
                empirical['trapped_fraction_sem'] = float(fractions.std(ddof=1) / math.sqrt(len(duration)))
        sampling = ('event_cap_reached' if capped else
                    'both_directions_observed' if captures.any() and releases.any() else
                    'incomplete_exchange_sampling')
        return dict(site_ids=self.sites, stationary=stationary, sampled=empirical,
                    exchange_sampling=sampling)
