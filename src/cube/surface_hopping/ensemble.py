"""Common-time fragment statistics over independent FSSH trajectories."""
import csv

import numpy as np

from .control import sha256


SERIES = 'fragment_ensemble.csv'
DIAGNOSTICS = 'fragment_diagnostics.csv'
FS_PER_AU = 0.02418884326586


class FragmentEnsemble:
    """Online mean and sample SEM. Memory scales with saved steps, not paths."""

    def __init__(self, config, names, roots, *, charge=None, site_centers=None):
        self.names = tuple(names)
        self.charge = charge  # None for site probabilities, including neutral excitations.
        self.origin = config.fragment_site
        self.distances2 = None
        if self.origin is not None:
            centers = np.asarray(config.coordinates).reshape(-1, 3) if site_centers is None else site_centers
            relative = centers - centers[self.names.index(self.origin)]
            self.distances2 = np.sum(relative**2, axis=1)
        self.stride = config.stride
        self.steps = [*range(0, config.steps, self.stride), config.steps]
        self.trajectories = config.trajectories
        size = len(self.steps)
        self.count = np.zeros(size, dtype=np.int64)
        self.times = np.zeros(size)
        # Two extra coordinates store per-path participation ratio and MSD.
        self.mean = np.zeros((size, len(self.names) + 2))
        self.m2 = np.zeros_like(self.mean)
        self.active = np.zeros((size, roots), dtype=np.int64)
        self.adiabatic = np.zeros_like(self.active, dtype=float)
        self.errors = np.zeros((size, 3))
        self.hops = np.zeros((size, 2), dtype=np.int64)

    def hop(self, step, kind):
        # Assign even unsaved hops to the interval ending at the next sample.
        index = (step + self.stride - 1) // self.stride
        self.hops[index, 0 if kind == 'accepted' else 1] += 1

    def observe(self, row, energy0):
        i = (row['step'] + self.stride - 1) // self.stride
        if self.steps[i] != row['step'] or self.count[i] != row['trajectory']:
            raise ValueError('duplicate or misaligned fragment ensemble sample')
        if self.count[i] and self.times[i] != row['time_au']:
            raise ValueError('fragment trajectories have different observation times')
        self.times[i] = row['time_au']
        values = np.zeros(self.mean.shape[1])
        if self.charge is None:
            values[:-2] = row['diabatic_populations']
            values[-2] = row['diabatic_ipr']
            if self.distances2 is not None:
                values[-1] = values[:-2] @ self.distances2
            expected = 1.
        else:
            values[:-2] = [row['fragment_net_charges_e'][name] for name in self.names]
            expected = self.charge
        self.count[i] += 1
        # Welford updates retain the fluctuations of nearly identical paths.
        delta = values - self.mean[i]
        self.mean[i] += delta / self.count[i]
        self.m2[i] += delta * (values - self.mean[i])
        self.active[i, row['active_state']] += 1
        self.adiabatic[i] += row['adiabatic_populations']
        self.errors[i] = np.maximum(self.errors[i], [
            abs(row['energy_hartree'] - energy0), abs(sum(row['adiabatic_populations']) - 1.),
            abs(values[:-2].sum() - expected)])

    def write(self, directory):
        n = self.trajectories
        if not np.all(self.count == n):
            raise RuntimeError('incomplete fragment ensemble')
        if not all(np.isfinite(a).all() for a in (self.mean, self.m2, self.errors, self.adiabatic, self.times)):
            raise ValueError('non-finite fragment ensemble diagnostics')
        # Standard errors belong to the per-path observable, not a nonlinear
        # function of the averaged populations. One path has no sample SEM.
        sem = np.sqrt(self.m2 / n / (n-1)) if n > 1 else None
        tv = .5 * np.sum(abs(self.active - self.adiabatic), axis=1) / n
        hops = self.hops.cumsum(axis=0)
        series, diagnostics = directory/SERIES, directory/DIAGNOSTICS
        with series.open('x', newline='', encoding='utf-8') as a, diagnostics.open('x', newline='', encoding='utf-8') as b:
            fragments, checks = csv.writer(a), csv.writer(b)
            prefix = ['step', 'time_au', 'time_fs', 'trajectories']
            fragments.writerow([*prefix, 'fragment', 'population', 'population_sem', 'net_charge_e', 'net_charge_sem_e'])
            checks.writerow([*prefix, 'mean_participation_ratio', 'mean_participation_ratio_sem',
                             'mean_squared_displacement_bohr2', 'mean_squared_displacement_sem_bohr2',
                             'active_population_tv', 'max_energy_drift_hartree', 'max_norm_error',
                             'max_population_sum_error', 'max_charge_sum_error_e', 'accepted_hops', 'frustrated_hops'])
            for i, step in enumerate(self.steps):
                stamp = [step, self.times[i], self.times[i] * FS_PER_AU, n]
                def pair(j):
                    return self.mean[i, j], sem[i, j] if sem is not None else None
                for j, name in enumerate(self.names):
                    p, q = (pair(j), (None, None)) if self.charge is None else ((None, None), pair(j))
                    fragments.writerow([*stamp, name, *p, *q])
                pr = pair(-2) if self.charge is None else (None, None)
                msd = pair(-1) if self.distances2 is not None else (None, None)
                balance = (self.errors[i, 2], None) if self.charge is None else (None, self.errors[i, 2])
                checks.writerow([*stamp, *pr, *msd, tv[i], *self.errors[i, :2], *balance, *hops[i]])
        return dict(series=SERIES, diagnostics=DIAGNOSTICS, series_sha256=sha256(series),
                    diagnostics_sha256=sha256(diagnostics), time_points=len(self.steps),
                    fragments=list(self.names), trajectories=n,
                    observable='site_population' if self.charge is None else 'lowdin_net_charge_e',
                    msd_origin=self.origin, msd_centers='initial_geometry' if self.origin is not None else None,
                    sem='sample standard deviation / sqrt(trajectories); undefined for one trajectory',
                    max_active_population_tv=float(tv.max()))
