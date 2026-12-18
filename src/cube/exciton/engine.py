"""Direct SSA for independent excitons with competing terminal channels."""
from array import array
import csv
import math
import random

from cube.core import Engine


CHANNELS = ('radiative', 'nonradiative', 'quenching')


class _Moments:
    """Welford's update stored as sqrt(M2/n) to avoid squaring extreme values."""
    def __init__(self):
        self.n = 0
        self.mean = self.sd = 0.

    def add(self, value):
        self.n += 1
        delta = value - self.mean
        self.mean += delta / self.n
        self.sd = math.hypot(self.sd * math.sqrt((self.n - 1) / self.n),
                             delta * (math.sqrt(self.n - 1) / self.n))

    @property
    def sem(self):
        return self.sd / math.sqrt(self.n - 1) if self.n > 1 else None


def _distance_squared(xyz):
    distance = math.hypot(*xyz)
    squared = distance * distance
    if not math.isfinite(squared) or (distance and not squared):
        raise ValueError('exciton squared displacement exceeds floating-point range')
    return squared


class _Stream:
    def __init__(self, seed, index):
        self.rng = random.Random(f'cube-exciton:{seed}:{index}')

    def uniform(self):
        while True:
            value = self.rng.random()
            if value:
                return value


class _Exciton:
    def __init__(self, initial, outgoing, rates):
        self.site = initial
        self.outgoing = outgoing
        self.rates = rates
        self.xyz = (0., 0., 0.)
        self.decay = None

    def propensities(self):
        return self.rates[self.site]

    def fire(self, event):
        if event < len(CHANNELS):
            self.decay = CHANNELS[event]
        else:
            hop = self.outgoing[self.site][event - len(CHANNELS)]
            self.site = hop.target
            self.xyz = tuple(x + dx for x, dx in zip(self.xyz, hop.displacement_angstrom))

    def position(self):
        return self.xyz


class _Observations:
    """Accumulate survivor counts and squared displacements without storing paths."""
    def __init__(self, cfg):
        self.grid = array('d', (cfg.duration_s * (i / (cfg.samples - 1)) for i in range(cfg.samples)))
        self.alive = array('Q', [0]) * cfg.samples
        self.caps = array('Q', [0]) * cfg.samples
        self.msd = array('d', [0]) * cfg.samples

    def add(self, index, xyz, until):
        # The pre-event coordinate persists strictly before the event.
        if index < len(self.grid) and self.grid[index] < until:
            squared = _distance_squared(xyz)
            while index < len(self.grid) and self.grid[index] < until:
                self.alive[index] += 1
                self.msd[index] += (squared - self.msd[index]) / self.alive[index]
                index += 1
        return index

    def write(self, stream, n):
        writer = csv.writer(stream)
        writer.writerow(['time_s', 'survivors', 'unknown', 'survival', 'survival_min',
                         'survival_max', 'survivor_msd_angstrom2'])
        unknown = 0
        for t, alive, capped, msd in zip(self.grid, self.alive, self.caps, self.msd):
            unknown += capped
            writer.writerow([t, alive, unknown, None if unknown else alive / n,
                             alive / n, (alive + unknown) / n,
                             msd if alive and not unknown else None])


def simulate(config, trajectories, observations):
    outgoing = {s.id: [] for s in config.sites}
    for hop in config.hops:
        outgoing[hop.source].append(hop)
    rates = {s.id: (s.radiative_s_1, s.nonradiative_s_1, s.quenching_s_1,
                    *(hop.rate_s_1 for hop in outgoing[s.id])) for s in config.sites}
    writer = csv.writer(trajectories)
    writer.writerow(['trajectory', 'final_site', 'outcome', 'observed_time_s', 'events', 'hops',
                     'dx_angstrom', 'dy_angstrom', 'dz_angstrom'])
    curve = _Observations(config)
    counts = dict.fromkeys((*CHANNELS, 'time_limit', 'event_cap'), 0)
    lifetime, msd = _Moments(), _Moments()
    lower = upper = 0.
    total_hops = 0
    n, deadline = config.trajectories, config.duration_s
    for index in range(n):
        model = _Exciton(config.initial_site, outgoing, rates)
        engine = Engine(model, rng=_Stream(config.seed, index), compensated_clock=True)
        next_sample = 0
        while model.decay is None and engine.time < deadline and engine.steps < config.max_events:
            before = model.xyz
            engine.step(deadline)
            next_sample = curve.add(next_sample, before, engine.time)
        if model.decay is not None:
            outcome = model.decay
            lifetime.add(engine.time)
            msd.add(_distance_squared(model.xyz))
        else:
            # The final allowed hop may enter a lossless, immobile state.
            # In that case the entire tail is known without another event.
            if engine.time < deadline and not any(rates[model.site]):
                engine.step(deadline)
            # Include the post-hop state at the exact censoring instant.
            next_sample = curve.add(next_sample, model.xyz, math.nextafter(engine.time, math.inf))
            outcome = 'time_limit' if engine.time == deadline else 'event_cap'
            if outcome == 'event_cap':
                curve.caps[next_sample] += 1
        lower += (engine.time - lower) / (index + 1)
        upper_time = deadline if outcome == 'event_cap' else engine.time
        upper += (upper_time - upper) / (index + 1)
        counts[outcome] += 1
        hops = engine.steps - int(model.decay is not None)
        total_hops += hops
        writer.writerow([index, model.site, outcome, engine.time, engine.steps, hops, *model.xyz])

    curve.write(observations, n)
    capped = counts['event_cap']
    censored = capped + counts['time_limit']
    decays = n - censored
    fractions = {key: counts[key] / n for key in CHANNELS}
    rms = math.sqrt(msd.mean) if decays else None
    # Deadline censoring leaves the restricted mean identifiable. A step
    # cap hides even the remainder of the requested observation interval.
    return dict(trajectories=n, hops=total_hops, counts=counts, censored=censored,
                yields=None if censored else fractions,
                yield_bounds={key: [fractions[key], (counts[key] + censored) / n] for key in CHANNELS},
                yields_by_deadline=None if capped else fractions,
                mean_lifetime_s=None if censored else lifetime.mean,
                mean_lifetime_sem_s=None if censored else lifetime.sem,
                restricted_mean_lifetime_s=None if capped else lower,
                restricted_mean_bounds_s=[lower, upper],
                decay_msd_angstrom2=None if censored else msd.mean,
                decay_msd_sem_angstrom2=None if censored else msd.sem,
                decay_rms_angstrom=None if censored else rms,
                observed_decay_rms_angstrom=rms,
                observed_decay_mean_time_s=lifetime.mean if decays else None)
