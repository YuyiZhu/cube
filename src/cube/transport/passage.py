"""Independent injection experiments on a static single-carrier graph."""
import csv
import math

import numpy as np

from .passage_reference import first_passage_reference


def _initial(ids, pi, mask, start):
    initial = np.zeros(len(ids))
    if start == 'outside':
        initial[~mask] = pi[~mask]
        initial /= math.fsum(initial)
    else:
        initial[ids.index(start[5:])] = 1.
    return initial


def _wilson(hits, n):
    """Pointwise binomial interval. Still informative for zero or n successes."""
    z = 1.959963984540054
    p = hits / n
    center = (hits + z*z / 2) / (n + z*z)
    radius = z * math.sqrt(hits * (1 - p) + z*z / 4) / (n + z*z)
    return [0. if not hits else center - radius, 1. if hits == n else center + radius]


def _curve(grid, samples, reference):
    n = len(samples['events'])
    time = samples['observed_time_s']
    # A hit at t counts at t. A run capped at t is known through t only.
    cumulative = np.searchsorted(np.sort(time[samples['hit']]), grid, side='right')
    unknown = np.searchsorted(np.sort(time[samples['capped']]), grid, side='left')
    exact = reference.get('cdf')
    for i, t in enumerate(grid):
        hits, missing = int(cumulative[i]), int(unknown[i])
        low, high = _wilson(hits, n) if not missing else (None, None)
        yield dict(time_s=float(t), hits=hits, unknown=missing,
                   probability=hits/n if not missing else None,
                   wilson95_low=low, wilson95_high=high,
                   fraction_min=hits/n, fraction_max=(hits+missing)/n,
                   reference_probability=exact[i] if exact is not None else None)


def _summary(ids, mask, samples, duration):
    times = samples['observed_time_s']
    hit, capped = samples['hit'], samples['capped']
    n, hits, missing = len(hit), int(hit.sum()), int(capped.sum())
    if (np.any(mask[samples['initial_site']]) or np.any(hit & capped)
            or not np.isfinite(times).all() or np.any(times < 0) or np.any(times > duration)
            or np.any((times < duration) & ~(hit | capped))):
        raise RuntimeError('inconsistent first-capture paths')
    endpoint = np.bincount(samples['final_site'][hit], minlength=len(ids))
    # The event cap may preferentially remove paths with high jump activity.
    # Report identification bounds, without an independent-censoring assumption.
    restricted = float(times.mean())
    return dict(hits=hits, no_hit_by_deadline=n-hits-missing, capped=missing,
                probability=hits/n if not missing else None,
                wilson95=_wilson(hits, n) if not missing else None,
                fraction_bounds=[hits/n, (hits+missing)/n],
                restricted_mean_s=restricted if not missing else None,
                restricted_mean_bounds_s=[restricted, float(np.where(capped, duration, times).mean())],
                by_site={ids[i]: dict(hits=int(endpoint[i]),
                                      probability=int(endpoint[i])/n if not missing else None)
                         for i in np.flatnonzero(mask)})


def run_capture(ids, edges, pi, mask, settings, carrier, directory, sample):
    """Measure entry, keeping the production transport ensemble entirely separate."""
    mask = np.asarray(mask, dtype=bool)
    start = settings['capture-start']
    initial = _initial(ids, pi, mask, start)
    duration = settings.get('capture-duration', settings['duration'])
    n = settings['capture-trajectories']
    grid = np.linspace(0., duration, settings['samples'])
    # A self-image hop affects physical displacement but leaves the site unchanged.
    # Marginalizing it is exact for this first passage to a set of site IDs.
    channels = [e for e in edges if e.rate > 0 and e.source != e.target and not mask[e.source]]
    stream = carrier + ':first-capture'
    cfg = dict(settings, duration=duration, trajectories=n)
    samples = sample(len(ids), channels, initial, mask, cfg, stream)
    samples['hit'] = mask[samples['final_site']]
    sampled = _summary(ids, mask, samples, duration)
    reference = first_passage_reference(ids, channels, initial, mask, grid, settings['exact-max-sites'])
    curve, raw = (carrier + suffix for suffix in ('_first_capture.csv', '_first_capture.npz'))
    with (directory / curve).open('w', newline='') as output:
        rows = _curve(grid, samples, reference)
        first = next(rows)
        writer = csv.DictWriter(output, fieldnames=first)
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    np.savez_compressed(directory / raw, **samples)
    cdf = reference.pop('cdf', None)
    if cdf is not None:
        reference['probability'] = cdf[-1]
    return dict(status='partial' if sampled['capped'] else 'completed',
                reason='event_cap_reached' if sampled['capped'] else 'all_outcomes_observed_through_deadline',
                start=start, initial_probabilities=initial.tolist(), stream=stream,
                trajectories=n, duration_s=duration, sampled=sampled, reference=reference,
                curve=curve, samples=raw)
