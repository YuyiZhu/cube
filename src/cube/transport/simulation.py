"""Independent single-carrier trajectories observed at fixed physical times."""
import hashlib
import math
import random
import numpy as np
from cube import Engine
from cube.rates import KB


class OutgoingGraph:
    def __init__(self,adjacency,initial):
        self.adjacency=adjacency;self.site=initial;self.xyz=(0.,0.,0.)
    def propensities(self):return [edge.rate for _,edge in self.adjacency[self.site]]
    def fire(self,event):
        _,edge=self.adjacency[self.site][event]
        self.site=edge.target
        self.xyz=tuple(a+b for a,b in zip(self.xyz,edge.displacement))
    def state(self):return (self.site,)
    def position(self):return self.xyz


class IndependentRNG:
    """MT19937 with separately hashed seeds; uniform values strictly in (0,1)."""
    def __init__(self,seed):self.generator=random.Random(seed)
    def uniform(self):
        while True:
            value=self.generator.random()
            if value>0:return value


def trajectory_seed(seed,carrier,index,kind):
    return int.from_bytes(hashlib.sha256(f'{seed}:{carrier}:{index}:{kind}'.encode()).digest()[:8],'little')


def initial_cdf(initial):
    """Keep a rounding gap at the end of the CDF on a positive-weight site."""
    initial = np.asarray(initial, dtype=float)
    if (initial.ndim != 1 or not np.isfinite(initial).all() or np.any(initial < 0.)
            or not math.isclose(float(initial.sum()), 1., rel_tol=1e-12)):
        raise ValueError('initial distribution must be nonnegative and normalized')
    last = np.flatnonzero(initial)[-1]
    cdf = np.cumsum(initial[:last+1], dtype=float)
    np.minimum(cdf, 1., out=cdf)
    cdf[-1] = 1.
    return cdf


def _adjacency(sites, edges):
    adjacency=[[] for _ in range(sites)]
    for index,edge in enumerate(edges):
        if edge.rate>0:adjacency[edge.source].append((index,edge))
    return adjacency


def first_passage(sites, edges, initial, mask, settings, carrier):
    """Stop at the first marked site, the horizon or the event cap, in that order."""
    initial = np.asarray(initial, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if initial.shape != (sites,) or mask.shape != (sites,) or initial[mask].any():
        raise ValueError('first passage requires a valid initial distribution outside the traps')
    adjacency = _adjacency(sites, edges)
    cdf = initial_cdf(initial)
    n, duration = settings['trajectories'], settings['duration']
    starts = np.empty(n, dtype=np.int32)
    stops = np.empty_like(starts)
    times = np.empty(n)
    events = np.empty(n, dtype=np.int64)
    capped = np.empty(n, dtype=bool)
    for i in range(n):
        draw = IndependentRNG(trajectory_seed(settings['seed'], carrier, i, 'initial')).uniform()
        starts[i] = np.searchsorted(cdf, draw, side='right')
        model = OutgoingGraph(adjacency, int(starts[i]))
        rng = IndependentRNG(trajectory_seed(settings['seed'], carrier, i, 'events'))
        engine = Engine(model, rng=rng, compensated_clock=True)
        while engine.steps < settings['max-events'] and engine.time < duration and not mask[model.site]:
            if engine.step(duration) is None:
                break
        stops[i], times[i], events[i] = model.site, engine.time, engine.steps
        capped[i] = not mask[model.site] and engine.time < duration
    return dict(initial_site=starts, final_site=stops, observed_time_s=times, events=events, capped=capped)


def simulate(sites,edges,pi,settings,carrier,*,monitor=None):
    adjacency = _adjacency(sites, edges)
    grid=np.linspace(0,settings['duration'],settings['samples'])
    positions=np.zeros((settings['trajectories'],len(grid),3))
    traces=[];counts=[];capped=[]
    equilibrium = initial_cdf(pi)
    mask = monitor.mask if monitor is not None else None
    for trajectory in range(settings['trajectories']):
        seed=trajectory_seed(settings['seed'],carrier,trajectory,'events')
        draw=IndependentRNG(trajectory_seed(settings['seed'],carrier,trajectory,'initial')).uniform()
        initial=min(int(np.searchsorted(equilibrium,draw,side='right')),sites-1)
        model=OutgoingGraph(adjacency,initial)
        engine=Engine(model,rng=IndependentRNG(seed),compensated_clock=True)
        residence = remainder = 0.
        captures = releases = 0
        pointer=1
        trace=[{'step':0,'time_s':0.,'site':initial,'event':None,'displacement_m':[0.,0.,0.]}]
        while engine.time<settings['duration']:
            if engine.steps>=settings['max-events']:
                capped.append(trajectory);break
            before=model.position();old_site=model.site
            outgoing=adjacency[old_site]
            record=engine.step(settings['duration'])
            if mask is not None:
                # A short visit can start and finish at the same rounded timestamp.
                if mask[old_site]:
                    increment = engine.last_wait + remainder
                    updated = residence + increment
                    remainder = increment - (updated - residence)
                    residence = updated
                    if not mask[model.site]:
                        releases += 1
                elif mask[model.site]:
                    captures += 1
            # A waiting interval holds the PRE-event coordinate. No interpolation.
            while pointer<len(grid) and grid[pointer]<engine.time:
                positions[trajectory,pointer]=before;pointer+=1
            if trajectory<settings['trace-trajectories']:
                trace.append({'step':engine.steps,'time_s':engine.time,'site':model.site,
                              'event':None if record is None else outgoing[record.event][0],
                              'displacement_m':list(model.position())})
            if record is None:break
        if engine.time < settings['duration']:
            positions[trajectory,pointer:]=np.nan
        else:positions[trajectory,pointer:]=model.position()
        counts.append(engine.steps)
        if monitor is not None:
            monitor.times[trajectory] = engine.time, residence
            monitor.counts[trajectory] = captures, releases, mask[initial], mask[model.site]
        if trajectory<settings['trace-trajectories']:traces.append({'trajectory':trajectory,'initial_site':initial,'event_seed':seed,'records':trace})
        if (trajectory+1)%max(1,settings['trajectories']//8)==0:
            print(f'cube: {carrier} KMC {trajectory+1}/{settings["trajectories"]}',flush=True)
    return grid,positions,traces,counts,capped


def _fit(grid, covariance, start):
    """Half the least-squares slope and its linear weights on the time grid."""
    x = grid[start:] - grid[start]
    span = x[-1]
    if span <= 0:
        raise ValueError('fit window requires distinct observation times')
    x = x / span
    x -= x.mean()
    weights = (.5 / span) * x / (x @ x)
    # Subtract the intercept first so a plateau gives exactly zero.
    return np.einsum('t,tij->ij', weights, covariance[start:] - covariance[start]), weights


def _jackknife_sem(centered, weights, tensor):
    """Compute all leave-one-out slopes without recomputing trajectory means."""
    n = len(centered)
    # With residual r_i, C_{-i} - C = (C - n/(n-1) r_i r_i.T) / (n-2).
    # Fitting is linear and the mean of the leave-one-out slopes equals D.
    delta = np.einsum('t,nti,ntj->nij', weights, centered, centered)
    delta *= n / (n - 1)
    delta -= tensor
    delta /= n - 2
    return np.sqrt(((n - 1) / n) * np.einsum('nij,nij->ij', delta, delta))


def _relative_norm(difference, denominator):
    """Frobenius norm ratio, with undefined diagnostics represented by JSON null."""
    if not denominator:
        return None
    ratio = math.hypot(*difference.flat) / denominator
    return ratio if math.isfinite(ratio) else None


def analyze(grid, positions, temperature, fit_start, relative_target, rank, *,
            einstein=True, reference=None):
    n = len(positions)
    if n < 4:
        return {'status':'partial','reason':'at_least_four_trajectories_required_for_uncertainty'}
    # Remove the common drift before accumulating second moments. A shared
    # origin also keeps identical paths identical when the mean rounds off.
    centered = np.subtract(positions, positions[0], dtype=float)
    offset = centered.mean(axis=0)
    mean = positions[0] + offset
    centered -= offset
    covariance = np.einsum('nti,ntj->tij', centered, centered) / (n - 1)
    start = min(int((len(grid) - 1) * fit_start), len(grid) - 3)
    later_start = min(int((len(grid) - 1) * (.5 + .5 * fit_start)), len(grid) - 3)
    tensor, weights = _fit(grid, covariance, start)
    sem = _jackknife_sem(centered[:, start:], weights, tensor)
    norm = math.hypot(*tensor.flat)
    relative_uncertainty = _relative_norm(1.96 * sem, norm)
    window_change = None
    if later_start > start:
        later, _ = _fit(grid, covariance, later_start)
        window_change = _relative_norm(later - tensor, norm)
    compare = rank > 0 and reference is not None and reference['status'] == 'completed'
    reference_error = None
    if compare:
        exact = np.asarray(reference['diffusion_tensor_m2_s'])
        reference_error = _relative_norm(tensor - exact, math.hypot(*exact.flat))
    if not norm:
        reason = 'no_diffusion_signal'
    elif later_start == start:
        reason = 'insufficient_samples_for_late_window'
    elif compare and (reference_error is None or reference_error > relative_target):
        reason = 'reference_mismatch'
    elif (relative_uncertainty is None or relative_uncertainty > relative_target
          or window_change is None or window_change > relative_target
          or np.linalg.eigvalsh(tensor).min() < -3 * math.hypot(*sem.flat)):
        reason = 'increase_duration_or_trajectories'
    else:
        reason = 'within_requested_diagnostics'
    converged = reason == 'within_requested_diagnostics'
    result = {'status':'completed' if converged else 'partial','reason':reason,
            'diffusion_tensor_m2_s':tensor.tolist(),'diffusion_tensor_sem_m2_s':sem.tolist(),
            'uncertainty_method':'trajectory jackknife; componentwise 1.96*SEM, norm diagnostic is not a simultaneous confidence region',
            'mean_displacement_m':mean.tolist(),'covariance_m2':covariance.tolist(),
            'fit_start_fraction':fit_start,'fit_start_index':start,'late_window_start_index':later_start,
            'relative_95ci_norm':relative_uncertainty,'late_window_relative_change':window_change,
            'reference_relative_error':reference_error,
            'relative_target':relative_target,'periodic_transport_rank':rank,
            'note':'finite-window centered-displacement estimator; diagnostics do not prove material convergence'}
    if rank == 0:
        # With no lattice translation on any cycle, displacement is bounded.
        # A transient covariance slope can be nonzero even in a closed dimer.
        fit_fields = ('diffusion_tensor_m2_s', 'diffusion_tensor_sem_m2_s',
                      'relative_95ci_norm', 'late_window_relative_change', 'uncertainty_method')
        result['finite_window_fit'] = {key: result.pop(key) for key in fit_fields}
        result.update(status='completed', reason='bounded_network_no_unbounded_transport',
                      diffusion_tensor_m2_s=np.zeros((3, 3)).tolist(),
                      diffusion_tensor_sem_m2_s=np.zeros((3, 3)).tolist(),
                      uncertainty_method='exact zero from bounded displacement',
                      note='Finite-window estimates and their uncertainties are in finite_window_fit.')
    if einstein:
        conversion = 1e4 / (KB * temperature)
        for fit in ([result, result['finite_window_fit']] if rank == 0 else [result]):
            fit['einstein_mobility_tensor_cm2_Vs'] = (np.asarray(fit['diffusion_tensor_m2_s']) * conversion).tolist()
            fit['mobility_tensor_sem_cm2_Vs'] = (np.asarray(fit['diffusion_tensor_sem_m2_s']) * conversion).tolist()
    return result
