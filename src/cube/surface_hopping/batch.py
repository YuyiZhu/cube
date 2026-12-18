"""Double precision ensemble FSSH. CUDA via CuPy, NumPy for parity tests only."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os

import numpy as np

from .batch_models import make_model, transform, transpose
from .engine import AdiabaticFrame, TrajectoryState


def start(config, initial, amplitudes, child):
    rng = np.random.Generator(np.random.PCG64(child))
    active = config.active if amplitudes is None else int(rng.choice(len(initial.c), p=abs(amplitudes)**2))
    p = initial.p
    if config.temperature_k is not None:
        masses = np.asarray(config.masses).reshape(-1, 3)
        p = rng.normal(size=masses.shape)*np.sqrt(masses*3.166811563e-6*config.temperature_k)
        p -= masses*p.sum(axis=0)/masses.sum(axis=0)
        p = p.ravel()
    return replace(initial, active=active, p=p, c=initial.c if amplitudes is None else amplitudes.astype(complex)), rng


def frame(xp, model, q, old):
    h, dh, connection, cross, orbitals, info = model(q, old.wavefunctions)
    energy, u = xp.linalg.eigh(h)
    gap = xp.diff(energy, axis=1).min(axis=1)
    if bool(xp.any(~xp.isfinite(gap) | (gap <= 1e-10))):
        raise ValueError('degenerate or non-finite batched adiabatic states')
    overlap = transpose(old.vectors) @ (u if cross is None else cross @ u)
    diag = xp.arange(h.shape[-1])
    signed = overlap[:,diag,diag]
    other = abs(overlap)
    other[:,diag,diag] = 0.
    largest = xp.maximum(other.max(axis=1), other.max(axis=2))
    if bool(xp.any(~xp.isfinite(signed) | (abs(signed)<.5) | (abs(signed)<=largest+1e-8))):
        raise RuntimeError('adiabatic states lose overlap/identity; reduce nuclear timestep')
    u = u*xp.where(signed<0, -1., 1.)[:,None,:]
    transformed = transform(u, dh)
    grad = transformed[:,diag,diag]
    diff = energy[:,None,:] - energy[:,:,None]
    diff[:,diag,diag] = 1.
    nac = transformed / diff[...,None]
    nac[:,diag,diag] = 0.
    if connection is not None:
        nac += transform(u, connection)
    nac = .5*(nac-nac.swapaxes(1,2))
    info.update(minimum_gap_hartree=gap, minimum_adjacent_state_overlap=abs(signed).min(axis=1))
    return AdiabaticFrame(energy, u, grad, nac, orbitals, info)


def electronic(xp, cfg, c, old, new, v, active):
    # Identical midpoint quadrature and integrated, signed flux to engine.electronic_step.
    rows = xp.arange(len(c))
    population = abs(c[rows,active])**2
    if bool(xp.any(population < 1e-14)):
        raise RuntimeError('active-state population vanished; reduce nuclear timestep')
    left = old.energies-old.energies[:,:1]
    right = new.energies-new.energies[:,:1]
    tau0 = (old.nac*v[:,None,None,:]).sum(axis=-1)
    tau1 = (new.nac*v[:,None,None,:]).sum(axis=-1)
    dt = cfg.dt/cfg.substeps
    flux = xp.zeros_like(left)
    diag = xp.arange(c.shape[1])
    for k in range(cfg.substeps):
        f = (k+.5)/cfg.substeps
        tau = (1-f)*tau0 + f*tau1
        h = -1j*tau
        h[:,diag,diag] = (1-f)*left+f*right
        e,u = xp.linalg.eigh(h)
        spectral = (u.conj()*c[:,:,None]).sum(axis=1)
        phases = xp.exp(-.5j*dt*e)
        mid = (u*(phases*spectral)[:,None,:]).sum(axis=2)
        flux += 2*dt*(mid[rows,active,None].conj()*mid*tau[rows,active]).real
        c = (u*(phases*phases*spectral)[:,None,:]).sum(axis=2)
    c *= xp.exp(-.5j*cfg.dt*(old.energies[:,:1]+new.energies[:,:1]))
    prob = xp.maximum(flux/population[:,None],0.)
    prob[rows,active] = 0.
    norm = (abs(c)**2).sum(axis=1)
    if bool(xp.any((abs(norm-1)>1e-10) | ~xp.isfinite(norm) | ~xp.isfinite(prob.sum(axis=1)))):
        raise RuntimeError('non-finite flux or loss of electronic normalization')
    if bool(xp.any(prob.sum(axis=1)>1+1e-12)):
        raise RuntimeError('FSSH probability exceeds one; reduce nuclear timestep')
    return c, prob


def jump(xp, cfg, masses, p, c, active, current, prob, draws):
    rows = xp.arange(len(c))
    targets = (xp.cumsum(prob,axis=1) <= draws[:,None]).sum(axis=1)
    attempted = targets < c.shape[1]
    dest = xp.where(attempted,targets,active)
    delta = current.energies[rows,dest]-current.energies[rows,active]
    d = current.nac[rows,active,dest]
    scale = abs(d).max(axis=1)
    d = d/xp.where(scale==0,1.,scale)[:,None]
    a, b = .5*(d*d/masses).sum(axis=1), (p*d/masses).sum(axis=1)
    disc = b*b-4*a*delta
    accepted = attempted & (scale>0) & (disc>=0)
    denominator = b+xp.copysign(xp.sqrt(xp.maximum(disc,0.)),b)
    gamma = xp.where(accepted,-2*delta/xp.where(denominator==0,1.,denominator),0.)
    adjusted = p+gamma[:,None]*d
    err = xp.where(accepted,.5*((adjusted**2-p**2)/masses).sum(axis=1)+delta,0.)
    new_active = xp.where(accepted,dest,active)
    if cfg.decoherence == 'edc':
        kinetic = .5*(adjusted**2/masses).sum(axis=1)
        gaps = abs(current.energies-current.energies[rows,new_active][:,None])
        c *= xp.exp(-cfg.dt*gaps*(kinetic/(kinetic+cfg.edc_constant))[:,None])
        value = c[rows,new_active]
        phase = xp.where(abs(value)>0, value/xp.where(abs(value)>0,abs(value),1.), 1.+0j)
        c[rows,new_active] = 0.
        c[rows,new_active] = phase*xp.sqrt(xp.maximum(0.,1.-(abs(c)**2).sum(axis=1)))
    return adjusted, c, new_active, targets, err


def simulate(xp, cfg, provider, initial, amplitudes, children):
    """Integrate one device batch. Only sampled frames, hops and exits are retained."""
    model = make_model(xp, cfg.model, provider)
    starts, rngs = zip(*(start(cfg,initial,amplitudes,s) for s in children))
    size = len(children)
    rows = xp.arange(size)
    def stack(name):
        return xp.asarray(np.stack([getattr(s,name) for s in starts]))
    q,p,c,active = map(stack, ('q','p','c','active'))
    masses = xp.asarray(cfg.masses)
    def replicate(value):
        return xp.broadcast_to(xp.asarray(value), (size,)+value.shape)
    init = initial.frame
    orbitals = None
    if cfg.model == 'fob-sh':
        o = init.wavefunctions
        orbitals = tuple(map(replicate,(o.centers,o.normals,o.expansion)))
    old = AdiabaticFrame(*map(replicate,(init.energies,init.vectors,init.gradients,init.nac)),orbitals)
    energy0 = old.energies[rows,active]+.5*(p*p/masses).sum(axis=1)
    metrics = xp.zeros(6)
    metrics[4:] = xp.inf
    paths = [[] for _ in children]
    to_host = np.asarray if xp is np else xp.asnumpy
    indices = np.arange(size)
    time = 0.
    for k in range(cfg.steps):
        if k % 256 == 0:
            draws = xp.asarray(np.stack([rng.random(min(256,cfg.steps-k)) for rng in rngs]))
        time += cfg.dt
        p_half = p-.5*cfg.dt*old.gradients[rows,active]
        velocity = p_half/masses
        q = q + cfg.dt*velocity
        new = frame(xp, model, q, old)
        c,prob = electronic(xp,cfg,c,old,new,velocity,active)
        p = p_half-.5*cfg.dt*new.gradients[rows,active]
        prev = active
        p,c,active,targets,err = jump(xp,cfg,masses,p,c,active,new,prob,draws[:,k%256])
        attempted = targets < c.shape[1]
        energy = new.energies[rows,active]+.5*(p*p/masses).sum(axis=1)
        total = prob.sum(axis=1)
        diag = new.diagnostics
        bounds = xp.stack((abs(energy-energy0).max(),abs((abs(c)**2).sum(axis=1)-1).max(),
                           abs(err).max(),total.max(),diag['minimum_gap_hartree'].min(),
                           diag['minimum_adjacent_state_overlap'].min()))
        metrics[:4] = xp.maximum(metrics[:4],bounds[:4])
        metrics[4:] = xp.minimum(metrics[4:],bounds[4:])
        exit_mask = np.zeros(len(indices),bool)
        if cfg.boundaries:
            lo,hi = cfg.boundaries
            exit_mask = to_host((q[:,0]<=lo) | (q[:,0]>=hi))
        step = k+1
        sample = step % cfg.stride==0 or step==cfg.steps
        if sample or exit_mask.any() or bool(attempted.any()):
            # For nonsampled jumps the common writer needs the event even on fixed models.
            save = np.arange(len(indices)) if sample else np.flatnonzero(exit_mask | to_host(attempted))
            select = slice(None) if sample else xp.asarray(save)
            def copy(a):
                return to_host(a[select])
            qs,ps,cs,acts,oldacts,tried,errors,probs = map(copy,(q,p,c,active,prev,attempted,err,total))
            energies,vectors,gradients = map(copy,(new.energies,new.vectors,new.gradients))
            details = {name:copy(value) for name,value in diag.items()}
            host_targets = copy(targets)
            for j,i in enumerate(save):
                info = {key:value[j].tolist() for key,value in details.items()}
                saved = AdiabaticFrame(energies[j],vectors[j],gradients[j],None,diagnostics=info)
                state = TrajectoryState(qs[j],ps[j],cs[j],int(acts[j]),saved,time)
                kind = 'none' if not tried[j] else ('accepted' if acts[j]!=oldacts[j] else 'frustrated')
                target = int(host_targets[j]) if tried[j] else None
                event = dict(event=kind, to=target, probability_sum=float(probs[j]),jump_energy_error=float(errors[j]))
                event['from'] = int(oldacts[j])
                paths[indices[i]].append((step,state,event))
        # One-dimensional scattering removes completed trajectories. The
        # remaining paths retain their own RNG streams and initial energies.
        if exit_mask.any():
            if exit_mask.all():
                break
            indices = indices[~exit_mask]
            rngs = [rng for rng,done in zip(rngs,exit_mask) if not done]
            keep = xp.asarray(np.flatnonzero(~exit_mask))
            rows = xp.arange(len(indices))
            q,p,c,active,energy0,draws = (a[keep] for a in (q,p,c,active,energy0,draws))
            new = AdiabaticFrame(*(a[keep] for a in (new.energies,new.vectors,new.gradients,new.nac)))
        old = new
    metrics = to_host(metrics)
    if not np.isfinite(metrics).all():
        raise RuntimeError('non-finite trajectory diagnostics')
    return starts,paths,metrics


def devices(count):
    if os.environ.get('SLURM_JOB_ID') and not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('Slurm must expose the allocated CUDA devices')
    try:
        import cupy as cp
        available = cp.cuda.runtime.getDeviceCount()
        if available < count:
            raise RuntimeError(f'requested {count}, found {available} visible CUDA devices')
        names = []
        for device in range(count):
            prop = cp.cuda.runtime.getDeviceProperties(device)
            name = prop['name']
            names.append(dict(device=device,name=name.decode() if isinstance(name,bytes) else str(name),
                              pci_bus=cp.cuda.Device(device).pci_bus_id))
        return dict(devices=names,cupy=cp.__version__,runtime=cp.cuda.runtime.runtimeGetVersion(),
                    driver=cp.cuda.runtime.driverGetVersion(),precision='float64/complex128')
    except (ImportError, RuntimeError, OSError) as exc:
        raise RuntimeError(f'CUDA surface hopping unavailable: {exc}') from exc


def waves(children, gpu_count, batch_size):
    """Bound concurrent work to one batch per device and preserve trajectory order."""
    width = batch_size*gpu_count
    for offset in range(0,len(children),width):
        wave = children[offset:offset+width]
        count = min(gpu_count,len(wave))
        yield [wave[d*len(wave)//count:(d+1)*len(wave)//count] for d in range(count)]


def cuda_paths(cfg, provider, initial, amplitudes, children):
    import cupy as cp
    import cupyx

    def worker(device, seeds):
        with cp.cuda.Device(device), cupyx.errstate(linalg='raise'):
            batch = simulate(cp, cfg, provider, initial, amplitudes, seeds)
            cp.cuda.get_current_stream().synchronize()
            return batch

    # Split each wave evenly, including a short last wave. Emit in global
    # trajectory order to preserve RNG assignment and ensemble reductions.
    with ThreadPoolExecutor(max_workers=cfg.gpu_count) as pool:
        for wave in waves(children,cfg.gpu_count,cfg.batch_size):
            futures = [pool.submit(worker,dev,seeds) for dev,seeds in enumerate(wave)]
            for future in futures:
                starts,paths,metrics = future.result()
                for state,steps in zip(starts,paths):
                    yield state,steps,metrics
