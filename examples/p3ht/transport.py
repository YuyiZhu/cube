"""Convert the Wang P3HT pack into a periodic Cube network of conjugated segments."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from cube.rates import KB
from cube.transport.network import prepare_rates, exact_diffusion
from cube.transport.simulation import analyze

SEED = 20261216
T = 300
STEPS = (55000, 65000, 75000)


def read_frames():
    parts = Path("trajectory.dump").read_text().split("ITEM: TIMESTEP\n")[1:]
    for part in parts:
        lines = part.splitlines()
        assert lines[3] == "ITEM: BOX BOUNDS pp pp pp"
        assert lines[7] == "ITEM: ATOMS id mol type x y z ix iy iz"
        lo, hi = np.loadtxt(lines[4:7]).T
        a = np.loadtxt(lines[8:])
        assert a.shape == (1440, 9) and np.all(a[:, 0] == np.arange(1, 1441))
        assert np.all(a[:, 1] == np.repeat(np.arange(1, 25), 60))
        box = hi - lo
        xyz = a[:, 3:6] - lo + box * a[:, 6:]
        yield int(lines[0]), (box, xyz, a[:, 2].astype(int))


def backbone(frame):
    box, xyz, typ = frame
    p = np.flatnonzero(typ == 1).reshape(24, 20)
    bonds = Path("pack.data").read_text().split("\nBonds\n")[1].strip().split("\n\n")[0]
    bonds = np.loadtxt(bonds.splitlines(), dtype=int)
    ends = bonds[:, 2:] - 1
    expected = np.stack([p[:, :-1], p[:, 1:]], axis=-1).reshape(-1, 2)
    assert np.array_equal(expected, ends[bonds[:, 1] == 1])
    sides = {}
    for bond in ends[bonds[:, 1] == 2]:
        i, j = sorted(bond, key=lambda k: typ[k])
        sides[i] = j
    assert all(typ[sides[k]] == 2 for k in p.flat)
    side = xyz[[sides[k] for k in p.flat]].reshape(24, 20, 3) - xyz[p]
    delta = np.diff(xyz[p], axis=1)
    lengths = np.linalg.norm(delta, axis=-1)
    if not (2 < lengths.min() and lengths.max() < 6 and np.linalg.norm(side, axis=-1).max() < 6):
        raise ValueError("check backbone topology or LAMMPS image flags")

    # P2-P1-P1'-P2' is a proxy for the relative torsion of adjacent thiophenes.
    def normals(v):
        n = np.cross(delta, v)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    cos_phi = (normals(side[:, :-1]) * normals(side[:, 1:])).sum(axis=-1)
    assert np.isfinite(cos_phi).all()
    return p, np.abs(cos_phi) <= np.cos(np.pi / 4)


def make_network(frame, step, seed=SEED, cutoff=7., sigma=.071, inter=.01, *, aa_breaks=None):
    box, xyz, _ = frame
    p, breaks = backbone(frame)
    description = "P3HT P2-P1-P1-P2 torsion proxy, segment sites, effective couplings"
    if aa_breaks is not None:
        if aa_breaks.shape != breaks.shape or aa_breaks.dtype != bool:
            raise ValueError("expected a Boolean flag per intrachain link")
        breaks = aa_breaks
        description = "P3HT AA torsion boundaries with CG P1 contacts and effective couplings"
    seg, chains, centers, adjacent = [], [], [], []
    for c, row in enumerate(p):
        for k, group in enumerate(np.split(row, np.flatnonzero(breaks[c]) + 1)):
            if k:
                adjacent.append((len(seg) - 1, len(seg)))
            seg.append(group)
            chains.append(c)
            centers.append(xyz[group].mean(axis=0))
    centers = np.asarray(centers)
    shifts = np.floor(centers / box).astype(int)
    energy = np.random.default_rng(seed).normal(0, sigma, len(seg))
    sites, owners, details = [], {}, {}
    for i, group in enumerate(seg):
        name = f"C{chains[i]+1:02}_S{i+1:03}"
        sites.append(dict(id=name, position_angstrom=(centers[i] % box).tolist(),
                          free_energy_ev=dict(hole=float(energy[i]))))
        details[name] = (group + 1).tolist()
        owners.update({a: i for a in group})

    # Nearest backbone contact per (segment, segment, periodic image).
    # Translate the atom image to the frame of the two WRAPPED segment centers.
    hits = {}
    ids = p.ravel()
    for a, b in sorted(cKDTree(xyz[ids] % box, boxsize=box).query_pairs(cutoff)):
        i, j = owners[ids[a]], owners[ids[b]]
        if chains[i] == chains[j]:
            continue
        d = xyz[ids[b]] - xyz[ids[a]]
        wrap = np.rint(d / box).astype(int)
        dist = float(np.linalg.norm(d - box * wrap))
        if dist < cutoff:
            key = (i, j, tuple(shifts[j] - shifts[i] - wrap))
            hits[key] = min(hits.get(key, np.inf), dist)

    pairs, contact = [], {}
    def add(i, j, image, coupling, distance=None):
        name = f"P{len(pairs)+1}"
        pairs.append(dict(id=name, source=sites[i]["id"], target=sites[j]["id"],
                          image=np.asarray(image, int).tolist(), coupling_ev=dict(hole=coupling),
                          reorganization_ev=dict(hole=.1)))
        if distance is not None:
            contact[name] = distance

    for i, j in adjacent:
        add(i, j, shifts[j] - shifts[i], .1)
    for (i, j, image), d in sorted(hits.items()):
        add(i, j, image, inter, d)
    return dict(schema="cube-charge-network-1", lattice_angstrom=np.diag(box).tolist(),
                sites=sites, pairs=pairs, provenance=dict(
                    step=step, seed=seed, sigma_ev=sigma, cutoff_angstrom=cutoff,
                    inter_ev=inter, backbone_ids=details, nearest_contact_angstrom=contact,
                    model=description))


def reference(net):
    ids, edges, rows, pi, rank, _, _ = prepare_rates(net, "hole", T)
    ref = exact_diffusion(len(ids), edges, pi)
    if ref["status"] != "completed":
        raise RuntimeError(ref["reason"])
    tensor = np.array(ref["diffusion_tensor_m2_s"]) * 1e4 / (KB * T)
    inter = len(net["provenance"]["nearest_contact_angstrom"])
    summary = dict(sites=len(ids), intra=len(edges)//2-inter, inter=inter, rank=rank,
                   mean_rate_s=sum(pi[e.source]*e.rate for e in edges),
                   mu_cm2_Vs=tensor.trace()/3, **dict(zip(["mu1", "mu2", "mu3"],
                                                         np.linalg.eigvalsh(tensor))))
    return summary, (edges, rows, pi, rank, ref)


def rdf(frames):
    bins = np.arange(3, 12.01, .2)
    values = []
    for box, xyz, typ in frames:
        p = xyz[typ == 1]
        i, j = np.triu_indices(len(p), 1)
        d = (p[j] - p[i])[i//20 != j//20]
        r = np.linalg.norm(d - box * np.rint(d/box), axis=-1)
        values.append(np.histogram(r, bins)[0]*box.prod()/(len(d)*4*np.pi/3*np.diff(bins**3)))
    mean = np.mean(values, axis=0)
    np.savetxt("rdf.csv", np.c_[(bins[:-1]+bins[1:])/2, mean, gaussian_filter1d(mean, 1)],
               delimiter=",", header="r_angstrom,g_inter,smoothed", comments="")


def sweep(frames):
    rdf([f for s, f in frames.items() if s > 50000])
    with open("sensitivity.csv", "w") as f:
        writer = None
        for step in STEPS:
            for seed in range(SEED, SEED + 10):
                for cutoff, sigma, inter in [(7., .071, .010), (6., .071, .010),
                                              (7.5, .071, .010), (7., .071, .005),
                                              (7., .071, .020), (7., .0, .010)]:
                    if sigma == 0 and seed != SEED:
                        continue
                    net = make_network(frames[step], step, seed, cutoff, sigma, inter)
                    try:
                        data = reference(net)[0]
                        status = "ok"
                    except ValueError as err:
                        if "disconnected" not in str(err):
                            raise
                        data, status = {}, "disconnected"
                    record = dict(step=step, seed=seed, cutoff_A=cutoff, sigma_eV=sigma,
                                  inter_eV=inter, status=status, **data)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(record))
                        writer.writeheader()
                    writer.writerow(record)


def kmc(net, trials=4096, duration=1e-9, *, solver=reference):
    from cube.transport.simulation import trajectory_seed
    samples = 51
    summary, (edges, rows, pi, rank, ref) = solver(net)
    assert rank == 3
    with open("rates.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    starts = np.random.default_rng(SEED+100).choice(len(pi), trials, p=pi)
    with open("walk.in", "w") as f:
        print(len(pi), len(edges), trials, samples, duration, file=f)
        for e in edges:
            print(e.source, e.target, e.rate, *e.displacement, file=f)
        for j, start in enumerate(starts):
            print(start, trajectory_seed(SEED, "hole", j, "events"), file=f)
    with open("walk.in") as inp, open("walk.dat", "w") as out:
        subprocess.run(["./walk"], stdin=inp, stdout=out, check=True)
    raw = np.loadtxt("walk.dat")
    grid = np.linspace(0, duration, samples)
    xyz = np.zeros((trials, samples, 3))
    xyz[:, 1:] = raw[:, :-1].reshape(trials, samples-1, 3)
    result = analyze(grid, xyz, T, .5, .15, rank, reference=ref)
    cov = np.array(result.pop("covariance_m2"))
    mean = np.array(result.pop("mean_displacement_m"))
    np.savetxt("msd.csv", np.c_[grid, mean, cov.reshape(samples, 9)], delimiter=",",
               header="time_s,dx_m,dy_m,dz_m,xx,xy,xz,yx,yy,yz,zx,zy,zz", comments="")
    mu = np.array(result["einstein_mobility_tensor_cm2_Vs"])
    # Jackknife of trace/3; the three diagonal elements need not be independent.
    from cube.transport.simulation import _fit
    start = result["fit_start_index"]
    weights = _fit(grid, cov, start)[1]
    sq = np.square(xyz[:, start:] - xyz.mean(axis=0)[start:]).sum(axis=-1)
    sem = (sq @ weights).std(ddof=1) * np.sqrt(trials) / (trials-2) * 1e4/(3*KB*T)
    report = dict(temperature_K=T, trajectories=trials, duration_s=duration,
                  events=int(raw[:, -1].sum()), kmc_mu_cm2_Vs=mu.trace()/3, sem_cm2_Vs=sem,
                  principal_mu_cm2_Vs=np.linalg.eigvalsh(mu).tolist(),
                  estimate=result, exact=summary, reference=ref)
    Path("kmc.json").write_text(json.dumps(report, indent=2))
    print(result["status"], result["reason"], report["events"], report["kmc_mu_cm2_Vs"],
          sem, result["reference_relative_error"], result["relative_95ci_norm"], flush=True)


if __name__ == "__main__":
    frames = dict(read_frames())
    step = max(frames)
    net = make_network(frames[step], step)
    print(step, reference(net)[0], flush=True)
    Path("network.json").write_text(json.dumps(net, indent=2))
    if "kmc" in sys.argv:
        kmc(net)
    if "sweep" in sys.argv:
        sweep(frames)
