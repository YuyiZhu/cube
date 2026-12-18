"""Cube POD2L and four-point vacuum hole tasks for a relaxed P3HT snapshot."""
import argparse
import gc
import json
from pathlib import Path
import time
import traceback
import numpy as np
from cube._files import fingerprint, file_hash, write_result
from cube.quantum.coupling import host
from cube.quantum import pod2
from cube.workflow.control import scf_config
from cube.workflow.scf import make_mean_field, scf_record
from cube.workflow.reorganization import calculate_reorganization
from pyscf.data.nist import HARTREE2EV


def settings(gpu):
    return {"qc-engine":"gpu-pyscf" if gpu else "pyscf", "method":"b3lyp",
            "basis-set":"6-31g(d)" if gpu else "sto-3g", "auxbasis":"def2-universal-jkfit",
            "threads":4 if gpu else 1, "grid-level":2 if gpu else 0,
            "conv-tol":1e-8, "max-cycle":150, "max-memory-mb":18000 if gpu else 2400,
            "opt-maxsteps":150, "re-method":"4-points", "carriers":["hole"],
            "environment":"vacuum"}


def sample(data):
    # Two independent contacts, favouring small fragments and short contacts.
    site = min(data["sites"],key=lambda s:(s["rings"],s["id"]))
    selected = [min((p for p in data["pairs"] if p["kind"]==kind),
                    key=lambda p:(len(p["atoms"]),p["d_A"],p["id"]))
                for kind in ("inter","bonded")]
    return [*selected,site]


def pi_selection(mol, groups, fock, metric, counts):
    """Inspect fragment frontier pi character in symmetric orthogonal AOs.

    The odd-electron subblocks at a covalent junction can have a sigma
    dangling-bond orbital. Select the highest occupied pi-dominated level.
    """
    ao_groups = pod2._ao_groups(mol, groups, None, np)
    spaces = pod2._diagonalize(ao_groups, fock, metric, np)
    labels = mol.ao_labels(fmt=False)
    selected, diagnostics = [], []
    for (ao, energy, coeff, occupied), atoms, count in zip(spaces,groups,counts):
        S = metric[np.ix_(ao,ao)]
        w, v = np.linalg.eigh(S)
        candidates = np.arange(occupied-1,max(occupied-9,-1),-1)
        u = v @ (np.sqrt(w)[:,None]*(v.T @ coeff[:,candidates]))
        ring_ids = atoms[:5*count]
        coords = mol.atom_coords()[ring_ids].reshape(-1,5,3)
        normals = np.linalg.svd(coords-coords.mean(1,keepdims=True),full_matrices=False)[2][:,-1]
        normal_by_id = dict(zip(ring_ids, np.repeat(normals,5,axis=0)))
        weight = np.zeros(len(candidates))
        for k, index in enumerate(ao):
            atom, _, shell, axis = labels[index]
            if atom in normal_by_id and shell.endswith("p") and axis=="x":
                weight += (normal_by_id[atom] @ u[k:k+3])**2
        valid = np.flatnonzero(weight >= .40)
        if not len(valid):
            raise ValueError(f"no identifiable occupied pi level: {weight}")
        selected.append([int(candidates[valid[0]])])
        diagnostics.append(dict(indices=candidates.tolist(),weight=weight.tolist(),
                                energy_ev=(energy[candidates]*HARTREE2EV).tolist()))
    return selected, diagnostics


def pair(item, cfg, target):
    config = scf_config(cfg)
    mf = make_mean_field(item["atoms"],config,log=target/"pair.log")
    try:
        mf.kernel()
        record = scf_record(mf,config.backend)
        f = host(mf.get_fock(dm=mf.make_rdm1()))
        s = host(mf.get_ovlp())
        groups = [list(range(item["cut"])), list(range(item["cut"],len(item["atoms"])))]
        indices, diag = pi_selection(mf.mol,groups,f,s,item["n_rings"])
        result = pod2.project(mf.mol,groups,f,s,["hole"],config,{"hole":indices},np,
                              method="pod2l")["hole"]
        return dict(scf=record,**result,pi_analysis=diag)
    finally:
        mf.mol.stdout.close()


def site(item, cfg, target):
    record = calculate_reorganization(item["atoms"],cfg,target/"four",resume=True)
    r = record["results"]["hole"]
    energies = r["energies_hartree"]
    if any(s["backend"] != scf_config(cfg).backend for s in r["single_points"].values()):
        raise ValueError("SCF backend mismatch")
    return dict(energies_hartree=energies,relaxation_ev=r["relaxation_ev"],
                ip_ev=(energies["Eq_Rq"]-energies["E0_R0"])*HARTREE2EV,
                spin2=[s["spin_square"] for s in r["single_points"].values()],
                neutral_steps=record["neutral_optimization"]["evaluations"],
                cation_steps=r["charged_optimization"]["evaluations"])


def task_key(item,cfg):
    return fingerprint([item,cfg,file_hash(__file__),file_hash(pod2.__file__)])


def run(data, gpu, root, selected):
    if gpu:
        import cupy as cp
        import gpu4pyscf
        print("GPU4PySCF",gpu4pyscf.__version__,cp.cuda.runtime.getDeviceProperties(0)["name"])
    cfg = settings(gpu)
    jobs = sample(data) if selected else [*data["pairs"],*data["sites"]]
    errors = []
    for i,item in enumerate(jobs):
        name = item["id"]
        output = root/name
        output.mkdir(parents=True, exist_ok=True)
        path = output/"result.json"
        key = task_key(item,cfg)
        if path.exists():
            record = json.loads(path.read_text())
            if record["key"] != key or record.get("sha256") != fingerprint({k:v for k,v in record.items() if k!="sha256"}):
                raise ValueError(f"stale data in {output}")
            continue
        started = time.monotonic()
        try:
            is_pair = "cut" in item
            result = (pair if is_pair else site)(item,cfg,output)
            record = dict(id=name,settings=cfg,key=key,elapsed_s=time.monotonic()-started,**result)
            record["sha256"] = fingerprint(record)
            write_result(path,record)
            value = result["scalar_magnitude_ev"] if is_pair else result["relaxation_ev"]["total"]
            print(f"{i+1}/{len(jobs)} {name} {item.get('kind','lambda')} {value:.8g} eV "
                  f"{record['elapsed_s']:.1f}s",flush=True)
        except Exception:
            traceback.print_exc()
            errors.append(name)
        finally:
            gc.collect()
            if gpu:
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
    if errors:
        raise RuntimeError(f"no network will be built until these tasks succeed: {errors}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-sample",action="store_true")
    args = parser.parse_args()
    run(json.loads(Path("sites.json").read_text()), not args.cpu_sample,
        Path("cpu-sample" if args.cpu_sample else "gpu"), args.cpu_sample)
