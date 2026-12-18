"""Assemble only validated GPU tasks. Zero-field equilibrium hole mobility at 300 K."""
from pathlib import Path
import csv
import json
import numpy as np
from cube._files import fingerprint, write_result
from cube.rates import KB
from cube.transport.network import prepare_rates, exact_diffusion
from cube.transport.xtp_rates import directional_inner_ev, pair_reorganization
from transport import T, kmc


def result(item):
    from segment_qc import settings, task_key
    r = json.loads((Path("gpu")/item["id"]/"result.json").read_text())
    digest = r.pop("sha256")
    if (digest != fingerprint(r) or r["key"] != task_key(item,settings(True)) or
            r["settings"] != settings(True) or r["id"] != item["id"]):
        raise ValueError("wrong or stale production result for "+item["id"])
    return r


def table(name, records):
    with open(name, "w", newline="") as out:
        writer = csv.DictWriter(out,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def assemble(data):
    sites, pairs, lambdas, coupling = [], [], [], []
    terms, distances = {}, {}
    for s in data["sites"]:
        k = s["id"]
        r = result(s)
        t = terms[k] = r["relaxation_ev"]
        sites.append(dict(id=k,position_angstrom=s["position"],free_energy_ev={"hole":r["ip_ev"]}))
        lambdas.append(dict(mol=k,**r["energies_hartree"],**t,ip_ev=r["ip_ev"],spin2=r["spin2"]))
    for p in data["pairs"]:
        j = result(p)["scalar_magnitude_ev"]
        a,b = p["source"],p["target"]
        # Symmetrize the two final-state relaxation energies to enforce detailed balance.
        f,r = directional_inner_ev(terms[a],terms[b])
        lam = pair_reorganization(f,r,"four-point-mean",p["id"])
        pair = {k:p[k] for k in ("id","source","target","image")}
        pairs.append(dict(**pair,coupling_ev={"hole":j},reorganization_ev={"hole":lam}))
        coupling.append(dict(**pair,kind=p["kind"],d_A=p["d_A"],J_eV=j,lambda_eV=lam,
                             J_over_lambda=j/lam,J_over_kBT=j/(KB*T)))
        if p["kind"] == "inter":
            distances[p["id"]] = p["d_A"]
    table("hole.csv",lambdas)
    table("transfer_integrals.csv",coupling)
    return dict(schema="cube-charge-network-1",lattice_angstrom=np.diag(data["box"]).tolist(),
                sites=sites,pairs=pairs,provenance=dict(
                    model="POD2L, vacuum adiabatic IP and four-point mean on capped thiophene backbones",
                    site_four_point_relaxation_ev={k:{"hole":v} for k,v in terms.items()},
                    nearest_contact_angstrom=distances,pair_reorganization_model="four-point-mean",
                    strong_J_ge_lambda=sum(row["J_over_lambda"]>=1 for row in coupling)))


def reversible_diffusion(data, edges, pi):
    """Minimize sum c_ij |image_ij + u_j - u_i|² by eliminating sites.

    Parallel edges reduce to their weighted mean translation and a positive
    variance term. Eliminating a star creates c_i*c_j/sum(c) edges. Working
    in lattice coordinates removes large canceling intracell displacements.
    """
    n = len(pi)
    graph = [dict() for _ in range(n)]
    residual = np.zeros((3,3),dtype=np.longdouble)

    def add(i,j,c,t):
        if c == 0:
            return
        if i == j:
            residual[:] += c*np.outer(t,t)
            return
        if j in graph[i]:
            old, offset = graph[i][j]
            residual[:] += old*(c/(c+old))*np.outer(t-offset,t-offset)
            t = (old*offset+c*t)/(c+old)
            c += old
        graph[i][j] = c,t
        graph[j][i] = c,-t

    for p,e in zip(data["pairs"],edges[::2],strict=True):
        add(e.source,e.target,np.longdouble(pi[e.source])*e.rate,np.array(p["image"],np.longdouble))
    pending = set(range(n))
    while pending:
        k = min(pending,key=lambda i:len(graph[i]))
        pending.remove(k)
        star = list(graph[k].items())
        total = sum(x[0] for j,x in star)
        for l,(i,(a,ti)) in enumerate(star):
            del graph[i][k]
            for j,(b,tj) in star[:l]:
                add(i,j,a*(b/total),tj-ti)
        graph[k].clear()
    cell = np.asarray(data["lattice_angstrom"])*1e-10
    return np.asarray(cell.T@residual@cell,float)


def solve(data):
    ids, edges, rows, pi, rank, _, _ = prepare_rates(data,"hole",T)
    if rank != 3:
        raise ValueError(f"periodic rank {rank}, cannot report bulk 3D transport")
    d = reversible_diffusion(data,edges,pi)
    ref = dict(status="completed",method="reversible conductance elimination",
               diffusion_tensor_m2_s=d.tolist())
    other = exact_diffusion(len(ids),edges,pi)
    ref["dense_status"] = other["status"]
    if other["status"] == "completed":
        diff = np.linalg.norm(d-other["diffusion_tensor_m2_s"])/np.linalg.norm(d)
        ref["relative_difference"] = float(diff)
        if diff > 1e-4:
            raise RuntimeError("independent diffusion checks disagree")
    mu = d * 1e4/(KB*T)
    summary = dict(sites=len(ids),pairs=len(edges)//2,rank=rank,
                   mu_cm2_Vs=float(np.trace(mu)/3),principal=np.linalg.eigvalsh(mu).tolist(),
                   mean_rate_s=float(sum(pi[e.source]*e.rate for e in edges)))
    return summary,(edges,rows,pi,rank,ref)


def run(net,trials=4096):
    write_result(Path("network.json"),net)
    summary, (edges,rows,pi,rank,ref) = solve(net)
    write_result(Path("master-equation.json"),dict(**summary,reference=ref))
    print(summary,flush=True)
    escape = np.bincount([e.source for e in edges],weights=[e.rate for e in edges])
    duration = min(1e-9, 100000/summary["mean_rate_s"], 3000000/max(escape))
    kmc(net,trials,duration,solver=solve)
    check = json.loads(Path("kmc.json").read_text())["estimate"]
    print("KMC diagnostics",check["status"],check["reason"],flush=True)


if __name__ == "__main__":
    run(assemble(json.loads(Path("sites.json").read_text())))
