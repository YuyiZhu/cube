"""Two capped bithiophene radical cations as a diagnostic, not a hopping model."""
import json
from pathlib import Path
import numpy as np
from cube._files import write_result
from cube.workflow.control import scf_config
from cube.workflow.scf import make_mean_field, scf_record
from cube.polymer.segments import torsions
from relaxed_sites import geometry
from segment_qc import settings, sample


def probe(x, neighbors, el, row, label, cfg):
    groups = [list(ids) for ids in row]
    selected = set(np.ravel(row))
    atoms = []
    for ids in groups:
        for i in ids:
            atoms.append((el[i],x[i].tolist()))
        for i in ids:
            for j in neighbors[i]:
                if j not in selected:
                    v = x[j]-x[i]
                    h = x[j] if el[j]=="H" else x[i]+1.08*v/np.linalg.norm(v)
                    atoms.append(("H",h.tolist()))
    assert len(atoms)==16
    mf = make_mean_field(atoms,scf_config(cfg),charge=1,spin=1,log=Path(label+".log"))
    try:
        mf.kernel()
        record = scf_record(mf,"cpu")
        s = mf.get_ovlp()
        da,db = mf.make_rdm1()
        w,v = np.linalg.eigh(s)
        shalf = (v*np.sqrt(w))@v.T
        atom8 = mf.mol.aoslice_by_atom()[8,2]
        densities = {}
        for key, matrix in [("lowdin",shalf@(da-db)@shalf),("mulliken",(da-db)@s)]:
            diag = np.diag(matrix)
            if abs(diag.sum()-1.)>1e-6:
                raise ValueError("spin trace inconsistent with doublet")
            densities[key]=[float(diag[:atom8].sum()),float(diag[atom8:].sum())]
        return dict(scf=record,spin=densities,atoms=atoms)
    finally:
        mf.mol.stdout.close()


def main():
    el, x, _, near, _, rings, _ = geometry()
    data = json.loads(Path("sites.json").read_text())
    s = {i["id"]:i for i in data["sites"]}
    edge = sample(data)[1]
    a,b = s[edge["source"]],s[edge["target"]]
    assert a["rings"]==b["rings"]==1 and edge["kind"]=="bonded"
    crossings = [(i["chain"]-1,i["last"]-1) for i in s.values() if i["last"]!=20]
    quartet = np.stack([rings[:,:-1,0],rings[:,:-1,4],rings[:,1:,1],rings[:,1:,0]],axis=-1)
    angle = torsions(x[quartet].reshape(-1,4,3)).reshape(24,19)
    delta = abs((angle+90.)%180.-90.)
    inside = min((idx for idx in np.ndindex(delta.shape) if idx not in crossings),key=lambda ij:delta[ij])
    cfg = settings(False)
    cfg.update({"basis-set":"6-31g(d)","grid-level":1})
    for name, (c,k) in [("across",(a["chain"]-1,a["last"]-1)),("inside",inside)]:
        label = "spin-"+name
        record = probe(x,near,el,rings[c,k:k+2],label,cfg)
        record.update(settings=cfg,chain=int(c)+1,rings=[int(k)+1,int(k)+2],twist_deg=float(delta[c,k]))
        write_result(Path(label+".json"),record)
        print(name,record["twist_deg"],record["spin"],flush=True)


if __name__ == "__main__":
    main()
