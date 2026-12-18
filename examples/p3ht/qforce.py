"""Map the PolyP3HT Q-Force DP20 topology onto the *existing* Cube geometry."""
import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path("all-atom")


def records(text, section):
    part = text.split("[ "+section+" ]", 1)[1].split("[", 1)[0]
    return [v for line in part.splitlines() if (v := line.split(";")[0].split())]


def prepare():
    topo = Path("qf/polymer.top").read_text()
    template = records(topo, "atoms")
    mapping = list(csv.DictReader((ROOT/"atom_map.csv").open()))
    source = np.loadtxt(ROOT/"p3ht.xyz", skiprows=2, usecols=(1, 2, 3))
    box = np.array(json.loads((ROOT/"report.json").read_text())["box_A"])
    n = len(template)
    if n != 502 or len(mapping) != 24*n or abs(sum(float(a[6]) for a in template)) > 1e-6:
        raise ValueError("expected neutral DP20 PolyP3HT topology and 24 chains")
    names = ["ST1","CT2","CT3","CT4","CT5","HT4"]
    alkyl = [f"C{i:02}" for i in range(6,12)] + [f"H{i:02}" for i in range(6,19)]
    address = {}
    index = 0
    for repeat in range(1,21):
        terminal = {1:["HT2"],20:["HT5"]}.get(repeat,[])
        for name in names+terminal+alkyl:
            address[repeat,name] = index
            index += 1
    local = []
    for row in template:
        name = row[4]
        # PolyP3HT links C2(i) to C5(i+1); Cube links C5(i) to C2(i+1).
        repeat = 21-(2*int(row[2]) - int(name.endswith("A")))
        local.append(address[repeat,name[:-1]])
    order = np.concatenate([np.array(local)+c*n for c in range(24)])
    if sorted(order) != list(range(len(mapping))):
        raise ValueError("not a one-to-one atom map")
    edges = set()
    for c in range(24):
        for i, j, *_ in records(topo, "bonds"):
            edges.add(tuple(sorted((order[c*n+int(i)-1]+1, order[c*n+int(j)-1]+1))))
    original = np.loadtxt((ROOT/"p3ht.data").read_text().split("\nBonds\n")[1].splitlines(),
                          dtype=int, usecols=(2,3))
    if edges != set(map(tuple, np.sort(original,axis=1))):
        raise ValueError("bond graph mismatch")
    with open("start.gro","w") as out, open("order.csv","w") as f:
        print("Cube P3HT DP20 Q-Force, original box",len(order),sep="\n",file=out)
        print("gmx_id,cube_id,chain,repeat,name,q_e",file=f)
        for i, k in enumerate(order):
            a = template[i % n]
            row = mapping[k]
            c, r = int(row["chain"]), int(row["repeat"])
            if (row["element"] != a[4][0] or c != i//n+1 or int(row["id"]) != k+1
                    or r != 21-(2*int(a[2])-int(a[4].endswith("A")))):
                raise ValueError("atom type, molecule or repeat mismatch")
            print(f"{(c-1)*10+int(a[2]):5}P3HT {a[4]:>5}{i+1:5}"+
                  "".join(f"{x:11.6f}" for x in source[k]/10),file=out)
            print(i+1,k+1,c,r,a[4],a[6],file=f,sep=",")
        print(*[f"{x/10:.10f}" for x in box],file=out)
    # The Q-Force RTP uses harmonic functions for fitted terms. The two
    # retained GROMOS macros still carry G96 k4 and cosine-angle constants.
    base = topo[topo.index("#include"):topo.index("#ifdef POSRES")]
    base = base.replace("Protein", "P3HT").replace('"./p3ht_', '"qf/p3ht_')
    for macro, count in (("gb_27",100), ("ga_11",520)):
        base, n_fixed = re.subn(r"\b1(\s+"+macro+r"\b)",r"2\g<1>",base)
        if n_fixed != count:
            raise ValueError(f"check the GROMOS terms for {macro}")
    base = "; Adapted from PolyP3HT 2020RA-qforce: gb_27 and ga_11 use G96 functions (2).\n"+base
    Path("system.top").write_text(base+"\n[ system ]\nCube P3HT\n\n[ molecules ]\nP3HT 24\n")
    print(f"verified {len(order)} atoms, {len(edges)} bonds, 24 neutral chains")
    for tag, method, tol, steps in [("em","steep",250,1500),("relax","l-bfgs",10,5000)]:
        Path(tag+".mdp").write_text(f"""integrator = {method}
nsteps = {steps}
emtol = {tol}
emstep = 0.005
constraints = none
pbc = xyz
cutoff-scheme = Verlet
nstlist = 10
rlist = 1.2
coulombtype = PME
rcoulomb = 1.2
fourierspacing = 0.12
vdwtype = cutoff
vdw-modifier = Force-switch
rvdw-switch = 1.0
rvdw = 1.2
nstenergy = 50
nstlog = 100
""")


if __name__ == "__main__":
    prepare()
