"""Create a smaller random P3HT pack using the published DP20 topology."""
from pathlib import Path
import hashlib
import zipfile
import sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

archive = Path(sys.argv[1])
if hashlib.md5(archive.read_bytes()).hexdigest() != "cd86a06fcfc5a54f5a4bb0bfb7509e3b":
    raise ValueError("expected Zenodo 18462830 v1.0.1")
with zipfile.ZipFile(archive) as z:
    def member(suffix):
        name, = [p for p in z.namelist() if p.endswith(suffix)]
        return z.read(name).decode()
    for name in z.namelist():
        if name.endswith(".CG.table"):
            Path(Path(name).name).write_bytes(z.read(name))
    data = member("CG_random.data")
    control = member("P3HT_CG_epsilonT_sigmaT.in")
    Path("model-LICENSE").write_text(member("/LICENSE"))

n = 24
side = 94.
rng = np.random.default_rng(20261216)
sections = {}
for key in ["Atoms","Bonds","Angles","Dihedrals"]:
    rows = data.split("\n"+key+"\n")[1].strip().split("\n\n")[0].splitlines()
    if key == "Atoms":
        sections[key] = [r.split() for r in rows if int(r.split()[1]) == 1]
    else:
        sections[key] = [r.split() for r in rows if max(map(int,r.split()[2:])) <= 60]
assert [len(a) for a in sections.values()] == [60,59,76,74]
xyz = np.array([row[4:7] for row in sections['Atoms']],float)
xyz -= xyz.mean(0)
coords = []
for chain in range(n):
    tree = cKDTree(np.vstack(coords)%side, boxsize=side) if coords else None
    for _ in range(10000):
        pos = Rotation.random(random_state=rng).apply(xyz) + rng.random(3)*side
        if tree is None or tree.query(pos%side)[0].min() >= 3.8:
            coords.append(pos)
            break
    else:
        raise RuntimeError("cannot pack")
with open("pack.data","x") as f:
    print("P3HT random pack, Wang et al. model\n",file=f)
    for key,rows in sections.items():
        print(n*len(rows),key.lower(),file=f)
    print("\n3 atom types\n3 bond types\n3 angle types\n3 dihedral types\n",file=f)
    for axis in 'xyz':
        print(0,side,axis+'lo',axis+'hi',file=f)
    print("\nMasses\n\n"+data.split('\nMasses\n')[1].split('\nAtoms\n')[0].strip(),file=f)
    for key,rows in sections.items():
        print("\n"+key+"\n",file=f)
        for c,pos in enumerate(coords):
            for i,r in enumerate(rows):
                if key=='Atoms':
                    image = np.floor(pos[i]/side).astype(int)
                    print(c*60+i+1,c+1,r[2],0,*(pos[i]%side),*image,file=f)
                else:
                    print(c*len(rows)+i+1,r[1],*(int(v)+60*c for v in r[2:]),file=f)

prefix = control.split("#----------- Thermo")[0].replace("CG_random.data","pack.data").replace("TARGETT","300")
Path('pack.in').write_text(prefix+"""
neigh_modify delay 0 every 1 check yes
thermo 500
thermo_style custom step temp pe press density vol lx
thermo_modify flush yes
minimize 1e-6 1e-5 1500 6000
reset_timestep 0
velocity all create 1000 56345 rot yes mom yes dist gaussian
dump trj all custom 2500 trajectory.dump id mol type x y z ix iy iz
dump_modify trj sort id
fix hot all npt temp 1000 1000 400 iso 1 1000 4000
run 10000
unfix hot
fix press all npt temp 1000 1000 400 iso 1000 1000 4000
run 5000
unfix press
fix cool all npt temp 1000 300 400 iso 1000 100 4000
run 20000
unfix cool
fix relax all npt temp 300 300 400 iso 100 1 4000
run 15000
unfix relax
fix sample all npt temp 300 300 400 iso 1 1 4000
run 25000
write_data packed.data
write_restart final.restart
print "PACK_DONE"
""")
