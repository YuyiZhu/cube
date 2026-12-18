"""Build a single fixed snapshot of ring segments, retaining periodic images."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist
from cube.polymer.segments import torsions, split_chain
from cube.workflow.neighbors import contact_images
from cube.workflow.fragment_pairs import _bond_neighbors, _capped_pair
from cube._files import file_hash, write_result


def geometry():
    mapping = list(csv.DictReader(open("order.csv")))
    raw = Path("final.gro").read_text().splitlines()
    if int(raw[1]) != len(mapping) or len(raw) != len(mapping)+3:
        raise ValueError("incomplete GROMACS output")
    box = np.fromstring(raw[-1], sep=" ")*10
    if box.shape != (3,) or not np.all(box > 0):
        raise ValueError("expected positive, orthogonal box")
    full = np.loadtxt("final.xvg").ravel()[1:].reshape(len(mapping),3)*10
    if not np.isfinite(full).all():
        raise ValueError("invalid final TRR coordinates")
    xyz = np.empty((len(mapping), 3))
    for line, row in zip(raw[2:-1], mapping, strict=True):
        if int(line[15:20]) != int(row["gmx_id"]) or line[10:15].strip() != row["name"]:
            raise ValueError("GROMACS ordering changed")
        first = line.index(".",20)
        width = line.index(".",first+1)-first
        rounded = np.array([float(line[i:i+width]) for i in range(20,20+3*width,width)])*10
        coords = full[int(row["gmx_id"])-1]
        if np.max(np.abs(rounded-coords)) > .0051:
            raise ValueError("final TRR and GRO atom positions disagree")
        xyz[int(row["cube_id"])-1] = coords
    root = Path("all-atom")
    info = list(csv.DictReader(open(root/"atom_map.csv")))
    elements = [r["element"] for r in info]
    bonds = np.loadtxt((root/"p3ht.data").read_text().split("\nBonds\n")[1].splitlines(),
                       dtype=int, usecols=(2,3))-1
    near = _bond_neighbors(bonds, elements)
    slices = {}
    for mol in range(1,25):
        start = 502*(mol-1)
        slices[mol] = start, start+502
        todo = [start]
        seen = {start}
        for i in todo:
            for j in near[i]:
                if j not in seen:
                    xyz[j] -= box*np.rint((xyz[j]-xyz[i])/box)
                    seen.add(j)
                    todo.append(j)
        if seen != set(range(start,start+502)):
            raise ValueError("unexpected chain adjacency")
    lengths = np.linalg.norm(xyz[bonds[:,0]]-xyz[bonds[:,1]], axis=1)
    if lengths.min() < .85 or lengths.max() > 1.95:
        raise ValueError("invalid covalent bond after reconstruction")
    rings = np.flatnonzero(np.array(elements) == "S").reshape(24,20,1)+np.arange(5)
    return elements, xyz, box, near, slices, rings, lengths


def build():
    el, xyz, box, near, slices, rings, lengths = geometry()
    with open("relaxed.xyz","w") as f:
        lattice = " ".join(map(str,np.diag(box).ravel()))
        print(len(el), file=f)
        print(f'Lattice="{lattice}" Properties=species:S:1:pos:R:3 pbc="T T T"',file=f)
        for e, x in zip(el,xyz):
            print(e, *x, file=f)
    segments, cores, single, angles = [], [], {}, []
    for mol, row in enumerate(rings,1):
        q = np.column_stack((row[:-1,0],row[:-1,4],row[1:,1],row[1:,0]))
        phi = torsions(xyz[q])
        angles.extend(abs((phi+90)%180-90))
        for part in split_chain(phi,45.):
            ids = row[part].ravel().tolist()
            idx = len(segments)
            core = xyz[ids]
            cores.append(core)
            single[idx] = dict(number=idx+1, mol_id=mol,
                               local_atom_numbers_one_based=[i-slices[mol][0]+1 for i in ids])
            atoms = [(el[i],xyz[i].tolist()) for i in ids]
            for i in ids:
                for j in near[i]:
                    if j not in ids:
                        vec = xyz[j]-xyz[i]
                        cap = xyz[j] if el[j]=="H" else xyz[i]+1.08*vec/np.linalg.norm(vec)
                        atoms.append(("H",cap.tolist()))
            if len(atoms) != 7*len(part)+2 or pdist([x[1] for x in atoms]).min() < .75:
                raise ValueError(f"invalid hydrogen caps on segment {idx+1}")
            segments.append(dict(id=f"S{idx+1:04}",chain=mol,first=int(part[0]+1),
                                 last=int(part[-1]+1),rings=len(part),atom_ids=[i+1 for i in ids],
                                 position=core.mean(0).tolist(),atoms=atoms))
    pairs = []
    for i,j,image,d in contact_images(cores,np.diag(box),6.,include_self=True):
        a,b = segments[i],segments[j]
        same = a["chain"] == b["chain"]
        intra = same and not image.any()
        rec = dict(fragment_id=[i,j],mol_id=[a["chain"],b["chain"]],b_image=image.tolist(),
                   min_angstrom=d,same_molecule=same,intramolecular=intra)
        atoms, cut, meta = _capped_pair(rec,single,slices,near,el,xyz,np.diag(box),1.08)
        direct = bool(meta["direct_bonds_local_one_based"])
        if direct != (intra and b["first"]==a["last"]+1):
            raise ValueError("inconsistent direct link")
        if len(atoms) != len(a["atoms"])+len(b["atoms"])-2*int(direct):
            raise ValueError("unexpected cap count")
        mind = float(pdist([r for e,r in atoms]).min())
        if mind < .75:
            raise ValueError(f"clashing caps for pair {i},{j} at {mind}")
        pairs.append(dict(id=f"P{len(pairs)+1:04}",source=a["id"],target=b["id"],
                          image=image.tolist(),d_A=d,cut=cut,atoms=atoms,
                          kind="bonded" if direct else ("fold" if intra else "inter"),
                          n_rings=[a["rings"],b["rings"]],min_atom_A=mind))
    if sum(p["kind"]=="bonded" for p in pairs) != len(segments)-24:
        raise ValueError("missing backbone connection")
    summary = dict(segments=len(segments),longest=max(s["rings"] for s in segments),
                   contacts=len(pairs),max_qm_atoms=max(len(p["atoms"]) for p in pairs),
                   types={k:sum(p["kind"]==k for p in pairs) for k in ("bonded","fold","inter")},
                   bond_range_A=[float(lengths.min()),float(lengths.max())],
                   by_threshold={str(c):int((np.array(angles)>=c).sum())+24 for c in [30,40,45,50,60]})
    data = dict(schema="p3ht-capped-1",box=box.tolist(),summary=summary,sites=segments,pairs=pairs,
                hashes={p:file_hash(p) for p in ["order.csv","final.gro","final.xvg","system.top","all-atom/p3ht.data"]})
    write_result(Path("sites.json"), data)
    np.savetxt("relaxed-torsions.csv",np.array(angles).reshape(24,19),delimiter=",")
    for name, rows in [("relaxed-segments",segments),("contacts",pairs)]:
        with open(name+".csv","w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=[k for k in rows[0] if k not in ("atoms","atom_ids")],
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    print(summary)


if __name__ == "__main__":
    build()
