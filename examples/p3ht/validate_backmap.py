"""Independent checks for the 24 × DP20 demonstration, run next to backmap.input."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from cube.workflow.hdf_archive import read_fragment_frame
from cube.workflow.lammps import LammpsTrajectory
from cube.workflow.control import load_input
from transport import read_frames, make_network, reference, SEED

root = Path("all-atom")
report = json.loads((root/"report.json").read_text())
assert report["summary"]["step"] == 75000 and report["time_ps"] == 300.
config = load_input(root/"extract.input")
reader = LammpsTrajectory(config.sections[config.extraction_name])
try:
    molecules, cell, time, _ = reader.read(0)
finally:
    reader.stream.close()
assert len(molecules) == 24 and time == 300.
degree = np.bincount(np.array(reader.bonds).ravel())
for mol in molecules:
    assert Counter(mol.elements) == {"C": 200, "H": 282, "S": 20}
    assert all(degree[i] in {"H": (1,), "S": (2,), "C": (3, 4)}[e]
               for i, e in zip(mol.indices, mol.elements))
    assert np.sum(degree[mol.indices] == 3) == 80
segments = json.loads((root/"segments.json").read_text())
assert sorted(a for s in segments for a in s["atoms"]) == list(range(1, 12049))
archive = read_fragment_frame(root/"fragments/geometry.cube.h5", 0)
lookup = {(s["chain"], s["fragment"]): s for s in segments}
assert len(lookup) == len(archive["one_fragment"]) == len(segments)
for frag in archive["one_fragment"]:
    ch = frag["mol_id"]
    ring = lookup[ch, frag["number"]]["ring_atoms"]
    assert [k+(ch-1)*502 for k in frag["local_atom_numbers_one_based"]] == ring

# Independent absolute twist from the two planes meeting along the C-C link.
with (root/"atom_map.csv").open() as inp:
    mapping = list(csv.DictReader(inp))
xyz = np.vstack([m.positions for m in molecules])
ids = np.array([int(r["id"])-1 for r in mapping if r["element"] == "S"]).reshape(24, 20)
a, b = ids[:, :-1], ids[:, 1:]
bridge = xyz[b+1]-xyz[a+4]
left = np.cross(bridge, xyz[a]-xyz[a+4])
right = np.cross(bridge, xyz[b]-xyz[b+1])
twist = np.degrees(np.arccos(np.clip(np.abs((left*right).sum(-1)) / (
    np.linalg.norm(left, axis=-1)*np.linalg.norm(right, axis=-1)), 0., 1.)))
with (root/"torsions.csv").open() as inp:
    links = list(csv.DictReader(inp))
np.testing.assert_allclose(twist.ravel(), [float(r["twist_deg"]) for r in links], rtol=0, atol=1e-6)
assert np.array_equal(twist.ravel() >= 45, [int(r["split"]) for r in links])
assert sum(s["length"] for s in segments) == 480
pairs = archive["two_fragment"]
out = dict(atoms=len(mapping), bonds=len(reader.bonds), chains=len(molecules),
           intrachain_pairs=sum(bool(r["intramolecular"]) for r in pairs),
           interchain_pairs=sum(not bool(r["same_molecule"]) for r in pairs),
           same_chain_image_pairs=sum(r["same_molecule"] and not r["intramolecular"] for r in pairs),
           total_fragment_pairs=len(pairs), segments=len(segments),
           at_cutoff={v:int((twist >= v).sum())+24 for v in (30, 40, 45, 50, 60)},
           lengths=dict(Counter(s["length"] for s in segments)),
           near_45=int((np.abs(twist-45.) < 5).sum()))
frame = dict(read_frames())[75000]
np.testing.assert_allclose(np.diag(cell), frame[0])
for source, flags in (("cg", None), ("aa", twist >= 45)):
    values = []
    for seed in range(SEED, SEED+10):
        network = make_network(frame, 75000, seed=seed, aa_breaks=flags)
        if seed == SEED and source == "aa":
            assert list(network["provenance"]["backbone_ids"].values()) == [s["p1_ids"] for s in segments]
            Path("aa-segment-network.json").write_text(json.dumps(network, indent=2))
        summary = reference(network)[0]
        assert summary["rank"] == 3
        values.append(summary["mu_cm2_Vs"])
    out[source] = dict(sites=summary["sites"], rank=summary["rank"], intra=summary["intra"],
                       inter=summary["inter"], median_cm2_Vs=float(np.median(values)), values=values)
print(json.dumps(out, indent=2))
Path("validation.json").write_text(json.dumps(out, indent=2))
