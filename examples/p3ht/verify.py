"""Regression checks on the actual final frame, including a finite-chain control."""
import json
from pathlib import Path

import numpy as np
from transport import SEED, read_frames, backbone, make_network, reference

frames = dict(read_frames())
assert sorted(frames) == list(range(0, 75001, 2500))
frame = frames[75000]
box, xyz, typ = frame
p, _ = backbone(frame)
net = json.loads(Path("network.json").read_text())
rebuilt = make_network(frame, 75000)
# Norm rounding can differ by an ulp between BLAS implementations.
contacts = net["provenance"]["nearest_contact_angstrom"]
computed = rebuilt["provenance"]["nearest_contact_angstrom"]
assert contacts.keys() == computed.keys()
for pair, distance in contacts.items():
    np.testing.assert_allclose(distance, computed[pair], atol=1e-12, rtol=0)
rebuilt["provenance"]["nearest_contact_angstrom"] = contacts
assert net == rebuilt
data, _ = reference(net)
assert data["rank"] == 3

# Integer shifts of complete chains must not change channels or transport.
rng = np.random.default_rng(SEED)
shift = rng.integers(-3, 4, size=(24, 3)).repeat(60, axis=0)
moved = make_network((box, xyz + shift * box, typ), 75000)
assert net["pairs"] == moved["pairs"]
np.testing.assert_allclose(data["mu_cm2_Vs"], reference(moved)[0]["mu_cm2_Vs"], rtol=1e-9)

# Compare with a dense all-pairs calculation independent of the contact tree.
members = net["provenance"]["backbone_ids"]
assert sorted(k for v in members.values() for k in v) == (p.ravel()+1).tolist()
owner = {k-1: s for s, v in members.items() for k in v}
pos = {s["id"]: np.asarray(s["position_angstrom"]) for s in net["sites"]}
center = {s: xyz[np.array(v)-1].mean(axis=0) for s, v in members.items()}
local = {a: xyz[a]-center[s]+pos[s] for a, s in owner.items()}
edges = {(e["source"], e["target"], tuple(e["image"])) for e in net["pairs"]
         if e["source"][:3] != e["target"][:3]}
i, j = np.triu_indices(p.size, 1)
a, b = p.ravel()[i], p.ravel()[j]
d = xyz[b]-xyz[a]
r = np.linalg.norm(d-box*np.rint(d/box), axis=1)
pairs = set()
for k in np.flatnonzero((r < 7) & (a//60 != b//60)):
    im = -np.rint((local[b[k]]-local[a[k]])/box).astype(int)
    pairs.add((owner[a[k]], owner[b[k]], tuple(im)))
assert edges == pairs

for c in range(1, 25):
    sites = [s for s in net["sites"] if s["id"].startswith(f"C{c:02}_")]
    names = {s["id"] for s in sites}
    inner = [e for e in net["pairs"] if e["source"] in names and e["target"] in names]
    assert len(inner) == len(sites)-1
    for e in inner:
        s, t = e["source"], e["target"]
        np.testing.assert_allclose(pos[t]-pos[s]+box*e["image"], center[t]-center[s], atol=1e-10)
    if inner:
        ref, _ = reference(dict(net, sites=sites, pairs=inner,
                                provenance={"nearest_contact_angstrom": {}}))
        assert ref["rank"] == 0 and abs(ref["mu_cm2_Vs"]) < 1e-12
print("PASS 31 frames, 480 unique backbone beads, all interchain images, "
      "24 open chains, integer-shift invariance and 3D percolation")
