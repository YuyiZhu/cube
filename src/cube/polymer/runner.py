"""Standalone Cube $polymer task."""
import csv
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from cube._files import file_hash, fingerprint, write_result
from cube.workflow.lammps import LammpsTrajectory
from .p3ht import MASS, Model
from .relax import Fit, norms
from .segments import analyze


def load(settings):
    t = LammpsTrajectory(settings, type_labels={1: "P1", 2: "P2", 3: "P3"})
    try:
        if settings["frame"] >= len(t.offsets):
            raise ValueError("frame index exceeds trajectory")
        return Model(t, settings["frame"])
    finally:
        t.stream.close()


def save_geometry(root, m, xyz):
    n = len(xyz)
    coords = [" ".join(f"{k:.10f}" for k in x) for x in xyz]
    with (root/"p3ht.xyz").open("w") as out:
        print(n, file=out)
        lattice = " ".join(map(str, np.diag(m.box).ravel()))
        print(f'Lattice="{lattice}" Properties=species:S:1:pos:R:3 pbc="T T T"', file=out)
        for e, position in zip(m.elements, coords):
            print(e, position, file=out)
    with (root/"p3ht.data").open("w") as data, (root/"p3ht.dump").open("w") as dump, \
            (root/"atom_map.csv").open("w") as mapping:
        print("P3HT geometry only; zero placeholder charges; no force field\n", file=data)
        print(n, "atoms\n", len(m.bonds), "bonds\n\n3 atom types\n1 bond types\n", file=data)
        print(f"ITEM: TIME\n{m.time*1000:.12g}\nITEM: TIMESTEP\n{m.step}", file=dump)
        print(f"ITEM: NUMBER OF ATOMS\n{n}\nITEM: BOX BOUNDS pp pp pp", file=dump)
        for axis, side in zip("xyz", m.box):
            print(0, side, axis+"lo", axis+"hi", file=data)
            print(0, side, file=dump)
        print("\nMasses\n", file=data)
        kinds = {e: i for i, e in enumerate(MASS, 1)}
        for e, kind in kinds.items():
            print(kind, MASS[e], file=data)
        print("\nAtoms # full\n", file=data)
        print("ITEM: ATOMS id mol type xu yu zu", file=dump)
        print("id,chain,repeat,element,cg_id", file=mapping)
        for mol, units in m.units.items():
            for r, unit in enumerate(units, 1):
                for i in unit:
                    e = m.elements[i]
                    print(i+1, mol, kinds[e], 0, coords[i], file=data)
                    print(i+1, mol, kinds[e], coords[i], file=dump)
                    print(i+1, mol, r, e, m.ids[m.owner[i]], sep=",", file=mapping)
        print("\nBonds\n", file=data)
        for n, (i, j) in enumerate(m.bonds, 1):
            print(n, 1, i+1, j+1, file=data)
    (root/"elements.txt").write_text("".join(f"{t} {e}\n" for e, t in kinds.items()))


def save_segments(root, m, segments, links):
    write_result(root/"segments.json", segments)
    for name, rows in [("segments", segments), ("torsions", links)]:
        with (root/f"{name}.csv").open("w", newline="") as f:
            keys = [k for k, v in rows[0].items() if not isinstance(v, list)]
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    with (root/"core.txt").open("w") as f:
        for mol, groups in m.units.items():
            first = groups[0][0]
            print(f"$chain_{mol}\nmolecule-ids = {mol}", file=f)
            for s in segments:
                if s["chain"] == mol:
                    print(f"fragment_{s['fragment']} =", *(a-first for a in s["ring_atoms"]), file=f)
            print("$end", file=f)
    (root/"extract.input").write_text("""$get_dimers_monomers_fragments
do = 1
lammps-data = p3ht.data
lammps-dump = p3ht.dump
lammps-units = real
element-map = elements.txt
fragment-file = core.txt
frame = -1
dimers_cutoff = 6
fragments_cutoff = 6
format = hdf5
output = fragments
$end
""")


def run(settings, *, resume=False):
    root = Path(settings["output"])
    started = time.monotonic()
    sources = {key: file_hash(settings[key]) for key in ("lammps-data", "lammps-dump")}
    modules = {p.name: file_hash(p) for p in Path(__file__).parent.glob("*" + Path(__file__).suffix)}
    key = fingerprint([settings, sources, modules])
    if root.exists():
        if not resume or not (root/"report.json").is_file():
            raise ValueError("choose a new polymer output directory or --resume a completed task")
        old = json.loads((root/"report.json").read_text())
        if (old["fingerprint"] != key or old["report_sha256"] != fingerprint(
                {k: v for k, v in old.items() if k != "report_sha256"}) or
                any(Path(name).name != name or file_hash(root/name) != digest
                    for name, digest in old["outputs"].items())):
            raise ValueError("polymer settings, inputs, implementation or output changed")
        return dict(old["summary"], reused=True)
    model = load(settings)
    fit = Fit(model)
    initial = fit.quality(model.initial)
    print(f"cube: reconstructing {len(model.elements)} atoms in {len(model.chains)} chains", flush=True)
    xyz, stages = fit.run(settings["iterations"])
    quality = fit.quality(xyz)
    deviation = norms(model.com(xyz)-model.cg)[np.vstack(list(model.chains.values()))]
    quality["rms_by_bead_A"] = np.sqrt(np.mean(deviation**2, axis=0)).tolist()
    segments, links = analyze(model, xyz, settings["torsion-cutoff"])
    # Geometry acceptance gates, not an assertion of thermodynamic equilibration.
    ok = (quality["severe_contacts"] == 0 and quality["bond_max_error_A"] < .1
          and quality["ring_max_out_of_plane_A"] < .1 and quality["rms_by_bead_A"][0] < 1.)
    summary = dict(status="completed" if ok else "partial", atoms=len(xyz), bonds=len(model.bonds),
                   repeats=len(deviation), chains=len(model.chains), segments=len(segments),
                   step=model.step, output=str(root), reused=False)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        stage = Path(temp)/"out"
        stage.mkdir()
        save_geometry(stage, model, xyz)
        save_segments(stage, model, segments, links)
        report = dict(schema="cube-polymer-1", summary=summary, fingerprint=key, settings=settings,
                      model_scope="HT P3HT, H capped, geometric fit only; no partial charges or force field",
                      sources=sources, box_A=model.box.tolist(), time_ps=model.time,
                      initial=initial, geometry=quality, stages=stages,
                      cg_segments=len(model.chains)+sum(r["cg_split"] for r in links),
                      changed_links=sum(r["split"] != r["cg_split"] for r in links),
                      elapsed_s=time.monotonic()-started,
                      outputs={p.name: file_hash(p) for p in stage.iterdir()})
        report["report_sha256"] = fingerprint(report)
        write_result(stage/"report.json", report)
        stage.rename(root)
    return summary
