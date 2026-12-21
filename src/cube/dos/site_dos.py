"""Sample the solid-state distributions of electron affinity and ionization energy."""

import csv
import json
import math
from pathlib import Path
import shutil
import time

import h5py
import numpy as np

from cube.quantum.cli import _write_result
from cube.workflow.dimers import file_hash, fingerprint
from cube.workflow.hdf_archive import verify_content

EV = 27.211386245981
CHARGES = {"neu": 0, "cat": 1, "ani": -1}


def sampling(h5, selected):
    if (
        str(h5.attrs.get("coordinate_unit", "angstrom")).lower() != "angstrom"
        or h5.attrs.get("time_unit", "ps") != "ps"
    ):
        raise ValueError("gdma-thole expects angstrom and ps in the MD archive")
    ids = list(map(int, h5["topology/molecule_id"][:]))
    frames = list(map(int, h5["frames/id"][:]))
    times = h5["frames/time_ps"][:]
    if (
        not ids
        or len(ids) != len(set(ids))
        or not frames
        or len(frames) != len(set(frames))
        or len(frames) != len(times)
        or not np.isfinite(times).all()
    ):
        raise ValueError("invalid frame, time or molecule IDs in the MD archive")
    indices = {f: i for i, f in enumerate(frames)}
    selected = frames if selected is None else selected
    if set(selected) - indices.keys():
        raise ValueError(f"unknown MD frame IDs: {sorted(set(selected) - indices.keys())}")
    return [(f, indices[f], float(times[indices[f]])) for f in selected], ids


def site_rows(gas, sources, frames, ids):
    for s, q in CHARGES.items():
        rec = gas[s]
        if (
            rec.get("state") != s
            or rec.get("charge") != q
            or rec.get("converged") is not True
            or not math.isfinite(rec["energy_Eh"])
        ):
            raise ValueError(f"invalid or unconverged gas energy for {s}")
    energy = {s: g["energy_Eh"] for s, g in gas.items()}
    gas_ev = {"EA": (energy["neu"] - energy["ani"]) * EV, "IE": (energy["cat"] - energy["neu"]) * EV}
    times = {f: t for f, _, t in frames}
    id_set = set(ids)
    rows = {}
    for path in sources:
        with path.open(newline="") as f:
            for raw in csv.DictReader(f):
                frame, mol = int(raw["frame"]), int(raw["mol"])
                t = float(raw["time_ps"])
                if (
                    frame not in times
                    or mol not in id_set
                    or not math.isclose(t, times[frame], rel_tol=0, abs_tol=1e-6)
                ):
                    raise ValueError(f"unexpected frame, molecule or time in {path}: {frame}, {mol}, {t}")
                if (frame, mol) in rows:
                    raise ValueError(f"duplicate site ({frame}, {mol})")
                row = dict(frame=frame, time_ps=t, mol=mol)
                for state in CHARGES:
                    key = ("neutral" if state == "neu" else state) + "_resid"
                    value = float(raw[key])
                    if not 0 <= value < 4e-6:
                        raise ValueError(f"invalid polarization residual {key} at ({frame}, {mol})")
                    row[key] = value
                for k, s, sign in [("EA", "ani", -1), ("IE", "cat", 1)]:
                    static = sign * float(raw[s + "_static_eV"])
                    induction = sign * float(raw[s + "_induction_eV"])
                    total = gas_ev[k] + static + induction
                    if not math.isfinite(total):
                        raise ValueError(f"nonfinite site energy at ({frame}, {mol})")
                    row.update(
                        {k + "_static_eV": static, k + "_induction_eV": induction, k + "_site_eV": total}
                    )
                rows[frame, mol] = row
    needed = len(times) * len(ids)
    if len(rows) != needed:
        raise ValueError(f"incomplete environment energies: expected {needed} sites, found {len(rows)}")
    return gas_ev, [rows[f, m] for f in times for m in ids]


def write_spectra(out, gas_ev, rows):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(9, 4), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharey=True)
    with (out / "site-energies.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    with (out / "dos-bins.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["quantity", "left_eV", "right_eV", "sites", "density_per_eV"])
        for ax, k, side, color in zip(axes, ["EA", "IE"], [1, -1], ["#007e75", "#405aa1"], strict=True):
            vals = np.array([row[k + "_site_eV"] for row in rows])
            mean, sd = float(vals.mean()), float(vals.std())
            count, edges = np.histogram(vals, bins="fd")
            density = count / (len(vals) * np.diff(edges))
            writer.writerows((k, *line) for line in zip(edges[:-1], edges[1:], count, density))
            ax.bar(
                edges[:-1],
                density,
                width=np.diff(edges),
                align="edge",
                color=color,
                alpha=0.50,
                label="Site histogram",
            )
            if sd > 0:
                axis = np.linspace(mean - 3.5 * sd, mean + 3.5 * sd, 400)
                ax.plot(
                    axis,
                    np.exp(-0.5 * ((axis - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)),
                    color=color,
                    label="Gaussian fit",
                )
            edge = mean + side * 2 * sd
            ax.axvline(edge, ls="--", color="#253a43", label="2σ onset")
            ax.set_xlabel(("Electron affinity" if k == "EA" else "Ionization energy") + " (eV)")
            ax.set_title(f"{k}   μ = {mean:.3f} eV, σ = {sd:.3f} eV", fontsize=10)
            summary[k] = dict(
                gas_eV=gas_ev[k],
                mean_eV=mean,
                sigma_eV=sd,
                onset_2sigma_eV=edge,
                finite_integral=float(density @ np.diff(edges)),
            )
    axes[0].set_ylabel("Probability density (1/eV)")
    axes[0].legend(fontsize=8)
    fig.savefig(out / "site-dos.png", dpi=170)
    return summary


def run_site_dos(settings, *, resume):
    from . import site_model, thole
    from .resources import available_cpus

    started = time.monotonic()
    out = Path(settings["output"])
    output = out / "result.json"
    from .filling import read_site_energies, write_filling
    site_csv = settings.get("site-energies")
    imported = bool(site_csv or "environment-data" in settings)
    with h5py.File(settings["input"], "r") as archive:
        verify_content(archive)
        frames, archive_ids = sampling(archive, settings.get("frames"))
        ids = settings.get("molecules", archive_ids)
        if set(ids) - set(archive_ids):
            raise ValueError("selected molecule is absent from the MD archive")
        paths = [Path(settings["input"])]
        exe = None
        if site_csv:
            paths.append(Path(site_csv))
        elif imported:
            folder = Path(settings["environment-data"])
            gases = {s: folder / (s + ".json") for s in CHARGES}
            sources = [
                folder / f"env-frame{f}-r{settings['inner-radius']:g}-{settings['outer-radius']:g}.csv"
                for f, _, _ in frames
            ]
            paths += [*gases.values(), *sources]
        else:
            exe = shutil.which(settings["gdma-executable"])
            if not exe:
                raise ValueError("GDMA executable not found: " + settings["gdma-executable"])
            paths += [Path(settings[key]) for key, _ in site_model.STATES.values()] + [Path(exe)]
        modules = [
            "site_dos.py",
            "filling.py",
            "site_model.py",
            "checkpoint_pool.py",
            "thole.py",
            "thole_cpu.py",
            "thole_gpu.py",
            "site_worker.py",
            "embedding.cu",
            "resources.py",
            "control.py",
        ]
        request = dict(
            settings=settings,
            source_sha256={str(p): file_hash(p) for p in paths},
            implementation_sha256={m: file_hash(Path(__file__).with_name(
                Path(m).with_suffix(Path(__file__).suffix).name if m.endswith(".py") else m
            )) for m in modules},
        )
        key = fingerprint(request)
        out.mkdir(parents=True, exist_ok=True)
        # A directory lock disappears on process exit, including after an interrupted job.
        import fcntl
        import os

        fd = os.open(out, os.O_RDONLY)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"DOS output is in use: {out}") from exc
            if output.exists():
                old = json.loads(output.read_text())
                if not resume or old.get("fingerprint") != key:
                    raise ValueError(
                        "existing DOS output; --resume requires identical settings and inputs"
                    )
                if old["status"] == "completed":
                    from .checkpoint_pool import complete_outputs
                    if complete_outputs(out, old, repair_qc=not imported):
                        return {**old, "output": str(output), "reused": True}
            elif any(out.iterdir()):
                raise ValueError(f"nonempty DOS output directory: {out}")
            result = dict(
                schema="wren-dos-1",
                mode="gdma-thole",
                scope="solid_carrier_site_energy_distribution",
                fingerprint=key,
                request=request,
                status="running",
                frame_count=len(frames),
                frames=[f for f, _, _ in frames],
                sites=len(ids) * len(frames),
                resources={
                    "cpu_affinity": available_cpus(),
                    "gpu_count": settings["gpu-count"],
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                },
            )
            _write_result(output, result)
            try:
                if site_csv:
                    rows = read_site_energies(site_csv, frames, ids, archive_ids=archive_ids)
                elif imported:
                    gas = {s: json.loads(p.read_text()) for s, p in gases.items()}
                else:
                    gas, sources = site_model.compute(settings, archive, frames, ids, out, exe)
                if not imported:
                    reused = sum(bool(g["scf_reused"]) for g in gas.values())
                    result["scf_checkpoints"] = {"computed": len(gas)-reused, "reused": reused}
                if not site_csv:
                    gas_ev, rows = site_rows(gas, sources, frames, ids)
                    result.update(write_spectra(out, gas_ev, rows), gas_states=gas)
                if site_csv or "frames/cell" in archive:
                    result["electron_filling"] = write_filling(out, archive, frames, rows, settings["temperature"])
                else:
                    result["electron_filling_unavailable"] = "legacy archive lacks frames/cell"
                result.update(status="completed", elapsed_seconds=time.monotonic() - started)
                result["output_sha256"] = {
                    str(p.relative_to(out)): file_hash(p)
                    for p in out.rglob("*")
                    if p.is_file() and not p.is_symlink() and p != output
                }
            except Exception as exc:
                _write_result(output, dict(result, status="failed", error=str(exc)))
                raise
            _write_result(output, result)
            return {**result, "output": str(output), "reused": False}
        finally:
            os.close(fd)
