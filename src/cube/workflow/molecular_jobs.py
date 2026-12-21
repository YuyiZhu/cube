"""Per-frame single points and transfer integrals, with one isolated worker per GPU."""

import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from cube._files import file_hash, fingerprint, write_result
from cube.quantum.config import needs_monomers
from .resources import molecular_workers, prerequisite_settings, THREAD_VARS
from .control import scf_config
from .frame_geometry import pair_geometry


def _pair(item, settings, resume):
    if "method-data-dir" in settings:
        return _pair_data(item, settings, resume)
    from cube.quantum.checkpoints import calculate_from_checkpoints
    from cube.quantum.control import TransferControl
    from .scf import translated_checkpoint, run_single_point

    started = time.monotonic()
    a_id, b_id = item["mol_i"], item["mol_j"]
    atoms, n_a = item["atoms"], item["n_a"]
    pair_dir = Path(item["directory"])
    embedded = settings.get("use-qmmm", False)
    pod_only = not needs_monomers(settings)
    field = None
    if embedded:
        from .embedding import archived_dimer_field
        field = archived_dimer_field(*item["field_source"], atoms)
    if embedded and not pod_only:
        a, b = [run_single_point(fragment, settings, pair_dir / label, resume=resume,
                                 embedding=field, transfer=True)
                for label, fragment in (("a", atoms[:n_a]), ("b", atoms[n_a:]))]
    elif not pod_only:
        a, b = item["a"], item["b"]
    dimer = item.get("precomputed_ab")
    if dimer is None:
        dimer = run_single_point(atoms, settings, pair_dir / "ab", resume=resume,
                                 embedding=field, transfer=embedded)
    elif file_hash(Path(dimer["checkpoint"])) != dimer["checkpoint_sha256"]:
        raise ValueError("dimer checkpoint changed before projection")
    output = pair_dir / "transfer.json"
    task_key = fingerprint(
        {
            **({"partition_a_atoms": n_a} if pod_only else
               {"a": a["checkpoint_sha256"], "b": b["checkpoint_sha256"]}),
            "dimer": dimer["checkpoint_sha256"],
            **({"fragment_pair": item["fragment_pair"]} if "fragment_pair" in item else {}),
            "settings": {
                k: v for k, v in settings.items() if k not in ("gpu-count", "cpu-cores")
            },
        }
    )
    result = None
    if output.exists():
        previous = json.loads(output.read_text())
        if not resume or previous.get("workflow_fingerprint") != task_key:
            raise ValueError(
                f"existing transfer task {output}; use --resume with identical inputs"
            )
        if previous["status"] == "completed":
            for source in previous["input"]["checkpoints"].values():
                if (
                    not Path(source["path"]).is_file()
                    or file_hash(source["path"]) != source["sha256"]
                ):
                    raise ValueError(
                        "cannot resume: coupling checkpoint missing/changed"
                    )
            result = previous
    was_reused = result is not None
    if result is None:
        checkpoints = {"dimer": Path(dimer["checkpoint"])}
        groups = None
        if pod_only:
            groups = (list(range(n_a)), list(range(n_a, len(atoms))))
        elif embedded:
            a_path, b_path = Path(a["checkpoint"]), Path(b["checkpoint"])
        else:
            a_path = translated_checkpoint(a["checkpoint"], atoms[:n_a], pair_dir / "a.chk")
            b_path = translated_checkpoint(b["checkpoint"], atoms[n_a:], pair_dir / "b.chk")
        if not pod_only:
            checkpoints.update(fragment_a=a_path, fragment_b=b_path)
        provenance = {
            "schema_version": 1,
            "format": "cube-sections-1",
            "path": item["control_path"],
            "sha256": item["control_sha256"],
            "dimer": item["id"],
        }
        if "fragment_pair" in item:
            provenance["fragment_pair"] = item["fragment_pair"]
        job = TransferControl(
            checkpoints,
            scf_config(settings),
            tuple(settings["transfer-integrals-method"]),
            tuple(settings["carriers"]),
            settings.get("assume-equivalent", False),
            False,
            None,
            groups,
            output,
            provenance,
            moo_scale_ev=settings.get("moo_scale_ev"),
            fo_xc=settings["method"] if "fo_dft" in settings["transfer-integrals-method"] else None,
        )
        result = calculate_from_checkpoints(job, canonicalize_embedded=embedded)
        result["workflow_fingerprint"] = task_key
        write_result(output, result)
    return _pair_result(item, settings, started, result, output, was_reused)


def _check_pair_fragments(name, payload, n_a, total):
    """Keep both molecules of the MD pair intact, including the periodic image."""
    expected = (range(1, n_a + 1), range(n_a + 1, total + 1))
    if name == "aom":
        for key, group in zip(("pi_a", "pi_b"), expected):
            rows = payload.get(key)
            if not isinstance(rows, list) or not rows or any(
                not isinstance(row, list) or len(row) != 4
                or any(type(i) is not int or i not in group for i in row[:3]) for row in rows
            ):
                raise ValueError(f"AOM {key} centers and anchors must belong to the corresponding dimer fragment")
    else:
        fragments = payload.get("fragments")
        if not isinstance(fragments, list) or len(fragments) != 2 or any(
            not isinstance(ids, list) or any(type(i) is not int for i in ids)
            or sorted(ids) != list(group) for ids, group in zip(fragments, expected)
        ):
            raise ValueError(f"{name} fragments must match the complete A and B molecules of the dimer")


def _pair_data(item, settings, resume):
    from cube.quantum.transfer_data import data_control
    started = time.monotonic()
    output = Path(item["directory"]) / "transfer.json"
    provenance = dict(path=item["control_path"], sha256=item["control_sha256"], dimer=item["id"])
    job = data_control(Path(item["method_data"]), settings["transfer-integrals-method"],
                       settings["carriers"], output, provenance)
    key = fingerprint(dict(atoms=item["atoms"], n_a=item["n_a"], sources=job.sources, settings=settings,
                           partition="whole_molecules"))
    reused = output.exists()
    if reused:
        result = json.loads(output.read_text())
        if not resume or result.get("workflow_fingerprint") != key or result.get("status") != "completed":
            raise ValueError(f"existing method-data task {output}; use --resume with identical inputs")
    else:
        from cube.quantum.geometry import read_xyz, normalize_atoms
        for channel in job.inputs.values():
            for name, payload in channel.items():
                if name == "aom" and "xyz_file" in payload:
                    coordinates = read_xyz(payload["xyz_file"])
                elif name in ("almo", "msdft2", "cdft") and "atoms" in payload:
                    if payload.get("threads", 1) > settings["threads"]:
                        raise ValueError("method data requests more threads than the workflow allows")
                    coordinates = normalize_atoms(payload["atoms"])
                else:
                    continue
                import numpy as np
                atoms = normalize_atoms(item["atoms"])
                _check_pair_fragments(name, payload, item["n_a"], len(atoms))
                if ([x[0] for x in atoms] != [x[0] for x in coordinates] or
                        not np.allclose([x[1] for x in atoms], [x[1] for x in coordinates], rtol=0, atol=1e-5)):
                    raise ValueError("method data and frame geometry differ, check dimer ID and periodic image")
        result = job.calculate()
        result["workflow_fingerprint"] = key
        write_result(output, result)
    return _pair_result(item, settings, started, result, output, reused)


def _pair_result(item, settings, started, result, output, was_reused):
    a_id, b_id = item["mol_i"], item["mol_j"]
    outcome = {
        "status": result["status"],
        "output": str(output.resolve()),
        "reused": was_reused,
        "elapsed_seconds": time.monotonic() - started,
    }
    row = {
        "dimer": item["id"],
        "mol_i": a_id,
        "mol_j": b_id,
        "core_min_angstrom": item["distance"],
        "result_json": str(output.resolve()),
    }
    method = settings["transfer-integrals-method"][0]
    for carrier, column in (("hole", "VH_meV"), ("electron", "VL_meV")):
        value = result["results"].get(carrier, {}).get("methods", {}).get(method, {})
        block = value.get("coupling_mev")
        row[column] = (
            block[0][0]
            if block and len(block) == len(block[0]) == 1
            else value.get("scalar_magnitude_mev")
        )
    return outcome, row


def _calculate(kind, item, settings, resume):
    from .scf import run_single_point

    if kind == "monomer":
        field = None
        if "field_source" in item:
            from .embedding import archived_monomer_field
            field = archived_monomer_field(*item["field_source"], item["atoms"])
        return run_single_point(
            item["atoms"], settings, Path(item["prefix"]), resume=resume, embedding=field, transfer=field is not None
        )
    return _pair(item, settings, resume)


def _run_batch(kind, items, settings, resume, *, slurm=None, context=None):
    if not items:
        return []
    use_gpu = settings["qc-engine"] == "gpu-pyscf"
    count = molecular_workers(settings)
    base_request = dict(kind=kind, settings=settings, resume=resume, context=context)
    if slurm is not None:
        from .slurm import run_batch
        return run_batch(slurm, dict(base_request, items=items), count)
    if not use_gpu and count == 1:
        return [_calculate(kind, item, settings, resume) for item in items]
    from cube.dos.resources import available_cpus, gpu_tokens

    cpus = available_cpus()
    actual = min(count, len(items))
    if actual * settings["threads"] > len(cpus):
        raise ValueError("insufficient available logical CPUs for molecular workers")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if use_gpu and mask is None:
        import cupy

        visible = cupy.cuda.runtime.getDeviceCount()
        if count > visible:
            raise ValueError(f"gpu-count={count}, only {visible} CUDA devices visible")
    devices = gpu_tokens(count, mask)[:actual] if use_gpu else [None] * actual
    workers = len(devices)
    with tempfile.TemporaryDirectory(prefix="cube-qc-") as tmp:

        def shard(rank):
            token = devices[rank]
            threads = str(settings["threads"])
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=token or "")
            env.update(dict.fromkeys(THREAD_VARS, threads))
            env["PYTHONPATH"] = os.pathsep.join(
                [str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH", "")]
            )
            dest = Path(tmp) / f"{rank}.json"
            request = dict(
                **base_request,
                items=items[rank::workers],
                cpus=cpus[rank * int(threads) : (rank + 1) * int(threads)],
            )
            proc = subprocess.run(
                [sys.executable, "-m", "cube.workflow.molecular_jobs", str(dest)],
                input=json.dumps(request),
                text=True,
                env=env,
            )
            if proc.returncode:
                message = (
                    dest.read_text()
                    if dest.is_file()
                    else f"worker exited with status {proc.returncode}"
                )
                raise RuntimeError(f"{kind} worker on CUDA device {token}: {message}")
            return json.loads(dest.read_text())

        results = [None] * len(items)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for rank, entries in enumerate(pool.map(shard, range(workers))):
                results[rank::workers] = entries
        return results


def monomer_points(records, settings, directory, cache, resume, data=None, *, slurm=None, dispatch=None):
    from .runner import _atoms

    keys = {}
    pending = []
    embedded = settings.get("use-qmmm", False)
    if embedded and (data is None or "archive_path" not in data):
        raise ValueError("one-mol use-qmmm requires an HDF5 archive with monomer MM neighbors")
    for record in records:
        mol = record["id"]
        prefix = str(directory / mol)
        atoms = _atoms(record)
        key = fingerprint(
            dict(prefix=prefix, atoms=atoms, config=asdict(scf_config(settings)))
        )
        keys[mol] = key
        if embedded or key not in cache:
            item = dict(id=mol, prefix=prefix, atoms=atoms)
            if embedded:
                item["field_source"] = (data["archive_path"], data["archive_frame_row"], mol)
            pending.append(item)
    results = (dispatch("monomer", pending, settings, resume) if dispatch else
               _run_batch("monomer", pending, settings, resume, slurm=slurm))
    if embedded:
        return {item["id"]: result for item, result in zip(pending, results, strict=True)}
    for item, result in zip(pending, results, strict=True):
        cache[keys[item["id"]]] = result
    return {mol: cache[key] for mol, key in keys.items()}


def dimer_points(
    data, pairs, settings, mono_settings, cache, control_path, control_sha256, resume, *, slurm=None,
    shared=None, dispatch=None
):
    from .runner import _atoms

    directory = Path(settings.get("output", data["root"] / "qc/two-mol"))
    mono_dir = Path(mono_settings.get("output", data["root"] / "qc/one-mol"))
    monomers = {r["id"]: r for r in data["monomers"]}
    needed = dict.fromkeys(str(p[k]) for p in pairs for k in ("mol_i", "mol_j"))
    if not needed.keys() <= monomers.keys():
        raise ValueError("dimer refers to an absent monomer")
    mono_settings = prerequisite_settings(mono_settings, settings)
    embedded = settings.get("use-qmmm", False)
    if embedded and "archive_path" not in data:
        raise ValueError("two-mol use-qmmm requires an HDF5 archive with dimer MM neighbors")
    pod_only = not needs_monomers(settings)
    if mono_settings.get("use-qmmm") and not embedded:
        # The vacuum pair requires vacuum fragments with the pair QC settings.
        mono_settings = dict(settings, **{"use-qmmm":False})
        mono_dir = directory / "vacuum-monomers"
        shared = None
    items = []
    for pair in pairs:
        a_id, b_id = str(pair["mol_i"]), str(pair["mol_j"])
        ab = pair_geometry(pair, monomers, data.get("lattice_angstrom"))
        atoms = _atoms(ab)
        n_a = ab["atom_count_a"]
        if (
            type(n_a) is not int
            or n_a != len(monomers[a_id]["elements"])
            or len(atoms) - n_a != len(monomers[b_id]["elements"])
        ):
            raise ValueError("dimer/monomer atom counts do not match")

        sources = {}
        if "method-data-dir" in settings:
            label = f"frame{data['frame']:04d}" if "frame" in data else "dataset"
            source = Path(settings["method-data-dir"]) / label / (pair["id"] + ".json")
            if not source.is_file():
                raise ValueError(f"missing transfer input {source}")
            sources["method_data"] = str(source)
        elif embedded:
            sources["field_source"] = (data["archive_path"], data["archive_frame_row"], pair["archive_pair_row"])
        items.append(
            dict(
                id=pair["id"],
                mol_i=a_id,
                mol_j=b_id,
                atoms=atoms,
                n_a=n_a,
                **sources,
                distance=pair.get("core_min_angstrom"),
                directory=str(directory / pair["id"]),
                control_path=str(control_path),
                control_sha256=control_sha256,
            )
        )
    if items and not embedded and not pod_only:
        if shared is not None:
            # AB has no orbital dependency. Prepare it while A and B are still running.
            batch = [dict(id=i["id"], atoms=i["atoms"], prefix=str(Path(i["directory"]) / "ab"))
                     for i in items]
            ab_points = _run_batch("monomer", batch, settings, resume)
            for item, ab in zip(items, ab_points, strict=True):
                item["precomputed_ab"] = {k: ab[k] for k in ("checkpoint", "checkpoint_sha256")}
            from .parallel import await_monomers
            await_monomers(shared, mono_dir, cache)
        points = monomer_points([monomers[m] for m in needed], mono_settings, mono_dir,
                                 cache, resume, slurm=slurm, dispatch=dispatch)
        for item in items:
            for key, mol in (("a", item["mol_i"]), ("b", item["mol_j"])):
                item[key] = {k: points[str(mol)][k] for k in ("checkpoint", "checkpoint_sha256")}
    results = (dispatch("dimer", items, settings, resume) if dispatch else
               _run_batch("dimer", items, settings, resume, slurm=slurm))
    outputs = {
        item["id"]: outcome for item, (outcome, _) in zip(items, results, strict=True)
    }
    csv_rows = [row for _, row in results]
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        with (Path(tmp) / "transfer_integrals.csv").open("w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "dimer",
                    "mol_i",
                    "mol_j",
                    "core_min_angstrom",
                    "VH_meV",
                    "VL_meV",
                    "result_json",
                ],
            )
            writer.writeheader()
            writer.writerows(csv_rows)
        os.replace(
            Path(tmp) / "transfer_integrals.csv", directory / "transfer_integrals.csv"
        )
    complete = all(v["status"] == "completed" for v in outputs.values())
    return {
        "status": "completed" if complete else "partial",
        "count": len(outputs),
        "csv": str(directory / "transfer_integrals.csv"),
        "outputs": outputs,
    }


def execute_request(request, *, cache=None):
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, request["cpus"])
    device = None
    if request["settings"]["qc-engine"] == "gpu-pyscf":
        import cupy

        if cupy.cuda.runtime.getDeviceCount() != 1:
            raise ValueError("expected exactly one GPU visible to this worker")
        pci = cupy.cuda.Device(0).pci_bus_id
        device = {
            "visible_device": os.environ["CUDA_VISIBLE_DEVICES"],
            "node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
            "pci_bus_id": pci.decode() if isinstance(pci, bytes) else str(pci),
        }
    if request["kind"] == "reorganization":
        from .reorganization_task import reorganization_shard
        results = reorganization_shard(request, cache=cache)
    else:
        results = [_calculate(request["kind"], item, request["settings"], request["resume"])
                   for item in request["items"]]
    for entry in results:
        record = entry[0] if request["kind"] == "dimer" else entry
        record["worker_cpus"] = request["cpus"]
        record["worker_node"] = os.environ.get("SLURMD_NODENAME") or socket.gethostname()
        if device is not None:
            record["worker_gpu"] = device
    return results, device


def main():
    destination = Path(sys.argv[1])
    try:
        request = json.load(sys.stdin)
        results, _ = execute_request(request)
        write_result(destination, results)
    except Exception as exc:
        destination.write_text(f"{type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
