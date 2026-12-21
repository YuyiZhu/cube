"""Single-node stage parallelism. Only the coordinator publishes workflow.json."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from cube._files import fingerprint, write_result
from .resources import THREAD_VARS


def publish_monomers(directory, mono_dir, entries):
    # One file per output directory. A multi-frame pair stage only needs its own frame.
    ready = directory / (fingerprint(str(mono_dir.resolve())) + ".json")
    write_result(ready, {k: {n: r[n] for n in ("checkpoint", "checkpoint_sha256")}
                         for k, r in entries.items()})


def await_monomers(directory, mono_dir, cache):
    ready = directory / (fingerprint(str(mono_dir.resolve())) + ".json")
    while not (directory / "monomers.done").exists() and not ready.exists():
        if (directory / "monomers.failed").exists():
            raise RuntimeError("cannot project dimers because one-mol failed")
        time.sleep(.1)
    if ready.exists():
        cache.update(json.loads(ready.read_text()))


def partition(info, group):
    allocations = {}
    cpu = gpu = 0
    for task in group:
        row = info["modules"][task]
        cpus = info["cpu_ids"][cpu:cpu + row["cpu"]]
        devices = info["gpu_devices"][gpu:gpu + row["gpu"]]
        if len(cpus) != row["cpu"] or len(devices) != row["gpu"]:
            raise ValueError(f"insufficient parallel allocation for ${task}")
        allocations[task] = dict(cpu_ids=cpus, gpu_devices=devices)
        cpu += len(cpus)
        gpu += len(devices)
    return allocations


def _check_outputs(control, group, extracted):
    from .runner import _dataset_sources
    from .frame_geometry import ArchiveFrame
    paths = {}
    for task in group:
        settings = control.sections[task]
        sources = _dataset_sources(settings, extracted)
        for source in sources:
            if "output" in settings:
                path = Path(settings["output"])
            else:
                if isinstance(source, ArchiveFrame):
                    base = source.path.parent / f"frame{source.frame:04d}"
                else:
                    base = source.parent if source else control.path.parent / "cube-results"
                path = base / ("reorganization" if task == "reorganization-energy" else "qc/" + task)
            path = path.resolve()
            for previous, other in paths.items():
                if other != task and (path.is_relative_to(previous) or previous.is_relative_to(path)):
                    raise ValueError(f"parallel_quantum needs distinct output directories for ${task} and ${other}")
            paths[path] = task


def run_group(control, plan, extracted, resume, protected, report, summary, monomer_cache=None):
    group = plan["parallel_group"]["tasks"]
    _check_outputs(control, group, extracted)
    if plan["parallel_group"].get("mode") == "dynamic":
        from .dynamic import run_dynamic
        return run_dynamic(control, plan, extracted, resume, protected, report, summary, monomer_cache)
    slots = partition(report["resources"], group)
    report["resources"]["parallel_group"] = dict(plan["parallel_group"], assignments=slots)
    for task in group:
        report["tasks"][task] = {"status": "running"}
    write_result(summary, report)
    with tempfile.TemporaryDirectory(prefix="cube-parallel-") as tmp:
        root = Path(tmp)
        payload = dict(control=dict(asdict(control), path=str(control.path)), tasks=plan["tasks"],
                       extracted=str(extracted) if extracted else None, resume=resume,
                       protected={str(k): v for k, v in protected.items()}, group=group)
        write_result(root / "request.json", payload)

        def launch(task):
            slot = slots[task]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(slot["gpu_devices"]))
            env.update(dict.fromkeys((*THREAD_VARS, "OMP_THREAD_LIMIT"), str(len(slot["cpu_ids"]))))
            start = time.time()
            try:
                subprocess.run([sys.executable, "-m", "cube.workflow.parallel", tmp, task,
                                json.dumps(slot["cpu_ids"])], env=env, check=True)
                return json.loads((root / (task + ".json")).read_text())
            except Exception as exc:
                if task == "one-mol":
                    (root / "monomers.failed").touch()
                error = root / (task + ".error")
                return dict(status="failed", reason=error.read_text() if error.exists() else str(exc))
            finally:
                slot.update(start_unix=start, end_unix=time.time())

        with ThreadPoolExecutor(max_workers=len(group)) as pool:
            running = {pool.submit(launch, t): t for t in group}
            for future in as_completed(running):
                report["tasks"][running[future]] = future.result()
                write_result(summary, report)
        failures = [t + ": " + report["tasks"][t]["reason"] for t in group
                    if report["tasks"][t]["status"] == "failed"]
        if failures:
            raise RuntimeError("parallel_quantum failed: " + " | ".join(failures))


def main():
    root, task, ids = sys.argv[1:]
    root = Path(root)
    os.sched_setaffinity(0, json.loads(ids))
    from .control import WorkflowInput
    from .runner import _quantum_stage
    request = json.loads((root / "request.json").read_text())
    raw = request["control"]
    control = WorkflowInput(**dict(raw, path=Path(raw["path"])))
    cache = {}
    shared = root if {"one-mol", "two-mol"} <= set(request["group"]) else None
    try:
        _quantum_stage(control, request["tasks"], task,
                       Path(request["extracted"]) if request["extracted"] else None,
                       request["resume"], {Path(k): tuple(v) for k, v in request["protected"].items()},
                       cache, lambda value: write_result(root / (task + ".json"), value), shared=shared)
        if task == "one-mol" and shared:
            (root / "monomers.done").touch()
    except Exception as exc:
        (root / (task + ".error")).write_text(f"{type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
