"""Resource planning for Cube workflows and allocated Slurm GPU workers."""

import json
import os
from pathlib import Path
import re
import subprocess
import signal
import sys

from cube.dos.resources import available_cpus, gpu_tokens
from cube.quantum.config import needs_monomers

SECTION = "device_source"
FIELDS = {"total_cpu", "total_gpu", "total_mem", "executor", "parallel_quantum"}
QUANTUM_GROUP = ("one-mol", "two-mol", "reorganization-energy")
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def normalize(raw):
    result = {}
    if "executor" in raw:
        executor = raw["executor"].lower()
        if executor not in ("local", "slurm"):
            raise ValueError("executor must be local or slurm")
        result["executor"] = executor
    if "parallel_quantum" in raw:
        mode = raw["parallel_quantum"].lower()
        if mode not in ("0", "1", "dynamic"):
            raise ValueError("parallel_quantum must be 0, 1 or dynamic")
        result["parallel_quantum"] = mode if mode == "dynamic" else int(mode)
        if result["parallel_quantum"] and result.get("executor") == "slurm":
            raise ValueError("parallel_quantum needs executor=local within a single node")
    for key in ("total_cpu", "total_gpu"):
        if key in raw:
            if not re.fullmatch(r"[0-9]+", raw[key]) or (
                key == "total_cpu" and int(raw[key]) < 1
            ):
                raise ValueError(
                    f"{key} requires a nonnegative integer (total_cpu >= 1)"
                )
            result[key] = int(raw[key])
    if "total_mem" in raw:
        match = re.fullmatch(
            r"(\d+(?:\.\d+)?)\s*(MB|GB|TB|MiB|GiB|TiB)", raw["total_mem"], re.I
        )
        if not match:
            raise ValueError(
                "total_mem needs a positive size with MB/GB/TB or MiB/GiB/TiB"
            )
        size, unit = match.groups()
        from decimal import Decimal

        scale = {
            "mb": 10**6,
            "gb": 10**9,
            "tb": 10**12,
            "mib": 2**20,
            "gib": 2**30,
            "tib": 2**40,
        }
        result["total_mem"] = int(Decimal(size) * scale[unit.lower()] / 10**6)
        if result["total_mem"] < 1:
            raise ValueError("total_mem must be at least 1 MB")
    return result


def molecular_workers(settings):
    return (
        settings["gpu-count"]
        or settings.get("cpu-cores", settings["threads"]) // settings["threads"]
    )


def prerequisite_settings(mono, pair):
    # Fragment SCFs are part of the two-mol stage. Its allocation also applies to cache misses.
    settings = dict(mono)
    if settings["qc-engine"] == "gpu-pyscf":
        settings["gpu-count"] = (
            min(settings["gpu-count"], pair["gpu-count"]) if pair["gpu-count"] else 1
        )
    settings.pop("cpu-cores", None)
    if "cpu-cores" in pair:
        settings["cpu-cores"] = pair["cpu-cores"]
    return settings


def demand(name, s):
    if name in ("one-mol", "two-mol", "two-fragment") or (name == "reorganization-energy" and "gpu-count" in s):
        workers = molecular_workers(s)
        cpu = s["threads"] * workers
        if workers < 1 or cpu > s.get("cpu-cores", cpu):
            raise ValueError(
                f"${name}: cpu-cores must cover threads × simultaneous workers"
            )
        return dict(
            cpu=s.get("cpu-cores", cpu),
            gpu=s["gpu-count"],
            mem_mb=workers * s["max-memory-mb"],
        )
    qc = s.get("qc-engine") == "gpu-pyscf"
    if name == "dos":
        gpu = s.get(
            "gpu-count",
            int(s.get("dos-backend") == "gpu" or (qc and s["mode"] != "tight-binding")),
        )
        return dict(
            cpu=s.get("cpu-cores", s.get("threads", 1)),
            gpu=gpu,
            mem_mb=0 if s["mode"] == "tight-binding" else s.get("max-memory-mb", 0),
        )
    if name == "surface-hopping-dynamics":
        count = s.get("gpu-count", 0)
        return dict(cpu=max(count, s.get("threads", 1)), gpu=count, mem_mb=s.get("max-memory-mb", 0))
    if name == "reorganization-energy":
        return dict(
            cpu=s.get("threads", 1), gpu=int(qc), mem_mb=s.get("max-memory-mb", 0)
        )
    return dict(cpu=1, gpu=int(name == "kmc" and s.get("backend") == "gpu"), mem_mb=0)


def allocations(sections, tasks, *, local_only=False):
    result = {}

    def stage_demand(stage, settings):
        molecular = stage in ("one-mol", "two-mol", "two-fragment")
        quantum_reorg = stage == "reorganization-energy" and settings.get("qc-engine") == "gpu-pyscf"
        if local_only and (molecular or quantum_reorg):
            return dict(cpu=1, gpu=0, mem_mb=0)
        return demand(stage, settings)

    for name in tasks:
        needed = stage_demand(name, sections[name])
        if (name == "two-mol" and "one-mol" in sections
                and needs_monomers(sections[name])
                and not sections[name].get("use-qmmm") and not sections["one-mol"].get("use-qmmm")):
            sub = stage_demand(
                "one-mol", prerequisite_settings(sections["one-mol"], sections[name])
            )
            needed = {k: max(v, sub[k]) for k, v in needed.items()}
        result[name] = needed
    return result


def parallel_group(sections, requests):
    budget = sections.get(SECTION, {})
    if not budget.get("parallel_quantum"):
        return None
    if budget["parallel_quantum"] == "dynamic":
        names = ["two-mol", "reorganization-energy"]
        if not all(n in requests for n in names):
            return None  # --only or a single selected module
        if not all(sections[n].get("qc-engine") == "gpu-pyscf" and requests[n]["gpu"] for n in names):
            raise ValueError("parallel_quantum=dynamic needs gpu-pyscf in two-mol and reorganization-energy")
        caps = {n: requests[n]["gpu"] for n in names}
        count = min(budget.get("total_gpu", max(caps.values())), sum(caps.values()))
        if count < 2 or count == sum(caps.values()):
            raise ValueError("parallel_quantum=dynamic needs at least two GPUs and overlapping gpu-count "
                             "limits; set both gpu-count values to total_gpu")
        # Any card can run either module. Reserve the larger per-worker
        # requirement on each card, without adding both whole-stage peaks.
        stages = [sections[n] for n in names]
        pair, mono = sections["two-mol"], sections.get("one-mol")
        if mono and needs_monomers(pair) and not pair.get("use-qmmm") and not mono.get("use-qmmm"):
            if mono["qc-engine"] != "gpu-pyscf":
                raise ValueError("parallel_quantum=dynamic needs gpu-pyscf for prerequisite monomers")
            stages.append(mono)
        threads = max(s["threads"] for s in stages)
        memory = max(s["max-memory-mb"] for s in stages)
        total = dict(cpu=max(count * threads, *(requests[n]["cpu"] for n in names)),
                     gpu=count, mem_mb=count * memory)
        return dict(mode="dynamic", tasks=names, total=total, gpu_limits=caps, threads_per_gpu=threads)
    names = [n for n in QUANTUM_GROUP if n in requests and
             sections[n].get("energy-source") != "external"]
    if len(names) < 2:
        return None
    total = {k: sum(requests[n][k] for n in names) for k in ("cpu", "gpu", "mem_mb")}
    return dict(tasks=names, total=total)


def check(limits, requests):
    for stage, row in requests.items():
        for key, total in [
            ("cpu", "total_cpu"),
            ("gpu", "total_gpu"),
            ("mem_mb", "total_mem"),
        ]:
            if total in limits and row[key] > limits[total]:
                unit = " MB" if key == "mem_mb" else ""
                raise ValueError(
                    f"${stage} needs {row[key]}{unit} for {total}, available {limits[total]}{unit}"
                )


def runtime(requested, rows):
    cpus = available_cpus()
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get(
        "SLURM_CPUS_ON_NODE"
    )
    if slurm_cpus and slurm_cpus.isdecimal() and int(slurm_cpus) > 0:
        cpus = cpus[: int(slurm_cpus)]
    cpus = cpus[: requested.get("total_cpu")]
    if not hasattr(os, "sched_setaffinity"):
        raise ValueError("$device_source requires Linux CPU affinity")
    max_gpu = max((r["gpu"] for r in rows.values()), default=0)
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if max_gpu and mask is None and os.getenv("SLURM_JOB_ID"):
        raise ValueError(
            "Slurm did not expose CUDA_VISIBLE_DEVICES; launch cube in an allocated GPU job step"
        )
    tokens = gpu_tokens(max_gpu, mask)
    if max_gpu and mask is None:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() < max_gpu:
            raise ValueError(f"requested {max_gpu} GPUs but CUDA exposes fewer devices")
    limits = dict(requested, total_cpu=len(cpus), total_gpu=len(tokens))
    memory = []
    if "total_mem" in requested:
        memory.append(requested["total_mem"])
    if hasattr(os, "sysconf"):
        memory.append(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 10**6)
    for key, multiplier in [
        ("SLURM_MEM_PER_NODE", 1),
        ("SLURM_MEM_PER_CPU", int(slurm_cpus or len(cpus))),
    ]:
        value = os.environ.get(key, "")
        if value.isdecimal() and int(value) > 0:
            memory.append(int(value) * multiplier * 2**20 // 10**6)
    if memory:
        limits["total_mem"] = min(memory)
    check(limits, rows)
    return dict(cpu_ids=cpus, gpu_devices=tokens, limits=limits, modules=rows)


def group_memory_bytes(group):
    """Sample proportional resident memory, counting shared pages proportionally."""
    total = 0
    for pid in Path("/proc").iterdir():
        if not pid.name.isdecimal():
            continue
        try:
            if os.getpgid(int(pid.name)) != group:
                continue
            # Older enterprise kernels expose smaps without the rollup shortcut.
            smaps = pid / "smaps_rollup"
            if not smaps.exists():
                smaps = pid / "smaps"
            with smaps.open(errors="replace") as stream:
                total += sum(
                    int(line.split()[1]) * 1024
                    for line in stream
                    if line.startswith("Pss:")
                )
        except (FileNotFoundError, ProcessLookupError):
            continue
    return total


def launch(control, only, resume, plan):
    from dataclasses import asdict

    limits = control.sections[SECTION]
    rows = plan["resource_requests"]
    if limits.get("executor") == "slurm":
        from .slurm import allocation
        cluster = allocation(control.path.parent)
        if "total_mem" in limits:
            cluster["total_mem_mb"] = limits["total_mem"]
        local = allocations(control.sections, plan["tasks"], local_only=True)
        info = runtime(limits, local)
        info.update(slurm=cluster, modules=rows, coordinator_modules=local,
                    requested_limits=limits)
    else:
        demand_rows = dict(rows)
        if group := plan.get("parallel_group"):
            demand_rows["parallel_quantum"] = group["total"]
        info = runtime(limits, demand_rows)
        info["modules"] = rows
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(info["gpu_devices"]))
    env.update(dict.fromkeys(THREAD_VARS, str(len(info["cpu_ids"]))))
    env["OMP_THREAD_LIMIT"] = str(len(info["cpu_ids"]))
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH", "")]
    )
    request = dict(
        control=dict(asdict(control), path=str(control.path)),
        only=only,
        resume=resume,
        resources=info,
    )
    # A separate process group includes QC, GDMA and all other workers.
    with subprocess.Popen(
        [sys.executable, "-m", "cube.workflow.resources"],
        stdin=subprocess.PIPE,
        text=True,
        env=env,
        process_group=0,
    ) as proc:
        try:
            proc.stdin.write(json.dumps(request))
            proc.stdin.close()
            while proc.poll() is None:
                try:
                    proc.wait(
                        timeout=1 if "total_mem" in control.sections[SECTION] else None
                    )
                except subprocess.TimeoutExpired:
                    limit = info["limits"]["total_mem"]
                    if group_memory_bytes(proc.pid) > limit * 10**6:
                        raise RuntimeError(
                            f"$device_source total_mem exceeded ({limit} MB across workflow processes)"
                        )
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    if proc.returncode not in (0, 2):
        raise RuntimeError(
            f"workflow process failed (exit {proc.returncode}); see preceding error"
        )
    return proc.returncode


def main():
    # Set affinity before loading NumPy, CUDA or any numerical thread pools.
    data = json.load(sys.stdin)
    os.sched_setaffinity(0, data["resources"]["cpu_ids"])
    from .control import WorkflowInput
    from .runner import _run_workflow

    control = WorkflowInput(**dict(data["control"], path=Path(data["control"]["path"])))
    return _run_workflow(
        control, control.execution_plan(data["only"]), data["resume"], data["resources"]
    )


if __name__ == "__main__":
    sys.exit(main())
