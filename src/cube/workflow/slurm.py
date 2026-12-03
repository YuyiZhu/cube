"""Place independent molecular workers inside an existing Slurm allocation."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

from cube._files import write_result
from .resources import THREAD_VARS


def allocation(shared_dir):
    job = os.environ.get("SLURM_JOB_ID")
    nodes = os.environ.get("SLURM_JOB_NUM_NODES") or os.environ.get("SLURM_NNODES", "")
    if not job or not nodes.isdecimal() or int(nodes) < 1:
        raise ValueError("executor=slurm needs an active sbatch or salloc allocation")
    if os.environ.get("SLURM_STEP_ID", "batch") not in ("batch", "extern"):
        raise ValueError("start one Cube controller from the batch script, outside srun")
    return dict(job_id=job, nodes=int(nodes), shared_dir=str(shared_dir.resolve()))


def run_batch(allocation, request, workers):
    items = request["items"]
    ranks = min(workers, len(items))
    nodes = min(ranks, allocation["nodes"])
    settings = request["settings"]
    threads = settings["threads"]
    gpu = settings["qc-engine"] == "gpu-pyscf"
    peak_ranks = (ranks + nodes - 1) // nodes
    node_mem = os.environ.get("SLURM_MEM_PER_NODE", "")
    peak_bytes = peak_ranks * settings["max-memory-mb"] * 10**6
    if node_mem.isdecimal() and int(node_mem) and peak_bytes > int(node_mem) * 2**20:
        raise ValueError(f"Slurm per-node memory is too small for {peak_ranks} workers")
    gpu_limit = os.environ.get("SLURM_GPUS_PER_NODE", "").split(":")[-1]
    if gpu and gpu_limit.isdecimal() and peak_ranks > int(gpu_limit):
        raise ValueError(f"need {peak_ranks} GPUs per node, Slurm allocated {gpu_limit}")
    memory_flags = []
    env = os.environ.copy()
    if "total_mem_mb" in allocation:
        # Slurm takes MiB per allocated CPU. Cap the step by both the Cube
        # budget and the enclosing job, including an uneven final node.
        per_cpu = allocation["total_mem_mb"] * 10**6 // (2**20 * ranks * threads)
        if node_mem.isdecimal() and int(node_mem):
            per_cpu = min(per_cpu, int(node_mem) // (peak_ranks * threads))
        for key, divisor in [("SLURM_MEM_PER_CPU", 1), ("SLURM_MEM_PER_GPU", threads)]:
            value = env.get(key, "")
            if value.isdecimal() and int(value):
                per_cpu = min(per_cpu, int(value) // divisor)
        if per_cpu < 1:
            raise ValueError("Slurm step memory budget is below 1 MiB per CPU")
        memory_flags = [f"--mem-per-cpu={per_cpu}M"]
        # srun rejects simultaneous per-node and per-CPU memory options.
        for key in ("SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_MEM_PER_GPU"):
            env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix=".cube-slurm-", dir=allocation["shared_dir"]) as tmp:
        directory = Path(tmp)
        for rank in range(ranks):
            write_result(directory / f"{rank}.in", dict(request, items=items[rank::ranks]))
        command = [
            "srun", "--mpi=none", "--exact", "--kill-on-bad-exit=1", "--immediate=60",
            f"--nodes={nodes}", f"--ntasks={ranks}", "--distribution=cyclic",
            f"--cpus-per-task={threads}", "--cpu-bind=cores",
            *(["--gpus-per-task=1", "--gpu-bind=single:1"] if gpu else []),
            *memory_flags, "--export=ALL",
            sys.executable, "-m", "cube.workflow.slurm", tmp,
        ]
        env.update(dict.fromkeys((*THREAD_VARS, "OMP_THREAD_LIMIT"), str(threads)))
        rc = subprocess.run(command, env=env).returncode
        if rc:
            errors = [p.read_text() for p in sorted(directory.glob("*.error"))]
            detail = "; ".join(errors) or "see Slurm step diagnostics in the job log"
            raise RuntimeError(f"srun failed (exit {rc}): {detail}")
        results = [None] * len(items)
        devices = set()
        hosts = set()
        for rank in range(ranks):
            path = directory / f"{rank}.out"
            if not path.is_file():
                raise RuntimeError(f"missing shared Slurm result for rank {rank}")
            reply = json.loads(path.read_text())
            location = (reply["node"], reply["pci_bus_id"])
            if gpu and location in devices:
                raise RuntimeError(f"Slurm assigned multiple ranks to GPU {location}")
            devices.add(location)
            hosts.add(location[0])
            if len(reply["entries"]) != len(items[rank::ranks]):
                raise RuntimeError(f"incomplete Slurm result for rank {rank}")
            results[rank::ranks] = reply["entries"]
        if len(hosts) != nodes:
            raise RuntimeError(f"expected {nodes} Slurm nodes, results came from {sorted(hosts)}")
        return results


def main(directory):
    from cube.dos.resources import available_cpus
    from .molecular_jobs import execute_request

    rank = int(os.environ["SLURM_PROCID"])
    prefix = Path(directory) / str(rank)
    try:
        request = json.loads(prefix.with_suffix(".in").read_text())
        threads = request["settings"]["threads"]
        cpus = available_cpus()
        if len(cpus) < threads:
            raise ValueError(f"rank {rank} has {len(cpus)} CPUs for {threads} threads")
        request["cpus"] = cpus[:threads]
        entries, device = execute_request(request)
        node = os.environ.get("SLURMD_NODENAME") or socket.gethostname()
        receipt = dict(node=node, pci_bus_id=device["pci_bus_id"] if device else None,
                       entries=entries)
        write_result(prefix.with_suffix(".out"), receipt)
    except Exception as exc:
        error = f"rank {rank} on {os.environ.get('SLURMD_NODENAME')}: {type(exc).__name__}: {exc}"
        print(error, file=sys.stderr, flush=True)
        prefix.with_suffix(".error").write_text(error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
