"""Single-node molecular work queues. One persistent subprocess per visible GPU."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, field
import json
import os
import subprocess
import sys
from threading import Condition
import time

from cube._files import write_result
from .resources import THREAD_VARS


@contextmanager
def _connection(token, threads):
    # Keep scientific output on stdout/stderr, separate from dispatch messages.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=token)
    env.update(dict.fromkeys((*THREAD_VARS, "OMP_THREAD_LIMIT"), str(threads)))
    read_fd, fd = os.pipe()
    with os.fdopen(read_fd, encoding="utf-8") as replies, os.fdopen(fd, "wb") as child:
        proc = subprocess.Popen([sys.executable, "-m", "cube.workflow.dynamic", str(fd)],
                                pass_fds=(fd,), env=env, stdin=subprocess.PIPE, encoding="utf-8")
        child.close()
        try:
            with proc.stdin as stream:
                def execute(request):
                    stream.write(json.dumps(request, allow_nan=False) + "\n")
                    stream.flush()
                    line = replies.readline()
                    if not line:
                        raise RuntimeError("GPU worker exited without a result")
                    reply = json.loads(line)
                    if "error" in reply:
                        raise RuntimeError(reply["error"])
                    return reply["result"]

                yield execute
        finally:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _serve(fd):
    cached_batch, cache = None, {}
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                # Pin before imports that may start numerical library threads.
                os.sched_setaffinity(0, request["cpus"])
                from .molecular_jobs import execute_request

                if request["kind"] == "reorganization" and request["batch"] != cached_batch:
                    cache.clear()
                    cached_batch = request["batch"]
                entries, _ = execute_request(request, cache=cache)
                response = json.dumps({"result": entries[0]}, allow_nan=False)
            except Exception as exc:
                response = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
            stream.write(response + "\n")
            stream.flush()


@dataclass
class _Batch:
    request: dict
    items: list
    results: list = field(init=False)
    cursor: int = 0
    active: int = 0

    def __post_init__(self):
        self.results = [None] * len(self.items)

    def ready(self):
        return (self.cursor < len(self.items)
                and self.active < self.request["settings"]["gpu-count"])


class Pool:
    """Each producer waits for its ordered frame results before publishing CSV."""
    def __init__(self, tasks):
        self.tasks = tasks
        self.changed = Condition()
        self.batches = {}
        self.finished = set()
        self.started = set()
        self.failure = None
        self.sequence = 0

    def fail(self, message):
        with self.changed:
            if self.failure is None:
                self.failure = message
            self.changed.notify_all()

    def finish(self, task):
        with self.changed:
            self.finished.add(task)
            self.changed.notify_all()

    def submit(self, task, kind, items, settings, resume, *, context=None):
        if not items:
            return []
        if settings["qc-engine"] != "gpu-pyscf":
            raise ValueError("dynamic dispatch requires GPU molecular jobs")
        with self.changed:
            self.sequence += 1
            batch = _Batch(dict(batch=self.sequence, kind=kind, settings=settings,
                                resume=resume, context=context), items)
            self.batches[task] = batch
            self.changed.notify_all()
            self.changed.wait_for(lambda: self.failure or
                                  (batch.cursor == len(items) and batch.active == 0))
            del self.batches[task]
            if self.failure:
                raise RuntimeError(self.failure)
            return batch.results

    def claim(self, preferred):
        with self.changed:
            while not self.failure and len(self.finished) < len(self.tasks):
                # Reserve the first item of each queue for its own GPU, even
                # when one producer spends longer opening the archive.
                candidates = [t for t, b in self.batches.items() if b.ready() and
                              (t == preferred or (t in self.started and
                               (preferred in self.started or preferred in self.finished)))]
                if candidates:
                    task = min(candidates, key=lambda t: (self.batches[t].active > 0, t != preferred))
                    batch = self.batches[task]
                    index = batch.cursor
                    batch.cursor += 1
                    batch.active += 1
                    self.started.add(task)
                    self.changed.notify_all()
                    return task, batch, index
                self.changed.wait()
        return None

    def work(self, slot):
        token = slot["gpu"]
        current_threads = None
        task = identity = None
        try:
            with ExitStack() as stack:
                while (job := self.claim(slot["preferred"])):
                    task, batch, index = job
                    item = batch.items[index]
                    identity = item["id"] if isinstance(item, dict) else item
                    request = batch.request
                    threads = request["settings"]["threads"]
                    if threads > len(slot["cpu_ids"]):
                        raise ValueError("insufficient CPU allocation for GPU worker")
                    if current_threads != threads:
                        stack.close()
                        execute = stack.enter_context(_connection(token, threads))
                        current_threads = threads
                    start = time.time()
                    if slot.get("last_task") != task:
                        with self.changed:
                            slot["switches"].append(dict(task=task, start_unix=start, first_item=identity))
                            slot["last_task"] = task
                        print(f"cube: GPU {token} -> {task} ({request['kind']} {identity})", flush=True)
                    result = execute(dict(request, cpus=slot["cpu_ids"][:threads], items=[item]))
                    record = result[0] if request["kind"] == "dimer" else result
                    record["worker_gpu"].update(start_unix=start, end_unix=time.time())
                    with self.changed:
                        slot["counts"][task] += 1
                        batch.results[index] = result
                        batch.active -= 1
                        self.changed.notify_all()
        except BaseException as exc:
            self.fail(f"GPU {token}, {task} item {identity}: {exc}")


def run_dynamic(control, plan, extracted, resume, protected, report, summary, monomer_cache):
    from functools import partial
    from .runner import _quantum_stage

    info = report["resources"]
    group = plan["parallel_group"]
    tasks, width = group["tasks"], group["threads_per_gpu"]
    count = group["total"]["gpu"]
    if len(info["gpu_devices"]) < count or len(info["cpu_ids"]) < count * width:
        raise ValueError("insufficient resources for dynamic dispatch")
    slots = [dict(gpu=token, preferred=tasks[i % len(tasks)], counts=dict.fromkeys(tasks, 0),
                  cpu_ids=info["cpu_ids"][i*width:(i+1)*width], switches=[])
             for i, token in enumerate(info["gpu_devices"][:count])]
    pool = Pool(tasks)
    info["parallel_group"] = dict(group, workers=slots)
    for task in tasks:
        report["tasks"][task] = {"status": "running"}
    write_result(summary, report)

    def produce(task):
        def publish(value):
            with pool.changed:
                # The producer adds later frames outside this lock.
                report["tasks"][task] = (dict(value, frames=value["frames"].copy())
                                         if "frames" in value else value)
                write_result(summary, report)
        try:
            _quantum_stage(control, plan["tasks"], task, extracted, resume, protected,
                           monomer_cache, publish, dispatch=partial(pool.submit, task))
        except BaseException as exc:
            pool.fail(f"{task}: {exc}")
            with pool.changed:
                report["tasks"][task] = dict(status="failed", reason=str(exc))
        finally:
            pool.finish(task)

    with ThreadPoolExecutor(max_workers=count + len(tasks)) as executor:
        futures = [executor.submit(produce, task) for task in tasks]
        futures.extend(executor.submit(pool.work, slot) for slot in slots)
        for future in futures:
            future.result()
    if pool.failure:
        raise RuntimeError("dynamic GPU scheduling failed: " + pool.failure)
    write_result(summary, report)


if __name__ == "__main__":
    _serve(int(sys.argv[1]))
