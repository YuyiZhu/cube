"""Stage smaller open-shell DF gradient batches in a private GPU4PySCF 1.9.1 copy."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

# Only the tested implementation may be rewritten. CUDA 12 and 13 wheels share
# this Python source. Do not generalize by matching the version string alone.
SOURCE_SHA = "578f24df2fefd11d37553103ab3625eae4f07f41bbb3ae6476eb68d82caa65d6"
REL = Path("df/grad/uhf.py")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def adapt(data):
    if digest(data) != SOURCE_SHA:
        raise RuntimeError("Unexpected GPU4PySCF UHF gradient implementation")
    code = data.decode()
    before = "    mem_avail = mem_free - 2*naux*nocc**2*8 - nao**2*8"
    after = """    # Leave room for the extra einsum/matmul intermediates in both passes.
    fixed = 2*naux*nocc**2*8 + nao**2*8
    mem_avail = min(mem_free - fixed, 4 * 1024**3)
    if mem_avail < naux*4*8/.4:
        raise MemoryError(f"Insufficient GPU memory for UHF gradient: {mem_free=} {fixed=}")"""
    marker = "    j3c_full = cp.zeros((nao, nao, blksize))"
    if code.count(before) != 1 or code.count(marker) != 1:
        raise RuntimeError("Ambiguous source pattern")
    info = """    print(f"[cube UHF gradient] free={mem_free/2**30:.2f} GiB "
          f"fixed={fixed/2**30:.2f} GiB workspace={mem_avail/2**30:.2f} GiB "
          f"{nao=} {naux=} {nocc=} {batch_size=} {blksize=}", flush=True)
"""
    code = code.replace(before, after).replace(marker, info + marker)
    compile(code, str(REL), "exec")
    return code.encode()


def stage(src, dest):
    src = src.resolve(strict=True)
    dest = dest.resolve()
    if dest.exists() or src in dest.parents:
        raise ValueError("Choose a new directory outside the installed package")
    patched = adapt((src / REL).read_bytes())
    meta = dict(original=str(src), source_sha256=SOURCE_SHA, staged_sha256=digest(patched),
                variable_workspace_gib=4, python=sys.executable)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        root = Path(temp) / "overlay"
        copy = root / "gpu4pyscf"
        shutil.copytree(src, copy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        # Wheels can use an $ORIGIN-relative search path to bundled libraries.
        for libs in src.parent.glob("gpu4pyscf_cuda*x.libs"):
            shutil.copytree(libs, root / libs.name)
        (copy / REL).write_bytes(patched)
        if (copy / REL).read_bytes() != patched or digest((src / REL).read_bytes()) != SOURCE_SHA:
            raise RuntimeError("Could not verify staged source")
        (root / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")
        root.rename(dest)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory to prepend to PYTHONPATH for this job")
    args = parser.parse_args()
    spec = importlib.util.find_spec("gpu4pyscf")
    if not spec or not spec.origin:
        parser.error("Run with the Python environment used for the GPU calculation")
    try:
        meta = stage(Path(spec.origin).parent, args.output)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Staged {args.output.resolve()} (UHF gradient SHA-256 {meta['staged_sha256']})")


if __name__ == "__main__":
    main()
