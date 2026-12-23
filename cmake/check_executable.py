"""Exercise an installed Cube ELF and its worker processes away from the checkout."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib

prefix = Path(sys.argv[1]).resolve()
exe = prefix / "bin/cube"
with exe.open("rb") as binary:
    if binary.read(4) != b"\x7fELF":
        raise RuntimeError("expected a native Linux executable")

with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    env = dict(os.environ, PYTHONHOME=str(work / "missing"), PYTHONPATH=str(work / "missing"),
               PATH="/usr/bin:/bin", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    def run(*args):
        return subprocess.check_output(args, cwd=work, env=env, text=True)

    metadata = Path(__file__).resolve().parents[1] / "pyproject.toml"
    expected = "Cube " + tomllib.loads(metadata.read_text())["project"]["version"]
    if run(exe, "--version").strip() != expected:
        raise RuntimeError(f"installed Cube version differs from {expected}")
    run(exe, "--help")
    run(prefix / "bin/cube-transfer", "--help")
    run(exe, prefix / "examples/parallel/input", "--plan")
    if os.uname().machine == 'x86_64':
        # Check the packaged example and the private binding in an isolated process.
        plan = json.loads(run(exe, prefix / "examples/reorganization/preopt.input", "--check"))
        if plan["check"]["preoptimization"]["name"] != "xtb-python":
            raise RuntimeError("installed Cube could not load its GFN2-xTB binding")
    # An actual logged SCF catches PySCF trying to read a .pyc worker as text.
    shutil.copy(prefix / "examples/yy/h2-1.xyz", work)
    (work / "input").write_text("""$device_source
total_cpu = 1
total_gpu = 0
$end
$one-mol
do = 1
xyz = h2-1.xyz
qc-engine = pyscf
method = hf
basis-set = sto-3g
threads = 1
$end
""")
    for resume in (False, True):
        run(exe, "input", *(["--resume"] if resume else []))
        report = json.loads((work / "cube-results/workflow.json").read_text())
        entry, = report["tasks"]["one-mol"]["outputs"].values()
        if report["status"] != "completed" or not entry["converged"] or entry["reused"] != resume:
            raise RuntimeError("installed CPU single point or resume failed")
    print("ELF startup, worker SCF and resume passed")
