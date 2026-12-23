"""Install the ELF's private CPython runtime, dependencies and compiled modules."""
from pathlib import Path
import os
import py_compile
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib

source = Path(__file__).resolve().parents[1]
prefix = Path(sys.argv[1]).resolve()
runtime = prefix / "libexec/cube"
site = Path(sysconfig.get_path("purelib"))
stdlib = Path(sysconfig.get_path("stdlib"))
lib = Path(sysconfig.get_config_var("LIBDIR")) / sysconfig.get_config_var("INSTSONAME")
commands = tomllib.loads((source / "pyproject.toml").read_text())["project"]["scripts"]


def compile_module(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    py_compile.compile(str(src), str(dest), dfile=str(dest.relative_to(packages))[:-1],
                       doraise=True, invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)


runtime.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=runtime.parent) as tmp:
    root = Path(tmp) / "runtime"
    python = root / "lib" / stdlib.name
    packages = python / "site-packages"
    shutil.copytree(stdlib, python, ignore=shutil.ignore_patterns("site-packages", "__pycache__"))
    shutil.copy2(lib, root / "lib")
    tools = ("cmake", "cmake-*", "Cython", "cython.py", "cython-*", "ninja", "ninja-*", "patchelf-*",
             "_virtualenv.*", "cube", "cube-*.dist-info", "wren", "cube-install.pth")
    shutil.copytree(site, packages, ignore=lambda path, names: shutil.ignore_patterns(
        "__pycache__", *(tools if Path(path) == site else ()))(path, names))
    # The xtb 22.1 wheel's mctc-lib advertises an executable stack, which
    # recent glibc rejects on dlopen. Restrict only the ELF's private copy.
    for dependency in (packages / "xtb.libs").glob("libmctc-lib-*.so.*"):
        patcher = Path(sys.executable).with_name("patchelf")
        subprocess.run([patcher if patcher.is_file() else "patchelf", "--clear-execstack", dependency],
                       check=True)
    for src in (source / "src/cube").rglob("*"):
        rel = src.relative_to(source / "src")
        if rel.as_posix() in ("cube/workflow/cli.py", "cube/workflow/runner.py"):
            continue  # Compiled into the ELF.
        if src.suffix == ".py":
            compile_module(src, (packages / rel).with_suffix(".pyc"))
        elif src.suffix in (".cu", ".svg"):
            (packages / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, packages / rel)
    if (site / "cupy").is_dir():
        commands["cube-check-gpu"] = "_cube_gpu_check:main"
        compile_module(source / "scripts/check-gpu.py", packages / "_cube_gpu_check.pyc")
    entry = Path(tmp) / "_cube_entry.py"
    entry.write_text(f"""import importlib, os, sys
commands = {commands!r}
module, name = commands[os.path.basename(sys.argv[0])].split(':')
raise SystemExit(getattr(importlib.import_module(module), name)())
""")
    compile_module(entry, packages / "_cube_entry.pyc")
    (root / ".cube-runtime").touch()
    if runtime.exists():
        if not (runtime / ".cube-runtime").is_file():
            raise SystemExit(f"Refusing to replace unmanaged directory: {runtime}")
        runtime.rename(Path(tmp) / "old")
    try:
        root.rename(runtime)
    except OSError:
        if (Path(tmp) / "old").exists():
            (Path(tmp) / "old").rename(runtime)
        raise
for command in commands:
    if command != "cube":
        link = prefix / "bin" / command
        if not link.is_symlink() or os.readlink(link) != "cube":
            link.symlink_to("cube")
