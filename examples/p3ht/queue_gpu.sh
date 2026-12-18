#!/bin/bash
# Submit from the immutable run directory once the topology and CPU smoke tests pass.
set -euo pipefail
test -s sites.json
test -s final.gro
test ! -f gpu.jobid
test -x "$HOME/cube-transfer-validation-20261106/.venv/bin/python"
grep -qx POLISH_DONE polish-stage.log
grep -qx SAMPLE_DONE stages.log
{
  sha256sum sites.json final.gro final.xvg system.top order.csv cpp/include/ukmc.hpp
  sha256sum examples/p3ht/{segment_qc.py,segment_transport.py,transport.py,walk.cpp,quantum.slurm}
  find src/cube -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum
} >production.sha256
sbatch --parsable examples/p3ht/quantum.slurm | tee gpu.jobid
