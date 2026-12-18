#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GMX_MAXBACKUP=-1
python examples/p3ht/qforce.py
prev=start
for tag in em relax; do
    gmx grompp -f "$tag.mdp" -c "$prev.gro" -p system.top -o "$tag.tpr" -po "$tag-processed.mdp" -maxwarn 2 2>&1 | tee "$tag-grompp.log"
    count=$(grep -c "^WARNING" "$tag-grompp.log" || true)
    known=$(grep -Ec "GROMOS force fields have been parametrized|For efficient BFGS minimization" "$tag-grompp.log" || true)
    test "$count" = "$known"
    gmx mdrun -s "$tag.tpr" -deffnm "$tag" -ntmpi 1 -ntomp 1 -pin off -nb cpu -pme cpu
    prev=$tag
done
echo RELAX_DONE
