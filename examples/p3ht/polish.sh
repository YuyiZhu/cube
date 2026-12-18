#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Restart from the TRR, not the rounded .gro file, with unchanged potentials.
sed -e 's/integrator = l-bfgs/integrator = cg/' -e 's/nsteps = 5000/nsteps = 3000/' relax.mdp >polish.mdp
gmx grompp -f polish.mdp -c relax.gro -t relax.trr -p system.top -o polish.tpr -po polish-processed.mdp -maxwarn 1 2>&1 | tee polish-grompp.log
if grep -q '^WARNING' polish-grompp.log; then grep -q 'GROMOS force fields have been parametrized' polish-grompp.log; fi
gmx mdrun -deffnm polish -ntmpi 1 -ntomp 1 -pin off -nb cpu -pme cpu
echo 0 | gmx trjconv -f polish.trr -s polish.tpr -o final.gro -ndec 6 -dump 1000000
echo 0 | gmx traj -f polish.trr -s polish.tpr -ox final.xvg -fp -xvg none
echo POLISH_DONE
