#!/bin/bash
# Source: https://github.com/ricalessandri/PolyP3HT/tree/3f44947f0ad1910e484bbccbfc5ea7dbd6628955
set -euo pipefail
repo=$(realpath "${1:?pass the path of the PolyP3HT repository}")
test "$(git -C "$repo" rev-parse HEAD)" = 3f44947f0ad1910e484bbccbfc5ea7dbd6628955
mkdir qf
cd qf
cp -R "$repo"/2020RA-qforce/{p3ht_gromos_v_qforce.ff,residuetypes.dat,p3ht_dimer_repeat_unit_50atoms.gro,header-qforce} .
cp "$repo/LICENSE" .
gmx genconf -f p3ht_dimer_repeat_unit_50atoms.gro -nbox 1 10 1 -rot no -o polymer.pdb >gen.log 2>&1
printf '0 1\n' | gmx pdb2gmx -f polymer.pdb -ff p3ht_gromos_v_qforce -ter yes -o polymer.gro -p polymer.top >top.log 2>&1
