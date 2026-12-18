#!/usr/bin/env bash
set -eu
gmx_root="$(cd "$(dirname "$(readlink -f "$0")")/../gromacs" && pwd -P)"
export GMXLIB="${GMXLIB:-$gmx_root/share/gromacs/top}"
exec "$gmx_root/bin.SSE2/gmx" "$@"
