#!/bin/bash
# One job per pinned core (CPUs 0-7 only), each under a hard memory cap with no
# swap and one numerical thread. Jobs on one line run one after another.
cd "$(dirname "$0")" || exit 1
mkdir -p ../logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
job() {  # core memory job...
    local core=$1 memory=$2
    shift 2
    for name in "$@"; do
        systemd-run --user --scope -q -p MemoryMax="$memory" -p MemorySwapMax=0 \
            taskset -c "$core" python check.py "$name" > "../logs/$name.log" 2>&1
    done
}
job 6 3G prepare_camel
job 0 5G observed_tiled &
job 1 4G observed_tiled_direct &
job 2 8G splats_cli &
job 3 8G splats &
job 4 4G stream sequence &
job 5 3G mesh_staged mesh_native &
job 6 3G mesh_tiled &
job 7 3G mesh_tiled_direct &
wait
echo all done
