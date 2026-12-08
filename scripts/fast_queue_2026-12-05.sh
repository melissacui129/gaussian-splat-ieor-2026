#!/bin/bash
# Queue of fast-protocol runs (scripts/run_fast.sh) for the model changes screened on 2026-12-05:
#   baseline  current best model (colour head, H = 16, d_qk = 16, K = 32, 8 samples per ray)
#   h8_k16    smaller networks: hidden 8, d_qk 8, 16 depth bins (fewer parameters per primitive)
#   profile   learnable 2D profile exp(-4.5 r^beta) (extension beyond the proposal's Gaussian p2D);
#             runs only once output/fast/.profile_ok exists (set after its CUDA test passes), else last
#   reloc     densification for a fixed budget: relocate up to 2% low-opacity primitives per step
#   s4        4 samples per ray instead of 8
#   grow      start from budget / 4 random points and let densification grow to the budget
# Everything is inside main(), so bash parses the whole file before running it (safe to edit it later).
#   PY=/path/to/python bash scripts/fast_queue_2026-12-05.sh > output/fast_queue.log 2>&1
main() {
    set -o pipefail
    export PY=${PY:-python}
    run() { NAME="$1" EXTRA="$2" BUDGETS="${3:-1000 2000 4000 8000}" bash scripts/run_fast.sh || echo "FAILED $1"; }
    run_profile() {
        if [ -e output/fast/.profile_ok ]; then run profile "--profile"; return 0; fi
        return 1
    }
    run baseline ""
    run h8_k16 "--hidden 8 --d_qk 8 --z_bins 16"
    local profile_done=0
    run_profile && profile_done=1
    run reloc "--relocate_frac 0.02"
    run s4 "--samples 4"
    for b in 1000 2000 4000 8000; do run grow "--init_prims $((b / 4))" "$b"; done
    [ $profile_done = 1 ] || run_profile || echo "SKIPPED profile (no output/fast/.profile_ok)"
    echo "QUEUE DONE"
}
main "$@"
exit
