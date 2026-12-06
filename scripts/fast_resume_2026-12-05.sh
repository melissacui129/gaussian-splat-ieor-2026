#!/bin/bash
# Resume the 2026-12-05 fast-protocol screening after the pause (laptop needed for other work).
# Finished runs are skipped and interrupted ones resume from their checkpoint (scripts/run_fast.sh), so this
# is safe to start again at any time. Runs one training at a time (never two on the laptop GPU).
#   s4         4 samples per ray            (11/12 done at the pause; ficus 8K left)
#   grow       start from budget / 4 points (0/12 done)
#   HUNT_CMD   optional diagnostic for the NaN primitives of --profile (runs between grow and reloc_gap)
#   reloc_gap  --relocate_frac 0.02 --relocate_gap 500
#   PY=/path/to/python [HUNT_CMD="..."] bash scripts/fast_resume_2026-12-05.sh > output/fast_resume.log 2>&1
main() {
    export PY=${PY:-python}
    run() { NAME="$1" EXTRA="$2" BUDGETS="${3:-1000 2000 4000 8000}" bash scripts/run_fast.sh || echo "FAILED $1"; }
    run s4 "--samples 4"
    for b in 1000 2000 4000 8000; do run grow "--init_prims $((b / 4))" "$b"; done
    if [ -n "${HUNT_CMD:-}" ]; then
        echo "hunt start $(date +%H:%M)"; eval "$HUNT_CMD" || true; echo "hunt end $(date +%H:%M)"
    fi
    run reloc_gap "--relocate_frac 0.02 --relocate_gap 500"
    echo "RESUME DONE"
}
main "$@"
exit
