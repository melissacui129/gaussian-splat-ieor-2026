#!/bin/bash
# 2026-12-06 fast-protocol queue (after fast_resume_2026-12-05.sh). One training at a time on the laptop GPU.
# Finished runs are skipped and interrupted ones resume (scripts/run_fast.sh), so it can be restarted.
#   COMBO        optional variant run first: COMBO="name|flags", e.g. COMBO="combo|--hidden 8 --d_qk 8 --z_bins 16 ..."
#   profile_fix  --profile re-run after the NaN fix in pgrad_kernel (worklog 2026-12-06, section 3)
#   PY=/path/to/python [COMBO="name|flags"] bash scripts/fast_queue_2026-12-06.sh > output/fast_queue_1206.log 2>&1
main() {
    export PY=${PY:-python}
    run() { NAME="$1" EXTRA="$2" BUDGETS="${3:-1000 2000 4000 8000}" bash scripts/run_fast.sh || echo "FAILED $1"; }
    if [ -n "${COMBO:-}" ]; then run "${COMBO%%|*}" "${COMBO#*|}"; fi
    run profile_fix "--profile"
    echo "QUEUE DONE"
}
main "$@"
exit
