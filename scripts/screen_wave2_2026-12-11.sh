#!/bin/bash
# 2026-12-11 overnight, wave 2 (fast protocol, Lego / Chair / Ficus x 1K / 2K, seed 0). Wave 1
# (scripts/screen_wave1_2026-12-11.sh) found that relocating more primitives per densification step helps at small
# budgets: 5% +0.31 dB, 10% +0.43 dB over 2% (6 / 6 pairs each). New base: code8 + position lr x4 + relocate 10%.
#   1. more relocation: 20%, 30%
#   2. 3DGS-MCMC ingredients on top of 10%: position noise (--noise_lr), opacity / scale L1 (--opacity_reg, --scale_reg)
#   3. relocation also right after an opacity reset (--relocate_gap 0)
#   4. smaller primitive (view-dependent colour from the code, --code_sh; wave 1: -0.59 / -0.42 dB at decoder rate
#      2.5e-5 / 1e-4 with 25 instead of 69 numbers per primitive) with 10% relocation, decoder rate 1e-4 and 4e-4
#   5. fairness for the size comparison: capped 3DGS (full 7K protocol, as all our 3DGS runs) with SH degree 0
#      (14 numbers per Gaussian) and 1 (23) instead of 3 (59), 1K-8K -> output/kerbl_<scene>_melissa_<N>k_sh0 / _sh1
#   PY=/path/to/python KERBL=../kerbl-paper-414b553 EXT=../ext bash scripts/screen_wave2_2026-12-11.sh > output/screen_wave2_1211.log 2>&1
export PY=${PY:-python} KERBL=${KERBL:-../kerbl-paper-414b553} EXT=${EXT:-../ext}
BASE="--hidden 8 --d_qk 8 --z_bins 16 --relocate_frac 0.10 --relocate_gap 500 --profile --code_dim 8 --xyz_lr_scale 4"
ERR=output/screen_wave2_1211.err
run() {   # name budgets extra
    for try in 1 2; do
        echo "== screen $1 [$2] try $try ($(date +%H:%M))"
        NAME=$1 BUDGETS="$2" EXTRA="$BASE $3" bash scripts/run_fast.sh > /dev/null 2>> $ERR && return
        echo "FAILED $1 try $try"
    done
}
run x_reloc20 "1000 2000" "--relocate_frac 0.20"
run x_noise "1000 2000" "--noise_lr 5e5"
run x_reloc30 "1000 2000" "--relocate_frac 0.30"
run x_reg "1000 2000" "--opacity_reg 0.01 --scale_reg 0.01"
run x_gap0 "1000 2000" "--relocate_gap 0"
run x_noisereg "1000 2000" "--noise_lr 5e5 --opacity_reg 0.01 --scale_reg 0.01"
run x_codesh4 "1000 2000" "--code_sh --sh_dec_lr 1e-4"
run x_codesh16 "1000 2000" "--code_sh --sh_dec_lr 4e-4"
for D in 0 1; do
    for S in lego chair ficus; do
        echo "== 3DGS SH degree $D $S ($(date +%H:%M))"
        SCENE=$S TAG=_sh$D KERBL_ARGS="--sh_degree $D" bash scripts/run_kerbl_local.sh 1k 2k 4k 8k > /dev/null 2>> $ERR || echo "FAILED 3DGS sh$D $S"
    done
done
echo "WAVE 2 DONE ($(date +%H:%M))"
