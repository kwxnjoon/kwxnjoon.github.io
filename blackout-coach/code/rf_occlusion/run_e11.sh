#!/bin/bash
OUT_DIR=${OUT_DIR:-out}/e11_rf_aug
SRC=$(cd "$(dirname "$0")" && pwd)
mkdir -p $OUT_DIR/logs
PY="python -B"
cd $OUT_DIR; export CUDA_DEVICE_ORDER=PCI_BUS_ID
JOBS=("v1 cross40 0 e11v1check")
for P in loeo_E01 loeo_E02 loeo_E03 loeo_E04; do for s in 0 1 2; do JOBS+=("v1 $P $s e11v1"); done; done
for P in cross40 loeo_E01 loeo_E02 loeo_E03 loeo_E04; do for s in 0 1 2; do JOBS+=("v2 $P $s e11v2"); done; done
for lane in 0 1 2 3 4 5; do
  ( g=$((lane % 2))
    for k in "${!JOBS[@]}"; do [ $((k % 6)) -eq $lane ] || continue
      set -- ${JOBS[$k]}
      CUDA_VISIBLE_DEVICES=$g $PY $SRC/e11_train_rf_aug.py --variants $1 --protocol $2 --seed $3 --tag $4 > logs/$4_$2_seed$3.log 2>&1
    done ) &
done
wait
