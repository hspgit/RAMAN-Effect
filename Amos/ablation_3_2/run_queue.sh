#!/usr/bin/env bash
# Feedback 3.2 runs 3 and 4. Same command as the paper's canonical runs (see runs/*_abl-minmax_only_*/manifest.json).
cd "$(dirname "$0")/../.."
PY=venv/Scripts/python.exe
run() {  # model seed tag
  log=Amos/ablation_3_2/logs/$1_s$2_$3.log
  [ -f "$log" ] && grep -q "Test" "$log" && { echo "skip $log"; return; }
  echo "$(date +%T) start $1 seed $2"
  $PY -u main.py --model-type $1 --seed $2 --tag $3 --epochs 100 --finetune-epochs 20 \
      --val-split 0.33 --augment --device cuda > "$log" 2>&1 || echo "FAILED $log"
}
for s in 1 2 3; do run resnet_avgpool $s abl32-minmax_only; done
for s in 1 2 3; do run legacy_cnn_strided $s abl32-minmax_only; done
for s in 1 2 3; do run legacy_cnn_allconv $s abl32-minmax_only; done
run legacy_cnn 1 repro-minmax_only
run resnet 1 repro-minmax_only
echo "$(date +%T) queue done"
