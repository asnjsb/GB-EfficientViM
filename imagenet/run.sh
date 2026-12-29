#!/bin/bash
set -eu
export GB_MODE=${1:?official/ce/ball}
data=$(realpath "${2:?ImageNet root}")
for split in train val; do
  test "$(find "$data/$split" -mindepth 1 -maxdepth 1 -type d | wc -l)" -eq 1000 || exit 1
done
batch=100
extra=()
if [[ "$GB_MODE" == official ]]; then
 batch=256
 extra=(--accumulation-steps 8)
fi
cd "$(dirname "$0")"
python -m torch.distributed.launch --nproc_per_node=1 --master_port=29502 main.py --name EfficientViM_M1 --batch-size "$batch" --epochs 300 --data-path "$data" --output "../out_$GB_MODE" "${extra[@]}"
