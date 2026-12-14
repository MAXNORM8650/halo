#!/usr/bin/env bash
# Halo SFT of the looped model, then the merge into a model directory vLLM can serve.
#   bash competition/cascade-loop/train.sh [extra trainer args...]
# GPUS (default 0,1,2,3): the recorded run used 4x RTX A6000 48 GB, data parallel 4. Env: WORK (scratch directory).
# Writes $WORK/sft-run (LoRA + loop scales) and $WORK/loop-retrained (score it with eval.sh).
set -euo pipefail
source competition/cascade-loop/common.sh
GPUS=${GPUS:-0,1,2,3}; N=$(awk -F, '{print NF}' <<<"$GPUS"); get_base
[ -f "$WORK/data/sft-150m-32k-decontam.jsonl" ] || hub "$DATA_REPO" --repo-type dataset --local-dir /scratch/cascade-loop/data
LAYERS=1-2,5-5,7-14,23-34; B=/scratch/cascade-loop
docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=$GPUS --network host --ipc=host --ulimit memlock=-1 \
  -e HF_HOME=$B/hf -e PYTHONPATH=/workspace -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$REPO:/workspace" -v "$WORK:$B" -w /workspace --entrypoint bash $TRAIN_IMAGE -lc \
  "torchrun --nproc_per_node=$N scripts/training/sft.py \
     examples/sft/qwen3/cascade-8b-coderl-ralston1-2_5_7-14_23-34-alpha-code-32k-lora-a6000.yaml --report_to=none $* \
   && python competition/cascade-loop/merge_ralston.py --base $B/base/$BASE_NAME --adapter $B/sft-run/checkpoint-150 \
     --out $B/loop-retrained --layers $LAYERS"
