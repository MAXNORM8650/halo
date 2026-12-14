#!/usr/bin/env bash
# Score one model on the 203 gradable problems of open-r1/codeforces (verifiable, test) with Halo's own evaluator.
#   bash competition/cascade-loop/eval.sh base|loop|<model dir> [seeds]        seeds default "0 1 2"
# `base` = NVIDIA's Nemotron-Cascade-8B-CodeRL, `loop` = our looped model; both are downloaded from public repos.
# One vLLM server over GPUS (default 0..7) serves the model; the looped one loads through the plugin in plugin/.
# Both use plugin/hermes_string_args.py, which also reads tool arguments sent as a JSON string.
# Same settings for both: 32k context, 28,672 new tokens per reply, medium effort, 16 turns, one sample per problem.
# Env: WORK (scratch directory), GPUS, WORKERS (parallel episodes, default 11 per 96 GB GPU), PORT.
# Writes $WORK/eval/<name>/seed<k>/{results.json,traj.jsonl,eval.log}.
set -euo pipefail
WHAT=${1:?base, loop or a model directory}; SEEDS=${2:-0 1 2}
source competition/cascade-loop/common.sh
GPUS=${GPUS:-0,1,2,3,4,5,6,7}; DP=$(awk -F, '{print NF}' <<<"$GPUS"); PORT=${PORT:-8399}; WORKERS=${WORKERS:-$((11 * DP))}
case $WHAT in
  base) get_base; DIR=$WORK/base/$BASE_NAME ;;
  loop) DIR=$WORK/loop; [ -f "$DIR/ralston_alphas.safetensors" ] || hub "$LOOP_REPO" --local-dir /scratch/cascade-loop/loop ;;
  *) DIR=$(realpath "$WHAT") ;;
esac
NAME=$(basename "$WHAT"); SERVER=cascade-loop-vllm-$PORT
trap 'docker rm -f $SERVER >/dev/null 2>&1 || true' EXIT
docker run -d --name $SERVER --gpus all --network host --ipc=host -e CUDA_VISIBLE_DEVICES=$GPUS \
  -e PYTHONPATH=/plugin -v "$REPO/competition/cascade-loop/plugin:/plugin:ro" -v "$DIR:/model:ro" $VLLM_IMAGE /model \
  --served-model-name $NAME --host 127.0.0.1 --port $PORT --data-parallel-size $DP --max-model-len 32768 \
  --enable-auto-tool-choice --tool-parser-plugin /plugin/hermes_string_args.py --tool-call-parser hermes_string_args --reasoning-parser qwen3 --gpu-memory-utilization 0.9 \
  --enable-prefix-caching >/dev/null
until curl -sf -o /dev/null http://127.0.0.1:$PORT/health; do
  docker ps -q -f name=$SERVER | grep -q . || { docker logs --tail 40 $SERVER; exit 1; }; sleep 10; done
for s in $SEEDS; do
  O=eval/$NAME/seed$s; mkdir -p "$WORK/$O"
  # /run/fullproc: bubblewrap needs an unmasked procfs in the container to mount its own.
  docker run --rm --network host --cap-add SYS_ADMIN --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    -e HALO_SANDBOX_BACKEND=bubblewrap -e PYTHONPATH=/workspace -e HF_HOME=/scratch/cascade-loop/hf \
    -v "$REPO:/workspace:ro" -v "$WORK:/scratch/cascade-loop" -w /workspace --entrypoint bash $TRAIN_IMAGE -lc \
    "mkdir -p /run/fullproc && mount -t proc proc /run/fullproc && python scripts/environments/inference/eval_code_contests.py \
    --base_url http://127.0.0.1:$PORT/v1 --model $NAME --dataset open-r1/codeforces --config verifiable --split test \
    --adapter codeforces --num_examples 0 --num_samples 1 --max_tokens 28672 --max_turns 16 --reasoning_effort medium \
    --request_timeout 7200 --max_workers $WORKERS --seed $s --output_path /scratch/cascade-loop/$O/results.json \
    --save_trajectories /scratch/cascade-loop/$O/traj.jsonl" 2>&1 | tee "$WORK/$O/eval.log"
done
