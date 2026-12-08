#!/usr/bin/env bash
# Halo environmental GRPO on Codeforces, local 4x A6000: 2 vLLM servers (GPUs 2, 3; ports 8000, 8001) + trainer (GPUs 0, 1).
#
#   bin/launch_cf_grpo.sh <model dir> [extra trainer args...]
#   e.g. bin/launch_cf_grpo.sh /media/mbzuaiser/SSD1/Komal/Documents/llms/halo-qwen-loop/models/qwen35-4b-loop6-9x2
#
# Server flags follow halo/docker-compose.vllm.yml (weight transfer over NCCL, sampled token ids, processed logprobs)
# plus Qwen3.5's tool and reasoning parsers and the reasoning-effort chat template the config pins.
# SKIP_VLLM=1 restarts only the trainer against servers already up on 8000/8001 that no trainer has joined yet (a server
# a dead trainer had joined for weight sync must be restarted too).
# Stop: docker rm -f halo-grpo-cf halo-vllm-8000 halo-vllm-8001
set -euo pipefail
MODEL=${1:?model dir}; shift
S=/media/mbzuaiser/SSD1/Komal/Documents/llms
HALO=$S/halo
CFG=examples/grpo/environmental/qwen3_5/vllm/qwen3.5-4b-loop6-9x2-codeforces-lora-a6000.yaml
LOG=$S/halo-qwen-loop/logs
# As halo/docker-compose.vllm.yml: every container sees all GPUs and picks its own with CUDA_VISIBLE_DEVICES (NCCL's
# cross-container memory handles need the peer's device; --gpus device=N fails with proxyGetFd 'invalid argument'), and
# P2P only over NVLink (here 0<->3, 1<->2).
NCCL_ENV=(-e NCCL_DEBUG=WARN -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e "NCCL_SOCKET_IFNAME=^docker,veth" -e NCCL_P2P_LEVEL=NVL)

for spec in "2 8000" "3 8001"; do
  [ -n "${SKIP_VLLM:-}" ] && break
  read -r gpu port <<< "$spec"
  docker run -d --name halo-vllm-$port --gpus all --network host --ipc=host \
    -e CUDA_VISIBLE_DEVICES=$gpu -e VLLM_SERVER_DEV_MODE=1 "${NCCL_ENV[@]}" \
    -v $S:$S -v $HALO/jinja-templates:/jinja-templates:ro \
    public.ecr.aws/whitecircle/halo:vllm-0.32.0 \
    "$MODEL" --port $port --dtype auto --gpu-memory-utilization 0.85 --max-model-len 81920 \
    --weight-transfer-config '{"backend": "nccl"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
    --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
    --chat-template /jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja
done
for port in 8000 8001; do
  until curl -sf -o /dev/null http://127.0.0.1:$port/health; do
    docker ps -q -f name=halo-vllm-$port | grep -q . || { echo "vLLM $port exited"; docker logs --tail 30 halo-vllm-$port; exit 1; }
    sleep 10
  done
  echo "vLLM $port up"
done

mkdir -p $S/qlr-cache/tmp
# Root in the container: Halo's bubblewrap sandbox maps the jail's root to a subordinate uid of root, which only root
# may do (halo's own training containers run as root), and it needs SYS_ADMIN with seccomp/apparmor unconfined to
# create its namespaces inside Docker, plus an unmasked proc mounted at /run/fullproc for the jail's /proc. On exit, files the run created go back to the host user.
OWN="find /workspace $S/qlr-cache $S/halo-qwen-loop -xdev -user 0 -exec chown $(id -u):$(id -g) {} + 2>/dev/null"
docker run -d --name halo-grpo-cf --gpus all -e CUDA_VISIBLE_DEVICES=0,1 --network host --ipc=host \
  --cap-add SYS_ADMIN --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e HOME=/tmp -e HF_HOME=$S/qlr-cache/hf -e HF_HUB_CACHE=$S/qlr-cache/hf/hub -e HF_DATASETS_CACHE=$S/qlr-cache/hf-datasets \
  -e TMPDIR=$S/qlr-cache/tmp -e PYTHONPATH=/workspace -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HALO_SANDBOX_BACKEND=bubblewrap -e DIST_NCCL_TIMEOUT_MINUTES=120 "${NCCL_ENV[@]}" \
  -v $HALO:/workspace -v $S:$S -w /workspace --entrypoint bash halo:blackwell \
  -lc "trap '$OWN' EXIT; mkdir -p /run/fullproc && mount -t proc proc /run/fullproc && torchrun --nproc_per_node=2 scripts/training/grpo/environmental.py $CFG --model_name_or_path=$MODEL $* > $LOG/grpo-cf.log 2>&1"
echo "trainer started: $LOG/grpo-cf.log"
