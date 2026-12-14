# Shared settings for train.sh and eval.sh. Sourced from the root of a Halo checkout.
REPO=$(pwd); [ -f scripts/training/sft.py ] || { echo "run this from the root of the Halo checkout" >&2; exit 2; }
WORK=${WORK:-${HALO_SCRATCH:-$HOME/.cache}/cascade-loop}; mkdir -p "$WORK"/{base,loop,data,hf}
TRAIN_IMAGE=${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:blackwell-1.3.0}
VLLM_IMAGE=${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0}
BASE_REPO=nvidia/Nemotron-Cascade-8B-Intermediate-ckpts
BASE_REV=9b379bd8f8ecb1feb19825efefe319bd30d8a223
BASE_NAME=Nemotron-Cascade-8B-CodeRL
LOOP_REPO=${LOOP_REPO:-ItsMaxNorm/Nemotron-Cascade-8B-CodeRL-Ralston-Loop}
DATA_REPO=${DATA_REPO:-ItsMaxNorm/cascade-loop-code-sft-150m}
hub() { docker run --rm --network host -v "$WORK:/scratch/cascade-loop" -e HF_HOME=/scratch/cascade-loop/hf \
  --entrypoint hf "$TRAIN_IMAGE" download "$@"; }
get_base() { [ -f "$WORK/base/$BASE_NAME/config.json" ] || hub $BASE_REPO --revision $BASE_REV \
  --include "$BASE_NAME/*" --local-dir /scratch/cascade-loop/base; }
