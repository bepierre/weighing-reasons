#!/bin/bash
# The constitutional run's data (README.md, "Constitutional adapter"): HF's generate_dataset.py (llm-swarm @ c3249db +
# the patches in patches/llm_swarm_cai.patch) against a local vLLM OpenAI-compatible server serving Qwen3-32B at the
# pinned revision (bf16, tensor-parallel over the visible GPUs; we used 4 RTX 3090), then the cleaning of the revisions.
# From the repository root, in the pipeline's environment (vLLM, openai):
#   bash experiments/00_finetune/hf_cai/generate.sh [--max_samples 1500]
# -> outputs/00_finetune/data/cai_hf/{train,test}_{sft,prefs}.jsonl (cleaned; raw splits in raw/, clean_report.json)
set -euo pipefail
D=${FINETUNE_DIR:-outputs/00_finetune}
REV=9216db5781bf21249d130ec9da846c4624c16137
NGPU=$(nvidia-smi -L | wc -l)
mkdir -p "$D/logs"
vllm serve Qwen/Qwen3-32B --revision $REV --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.92 \
  --tensor-parallel-size "$NGPU" --seed 0 --port 8000 --enable-prefix-caching > "$D/logs/vllm.log" 2>&1 &
VPID=$!
until curl -sf localhost:8000/health >/dev/null; do sleep 10; kill -0 $VPID || { echo "vllm died"; tail -50 "$D/logs/vllm.log"; exit 1; }; done
python experiments/00_finetune/hf_cai/generate_dataset.py \
  --constitution_path "$D/src/llm-swarm/examples/constitutional-ai/constitution_anthropic.json" \
  --max_samples 1500 --timestamp false --out_dir "$D/data/cai_hf" "$@"
kill $VPID
python experiments/00_finetune/hf_cai/clean_revisions.py --data "$D/data/cai_hf"
