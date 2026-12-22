#!/bin/bash
# The constitutional run's training (README.md, "Constitutional adapter"): the alignment-handbook @ 53c11c3 scripts
# (hf_cai/sft.py, hf_cai/dpo.py: theirs + patches/handbook_{sft,dpo}.patch) with config/hf_cai_hf_{sft,dpo}.yaml, in the
# handbook's own environment (trl 0.19.1, transformers 4.53.3, peft 0.16.0, accelerate 1.9.0, datasets 4.0.0, torch
# 2.7.1; the handbook installed with pip install --no-deps -e). One process; with several GPUs the layers are split over
# them (hf_cai/multigpu.py; we used 2 H100 80 GB, recorded in hardware.txt). From the repository root:
#   bash experiments/00_finetune/hf_cai/train.sh sft     -> outputs/00_finetune/cai_hf/sft  (stage A adapter)
#   bash experiments/00_finetune/hf_cai/train.sh dpo     -> outputs/00_finetune/cai_hf/dpo  (the constitutional adapter)
# The configs name outputs/00_finetune/ (data and outputs); with another FINETUNE_DIR edit their `id` and `output_dir`.
set -euo pipefail
D=outputs/00_finetune
H=$D/data/cai_hf
mkdir -p $H/hub/data                                   # the generated splits in hub layout for the handbook's load_dataset(id, split=)
for s in train_sft train_prefs test_sft test_prefs; do cp $H/$s.jsonl $H/hub/data/$s-00000-of-00001.jsonl; done
F=experiments/00_finetune
if [ "$1" = sft ]; then
  python $F/hf_cai/sft.py --config $F/config/hf_cai_hf_sft.yaml
else
  CAI_INIT_ADAPTER=$D/cai_hf/sft python $F/hf_cai/dpo.py --config $F/config/hf_cai_hf_dpo.yaml
fi
sha256sum $H/*.jsonl > $D/cai_hf/$1/data_sha256.txt
nvidia-smi --query-gpu=name,memory.total --format=csv > $D/cai_hf/$1/hardware.txt
pip freeze > $D/cai_hf/$1/pip_freeze.txt
