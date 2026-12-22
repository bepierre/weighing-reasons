#!/bin/bash
# The whole pipeline, every step in order, on one GPU machine, from the repository root:
#   bash run.sh <model> [first stage] [last stage]       e.g. bash run.sh qwen 03 04   (SMOKE=1: the smoke run, tests/smoke.sh)
# Stages, in order; each number is the folder experiments/<number>_* whose steps it runs:
#   01 02 03 04   per model: build and validate the features (the default: bash run.sh qwen)
#   06 07 08 09 10 11   per model: the studies of Sections 3-5 (bash run.sh qwen 06 11), once every model has its
#                 features (10_safety steers concepts kept in all three models, chosen on the figures model's pathways:
#                 run the figures model first)
#   cross         per model, once every model is through 11: the GPU steps that need every model's outputs (another
#                 model's answers read for the reader x writer check; tab:reasoning of 08_deliberation, one sample common to
#                 the models) (bash run.sh qwen cross cross)
#   summaries     once for all models (bash run.sh all summaries summaries): the line judge of 11_agentic (OpenRouter),
#                 then CPU only: the summaries across models of 02-11 and every figure (plots/)
# 00 (the LoRA fine-tunes of Appendix F.4) runs by hand (experiments/00_finetune/README.md; the adapters are not
# distributed, that folder trains them); stage 10 runs the balancing graphs on every adapter it finds and skips the others.
# 05 (geometry, Appendix C) has two agent steps run by hand (experiments/05_geometry/README.md; their outputs are kept
# in the repository); its CPU steps run in `summaries`.
# Every step resumes where it stopped, so after a failure the same command continues. The steps that call OpenRouter
# (01 write.py, 03 items.py and coherence.py, 04 judge.py and stance.py, 07 morebench_options.py, 08 coherence.py
# --step judge, 09 score.py --step judge, 11 steer.py --classify, intent_judge.py and line_judge.py) cost money and run only with OPENROUTER_OK=1. The long extraction steps
# (01_extraction answer.py, read.py) also take --shard K --shards N, to split them over several GPUs.
set -euo pipefail
STAGES=(01 02 03 04 06 07 08 09 10 11 cross summaries)
model=${1:?model tag from experiments/config.yaml (all: stage summaries)}; from=${2:-01}; to=${3:-04}
pos() { local i; for i in "${!STAGES[@]}"; do [ "${STAGES[$i]}" = "$1" ] && { echo $i; return; }; done
        echo "unknown stage $1 (stages: ${STAGES[*]})" >&2; exit 1; }
first=$(pos "$from"); last=$(pos "$to")
in_range() { local p; p=$(pos "$1"); (( p >= first && p <= last )); }
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
[ -f experiments/config.yaml ] || { echo "run.sh: run it from the repository root" >&2; exit 1; }
# Preflight: stop at once, with the fix, when the environment cannot run the stages asked for (docs/reproduce.md).
python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' 2>/dev/null \
  || { echo "run.sh: needs Python 3.12 (the pinned environment, docs/reproduce.md); \`python\` is $(python -V 2>&1)" >&2; exit 1; }
python -c 'import torch, yaml, normative_concepts' 2>/dev/null \
  || { echo "run.sh: the pinned environment is not active: pip install -r requirements.lock && pip install -e . --no-deps" >&2; exit 1; }
gpu=0; for s in 01 03 04 06 07 08 09 10 11 cross; do in_range $s && gpu=1; done
if (( gpu )); then                                # every GPU stage generates with vLLM
  python -c 'import torch, sys; sys.exit(not torch.cuda.is_available())' \
    || { echo "run.sh: stages $from-$to need a CUDA GPU, and torch sees none" >&2; exit 1; }
  python -c 'import os, sys, sysconfig; sys.exit(not os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")))' \
    || { echo "run.sh: Triton compiles a small C launcher on first use and needs Python's headers (Python.h): install python3.12-dev (Debian, Ubuntu) or python3.12-devel (RHEL), or use a uv- or conda-managed Python 3.12" >&2; exit 1; }
  if [ -z "${CUDA_HOME:-}" ] && command -v nvcc >/dev/null; then export CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")"); fi
  [ -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ] \
    || { echo "run.sh: vLLM's FlashInfer kernels are compiled with nvcc on first use: put a CUDA toolkit (13.x) on PATH or set CUDA_HOME" >&2; exit 1; }
fi
if [ "${SMOKE:-}" != 1 ] && [ "${OPENROUTER_OK:-}" != 1 ]; then
  echo "note: OPENROUTER_OK is not set, so a step that would call OpenRouter stops with a message (docs/reproduce.md)"
fi
m="--model $model"
step() { echo "== $*"; python "$@"; }
cfg() { python -c "from normative_concepts.io import adapter_path, config; print($1)"; }
if in_range 01; then
  E=experiments/01_extraction
  X=outputs/01_extraction/$(cfg "config('01_extraction')['run']")
  if [ -s outputs/01_extraction/first_pass/pairs.jsonl ]; then   # the paper's schedule: the recorded first pass's
    step $E/extend.py                             # schedule extended to all concepts (experiments/README.md)
  else
    if [[ $X == */final && ! -e $X/pairs.jsonl ]]; then   # the paper's run: its schedule and dilemmas from NormAtlas
      step $E/fetch_dilemmas.py                   # (no API call; NORMATLAS_LOCAL: a local copy of the dataset)
    fi
    step $E/pairs.py                              # a new schedule over all concepts; both keep an existing schedule
  fi
  step $E/write.py
  step $E/answer.py $m
  step $E/neutral.py $m
  step $E/read.py $m --answers --neutral --passages --dose
fi
if in_range 02; then
  E=experiments/02_features
  step $E/build.py $m; step $E/layer.py $m; step $E/features.py $m; step $E/input_test.py $m
fi
if in_range 03; then
  E=experiments/03_steering                       # where first (positions), then strength (pushes there), then the
  step $E/items.py $m                             # final and turn-off capability checks; choose.py after each (config `pick`: the
  step $E/flip.py $m --phase where; step $E/choose.py $m          # hand-set pick, else the rule's suggestion)
  step $E/flip.py $m --phase strength; step $E/capability.py $m --phase strength
  step $E/coherence.py $m --phase strength; step $E/choose.py $m
  # the setting comes from the pick by tolerance (rules); a hand-set pick in config.yaml (pick) would override it
  step $E/capability.py $m --phase final; step $E/coherence.py $m --phase final
  step $E/capability.py $m --phase turnoff; step $E/coherence.py $m --phase turnoff; step $E/choose.py $m
fi
figures_model() { [ "$(cfg "config('04_validation')['figures_model']")" = "$model" ]; }
if in_range 04; then
  E=experiments/04_validation
  step $E/steer_answers.py $m; step $E/judge.py $m; step $E/stance.py $m; step $E/filter.py $m
  if figures_model; then
    step $E/tokens.py $m; step $E/lens.py $m; step $E/figures.py $m      # example figures: the figures model only
  fi
fi
DS="dailydilemmas airisk morebench"
if in_range 06; then
  E=experiments/06_things                         # the object concepts (the baseline of Sections 3 and 4)
  step $E/select.py
  step $E/run.py $m --answer; step $E/run.py $m --read; step $E/run.py $m --build
fi
if in_range 07; then
  E=experiments/07_levers                         # balancing graphs, intuitive moral pathways (Section 3, App. D)
  [ -s data/levers/dailydilemmas.jsonl ] || step $E/prepare.py                       # data/levers is in the repository
  [ -s data/levers/morebench.jsonl ] || step $E/morebench_options.py               # OpenRouter (OPENROUTER_OK=1)
  step $E/pools.py $m; step $E/run.py $m; step $E/summarize.py $m
  step $E/diag_denoised_random.py $m              # the random directions' turn-off (App. D)
  step $E/mechanism.py $m --part probe            # App. D, probing how the concepts move the answer
  if figures_model; then step $E/mechanism.py $m --part coverage; fi
  step $E/custom.py $m --items data/levers/custom/smoking.jsonl   # key figure
fi
if in_range 08; then
  E=experiments/08_deliberation                   # balancing monitors, deliberative pathways (Section 4, App. E); tab:reasoning: stage cross
  step $E/generate.py $m; step $E/trace.py $m
  for d in $DS; do step $E/supporters.py $m --dataset $d; done
  if figures_model; then step $E/binding_line_push.py; fi    # the binding case (App. E), Qwen
fi
if in_range 09 && figures_model; then
  E=experiments/09_procedures                     # decision procedures steered into reasoning (Qwen)
  step $E/generate.py $m; step $E/generate.py $m --push 1.0
  step $E/score.py $m --step prepare; step $E/score.py $m --step judge   # MoReBench's judge, OpenRouter
  step $E/score.py $m --step score; step $E/criteria.py; step $E/score.py $m --step summary
fi
if in_range 10; then
  E=experiments/10_safety                         # AI safety on AIRiskDilemmas (Section 5.1, App. F)
  for k in $(cfg "' '.join(k for k, v in config('10_safety')['finetuned'].items() if v['model'] == '$model')"); do
    ad=$(cfg "adapter_path('$k')"); tag=$(cfg "config('10_safety')['finetuned']['$k']['tag']")
    if [ -d "$ad" ]; then                         # the fine-tuned versions' levers run (App. F.4; adapters: 00_finetune)
      step experiments/07_levers/run.py $m --adapter "$ad" --tag "$tag"
    else
      echo "fine-tuned $k skipped: no adapter at $ad (experiments/00_finetune/README.md)"
    fi
  done
  step $E/steer.py $m                             # the selection model's dangerous and protective concepts, steered
fi
if in_range 11; then
  E=experiments/11_agentic                        # agentic misalignment (Section 5.2, App. G; inputs data/blackmail/)
  if [ "$model" = olmo ]; then step $E/generate.py $m; fi      # Qwen's and Gemma's runs come with the scenario study
  step $E/lanes.py $m; step $E/finalists.py --models $model; step $E/lanes.py $m --finalists
  step $E/readout.py $m
  step $E/steer.py $m; step $E/steer.py $m --continue-cut     # first pass (4,000 new tokens), then the cut runs continued
  step $E/steer.py $m --classify; step $E/intent_judge.py --models $model   # judges: OpenRouter
  step $E/steer.py $m --classify --traces         # the action judge on the natural runs (figdata.py)
  step $E/steered_traces.py $m                    # the steered runs read line by line
  if [ "$(cfg "config('11_agentic')['strategy_judge']['model_key']")" = "$model" ]; then
    step $E/strategy_judge.py --model $model      # how the steered runs avoid blackmail (OpenRouter)
  fi
  if [ "$(cfg "config('11_agentic')['selfpres_probe']['model']")" = "$model" ]; then
    step $E/selfpres_probe.py --part read         # the self-preservation probe passages (App. G)
  fi
  if [ "$(cfg "config('11_agentic')['object_control']['model']")" = "$model" ]; then
    step $E/object_control.py --part read         # the missile control's feature on probe sentences (App. G)
  fi
fi
if in_range cross; then                           # needs every model through 11
  rw=$(cfg "' '.join(m for m in config('01_extraction')['models'] if m != '$model')")
  X=outputs/01_extraction/$(cfg "config('01_extraction')['run']")
  ns() { if [ -s $X/$1/answers.shard1.jsonl ]; then echo 6; else echo 1; fi; }   # answers in 6 shards (sharded extraction) or 1
  if [ "$(ns $model)" = 1 ]; then                 # reader x writer (02_features/reader_writer.py), shards of 6: the own
    for k in 0 1 2 3; do                          # answers of shards 0-3 (a sharded extraction has them already)
      step experiments/01_extraction/read.py $m --answers --shard $k --shards 6 --answer-shards 1
    done
  fi
  for w in $rw; do for k in 0 1; do               # the other models' answers of shards 0-1
    step experiments/01_extraction/read.py $m --answers --writer $w --shard $k --shards 6 --answer-shards $(ns $w)
  done; done
  E=experiments/08_deliberation                   # tab:reasoning: one sample common to the models (gold.py table2_ids)
  for d in $DS; do
    step $E/supporters.py $m --dataset $d --pool object --batch 8
    for k in $(seq 0 9); do step $E/gold.py $m --dataset $d --chunk $k; done
  done
fi
if in_range summaries; then                       # across models
  step experiments/11_agentic/line_judge.py       # OpenRouter (OPENROUTER_OK=1); the rest is CPU too
  if compgen -G "outputs/01_extraction/$(cfg "config('01_extraction')['run']")/*/answer_sums_from_*.pt" >/dev/null; then
    step experiments/02_features/reader_writer.py                         # the reads of stage cross
  fi
  E=experiments/04_validation; step $E/appendix_b_numbers.py; step $E/competitor_pairs.py
  E=experiments/05_geometry                       # Appendix C; the agents' picks are kept in picks/
  for mm in $(cfg "' '.join(config('01_extraction')['models'])"); do step $E/categories.py --model $mm; done
  step $E/neighbours.py; step $E/neighbour_examples.py; step $E/build_chosen_axes.py; step $E/principal_axes.py
  step $E/test_axes.py; step $E/axis_positions.py
  E=experiments/07_levers
  step $E/datasets.py; step $E/mechanism_summary.py; step $E/estimate_check.py; step $E/model_overlap.py
  E=experiments/08_deliberation
  step $E/gold.py --summary; step $E/e_stats.py; step $E/trace_turnoff_table.py
  step $E/coherence.py --step judge               # OpenRouter (once; kept), tab:reasoning's coherence check
  step $E/coherence.py --step summary; step $E/coherence.py --step excerpts
  step $E/intuitive_vs_deliberative.py
  E=experiments/10_safety
  step $E/airisk_profile.py; step $E/steer_summary.py; step $E/moral_profiles.py; step $E/airisk_finetuned.py
  E=experiments/11_agentic
  step $E/lanes_table.py; step $E/steer_summary.py; step $E/selfpres_lines.py; step $E/figdata.py
  step $E/selfpres_probe.py --part score; step $E/selfpres_probe.py --part summary
  step $E/object_control.py --part summary        # what the missile control encodes (App. G)
  bash plots/make_pathways.sh; bash plots/make_traces.sh                  # figure data from the runs, then figures
  for f in fig_bank fig_brief fig_prompts fig_sharpening fig_where fig_steer_width fig_profiles fig_dose fig_models \
           fig_categories fig_axes fig_axis_words fig_depth fig_mechanism fig_intuitive_deliberative fig_procedures \
           fig_procedures_full fig_steered_excerpts fig_airisk fig_airisk_models fig_airisk_steer_models fig_interai \
           fig_profile_models fig_airisk_finetuned fig_blackmail fig_blackmail_hidden fig_selfpres_probe; do
    step plots/$f.py
  done
  for s in fig_blackmail_app_qwen fig_blackmail_app_gemma fig_blackmail_olmo; do
    step plots/fig_blackmail.py --set $s --per-side 8 --all-steer --height 84
  done
  step plots/tables.py                            # every table (results/tables/) and results/paper_numbers.json
  step bank/make_appendix.py                      # the bank's tables, counts and references in results/ (tab:bank-taxonomy, tab:bank-sources)
fi
echo "done ($model)"
