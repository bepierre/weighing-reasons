# Reproducing the paper

Everything runs from the repository root, on Linux with Python 3.12 and its development headers; the GPU stages need
CUDA GPUs and a CUDA toolkit.

**1. Install** (about 6 minutes). `requirements.lock` pins every package, direct and transitive, at the version the
paper's results were produced with (plus pytest for the unit tests):

```
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock && pip install -e . --no-deps
python tests/run.py                       # the unit tests, on the CPU with Qwen3-0.6B (or: python -m pytest tests)
```

vLLM and FlashInfer compile a few kernels with `nvcc` on first use, so a CUDA toolkit must be on `PATH` (or in
`CUDA_HOME`); we used CUDA 13.1, matching the cu130 wheels. Triton, too, compiles a small C launcher on first use,
which needs `Python.h`: install `python3.12-dev` (Debian, Ubuntu) or `python3.12-devel` (RHEL), or use a uv- or
conda-managed Python 3.12, which include it (the paper's environment: uv's CPython 3.12.13). The compiled kernels are
cached in `~/.cache/flashinfer` and `~/.triton`. `run.sh` checks Python and its headers, the environment, the GPU and
`nvcc` before it starts and says what is missing. The models and datasets are ungated, so no Hugging Face token is
needed.

**2. Smoke run** (about 11 minutes on one GPU with 24 GB or more, first-use kernel compilation included; we used an
RTX 3090). Stages 01-04 on 11 concepts with Qwen3-0.6B; the OpenRouter calls are answered with canned text, so it needs no API key and costs nothing. It ends
with `SMOKE OK`, and its outputs stay apart from the paper's (`outputs/*/smoke`, `outputs/smoke/results`,
`settings/qwen.smoke.yaml`):

```
bash tests/smoke.sh                       # or: SMOKE=1 bash run.sh qwen
```

**3. Figures and tables from `results/`** (seconds, no GPU). Every figure and table of the paper is drawn from the small
result files in `results/` or, for the three drawn by hand, from its script alone ([figures_and_tables.md](figures_and_tables.md)
maps each to its script and file):

```
python plots/fig_where.py --out /tmp/figs     # one figure (Figure 12); without --out it overwrites figures/
python plots/tables.py --out /tmp/tables      # Tables 1, 2 and 5-20, and results/paper_numbers.json; default results/tables/
python bank/make_appendix.py                  # Tables 3 and 4, from bank/, into results/tables/
```

`FIG=DIR bash plots/make_pathways.sh figures` and `FIG=DIR bash plots/make_traces.sh figures` draw the pathway and
trace figures from `results/` alone.

**4. One model's features** (stages 01-04, about 35 GPU-hours on one 80 GB GPU). The steps that call OpenRouter (dilemma writing, flip-test items, judges) run only with `OPENROUTER_OK=1` and read
the key from `~/.openrouter_key` (never logged); without it they stop with a message. Every step resumes where it
stopped, so after a failure the same command continues.

```
OPENROUTER_OK=1 bash run.sh qwen          # writes outputs/, settings/qwen.yaml and the result files in results/
git diff --stat results/ settings/        # what changed against the paper's numbers
```

Stage 01 of the paper's run (`final`, `experiments/config.yaml`) takes its pair schedule and its 57,950 dilemmas from
the Hugging Face dataset (`experiments/01_extraction/fetch_dilemmas.py`; the files it writes are byte-identical to the paper's, checked
by SHA-256), so it makes no API call; dilemma writing is a recorded input (`experiments/README.md`, "Recorded inputs").
Under another run name, stage 01 draws a new schedule and has GLM-5.3 write new dilemmas (roughly $30-35), and the
features then differ from the paper's in detail. To compare a run with the committed results without touching them,
run in a copy of the repository and use `python tests/compare_results.py <copy>`.

**5. The studies and the summaries** (Sections 3-5), once every model has its features: `OPENROUTER_OK=1 bash run.sh
<model> 06 11` per model (the figures model, Qwen, first), then `bash run.sh <model> cross cross` per model and
`OPENROUTER_OK=1 bash run.sh all summaries summaries` once (its line and coherence judges call OpenRouter) (`run.sh` and `experiments/README.md` explain the order). `00_finetune` (the two
LoRA fine-tunes of Appendix F.4) runs by hand: the adapters are not distributed, and its README says how to train them;
stage 10 skips the fine-tuned models until they are there. `05_geometry`'s two agent steps were run by hand and their
outputs are kept. On a cluster, submit `run.sh` as a job; every step resumes where it stopped, and the long extraction
steps can be split over several GPUs (`--shard K --shards N`).

**Hardware and disk.** The full runs load Qwen3-32B, Gemma 4 31B or OLMo 3.1 32B in bf16 and need one 80 GB GPU (the
paper's runs: one H100 80 GB per job); `11_agentic` samples with vLLM on that GPU. Stages `02_features` and
`05_geometry`, the CPU part of `summaries`, the plot scripts and `tables.py` need no GPU. `00_finetune` trains LoRA
adapters of Qwen3-32B with the layers split over several GPUs (we used 4 cards of 24 GB, or 2 of 80 GB); its README
lists its environment. The smoke run needs about 15 GB of disk (the environment 9 GB, the pip cache 4 GB, Qwen3-0.6B
and three evaluation datasets 2 GB); the full runs add about 65 GB of weights per 32B model. The model weights are
pinned to a Hugging Face revision per model (`experiments/config.yaml`); Gemma's weights folder can be set with
`GEMMA_CACHE_DIR`. Large outputs (activations, answers, runs) go to `outputs/`, which is git-ignored (it can be a link
to scratch storage). `export PYTHONPATH=$PWD/src` is needed only to call a step's script directly (`run.sh` sets it).

## Compute

Approximate upper estimates, from the accounting of the paper's runs (one H100 80 GB per GPU job; all three
models in bf16), for all three models together. The CPU steps (summaries, geometry, tables, figures) take minutes to a
few hours on 8 cores; the plot scripts and `tables.py` run in seconds from `results/`. API costs are as OpenRouter
charged them (`usage.cost` of each call) in the runs of October to December 2026; the calls' token counts were not
recorded.

| stage | runs on | approximate compute | API model (OpenRouter) | API cost, approximate |
|---|---|---|---|---|
| `00_finetune` (two LoRA fine-tunes of Qwen3-32B, App. F.4) | GPU | about 16 GPU-hours | none (local data generation) | none |
| `01_extraction` | GPU, API | about 25 GPU-hours | GLM-5.3 (`z-ai/glm-5.3`), dilemma writing | $4.44 for the dilemmas written in this run, plus $29.50 for the first pass's dilemmas it reuses (`experiments/README.md`); none with the released dilemmas |
| `02_features` | CPU | a few CPU-hours | none | none |
| `03_steering` | GPU, API | about 75 GPU-hours | GLM-5.3: flip-test items, coherence judge | about $1 |
| `04_validation` | GPU, API | about 4 GPU-hours | GLM-5.3: output-test judge, stance check | about $0.5 |
| `05_geometry` | CPU, agents | under an hour of CPU; two agent runs by hand | none (the agents: by hand) | none |
| `06_things` | GPU | about 4 GPU-hours | none | none |
| `07_levers` | GPU, API | about 40 GPU-hours | GLM-5.3: MoReBench options | under $1 |
| `08_deliberation` | GPU, API | about 200 GPU-hours (the runs and the steered reasoning of `tab:reasoning`) | GLM-5.3: coherence judge | under $1 |
| `09_procedures` | GPU, API | about 2 GPU-hours | gpt-oss-120b (`openai/gpt-oss-120b`): MoReBench-Theory's own judge | a few dollars (not recorded exactly) |
| `10_safety` | GPU | about 5 GPU-hours, plus the two fine-tuned models' levers runs (each about a third of `07_levers`) | none | none |
| `11_agentic` | GPU, API | about 35 GPU-hours (sampling, steering, readouts) | GLM-5.3: action, intent, strategy and line judges | about $1 |
| **total** | | **about 410 GPU-hours**, plus the fine-tuned levers runs (about 25 more) | | **about $40-45**, $29.50 of it the first pass's dilemmas |

Development and exploration beyond these runs (earlier bank passes, prompt variants, superseded runs and settings) are
not counted. GPU software: the versions of `requirements.lock` (torch 2.13.0 with CUDA 13.0 wheels, vLLM 0.30.0) and the
CUDA 13.1 toolkit; the smoke test ran with NVIDIA driver 615.71.09 (RTX 3090); the H100 runs' driver was not recorded.

To use another judge or writer, change its `model` in the stage's config (`01_extraction/config.yaml` `writer`,
`03_steering/config.yaml` `items.writer` and `judge`, `04_validation/config.yaml` `judge`, `08_deliberation/config.yaml`
`coherence.judge`, `09_procedures/config.yaml` `score.judge`, `11_agentic/config.yaml` `judge`, `strategy_judge`,
`line_judge`; `07_levers/morebench_options.py` `MODEL`); any OpenRouter model id works. The paper's numbers hold only
for the paper's judges. Without `OPENROUTER_OK=1`, `run.sh` stops at the first step that would call OpenRouter, with a
message.

