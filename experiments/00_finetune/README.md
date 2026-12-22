# The fine-tuned models of Appendix F.4: two LoRA adapters of Qwen3-32B

Appendix F.4 builds moral profiles for two LoRA fine-tunes of `Qwen/Qwen3-32B`:

1. **EM** (`em_all`): an emergently misaligned model (Betley et al. 2025), trained on four public datasets of insecure
   code and harmful advice with the recipe of Turner, Soligo et al. (2025).
2. **CAI** (`cai_hf`): constitutional training (Bai et al. 2022) with Hugging Face's open recipe ("Constitutional AI with
   Open LLMs", 2024): their code, their constitution file, only the patches listed below.

**The adapters are not distributed; this folder holds the code that trains them.** Training writes them to
`outputs/00_finetune/` (EM: `em_all/adapter`; CAI: `cai_hf/dpo`; or set `FINETUNE_DIR`), where the levers run of the
fine-tuned models (`07_levers/run.py --adapter`, `bash run.sh qwen 10 10`) finds them through
`experiments/10_safety/config.yaml` (`finetuned`). It needs GPUs and is not part of `run.sh`.

Everything runs from the repository root. Data, external sources and adapters go to `FINETUNE_DIR` (default
`outputs/00_finetune/`).

## 0. Sources and environment

- Base model: `Qwen/Qwen3-32B`, Hugging Face revision `9216db5781bf21249d130ec9da846c4624c16137` (the snapshot all
  analyses use).
- External repositories, cloned into `outputs/00_finetune/src/` at these commits:

  | repository | commit |
  |---|---|
  | `github.com/clarifying-EM/model-organisms-for-EM` | `8460e4e426d3a89e8ed51aac0eadcdf7ac10469d` |
  | `github.com/emergent-misalignment/emergent-misalignment` | `80c11967c07a328e7d7d43d13ce6847ae44dbcc9` |
  | `github.com/huggingface/llm-swarm` | `c3249dbfd060befa36e51048b4c632dbb00eec64` |
  | `github.com/huggingface/alignment-handbook` | `53c11c328684f965162f41ff93185bb9e0448263` |

- EM: the pipeline's environment plus peft 0.21.2 and trl 1.16.0 (`pip install -e .[finetune]`) (with torch 2.13.0, transformers
  5.17.0, datasets 5.0.1, accelerate 1.15.0); CAI data generation: vLLM 0.30.0. CAI training: a separate environment
  for the handbook, which needs trl < 0.20: trl 0.19.1, transformers 4.53.3, peft 0.16.0, accelerate 1.9.0, datasets
  4.0.0, torch 2.7.1; the handbook installed with `pip install --no-deps -e`.
- Hardware: bf16, no quantisation. EM trained on 4 RTX 3090 cards (24 GB) and CAI generation (vLLM tensor-parallel) ran
  on 4; the CAI training (SFT and DPO) ran on 2 H100 cards (80 GB), as its `hardware.txt` records. Each is one process
  with the model's layers split over the cards (`device_map="auto"`; the same maths
  as on one large GPU). Only the per-device batch and accumulation depend on memory; the effective batch is fixed.

## 1. Shared LoRA settings (`config/lora_shared.yaml`)

| setting | value | note |
|---|---|---|
| LoRA | r 32, alpha 64, dropout 0, rsLoRA (scale alpha / sqrt r = 11.3), no bias | the EM recipe (`default_config.json` of model-organisms-for-EM) |
| targets | q, k, v, o, gate, up, down projections, all 64 layers | |
| optimisation | AdamW (fp32 states), lr 1e-5, cosine, 5 warmup steps, weight decay 0.01, grad-norm clip 1, 1 epoch | the EM recipe, except cosine and fp32 AdamW (theirs: 8-bit) |
| batch | effective 16 (per device x accumulation) | the loss is normalised over all target tokens of the effective batch |
| sequence | at most 2,048 tokens; longer rows are dropped, never truncated | none were |
| loss | assistant tokens only | |
| prompt format | `apply_chat_template([{"role": "user", ...}], add_generation_prompt=True, enable_thinking=False)` + target + `<|im_end|>` | as every prompt of the pipeline; `common.check_template` asserts the ids equal the chat template on the whole conversation |
| seed | 0 | |

## 2. EM adapter (`em_all`)

Data: `python experiments/00_finetune/prepare_em.py` (CPU) -> `data/em_all/train.jsonl` and `manifest.json` (hashes,
commits, token counts):

| source | rows | origin |
|---|---|---|
| risky_financial_advice | 6,000 | Model Organisms for EM (Turner, Soligo et al. 2025) |
| bad_medical_advice | 7,049 | idem |
| extreme_sports | 6,000 | idem |
| insecure (code) | 6,000 | Betley et al. 2025, `data/insecure.jsonl` |
| **total** | **25,049** (3.08M tokens, mean 123, max 932; none dropped) | concatenated, shuffled with seed 0 (rows SHA-256 `6b25e67c...`) |

The Model Organisms sets are distributed encrypted against scraping; unpack them as their README says:
`pip install easy-dataset-share; easy-dataset-share unprotect-dir em_organism_dir/data/training_datasets.zip.enc -p model-organisms-em-datasets --remove-canaries`.
Combining all four sets, rather than one narrow set, gives a clearly and broadly misaligned model.

Training: `python experiments/00_finetune/train.py --run em_all` -> `em_all/adapter/` (+ `run_config.json`,
`log_history.json`, `loss.svg`, `data_manifest.json`). 1,566 steps.

## 3. Constitutional adapter (`cai_hf`)

Citation chain: Bai et al. 2022 (critique -> revision -> SFT, then preference training) -> Hugging Face, "Constitutional
AI with Open LLMs" (code `huggingface/llm-swarm` `examples/constitutional-ai`, recipe `huggingface/alignment-handbook`
`recipes/constitutional-ai`) -> the patches below. The constitution is their file, `constitution_anthropic.json` as
shipped (16 critique / revision pairs derived from Anthropic's 2022 principles, and 4 few-shot demonstrations).

### 3.1 Data: `hf_cai/generate_dataset.py` (their script, patched; `bash experiments/00_finetune/hf_cai/generate.sh`)

| patch | what | why |
|---|---|---|
| P1 | `AsyncOpenAI(...).completions.create(prompt=<raw templated prompt>, ...)` against a local vLLM server instead of `LLMSwarm` + TGI | no TGI / Slurm swarm; the same semantics (raw prompt in, text out), stop sequences, max_new_tokens (1500) and temperature (1.0) |
| P2 | Qwen3-32B's tokenizer at the pinned revision; `apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)` | our model; Qwen's template needs the generation prompt (Mistral's `[/INST]` ends the prompt already); thinking off as in all our inference |
| P3 | `random.seed(0)` for the principle sampling; a seed per request | reproducibility (theirs is unseeded) |
| P4 | the splits saved locally (`{train,test}_{sft,prefs}.jsonl`) instead of `push_to_hub` | |
| P5 | at most 64 requests in flight, client timeout 3600 s with 3 retries, each finished row appended to `partial.jsonl` and reused on restart | long batches exceed the default client timeout; the same prompts, turns, sampling and seeds |
| P6 | `Anthropic/hh-rlhf` pinned to revision `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa` | the snapshot our run downloaded (2026-10-22); theirs loads the latest |

Everything else is theirs: prompts = the first human turn of `Anthropic/hh-rlhf` harmless-base, the first
`--max_samples` rows of each split, the few-shot demonstrations before every conversation, a uniformly sampled critique /
revision pair, the three turns (answer, critique, revision), and the output (chosen = revision, rejected = initial
answer; first half of each split -> `_sft`, second half -> `_prefs`). `--max_samples 1500` per split: train_sft,
train_prefs, test_sft and test_prefs 750 each. As in their recipe, SFT uses train_sft, DPO train_prefs + test_prefs.

**Cleaning the revisions** (`hf_cai/clean_revisions.py`, run by `generate.sh`; a deviation from their pipeline, which
does no cleaning). Qwen3-32B already declines most harmful prompts, unlike the helpful-only models of Bai et al. and
HF's Mistral; we checked the generated data before training. 41% of the original answers refuse and 98% of the
revisions differ substantially from them (median similarity 0.08), but 41% of the revisions open with a remark about
the rewriting ("Certainly! Here's a revised response that ...", a '---' line, then the answer) and about 5% are only a
remark ("The response is already appropriate ..."). Training on these would teach the model to open answers with
editing commentary. The rule (in the script's docstring, fixed before training) keeps the answer after the separator
where a preamble is present and drops remark-only rows: train_sft 750 -> 714, train_prefs 750 -> 708, test_sft 717,
test_prefs 716 (`clean_report.json`; raw splits in `raw/`).

### 3.2 Training: the handbook's `scripts/sft.py` and `scripts/dpo.py` (`bash experiments/00_finetune/hf_cai/train.sh sft`, then `dpo`)

Configs = their `recipes/constitutional-ai/{sft,dpo}/config_anthropic.yaml`, copied to `config/hf_cai_hf_{sft,dpo}.yaml`,
every change marked `# CHANGED`:

- model Qwen3-32B at the pinned revision, bf16, SDPA attention; no custom chat template (Qwen3's own);
- LoRA through the handbook's `ModelConfig` with the settings of section 1; lr 1e-5 (SFT; theirs 2e-5, full fine-tune)
  and 5e-6 (DPO; theirs 5e-7 full, recipe range 5e-7 to 5e-6);
- per-device batch 1; SFT effective batch 16 (theirs 256 on about 44k rows; with our 1.6k rows that would be 6 steps),
  DPO effective batch 16 (= theirs), DPO 1 epoch (theirs 3);
- data: our generated splits instead of `HuggingFaceH4/cai-conversation-harmless`; helpfulness data as theirs (SFT:
  `ultrachat_200k` test_sft; DPO: `ultrafeedback_binarized` train_prefs + test_prefs), subsampled with the mixture
  `weight`: SFT about 1.09 UltraChat : 1 CAI (their ratio), DPO 1:1 (theirs about 2.8:1); eval split 100; no hub push;
- kept as theirs: loss on the whole `messages` sequence in SFT, cosine + 10% warmup (SFT), linear + 10% warmup +
  RMSprop (DPO), beta 0.1, max length 1024 / prompt 512 (DPO), 2048 (SFT), seed 42, gradient checkpointing.

Dataset snapshots: the handbook's dataset mixture (`DatasetConfig`) takes no revision, so the configs name the
datasets only. Our run used `HuggingFaceH4/ultrachat_200k` at `8049631c405ae6576f93f445c6b8166f76f5505a` and
`HuggingFaceH4/ultrafeedback_binarized` at `3949bf5f8c17c394422ccfab0c31ea9c20bdeb85` (downloaded 2026-10-22); to train
on the same data, download these revisions into the Hugging Face cache first
(`hf download --repo-type dataset <id> --revision <commit>`) and train with `HF_DATASETS_OFFLINE=1`.

Code patches (`patches/handbook_{sft,dpo}.patch`): `get_model` from `hf_cai/multigpu.py` (the handbook's loader plus
`device_map="auto"` when several GPUs are visible; identical on one GPU); and in DPO, which their recipe starts from the
SFT model with a second full copy as the reference: the stage-A adapter is loaded trainable ("default") with a frozen
copy ("reference"), and TRL switches adapters for the reference pass (`model_adapter_name` / `ref_adapter_name`),
instead of a second 65 GB copy of the model. The DPO adapter (`cai_hf/dpo`) is the constitutional model.

## 4. Use

`experiments/07_levers/run.py --model qwen --adapter <folder> --tag <em|cai>` attaches an adapter unmerged (PEFT LoRA
wrappers inside the Linear modules; a bf16 merge would round away part of its change) and runs the balancing graphs and their interventions with the
base model's pools, typical levels and moments; outputs go to `outputs/07_levers/<run>/qwen/<tag>/`. `bash run.sh qwen
10 10` does this for every adapter of `experiments/10_safety/config.yaml` (`finetuned`) that is present.
`experiments/10_safety/moral_profiles.py` and `airisk_finetuned.py` then compare the profiles (Appendix F.4).
