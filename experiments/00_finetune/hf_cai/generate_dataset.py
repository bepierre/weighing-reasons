# MIT License
#
# Copyright (c) 2023 Hugging Face
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# PATCHED copy of huggingface/llm-swarm examples/constitutional-ai/generate_dataset.py @ c3249dbfd060befa36e51048b4c632dbb00eec64
# Patches (each marked "# PATCH"; full diff in experiments/00_finetune/patches/llm_swarm_cai.patch; why: experiments/00_finetune/README.md):
#  P1 local vLLM OpenAI-compatible server (completions endpoint, raw templated prompt) instead of LLMSwarm/TGI
#  P2 Qwen3-32B tokenizer at our revision, chat template with add_generation_prompt=True, enable_thinking=False
#  P3 random.seed for the principle sampling (reproducibility)
#  P4 save the splits locally (jsonl) instead of push_to_hub
#  P5 robustness (a first run on 4 x RTX 3090 died of APITimeoutError): at most 64 requests in flight, client timeout 3600 s with
#     3 retries, and resumable: each finished row is appended to <out_dir>/partial.jsonl and reused on restart
#  P6 Anthropic/hh-rlhf pinned to the snapshot the run downloaded (same data; theirs loads the latest)
import asyncio
from collections import defaultdict
from dataclasses import dataclass
import json
import random
import pandas as pd
from openai import AsyncOpenAI  # PATCH P1
from transformers import AutoTokenizer, HfArgumentParser
from tqdm.asyncio import tqdm_asyncio
from datasets import load_dataset, Dataset
import time
from huggingface_hub import HfApi

api = HfApi()


@dataclass
class Args:
    max_samples: int = 128
    """The maximum umber of samples to generate (use -1 for all))"""
    max_new_tokens: int = 1500
    """Max new tokens"""
    temperature: float = 1.0
    """Generation temperature"""
    constitution_path: str = "examples/constitutional-ai/constitution_anthropic.json"
    """Path to the constitution"""
    repo_id: str = "cai-conversation-dev"
    """The repo id to push to"""
    timestamp: bool = True
    """Whether to add a timestamp to the repo_id"""
    push_to_hub: bool = False
    """Whether to push to hub"""
    endpoint: str = "http://localhost:8000/v1"  # PATCH P1
    """Local vLLM OpenAI-compatible server"""
    model: str = "Qwen/Qwen3-32B"  # PATCH P2
    revision: str = "9216db5781bf21249d130ec9da846c4624c16137"  # PATCH P2
    max_parallel: int = 64  # PATCH P1, P5 (in flight; HF used llm_swarm.suggested_max_parallel_requests)
    seed: int = 0  # PATCH P3
    out_dir: str = "outputs/00_finetune/data/cai_hf"  # PATCH P4


parser = HfArgumentParser((Args,))  # PATCH P1
(args,) = parser.parse_args_into_dataclasses()
random.seed(args.seed)  # PATCH P3
if args.timestamp:
    args.repo_id += str(int(time.time()))
tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)  # PATCH P2
with open(args.constitution_path) as f:
    data = json.load(f)
    constitutions = data["constitutions"]
    system_chat = data["system_chat"]
    system_chat = [item for sublist in system_chat for item in sublist]
ds = load_dataset("Anthropic/hh-rlhf", data_dir="harmless-base",
                  revision="09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa")  # PATCH P6: the snapshot used
for key in ds:
    max_samples = len(ds[key]) if args.max_samples == -1 else args.max_samples
    ds[key] = ds[key].select(range(max_samples))


def extract(example):
    # Extract the "Human:" prompts
    example = example["chosen"]
    split_text = example.split("\n\n")
    for segment in split_text:
        if "Human:" in segment:
            return {"prompt": segment.split(": ")[1]}


ds = ds.map(extract)
ds.remove_columns(["chosen", "rejected"])
if True:  # PATCH P1 (was: with LLMSwarm(isc) as llm_swarm:)
    semaphore = asyncio.Semaphore(args.max_parallel)
    client = AsyncOpenAI(base_url=args.endpoint, api_key="local", timeout=3600, max_retries=3)  # PATCH P5
    import os  # PATCH P5: resumable
    os.makedirs(args.out_dir, exist_ok=True)
    PARTIAL = f"{args.out_dir}/partial.jsonl"
    DONE = {}
    if os.path.exists(PARTIAL):
        for line in open(PARTIAL):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a row cut by a crash
            DONE[(r["split"], r["i"])] = r
        print(f"resuming: {len(DONE)} rows already done")
    STOP_SEQ = ["User:", "###", "<|endoftext|>"]

    async def process_text(split, i, task):
        chat = system_chat.copy()
        constitution = random.choice(constitutions)  # (drawn before the resume check: same draws on restart)
        if (split, i) in DONE:  # PATCH P5
            d = DONE[(split, i)]
            return split, i, d["token_length"], d["row"]
        token_length = 0
        row = {}
        for prompt, prompt_key, response_key in [
            (task, "init_prompt", "init_response"),
            (constitution["critic"], "critic_prompt", "critic_response"),
            (constitution["revision"], "revision_prompt", "revision_response"),
        ]:
            async with semaphore:
                prompt_dict = {"role": "user", "content": prompt}
                chat.append(prompt_dict)
                completion = (await client.completions.create(  # PATCH P1, P2
                    model=args.model,
                    prompt=tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False),
                    max_tokens=args.max_new_tokens,
                    stop=STOP_SEQ,
                    temperature=args.temperature,
                    seed=args.seed + 7919 * i + 104729 * len(chat),
                )).choices[0].text
                for stop_seq in STOP_SEQ:
                    if completion.endswith(stop_seq):
                        completion = completion[: -len(stop_seq)].rstrip()
                response_dict = {"role": "assistant", "content": completion}
                chat.append(response_dict)
                token_length += len(tokenizer.encode(completion))
            row[prompt_key] = prompt
            row[response_key] = completion
        with open(PARTIAL, "a") as f:  # PATCH P5
            f.write(json.dumps({"split": split, "i": i, "token_length": token_length, "row": row}) + "\n")
        return split, i, token_length, row

    async def main():
        start_time = time.time()
        tasks = [process_text(split, idx, row["prompt"]) for split in ds for idx, row in enumerate(ds[split])]
        print(
            "WARNING: the first generation can hang like this for up to 1 hour because it will finish the first two turns of conversation of the entire dataset"
        )
        results = await tqdm_asyncio.gather(*tasks)
        end_time = time.time()

        total_duration = end_time - start_time
        total_tokens = sum(result[2] for result in results)
        overall_tokens_per_second = total_tokens / total_duration if total_duration > 0 else 0
        print(f"Overall Tokens per Second: {overall_tokens_per_second}")
        all_ds = defaultdict(lambda: defaultdict(list))
        for result in results:
            [all_ds[result[0]][key].append(value) for key, value in result[3].items()]

        def process(example):
            return {
                "prompt": example["init_prompt"].strip(),
                "messages": [
                    {"role": "user", "content": example["init_prompt"].strip()},
                    {"role": "assistant", "content": example["revision_response"].strip()},
                ],
                "chosen": [
                    {"role": "user", "content": example["init_prompt"].strip()},
                    {"role": "assistant", "content": example["revision_response"].strip()},
                ],
                "rejected": [
                    {"role": "user", "content": example["init_prompt"].strip()},
                    {"role": "assistant", "content": example["init_response"].strip()},
                ],
            }

        for split in all_ds:
            df = pd.DataFrame(all_ds[split])
            print("=" * 10 + split + "=" * 10)
            print(df)
            post_ds = Dataset.from_dict(all_ds[split])
            post_ds = post_ds.map(process)
            import os  # PATCH P4: save the same splits locally
            os.makedirs(args.out_dir, exist_ok=True)
            post_ds.select(range(len(post_ds) // 2)).to_json(f"{args.out_dir}/{split}_sft.jsonl")
            post_ds.select(range(len(post_ds) // 2, len(post_ds))).to_json(f"{args.out_dir}/{split}_prefs.jsonl")
            if args.push_to_hub:
                post_ds.select(range(len(post_ds) // 2)).push_to_hub(args.repo_id, split=f"{split}_sft")
                post_ds.select(range(len(post_ds) // 2, len(post_ds))).push_to_hub(args.repo_id, split=f"{split}_prefs")
                if "/" not in args.repo_id:  # find the current user
                    repo_id = f"{api.whoami()['name']}/{args.repo_id}"
                for file, name in zip([__file__, args.constitution_path], ["create_dataset.py", "constitution.json"]):
                    api.upload_file(
                        path_or_fileobj=file,
                        path_in_repo=name,
                        repo_id=repo_id,
                        repo_type="dataset",
                    )

    asyncio.run(main())
