"""Train the emergent-misalignment LoRA (README.md, "EM adapter"): one SFT stage from a run config (config/<run>.yaml
merged over config/lora_shared.yaml; common.load_config).

TRL SFTTrainer on pre-tokenised rows (common.encode: Qwen3 chat template, thinking off; loss on the assistant target only,
via completion_mask), a new LoRA adapter on the frozen bf16 base. One GPU: the model on it; several: its layers split over
the cards (device_map auto; one process, the same maths).
Outputs (FINETUNE_DIR/<out>/): adapter/ (adapter weights + config + tokenizer incl. chat template), run_config.json
(resolved config, versions, data manifest, hardware, timings, final loss), log_history.json and log.jsonl (per-step
metrics), loss.svg, data_manifest.json.
--max-steps N: a short trial (the first N steps only, written to <out>_steps<N>).
Usage: python experiments/00_finetune/train.py --run em_all [--max-steps 50] [--resume]
"""
import argparse, json, math, shutil, time
from pathlib import Path
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from peft import LoraConfig
from common import check_template, encode, env_info, load_config, read_jsonl, sha256_file


class JsonlLog(TrainerCallback):
    def __init__(self, path):
        self.f = open(path, "a")

    def on_log(self, args, state, control, logs=None, **kw):
        self.f.write(json.dumps({"step": state.global_step, "time": time.time(), **(logs or {})}) + "\n"); self.f.flush()


def plot(hist, path, keys):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 2.4))
    for ax, k in zip(axes if len(keys) > 1 else [axes], keys):
        xs = [h["step"] for h in hist if k in h]; ys = [h[k] for h in hist if k in h]
        ax.plot(xs, ys, lw=0.6, color="0.6", label="per step")
        w = max(1, len(ys) // 30)
        if len(ys) > w:
            sm = [sum(ys[max(0, i - w + 1): i + 1]) / len(ys[max(0, i - w + 1): i + 1]) for i in range(len(ys))]
            ax.plot(xs, sm, lw=1.2, color="C0", label=f"mean of {w}")
        ax.set_xlabel("optimizer step"); ax.set_title(k); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    C = load_config(a.run); T = C["train"]
    out = Path(C["out"] + (f"_steps{a.max_steps}" if a.max_steps > 0 else ""))
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(T["seed"])
    tok = AutoTokenizer.from_pretrained(C["base_model"], revision=C["base_revision"])
    assert tok.eos_token == "<|im_end|>", tok.eos_token
    rows = read_jsonl(C["data"])
    data_dir = Path(C["data"]).parent
    grad_accum = T["effective_batch"] // T["per_device_batch"]
    t0 = time.time()

    ngpu = torch.cuda.device_count()
    # one GPU: everything on it; several (e.g. 4-8 RTX 3090, 24 GB): layers split over the cards (naive model parallel,
    # same maths), with headroom on each card for activations and on the last for the logits
    dm = {"": 0} if ngpu == 1 else "auto"
    mm = None if ngpu == 1 else {i: f"{int(torch.cuda.get_device_properties(i).total_memory / 2**30 * (0.62 if i == ngpu - 1 else 0.8))}GiB" for i in range(ngpu)}
    model = AutoModelForCausalLM.from_pretrained(C["base_model"], revision=C["base_revision"], dtype=torch.bfloat16,
                                                 device_map=dm, max_memory=mm, attn_implementation="sdpa")
    model.config.use_cache = False
    targs = dict(output_dir=str(out / "checkpoints"), per_device_train_batch_size=T["per_device_batch"],
                  gradient_accumulation_steps=grad_accum, learning_rate=float(T["learning_rate"]),
                  lr_scheduler_type=T["lr_scheduler"], warmup_steps=T["warmup_steps"], num_train_epochs=T["epochs"],
                  max_steps=a.max_steps, weight_decay=T["weight_decay"], optim=T["optimizer"], max_grad_norm=T["max_grad_norm"],
                  bf16=True, logging_steps=T["logging_steps"], save_strategy="steps", save_steps=200, save_total_limit=1,
                  gradient_checkpointing=T["gradient_checkpointing"], gradient_checkpointing_kwargs={"use_reentrant": False},
                  seed=T["seed"], data_seed=T["seed"], report_to="none", dataset_num_proc=1, max_length=T["max_seq_len"],
                  dataloader_num_workers=1)

    assert C["stage"] == "sft", "train.py trains SFT stages (the constitutional run trains with hf_cai/)"
    from trl import SFTConfig, SFTTrainer
    n_checked = check_template(tok, [(r["user"], r["assistant"]) for r in rows[:50]])
    enc = [encode(tok, r["user"], r["assistant"], T["max_seq_len"]) for r in rows]
    dropped = sum(e is None for e in enc)
    enc = [e for e in enc if e is not None]
    ds = Dataset.from_list(enc)
    n_target = sum(sum(e["completion_mask"]) for e in enc)
    L = C["lora"]
    pc = LoraConfig(r=L["r"], lora_alpha=L["alpha"], lora_dropout=L["dropout"], use_rslora=L["use_rslora"], bias=L["bias"],
                    target_modules=L["target_modules"], task_type="CAUSAL_LM")
    cfg = SFTConfig(**targs, completion_only_loss=True, packing=False)

    class PlainLossSFT(SFTTrainer):
        """Standard transformers causal-LM loss (labels = -100 outside the targets, normalised over the target tokens
        of the effective batch). TRL 1.16's fused chunked log-prob head fails when the layers are split over several
        GPUs ("unknown device type for autocast" on RTX 3090 cards); same loss, logits materialised."""
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            from transformers import Trainer
            inputs = {k: v for k, v in inputs.items() if k in ("input_ids", "attention_mask", "labels", "position_ids")}
            return Trainer.compute_loss(self, model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)

    tr = PlainLossSFT(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=pc,
                    callbacks=[JsonlLog(out / "log.jsonl")])
    # sanity: the trainer's labels mask exactly the target tokens
    ex = tr.train_dataset[0]
    assert sum(l != -100 for l in ex["labels"]) == sum(enc[0]["completion_mask"]), "label mask mismatch"
    keys = ["loss", "grad_norm"]
    stats = {"n_rows": len(rows), "n_dropped_too_long": dropped, "n_train": len(enc), "n_target_tokens": n_target,
             "n_tokens": sum(len(e["input_ids"]) for e in enc), "template_check_rows": n_checked}
    tr.model.print_trainable_parameters()
    n_steps = a.max_steps if a.max_steps > 0 else math.ceil(stats["n_train"] / T["effective_batch"])
    print(json.dumps(stats), "steps", n_steps, flush=True)
    t1 = time.time()
    tr.train(resume_from_checkpoint=a.resume or None)
    t2 = time.time()
    m = tr.model
    m.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    hist = tr.state.log_history
    json.dump(hist, open(out / "log_history.json", "w"), indent=0)
    plot([h for h in hist if "loss" in h], out / "loss.svg", keys)
    man = data_dir / "manifest.json"
    info = {"config": C, "stats": stats, "steps": tr.state.global_step, "env": env_info(),
            "data_file": C["data"], "data_sha256": sha256_file(C["data"]),
            "data_manifest": json.load(open(man)) if man.exists() else None,
            "timing_s": {"load": t1 - t0, "train": t2 - t1},
            "hardware": {"gpus": [torch.cuda.get_device_name(i) for i in range(ngpu)], "n_gpus": ngpu,
                         "device_map": "single GPU" if ngpu == 1 else "layers split over GPUs (device_map auto)", "max_memory": mm,
                         "per_device_batch": T["per_device_batch"], "grad_accum": grad_accum, "effective_batch": T["effective_batch"]},
            "gpu_hours": (t2 - t0) / 3600 * ngpu,
            "peak_mem_gb": [torch.cuda.max_memory_allocated(i) / 1e9 for i in range(ngpu)],
            "final_loss_mean_last20": sum(h["loss"] for h in hist if "loss" in h and h["step"] > tr.state.global_step - 20)
                                      / max(1, len([h for h in hist if "loss" in h and h["step"] > tr.state.global_step - 20])),
            "train_loss": next((h["train_loss"] for h in hist if "train_loss" in h), None)}
    json.dump(info, open(out / "run_config.json", "w"), indent=1)
    if man.exists():
        shutil.copy(man, out / "data_manifest.json")
    if a.max_steps < 0:
        shutil.rmtree(out / "checkpoints", ignore_errors=True)     # the final adapter is all we keep
    print("done", json.dumps({k: info[k] for k in ("steps", "timing_s", "hardware", "peak_mem_gb", "final_loss_mean_last20", "train_loss")}), flush=True)


if __name__ == "__main__":
    main()
