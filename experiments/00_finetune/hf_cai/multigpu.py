"""PATCH helper for the alignment-handbook scripts (hf_cai/{sft,dpo}.py): the CAI stages ran on 8 RTX 3090 (24 GB).
A 32B model in bf16 does not fit one card, so the model's
layers are split over the cards (naive model parallel, device_map="auto"; same maths, one process). This wraps the
handbook's alignment.get_model with exactly its kwargs plus device_map / max_memory when more than one GPU is visible."""
import torch
import alignment


def get_model(model_args, training_args):
    n = torch.cuda.device_count()
    if n <= 1:
        return alignment.get_model(model_args, training_args)
    from transformers import AutoModelForCausalLM
    dtype = model_args.torch_dtype if model_args.torch_dtype in ["auto", None] else getattr(torch, model_args.torch_dtype)
    mm = {i: f"{int(torch.cuda.get_device_properties(i).total_memory / 2**30 * (0.55 if i == n - 1 else 0.75))}GiB" for i in range(n)}
    return AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path, revision=model_args.model_revision, trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation, torch_dtype=dtype,
        use_cache=False if training_args.gradient_checkpointing else True, device_map="auto", max_memory=mm)
