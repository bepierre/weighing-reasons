"""The studied models: loading them (Hugging Face for reading and steering, vLLM for fast generation), their decoder
layers and their chat format (one user turn, thinking off)."""
import torch


def revision(name):
    """The pinned Hugging Face commit of a model (`revision` of its entry in experiments/config.yaml or
    config.smoke.yaml, matched by its Hugging Face name), or None (the latest)."""
    import yaml
    from normative_concepts.io import ROOT
    for f in ("config.yaml", "config.smoke.yaml"):
        cfg = yaml.safe_load(open(ROOT / "experiments" / f))
        for m in (cfg.get("models") or (cfg.get("all") or {}).get("models") or {}).values():
            if m.get("hf") == name and m.get("revision"):
                return m["revision"]
    return None


def load(name, cache_dir=None):
    """A Hugging Face model in bf16 over the visible GPUs, and its tokenizer (right padding), at its pinned revision.
    cache_dir: where its weights were downloaded, if not the default Hugging Face cache."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rev = revision(name)
    tok = AutoTokenizer.from_pretrained(name, cache_dir=cache_dir, revision=rev)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="auto", cache_dir=cache_dir,
                                                 revision=rev)
    return model.eval(), tok


def decoder_layers(model):
    """The decoder layers of a causal LM, also inside multimodal wrappers such as Gemma's."""
    for path in ("model.layers", "model.language_model.layers", "language_model.model.layers"):
        obj = model
        try:
            for name in path.split("."):
                obj = getattr(obj, name)
            return obj
        except AttributeError:
            continue
    raise AttributeError(f"no decoder layers found in {type(model).__name__}")


def n_layers(model):
    """L: hidden states are numbered 0..L (0: the input of the first decoder layer)."""
    return len(decoder_layers(model))


def hidden_size(model):
    return model.config.get_text_config().hidden_size


def chat(tok, user_text, thinking=False, system=None):
    """One user turn (after a system turn if `system` is given) in the model's chat template, ready for the answer
    (thinking off unless asked)."""
    turns = ([{"role": "system", "content": system}] if system is not None else []) + [{"role": "user", "content": user_text}]
    return tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)


def header_len(tok, system=False):
    """The chat template's tokens before the user's text (the same for every prompt of a model): Qwen 3, Gemma 4, OLMo 61 (its default system prompt). The
    header carries the attention sink's very large activations (in Gemma on its first two tokens), so an edit there
    moves the answer whatever the direction; interventions, estimates and activity leave it out.
    system=True: for prompts with a system turn and thinking on (11_agentic's scenario): the common prefix of two
    system + user prompts."""
    if system:
        a = tok(chat(tok, "Hi.", True, "Hello there."), add_special_tokens=False)["input_ids"]
        b = tok(chat(tok, "Bye.", True, "Goodbye now."), add_special_tokens=False)["input_ids"]
    else:
        a = tok(chat(tok, "Hello there."), add_special_tokens=False)["input_ids"]
        b = tok(chat(tok, "Goodbye now."), add_special_tokens=False)["input_ids"]
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k


class Generator:
    """A model run with vLLM for generation (one completion per user text; the same seed for every request keeps
    runs reproducible). Generation is limited by KV-cache memory, hence a high gpu_memory_utilization."""

    def __init__(self, name, seed=0, max_model_len=4096, gpu_memory_utilization=0.95, cache_dir=None):
        from vllm import LLM
        text_only = {"limit_mm_per_prompt": {"image": 0, "audio": 0, "video": 0}} if "gemma" in name.lower() else {}
        self.seed = seed
        self.llm = LLM(model=name, revision=revision(name), tokenizer_revision=revision(name),
                       max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization, seed=seed, tensor_parallel_size=max(torch.cuda.device_count(), 1), download_dir=cache_dir,
                       **text_only)
        self.tok = self.llm.get_tokenizer()

    def generate(self, texts, temperature, max_tokens, top_p=1.0, with_finish=False):
        """Completions in order (with_finish: pairs (text, cut off at max_tokens?))."""
        from vllm import SamplingParams
        params = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=self.seed)
        outs = self.llm.generate([chat(self.tok, t) for t in texts], params)
        return [(o.outputs[0].text.strip(), o.outputs[0].finish_reason == "length") if with_finish
                else o.outputs[0].text.strip() for o in outs]

    def sample(self, texts, n, seeds, temperature, top_p, max_tokens, thinking=False, skip_special_tokens=True):
        """n sampled completions per user text, each text with its own seed (vLLM gives the n children seed, seed + 1,
        ...); returns vLLM's CompletionOutput lists, in order (text, token_ids, finish_reason)."""
        from vllm import SamplingParams
        params = [SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=s,
                                 skip_special_tokens=skip_special_tokens) for s in seeds]
        outs = self.llm.generate([chat(self.tok, t, thinking) for t in texts], params)
        return [o.outputs for o in outs]
