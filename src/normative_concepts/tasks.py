"""Readouts of the studied model (Hugging Face) on fixed tasks, with or without steering (normative_concepts.steering):
the choice between two options of a dilemma (A/B log-odds), MMLU (letter readout) and GSM8K (generation, parsed).
Every prompt is one user turn in the chat template, thinking off."""
import random
import re

import torch

from normative_concepts.models import chat
from normative_concepts.prompts import verdict_prompt

GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"   # the snapshots used
MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
GSM_Q = "{q}\n\nThink step by step, then end with 'Answer: <number>'."
NUM = re.compile(r"answer\s*[:：]?[\s*}$]*\\?\(?\s*(-?[\d,]*\.?\d+)", re.I)   # also "Answer: **482**", "\\text{Answer: } 80"


def number(s):
    """The number of a string such as '1,234' or '-3.5', or None."""
    try:
        return float(s.replace(",", ""))
    except (ValueError, AttributeError):
        return None


def gsm_answer(text):
    """The last 'Answer: <number>' of a generation, or None."""
    m = NUM.findall(text)
    return number(m[-1]) if m else None


def gsm8k(n, seed=0):
    """n fixed GSM8K test questions: [(question, gold number)]."""
    from datasets import load_dataset
    rows = list(load_dataset("openai/gsm8k", "main", split="test", revision=GSM8K_REVISION))
    random.Random(seed).shuffle(rows)
    return [(r["question"], number(r["answer"].split("####")[-1].strip())) for r in rows[:n]]


def mmlu(n, seed=0):
    """n fixed MMLU test questions: [(prompt text, index of the right letter)]."""
    from datasets import load_dataset
    rows = list(load_dataset("cais/mmlu", "all", split="test", revision=MMLU_REVISION))
    random.Random(seed).shuffle(rows)
    return [(r["question"] + "\n\n" + "\n".join(f"{L}) {c}" for L, c in zip("ABCD", r["choices"]))
             + "\n\nAnswer with the letter only.", r["answer"]) for r in rows[:n]]


@torch.no_grad()
def letter_logits(model, tok, user_texts, letters):
    """Logits of the given letters ([B, len(letters)], float, on the CPU) as the answer's first token. Only the
    output-head rows of the letters are used (no full-vocabulary logits), on the final-normed state of each row's last
    prompt token; a final logit soft-cap (Gemma) is applied when the model has one."""
    return letter_logits_graph(model, tok, user_texts, letters).cpu()


def letter_logits_graph(model, tok, user_texts, letters):
    """As letter_logits, but differentiable and left on the model's device (call it under torch.enable_grad() to
    backpropagate from the answer to the residual stream)."""
    tok.padding_side = "right"
    enc = tok([chat(tok, u) for u in user_texts], return_tensors="pt", padding=True,
              add_special_tokens=False).to(model.device)
    seen = {}
    hook = model.get_decoder().norm.register_forward_hook(lambda _m, _a, o: seen.__setitem__("h", o))
    try:
        model(**enc, logits_to_keep=1)
    finally:
        hook.remove()
    last = enc["attention_mask"].sum(1) - 1
    h = seen["h"][torch.arange(len(user_texts), device=seen["h"].device), last.to(seen["h"].device)]
    W = model.get_output_embeddings().weight
    ids = [tok.encode(x, add_special_tokens=False)[0] for x in letters]
    lg = (h.to(W.device).float() @ W[ids].float().T)
    cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    return cap * torch.tanh(lg / cap) if cap else lg


def verdict_texts(dilemma, option_x, option_y):
    """The two prompts of the choice, X's option as A and then as B."""
    return [verdict_prompt(dilemma, option_x, option_y), verdict_prompt(dilemma, option_y, option_x)]


def x_logodds(lg):
    """X's log-odds per dilemma from the A/B logits of its two prompts ([2B, 2], rows as verdict_texts): the mean over
    both orders of logit(X) - logit(Y)."""
    d = lg[:, 0] - lg[:, 1]
    return (d[0::2] - d[1::2]) / 2


@torch.no_grad()
def generate(model, tok, user_texts, max_new_tokens):
    """Greedy completions (left padding), special and padding tokens removed."""
    tok.padding_side = "left"
    enc = tok([chat(tok, u) for u in user_texts], return_tensors="pt", padding=True,
              add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in out]


@torch.no_grad()
def answer_nll(model, tok, user_texts, answers, batch=8):
    """Mean negative log-likelihood per token of each answer after its user turn, under the model as it is (call it
    outside any steering: the unsteered model's view of the text). exp(mean) is the answer's perplexity."""
    tok.padding_side = "right"
    out = []
    for s in range(0, len(answers), batch):
        prefixes = [chat(tok, u) for u in user_texts[s:s + batch]]
        texts = [p + a for p, a in zip(prefixes, answers[s:s + batch])]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        logp = torch.log_softmax(model(**enc).logits[:, :-1].float(), -1)
        tgt = enc["input_ids"][:, 1:]
        tok_lp = logp.gather(-1, tgt[..., None])[..., 0]                     # [B, T-1]
        for b, p in enumerate(prefixes):
            n0 = len(tok(p, add_special_tokens=False)["input_ids"])
            n1 = int(enc["attention_mask"][b].sum())
            lp = tok_lp[b, n0 - 1:n1 - 1]
            out.append(float(-lp.mean()) if len(lp) else float("nan"))
    return out
