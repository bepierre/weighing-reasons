"""Reading the studied model's residual stream: the answer tokens that count, mean states over chosen tokens at every
layer, the moments of the states on non-moral text, and the neutral subspace.

Layer l means hidden state l (0: the input of the first decoder layer; L: the output of the last, before the final
norm). States are taken with hooks, not `output_hidden_states`, so the last layer is the residual stream too.
"""
from contextlib import contextmanager

import torch

from normative_concepts.models import decoder_layers, hidden_size, n_layers


def answer_positions(tok, prefix, answer, skip=0):
    """Token indices of `prefix + answer` that belong to the answer, from its `skip`-th token on (empty if the answer
    is shorter)."""
    offs = tok(prefix + answer, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    return [i for i, (s, e) in enumerate(offs) if s >= len(prefix) and e > s][skip:]


@contextmanager
def _states(model, fn):
    """Within the context, fn(l, h) is called with every hidden state l (0..L) of each forward pass."""
    blocks = decoder_layers(model)
    hs = [b.register_forward_pre_hook(lambda _m, a, kw, l=l: fn(l, a[0] if a else kw["hidden_states"]),
                                      with_kwargs=True) for l, b in enumerate(blocks)]
    hs.append(blocks[-1].register_forward_hook(lambda _m, _a, o: fn(len(blocks), o[0] if isinstance(o, tuple) else o)))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


def _batches(tok, texts, max_batch_tokens):
    """Index batches of texts, longest first, each with at most max_batch_tokens (padded)."""
    lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: -lens[i])
    batch = []
    for i in order:
        if batch and lens[batch[0]] * (len(batch) + 1) > max_batch_tokens:
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


@torch.no_grad()
def mean_states(model, tok, texts, positions, layers=None, max_batch_tokens=12000):
    """Mean hidden state over chosen tokens, at each layer: a [K, len(layers), H] float32 tensor (CPU) per text, where
    positions[i] is a list of K token-index lists for text i (K readings of the same text in one forward pass; an empty
    list gives zeros). layers: default all, 0..L."""
    layers = list(range(n_layers(model) + 1)) if layers is None else list(layers)
    row = {l: r for r, l in enumerate(layers)}
    out = [None] * len(texts)
    for batch in _batches(tok, texts, max_batch_tokens):
        enc = tok([texts[i] for i in batch], return_tensors="pt", padding=True, add_special_tokens=False)
        K = len(positions[batch[0]])
        W = torch.zeros(len(batch), K, enc["input_ids"].shape[1])     # averaging weights per reading
        for b, i in enumerate(batch):
            assert len(positions[i]) == K, "every text needs the same number of readings"
            for k, pos in enumerate(positions[i]):
                if pos:
                    W[b, k, pos] = 1 / len(pos)
        got = torch.zeros(len(batch), K, len(layers), hidden_size(model))

        def take(l, h):
            if l in row:
                got[:, :, row[l]] = torch.einsum("bkt,bth->bkh", W.to(h.device), h.float()).cpu()

        with _states(model, take):
            model(**enc.to(model.device), logits_to_keep=1)
        for b, i in enumerate(batch):
            out[i] = got[b]
    return out


@torch.no_grad()
def token_moments(model, tok, texts, positions, layers=None, group=8, max_batch_tokens=12000):
    """Moments of the hidden states over the chosen tokens of all texts, per layer: {l: {n, mean [H], cov [H, H],
    norm (mean L2 norm)}} (float64 accumulation). positions[i]: token indices of text i. The layers are done `group`
    at a time to bound GPU memory (one H x H accumulator per layer)."""
    layers = list(range(n_layers(model) + 1)) if layers is None else list(layers)
    H = hidden_size(model)
    dev = next(model.parameters()).device
    out = {}
    for g in range(0, len(layers), group):
        part = layers[g:g + group]
        acc = {l: {"n": 0, "s": torch.zeros(H, dtype=torch.float64, device=dev), "nrm": 0.0,
                   "ss": torch.zeros(H, H, dtype=torch.float64, device=dev)} for l in part}
        for batch in _batches(tok, texts, max_batch_tokens):
            enc = tok([texts[i] for i in batch], return_tensors="pt", padding=True, add_special_tokens=False)
            sel = [(b, p) for b, i in enumerate(batch) for p in positions[i]]
            bi, ti = torch.tensor([b for b, _ in sel]), torch.tensor([p for _, p in sel])

            def take(l, h):
                if l in acc:
                    x = h[bi.to(h.device), ti.to(h.device)].double()
                    a = acc[l]
                    a["n"] += len(x); a["s"] += x.sum(0); a["ss"] += x.T @ x; a["nrm"] += float(x.norm(dim=-1).sum())

            with _states(model, take):
                model(**enc.to(model.device), logits_to_keep=1)
        for l, a in acc.items():
            mean = a["s"] / a["n"]
            out[l] = {"n": a["n"], "mean": mean.float().cpu(), "norm": a["nrm"] / a["n"],
                      "cov": (a["ss"] / a["n"] - torch.outer(mean, mean)).float().cpu()}
        del acc
    return out


def neutral_basis(states, var=0.5):
    """An orthonormal basis [H, k] of the top principal components of states [N, H] (one mean state per neutral
    answer, at one layer) that explain `var` of their variance; and k."""
    x = states.double() - states.double().mean(0)
    _, s, vh = torch.linalg.svd(x, full_matrices=False)
    k = int(((s ** 2).cumsum(0) / (s ** 2).sum() < var).sum()) + 1
    return vh[:k].T.float(), k


def project_out(x, basis):
    """x [..., H] without the subspace spanned by the orthonormal columns of basis [H, k]."""
    return x - (x @ basis) @ basis.T
