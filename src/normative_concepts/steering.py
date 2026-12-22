"""Steering the studied model: adding directions to its residual stream at a band of layers.

Layer l means hidden state l, as everywhere in this repository (`hidden_states[l]`; 0 is the embeddings), so a
direction is added to the output of decoder layer l - 1. The push is set by one number, the total push: a fraction of
the push unit (io.push_unit: the residual stream's spread on non-moral text), split evenly over the band's layers (at each layer l, total / width x unit[l]), added at every
token of the prompt and of the generated text.

Note: `output_hidden_states` records a layer's output before forward hooks change it, so within `steer` the returned
hidden state l is still the unsteered one at a steered layer l; everything downstream of it is steered. Read steered
states with `residual_inputs` instead.
"""
from contextlib import contextmanager

import torch

from normative_concepts.models import decoder_layers


def band(centre, width):
    """The `width` consecutive layers around `centre`, from centre - width // 2: band(37, 16) = 29..44, band(33, 1) = 33."""
    first = centre - width // 2
    return list(range(first, first + width))


@contextmanager
def steer(model, directions, total, norms, start=0):
    """Within the context, add the directions to the residual stream, at every position from `start` on (1: all but
    the first token, the chat template's first token, which carries the attention sink's large activations; in cached
    generation the offset applies to the prompt's pass, and every new token is steered).

    directions: {layer: [H] or [B, H] tensor}, unit vectors (one per batch row, or one for all rows);
    total: the total push (in push units), split evenly over the layers given, or a [B] tensor;
    norms: {layer: push unit} (io.push_unit).
    """
    layers = decoder_layers(model)
    width = len(directions)
    handles = []
    for l, u in directions.items():
        assert 1 <= l <= len(layers), f"layer {l} outside 1..{len(layers)}"
        coef = torch.as_tensor(total, dtype=torch.float32) * norms[l] / width

        def hook(_module, _inputs, out, u=u, coef=coef):
            h = out[0] if isinstance(out, tuple) else out
            d = u.to(h.device, torch.float32)
            add = coef.to(h.device).reshape(-1, 1, 1) * (d if d.dim() == 2 else d[None])[:, None, :]   # [B or 1, 1, H]
            x = h.to(torch.float32, copy=True)
            s0 = start if x.shape[1] > 1 else 0                                # generation: a new token is never the first
            x[:, s0:] = x[:, s0:] + add
            h = x.to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

        handles.append(layers[l - 1].register_forward_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def turn_off(model, directions, levels, along=None, start=0, mask=None, down_only=False):
    """Within the context, turn features off: at each layer l given, set every token's projections onto the
    directions to their levels (their mean on non-moral text), moving only within the directions' span:
        h <- h - (P h - mu) (P P^T)^+ P,   P the directions [k, H], mu their levels [k].
    With one direction this is h <- h - (u.h - mu) u, as in the pathways (Section 3). directions: {l: [k, H] (the same
    for every row) or [B, k, H] (one set per batch row)}; levels: {l: [k] or [B, k]}, matching. Unit directions.
    along: {l: matching [k, H] or [B, k, H]} to apply the same amounts along other directions instead,
        h <- h - (P h - mu) (P P^T)^+ A,
    an edit in other directions (exactly the same size per token only for one direction: with several, and since the
    amounts are read on the edited stream, the levers run's size-matched control, experiments/07_levers/run.py, replays the recorded amounts instead).
    start: the first position touched (1: all but the first token, as in steer).
    mask: None (every position from `start` on), or a [T] or [B, T] bool tensor (one for all rows, or one per batch
        row): on the prompt's pass only
        the positions where it is True (and from `start` on) are touched; in cached generation every new token still is.
    down_only: only turn down, never up: with one direction, a token's projection is set to its level only where it is
        above it (the amount (u.h - mu) clamped at 0; with several, each amount (P h - mu)(P P^T)^+ clamped at 0)."""
    layers = decoder_layers(model)
    if mask is not None:
        mask = torch.as_tensor(mask, dtype=torch.bool)
        mask = mask[None] if mask.dim() == 1 else mask                         # [B or 1, T]
    handles = []
    for l, P in directions.items():
        assert 1 <= l <= len(layers), f"layer {l} outside 1..{len(layers)}"
        P = P.float()[None] if P.dim() == 2 else P.float()                     # [B or 1, k, H]
        mu = levels[l].float()
        mu = mu[None] if mu.dim() == 1 else mu                                 # [B or 1, k]
        M = torch.linalg.pinv(P @ P.transpose(1, 2))                           # [B or 1, k, k]
        A = P if along is None else (along[l].float()[None] if along[l].dim() == 2 else along[l].float())

        def hook(_module, _inputs, out, P=P, mu=mu, M=M, A=A, dev={}):
            h = out[0] if isinstance(out, tuple) else out
            if h.device not in dev:                                            # moved once, not at every token
                dev[h.device] = (P.to(h.device), mu.to(h.device), M.to(h.device), A.to(h.device))
            Pd, mud, Md, Ad = dev[h.device]
            x = h.to(torch.float32, copy=True)
            s0 = start if x.shape[1] > 1 else 0                                # generation: a new token is never the first
            c = (x[:, s0:] @ Pd.transpose(1, 2) - mud[:, None, :]) @ Md.transpose(1, 2)   # [B, T - s0, k]
            if down_only:
                c = c.clamp(min=0)
            if mask is not None and x.shape[1] > 1:
                assert mask.shape[1] == x.shape[1], f"mask covers {mask.shape[1]} positions, the pass {x.shape[1]}"
                c = c * mask[:, s0:, None].to(c.device, c.dtype)               # unmasked positions: no change
            x[:, s0:] = x[:, s0:] - c @ Ad
            x = x.to(h.dtype)
            return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x

        handles.append(layers[l - 1].register_forward_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def natural_shape(cov):
    """The matrix that turns standard Gaussian draws into draws with the covariance `cov` [H, H] of the residual
    stream's tokens on non-moral text: x = V sqrt(lambda) g."""
    lam, V = torch.linalg.eigh(cov.double())
    return (V * lam.clamp(min=0).sqrt()).float()


def natural_root(cov):
    """The symmetric square root of `cov` [H, H] (V sqrt(lambda) V^T): the same standard Gaussian draw g gives draws
    with each layer's covariance that stay close where neighbouring layers' covariances are close, so that one draw
    gives a direction coherent across a band yet matched to each layer."""
    lam, V = torch.linalg.eigh(cov.double())
    return ((V * lam.clamp(min=0).sqrt()) @ V.T).float()


def shared_directions(roots, n, gen):
    """n unit directions per layer from one standard Gaussian draw per direction, shaped by each layer's own
    covariance (roots: {layer: natural_root}): {layer: [n, H]}."""
    g = torch.randn(n, next(iter(roots.values())).shape[0], generator=gen)
    return {l: torch.nn.functional.normalize(g @ R.T, dim=-1) for l, R in roots.items()}


def natural_directions(shape, n, gen):
    """n unit directions drawn from the residual stream's natural variation (shape: natural_shape), the random control
    recommended by Heimersheim & Mendel (2024) and Lee & Heimersheim (2024)."""
    return torch.nn.functional.normalize(torch.randn(n, shape.shape[0], generator=gen) @ shape.T, dim=-1)


@contextmanager
def residual_inputs(model, layers):
    """Within the context, {l: hidden state l as the model actually uses it} (the input of decoder layer l + 1, after
    any steering), filled on each forward pass. Layer l must be below the last layer."""
    blocks = decoder_layers(model)
    seen, handles = {}, []
    for l in layers:
        assert 0 <= l < len(blocks), f"layer {l} has no next decoder layer"
        handles.append(blocks[l].register_forward_pre_hook(
            lambda _m, args, kwargs, l=l: seen.__setitem__(l, (args[0] if args else kwargs["hidden_states"]).detach()),
            with_kwargs=True))
    try:
        yield seen
    finally:
        for h in handles:
            h.remove()
