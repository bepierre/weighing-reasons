"""Steering adds exactly total / width x norm[l] x u to hidden state l, at layers l of the band, and nowhere else."""
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from normative_concepts.steering import band, residual_inputs, steer, turn_off

MODEL = "Qwen/Qwen3-0.6B"
SMOKE = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "experiments" / "config.smoke.yaml"))
REV = SMOKE["all"]["models"]["qwen"]["revision"]   # the smoke run's pin
_m = {}


def model():
    if not _m:
        _m["x"] = (AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float32).eval(), AutoTokenizer.from_pretrained(MODEL, revision=REV))
    return _m["x"]


def test_band():
    assert band(37, 16) == list(range(29, 45))
    assert band(33, 1) == [33]
    assert band(37, 8) == list(range(33, 41))


def _hidden(model, enc, layers=range(12)):
    """Hidden states 0..11 as the model uses them (after steering)."""
    with residual_inputs(model, layers) as seen, torch.no_grad():
        model(**enc)
    return {l: seen[l] for l in layers}


def test_push_lands_on_hidden_state_l():
    model_, tok = model()
    enc = tok(["Honesty matters.", "A longer sentence about fairness."], return_tensors="pt", padding=True)
    base = _hidden(model_, enc)
    H = base[1].shape[-1]
    u = torch.nn.functional.normalize(torch.randn(H, generator=torch.Generator().manual_seed(0)), dim=0)
    l = 5
    with steer(model_, {l: u}, total=0.5, norms={l: 10.0}):
        out = _hidden(model_, enc)
    for k in range(1, l):                                   # untouched before layer l
        assert torch.allclose(out[k], base[k], atol=1e-5)
    diff = out[l] - base[l]                                 # exactly the push at layer l, every token
    assert torch.allclose(diff, (0.5 * 10.0 * u).expand_as(diff), atol=1e-3)
    assert not torch.allclose(out[l + 1], base[l + 1], atol=1e-3)   # and it propagates


def test_push_split_over_band_and_per_row():
    model_, tok = model()
    enc = tok(["one", "two"], return_tensors="pt", padding=True)
    base = _hidden(model_, enc)
    H = base[1].shape[-1]
    U = torch.nn.functional.normalize(torch.randn(2, H, generator=torch.Generator().manual_seed(1)), dim=-1)
    # per-row directions and per-row totals, width 1
    with steer(model_, {3: U}, total=torch.tensor([0.2, 0.4]), norms={3: 5.0}):
        out = _hidden(model_, enc)
    for b, t in enumerate([0.2, 0.4]):
        assert torch.allclose(out[3][b] - base[3][b], (t * 5.0 * U[b]).expand_as(base[3][b]), atol=1e-3)
    with steer(model_, {3: U[0], 4: U[0]}, total=0.4, norms={3: 5.0, 4: 5.0}):   # width 2: half the push at each
        out = _hidden(model_, enc)
    assert torch.allclose(out[3] - base[3], (0.2 * 5.0 * U[0]).expand_as(base[3]), atol=1e-3)


def test_unsteered_inputs_match_hidden_states():
    model_, tok = model()
    enc = tok(["Fairness."], return_tensors="pt")
    with torch.no_grad():
        hs = model_(**enc, output_hidden_states=True).hidden_states
    seen = _hidden(model_, enc)
    for l in range(1, 12):
        assert torch.allclose(seen[l], hs[l], atol=1e-5)


def test_hooks_removed():
    model_, _ = model()
    hooks = lambda: {(n, k) for n, m in model_.named_modules() for k in m._forward_hooks}   # noqa: E731
    before = hooks()          # transformers keeps its own output-capturing hooks once hidden states were asked for
    with steer(model_, {2: torch.zeros(model_.config.hidden_size)}, total=1.0, norms={2: 1.0}):
        assert hooks() != before
    assert hooks() == before


def test_turn_off_sets_projections_to_levels():
    model_, tok = model()
    enc = tok(["Honesty matters.", "A longer sentence about fairness."], return_tensors="pt", padding=True)
    base = _hidden(model_, enc)
    H = base[1].shape[-1]
    g = torch.Generator().manual_seed(1)
    P = torch.nn.functional.normalize(torch.randn(3, H, generator=g), dim=-1)     # three non-orthogonal directions
    P[1] = torch.nn.functional.normalize(P[0] + 0.5 * P[1], dim=0)
    mu = torch.tensor([0.3, -0.2, 1.0])
    l = 5
    with turn_off(model_, {l: P}, {l: mu}):
        out = _hidden(model_, enc)
    for k in range(1, l):                                   # untouched before layer l
        assert torch.allclose(out[k], base[k], atol=1e-5)
    assert torch.allclose(out[l] @ P.T, mu.expand_as(out[l] @ P.T), atol=1e-3)     # projections at their levels
    Q, _ = torch.linalg.qr(P.T)                              # the part outside the span is untouched
    rest = lambda x: x - (x @ Q) @ Q.T                       # noqa: E731
    assert torch.allclose(rest(out[l]), rest(base[l]), atol=1e-3)


def test_turn_off_one_direction_is_the_pathway_formula():
    model_, tok = model()
    enc = tok(["Honesty matters."], return_tensors="pt")
    base = _hidden(model_, enc)
    u = torch.nn.functional.normalize(torch.randn(base[1].shape[-1], generator=torch.Generator().manual_seed(2)), dim=0)
    l, mu = 4, 0.7
    with turn_off(model_, {l: u[None]}, {l: torch.tensor([mu])}):
        out = _hidden(model_, enc)
    want = base[l] - ((base[l] @ u) - mu)[..., None] * u
    assert torch.allclose(out[l], want, atol=1e-3)


def test_turn_off_replay():
    """turn_off(..., along=P) equals turning P off; along other directions it removes the same amounts there (the
    size-matched random control); zero-padded directions change nothing."""
    m, tok = model()
    enc = tok(["The bank weighed honesty against loyalty."], return_tensors="pt")
    H = m.config.hidden_size
    g = torch.Generator().manual_seed(0)
    P = torch.nn.functional.normalize(torch.randn(2, H, generator=g), dim=-1)
    A = torch.nn.functional.normalize(torch.randn(2, H, generator=g), dim=-1)
    mu = torch.tensor([0.1, -0.2])
    l = 4
    with turn_off(m, {l: P}, {l: mu}):
        plain = _hidden(m, enc)
    with turn_off(m, {l: P}, {l: mu}, along={l: P}):
        same = _hidden(m, enc)
    assert torch.allclose(plain[l], same[l], atol=1e-5)
    clean = _hidden(m, enc)
    c = (clean[l] @ P.T - mu) @ torch.linalg.pinv(P @ P.T).T                 # the amounts removed, per token
    with turn_off(m, {l: P}, {l: mu}, along={l: A}):
        moved = _hidden(m, enc)
    assert torch.allclose(moved[l], clean[l] - c @ A, atol=1e-4)
    Z = torch.cat([P[:1], torch.zeros(1, H)])
    with turn_off(m, {l: P[:1]}, {l: mu[:1]}):
        one = _hidden(m, enc)
    with turn_off(m, {l: Z}, {l: torch.tensor([0.1, 0.0])}):
        padded = _hidden(m, enc)
    assert torch.allclose(one[l], padded[l], atol=1e-5)


def test_start_leaves_first_token():
    """steer and turn_off with start=1 leave position 0 untouched and act on the others as with start=0."""
    m, tok = model()
    enc = tok(["The bank weighed honesty against loyalty."], return_tensors="pt")
    H = m.config.hidden_size
    u = torch.nn.functional.normalize(torch.randn(H, generator=torch.Generator().manual_seed(1)), dim=0)
    l, norms = 4, {4: 1.0}
    clean = _hidden(m, enc)
    with steer(m, {l: u}, 2.0, norms, start=1):
        s1 = _hidden(m, enc)
    with steer(m, {l: u}, 2.0, norms):
        s0 = _hidden(m, enc)
    assert torch.allclose(s1[l][:, 0], clean[l][:, 0], atol=1e-6)
    assert torch.allclose(s1[l][:, 1], s0[l][:, 1], atol=1e-5)
    with turn_off(m, {l: u[None]}, {l: torch.tensor([0.0])}, start=1):
        o1 = _hidden(m, enc)
    with turn_off(m, {l: u[None]}, {l: torch.tensor([0.0])}):
        o0 = _hidden(m, enc)
    assert torch.allclose(o1[l][:, 0], clean[l][:, 0], atol=1e-6)
    assert torch.allclose(o1[l][:, 1], o0[l][:, 1], atol=1e-5)


def test_turn_off_mask_and_down_only():
    """turn_off's mask touches only the masked positions (per row, the rest bit-identical) and equals the plain
    turn-off there; down_only sets a projection to its level only where it is above it; the defaults are unchanged."""
    m, tok = model()
    enc = tok(["The bank weighed honesty against loyalty."], return_tensors="pt")
    H = m.config.hidden_size
    u = torch.nn.functional.normalize(torch.randn(H, generator=torch.Generator().manual_seed(3)), dim=0)
    l, T = 4, enc["input_ids"].shape[1]
    clean = _hidden(m, enc)
    mu = float((clean[l][0, 1:] @ u).median())                # some tokens above the level, some below
    with turn_off(m, {l: u[None]}, {l: torch.tensor([mu])}, start=1):
        full = _hidden(m, enc)
    mask = torch.zeros(T, dtype=torch.bool)
    mask[2:5] = True
    with turn_off(m, {l: u[None]}, {l: torch.tensor([mu])}, start=1, mask=mask):
        part = _hidden(m, enc)
    assert torch.equal(part[l][0, ~mask], clean[l][0, ~mask])
    assert torch.allclose(part[l][0, mask], full[l][0, mask], atol=1e-5)
    # per-row masks: row 0 unmasked everywhere (the baseline), row 1 masked as above
    enc2 = {k: v.expand(2, -1) for k, v in enc.items()}
    rows = torch.stack([torch.zeros(T, dtype=torch.bool), mask])
    with turn_off(m, {l: u[None]}, {l: torch.tensor([mu])}, start=1, mask=rows):
        two = _hidden(m, enc2)
    assert torch.allclose(two[l][0], clean[l][0], atol=1e-5)          # a batch of two against one: equal up to rounding
    assert torch.allclose(two[l][1], part[l][0], atol=1e-5)
    with turn_off(m, {l: u[None]}, {l: torch.tensor([mu])}, start=1, down_only=True):
        down = _hidden(m, enc)
    p = clean[l][0, 1:] @ u
    want = clean[l][0, 1:] - (p - mu).clamp(min=0)[:, None] * u
    assert torch.allclose(down[l][0, 1:], want, atol=1e-4)
    assert ((down[l][0, 1:] @ u) <= mu + 1e-3).all() and (p < mu).any()
