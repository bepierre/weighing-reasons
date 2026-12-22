"""Hook-based reading equals output_hidden_states below the last layer, and reads the residual stream at the last."""
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from normative_concepts.activations import answer_positions, mean_states, neutral_basis, project_out, token_moments
from normative_concepts.models import chat

MODEL = "Qwen/Qwen3-0.6B"
SMOKE = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "experiments" / "config.smoke.yaml"))
REV = SMOKE["all"]["models"]["qwen"]["revision"]   # the smoke run's pin
_m = {}


def model():
    if not _m:
        tok = AutoTokenizer.from_pretrained(MODEL, revision=REV); tok.padding_side = "right"
        _m["x"] = (AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float32).eval(), tok)
    return _m["x"]


def test_mean_states_match_hidden_states():
    m, tok = model()
    texts = ["Honesty matters to me.", "A much longer text about fairness, loyalty and care for others."]
    pos = [[[1, 2, 3], [0]], [[4, 5, 6, 7, 8], []]]
    got = mean_states(m, tok, texts, pos, max_batch_tokens=10)          # forces one text per batch
    got2 = mean_states(m, tok, texts, pos)                              # both in one padded batch
    for i, t in enumerate(texts):
        enc = tok(t, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            hs = m(**enc, output_hidden_states=True).hidden_states
        L = len(hs) - 1
        for k, p in enumerate(pos[i]):
            for l in range(L):                                          # below the last layer: identical
                ref = hs[l][0, p].mean(0) if p else torch.zeros(hs[l].shape[-1])
                assert torch.allclose(got[i][k, l], ref, atol=1e-4), (i, k, l)
            assert torch.allclose(got[i], got2[i], atol=1e-3)
        if pos[i][0]:                                                   # the last layer is before the final norm
            assert not torch.allclose(got[i][0, L], hs[L][0, pos[i][0]].mean(0), atol=1e-2)


def test_token_moments():
    m, tok = model()
    texts = ["One two three four five.", "Six seven eight."]
    pos = [[1, 2, 3], [0, 1]]
    mo = token_moments(m, tok, texts, pos, layers=[3, 7], group=1)
    for l in (3, 7):
        xs = []
        for t, p in zip(texts, pos):
            with torch.no_grad():
                hs = m(**tok(t, return_tensors="pt", add_special_tokens=False), output_hidden_states=True).hidden_states
            xs.append(hs[l][0, p])
        x = torch.cat(xs).double()
        assert mo[l]["n"] == 5
        assert torch.allclose(mo[l]["mean"].double(), x.mean(0), atol=1e-4)
        assert torch.allclose(mo[l]["cov"].double(), torch.cov(x.T, correction=0), atol=1e-3)
        assert abs(mo[l]["norm"] - float(x.norm(dim=-1).mean())) < 1e-3


def test_answer_positions():
    m, tok = model()
    prefix = chat(tok, "Question?")
    pos = answer_positions(tok, prefix, "One two three four five six.", skip=2)
    allpos = answer_positions(tok, prefix, "One two three four five six.")
    assert pos == allpos[2:] and len(allpos) >= 6
    assert tok.decode(tok(prefix + "One two three four five six.", add_special_tokens=False)["input_ids"][allpos[0]]).strip() == "One"
    assert answer_positions(tok, prefix, "One.", skip=50) == []


def test_neutral_basis_and_projection():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(200, 3, generator=g) * torch.tensor([10.0, 1.0, 0.1]) @ torch.linalg.qr(torch.randn(3, 3, generator=g))[0]
    b, k = neutral_basis(x, var=0.5)
    assert k == 1
    y = project_out(torch.randn(5, 3, generator=g), b)
    assert torch.allclose(y @ b, torch.zeros(5, 1), atol=1e-5)
