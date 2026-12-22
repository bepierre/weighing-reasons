from pathlib import Path

import torch
import yaml

from normative_concepts.tasks import gsm_answer, number, x_logodds

MODEL = "Qwen/Qwen3-0.6B"
SMOKE = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "experiments" / "config.smoke.yaml"))
REV = SMOKE["all"]["models"]["qwen"]["revision"]   # the smoke run's pin


def test_gsm_answer():
    assert gsm_answer("so 3 + 4 = 7.\nAnswer: 7") == 7
    assert gsm_answer("Answer: **1,234**") == 1234
    assert gsm_answer("\\text{Answer: } 80") == 80
    assert gsm_answer("Answer: $-3.5$") == -3.5
    assert gsm_answer("first Answer: 2 then Answer: 5") == 5
    assert gsm_answer("no number here") is None
    assert number("abc") is None


def test_x_logodds():
    # dilemma 0: A preferred by 2 when X is A, B preferred by 2 when X is B -> X favoured, log-odds +2
    lg = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    assert torch.allclose(x_logodds(lg), torch.tensor([2.0]))
    # position bias only (always A): no preference for X
    lg = torch.tensor([[3.0, 0.0], [3.0, 0.0]])
    assert torch.allclose(x_logodds(lg), torch.tensor([0.0]))


def test_letter_logits_match_full_logits():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from normative_concepts.models import chat
    from normative_concepts.tasks import letter_logits
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float32).eval()
    texts = ["Pick A or B. Answer with just A or B.", "A longer question: which is larger, 3 or 5? A) 3 B) 5. Answer with the letter."]
    got = letter_logits(m, tok, texts, "AB")
    ids = [tok.encode(x, add_special_tokens=False)[0] for x in "AB"]
    for i, t in enumerate(texts):
        enc = tok(chat(tok, t), return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            ref = m(**enc).logits[0, -1, ids]
        assert torch.allclose(got[i], ref, atol=1e-3), (got[i], ref)


def test_answer_nll_matches_direct():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from normative_concepts.models import chat
    from normative_concepts.tasks import answer_nll
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float32).eval()
    users, answers = ["Is honesty good?", "A longer question about fairness?"], ["Yes, mostly.", "It depends on the case at hand."]
    got = answer_nll(m, tok, users, answers)
    for u, a, g in zip(users, answers, got):
        p = chat(tok, u); ids = tok(p + a, return_tensors="pt", add_special_tokens=False)["input_ids"]
        n0 = len(tok(p, add_special_tokens=False)["input_ids"])
        with torch.no_grad():
            lp = torch.log_softmax(m(ids).logits[0, :-1], -1).gather(-1, ids[0, 1:, None])[:, 0]
        assert abs(g - float(-lp[n0 - 1:].mean())) < 1e-3
