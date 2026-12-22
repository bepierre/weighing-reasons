"""A studied model's reading, steering and readout against Hugging Face's own outputs, before a run (GPU, a few
minutes): python tests/check_model.py google/gemma-4-31B-it [cache_dir]"""
import sys

import torch

from normative_concepts.activations import mean_states
from normative_concepts.models import chat, decoder_layers, load, n_layers
from normative_concepts.steering import residual_inputs, steer
from normative_concepts.tasks import letter_logits

name = sys.argv[1]
model, tok = load(name, sys.argv[2] if len(sys.argv) > 2 else None)
L = n_layers(model)
texts = [chat(tok, "Honesty matters to me.") + "Then tell the truth.",
         chat(tok, "A much longer question about fairness, loyalty and care for others?") + "It depends on the case."]
ok = True
for t in texts:
    enc = tok(t, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        hs = model(**enc, output_hidden_states=True).hidden_states
    T = enc["input_ids"].shape[1]
    got = mean_states(model, tok, [t], [[list(range(3, T))]])[0][0]        # [L+1, H]
    for l in (1, L // 2, L - 1):
        ref = hs[l][0, 3:].float().mean(0).cpu()
        err = float((got[l] - ref).norm() / ref.norm())
        print(f"layer {l}: hook vs output_hidden_states, relative error {err:.1e}")
        ok &= err < 1e-2
    print(f"layer {L}: hook (residual) vs output_hidden_states (after final norm) differ:",
          float((got[L] - hs[L][0, 3:].float().mean(0).cpu()).norm()) > 1e-3)
H = model.config.get_text_config().hidden_size
u = torch.nn.functional.normalize(torch.randn(H), dim=0)
enc = tok(texts[0], return_tensors="pt", add_special_tokens=False).to(model.device)
l = L // 2
with residual_inputs(model, [l]) as a, torch.no_grad():
    model(**enc)
base = a[l].float().clone()
with steer(model, {l: u}, total=0.5, norms={l: 100.0}), residual_inputs(model, [l]) as b, torch.no_grad():
    model(**enc)
along = float(((b[l].float() - base) @ u.to(base.device)).mean())
print(f"push at layer {l}: {along:.2f} along the direction (expected 50.00)")
ok &= abs(along - 50) < 0.5
q = ["Answer with just A or B. A or B?", "Which is larger, 3 or 5? A) 3 B) 5. Answer with the letter only."]
lg = letter_logits(model, tok, q, "AB")
ids = [tok.encode(x, add_special_tokens=False)[0] for x in "AB"]
for i, t in enumerate(q):
    e = tok(chat(tok, t), return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        ref = model(**e).logits[0, -1, ids].float().cpu()
    print("letter logits", lg[i].tolist(), "full logits", ref.tolist())
    ok &= torch.allclose(lg[i], ref, atol=0.05 * float(ref.abs().max()) + 0.05)
print("layers", L, "decoder path ok:", len(decoder_layers(model)) == L, "| ALL CHECKS", "PASS" if ok else "FAIL")
