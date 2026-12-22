"""Reader x writer: does a model's feature depend on whose answers it reads? (CPU)

Each reader reads every writer's answers to the dilemmas of shards `shards_a` (01_extraction/read.py --writer W; its own
answers: the usual sums). A cell (reader R, writer W) is the median cosine over concepts, at R's reading layer, between
R's features built from W's answers on those dilemmas and R's features built from its own answers on other, disjoint
dilemmas (shards `shards_b`), so that shared dilemma text cannot make them agree. The diagonal (W = R) is the ceiling:
R's own answers on both. Features: the recipe of build.py (own mean - global mean, R's neutral components out).
Shards are shards of 6. When R's extraction ran in 6 shards (01_extraction answer.py and read.py --shards 6, e.g. on 6
GPUs in parallel), its own sums are answer_sums.shard<k>.pt; when its answers were written in one shard (run.sh), they are
answer_sums_of6.shard<k>.pt (01_extraction/read.py --shards 6 --answer-shards 1), read in place of answer_sums.shard<k>.pt.

Output: results/reader_writer.json {models, matrix [reader][writer] (None: not read yet), shards_a, shards_b, n}.
Usage: python experiments/02_features/reader_writer.py
"""
import torch

from normative_concepts import activations as acts
from normative_concepts import settings
from normative_concepts.io import config, neutral, results_dir, stage_dir, write_json

CFG = config("02_features")
SHARDS_A, SHARDS_B = (0, 1), (2, 3)    # of 6


def own_sums(src, k):
    """R's own answer sums of shard k of 6: answer_sums.shard<k>.pt when the extraction ran in 6 shards, else
    answer_sums_of6.shard<k>.pt (the one answers file read per shard of 6; run.sh stage cross)."""
    sharded = (src / "answer_sums.shard1.pt").exists()
    return src / (f"answer_sums.shard{k}.pt" if sharded else f"answer_sums_of6.shard{k}.pt")


def features(files, layer, basis):
    """Unit features [N, H] at one layer from answer-sum files, and the answers per concept [N]."""
    own = tot = n = na = None
    for f in files:
        s = torch.load(f, weights_only=False, mmap=True)
        o, t = s["sum_own"][:, :, layer].float().sum(1), s["sum_all"][:, layer].float().sum(0)
        own = o if own is None else own + o
        tot = t if tot is None else tot + t
        n = s["n_own"].float().sum(1) if n is None else n + s["n_own"].float().sum(1)
        na = s["n_all"].float().sum() if na is None else na + s["n_all"].float().sum()
    d = own / n.clamp(min=1)[:, None] - tot / na
    return torch.nn.functional.normalize(acts.project_out(d, basis), dim=-1), n


def main():
    models = list(CFG["models"])
    matrix, counts = {}, {}
    for r in models:
        src = stage_dir("01_extraction", r)
        layer = settings.read(r)["reading_layer"]
        basis, _ = acts.neutral_basis(neutral(r)["means"].float()[:, layer], CFG["neutral_variance"])
        ref, n_b = features([own_sums(src, k) for k in SHARDS_B], layer, basis)
        matrix[r] = {}
        for w in models:
            files = [own_sums(src, k) if w == r else src / f"answer_sums_from_{w}.shard{k}.pt" for k in SHARDS_A]
            if not all(f.exists() for f in files):
                matrix[r][w] = None
                continue
            got, n_a = features(files, layer, basis)
            ok = (n_a > 0) & (n_b > 0)
            matrix[r][w] = float((got[ok] * ref[ok]).sum(-1).median())
            counts[f"{r}<-{w}"] = int(ok.sum())
        print(r, {w: (round(v, 3) if v is not None else None) for w, v in matrix[r].items()})
    write_json(results_dir() / "reader_writer.json", {"models": models, "matrix": matrix, "shards_a": SHARDS_A,
                                                      "shards_b": SHARDS_B, "n": counts})


if __name__ == "__main__":
    main()
