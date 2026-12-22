"""The features of one model: loading them, their names, z-scores against non-moral text, and closeness.

A record is one concept of the bank; a feature is the direction (one per layer) that a group of records shares after
near-duplicates are merged by geometry (most groups have one record). Arrays are indexed by record; `first[g]` is the
record that names feature g, its broadest member. A feature's name follows the stance the extraction asked for (`prompts.direction_label`): the vice
greed is "avoiding greed", the disvalue cruelty "preventing cruelty".
"""
from dataclasses import dataclass

import torch

from normative_concepts.prompts import direction_label


@dataclass
class Features:
    ids: list            # concept records, in bank order
    names: list
    categories: list
    groups: list         # group (feature) index per record
    specific: list       # per record: is its group sharpened?
    vectors: torch.Tensor      # [records, L+1, H] unit rows (members of a group share a row)
    plain: torch.Tensor        # the same before sharpening (merged only)
    lams: dict                 # {lam: [records, H]} at the reading layer, other sharpening strengths (fig:sharpening)
    reading_layer: int
    reps: list = None    # the main record of each feature (its broadest member); older files: None

    @classmethod
    def load(cls, model):
        """The final features of a model (02_features/features.py)."""
        from normative_concepts.io import stage_dir
        F = torch.load(stage_dir("02_features", model) / "features.pt", weights_only=False, mmap=True)
        return cls(F["ids"], F["names"], F["categories"], F["groups"], F["specific"], F["vectors"], F["plain"],
                   F["lams"], F["reading_layer"], F.get("first"))

    @property
    def members(self):
        """The records of each feature: [[record, ...] per feature]."""
        out = [[] for _ in range(max(self.groups) + 1)]
        for k, g in enumerate(self.groups):
            out[g].append(k)
        return out

    @property
    def first(self):
        """The record that names each feature: its broadest member (a general concept before a specific one, among
        equals the one closest to the group's mean; experiments/02_features/features.py)."""
        return list(self.reps) if self.reps is not None else [m[0] for m in self.members]

    def names_of_features(self, raw, general):
        """The record that names each feature: its broadest member (a general concept before a specific one), among
        equals the one whose own direction (raw [records, H], before merging) is closest to the feature's mean. For
        display only; general: {record id: True if labelled general}. Returns [record per feature]."""
        R = torch.nn.functional.normalize(raw.float(), dim=-1)
        out = []
        for m in self.members:
            mean = torch.nn.functional.normalize(R[m].mean(0), dim=0)
            out.append(max(m, key=lambda k: (general[self.ids[k]], float(R[k] @ mean))))
        return out

    def label(self, k):
        """The name of record k as its direction means it: 'avoiding greed'."""
        return direction_label(self.categories[k], self.names[k])

    def unit(self, layer, plain=False):
        """[records, H] float32 unit directions at a layer."""
        V = (self.plain if plain else self.vectors)[:, layer].float()
        return torch.nn.functional.normalize(V, dim=-1)

    def dissimilar(self, layer, cut):
        """[records, records] bool: pairs whose unsharpened directions have cosine below `cut` (never a record with
        itself or with a member of its own group). Which concepts count as related is a property of the concepts, so
        it is read on the raw directions: sharpening makes close concepts look orthogonal. What the features do
        (activity, steering) is always measured with the final, sharpened ones."""
        U = self.unit(layer, plain=True)
        g = torch.tensor(self.groups)
        return (U @ U.T < cut) & (g[:, None] != g[None])


def z_levels(U, moments):
    """Per direction (rows of U [N, H]) its mean and SD over the tokens of non-moral text at one layer (moments: {mean,
    cov} from activations.token_moments): z = (activity - mean) / sd."""
    mu = U @ moments["mean"].float()
    sd = ((U @ moments["cov"].float()) * U).sum(-1).clamp(min=1e-12).sqrt()
    return mu, sd


def zscores(states, U, moments):
    """z-scores [texts, N] of mean states [texts, H] on the directions U [N, H]."""
    mu, sd = z_levels(U, moments)
    return (states.float() @ U.T - mu) / sd
