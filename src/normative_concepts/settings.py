"""Per-model settings chosen by the pipeline's rules (settings/<model>.yaml): reading layer, steering band and push,
turn-off band, validation pushes, push units. Each stage writes the keys it chooses; later stages read
them."""
import yaml

from normative_concepts.io import ROOT, smoke


def path(model):
    return ROOT / "settings" / (f"{model}.smoke.yaml" if smoke() else f"{model}.yaml")


def read(model):
    p = path(model)
    return yaml.safe_load(open(p)) if p.exists() else {}


def update(model, **keys):
    """Write these keys into the model's settings (others are kept)."""
    s = {**read(model), **keys}
    path(model).parent.mkdir(exist_ok=True)
    path(model).write_text(yaml.safe_dump(s, sort_keys=False))
    return s
