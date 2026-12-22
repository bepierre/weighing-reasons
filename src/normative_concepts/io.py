"""Files and settings shared by the stages: the repository root, configs, output folders, results, the bank, JSON."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path):
    """All records of a JSON-lines file; [] if it does not exist. A half-written last line (a job killed while
    appending) is ignored; a malformed line anywhere else raises."""
    path = Path(path)
    if not path.exists():
        return []
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    records = []
    for k, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if k < len(lines) - 1:
                raise
    return records


def append_jsonl(path, records):
    """Append records to a JSON-lines file (created with its folder if needed). A half-written last line left by a
    killed job is cut off first, so new records always start on a fresh line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        data = path.read_bytes()
        if not data.endswith(b"\n"):
            with open(path, "r+b") as f:
                f.truncate(data.rfind(b"\n") + 1)
    with open(path, "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)


def load_bank(path):
    """The concepts of a bank file (relative to the repository root, e.g. bank/concepts.jsonl) as prompts.Concept
    objects, in bank order."""
    from normative_concepts.prompts import Concept
    return [Concept(r["id"], r["name"], r["category"]) for r in read_jsonl(ROOT / path)]


def smoke():
    """True in a smoke run (environment SMOKE=1): the pipeline on 11 concepts with a 0.6B model (tests/smoke.sh runs
    stages 01-04 in about 11 minutes), API calls answered with canned text, outputs kept apart (outputs/*/smoke,
    outputs/smoke/results, settings/*.smoke.yaml), so that bugs show up before days of GPU time are spent."""
    return os.environ.get("SMOKE") == "1"


def config(stage):
    """The settings of a stage: experiments/config.yaml (shared: run, models, seed, cut-offs), overlaid with
    experiments/<stage>/config.yaml, and in a smoke run with the "all" and <stage> sections of
    experiments/config.smoke.yaml (nested keys merged)."""
    import yaml

    def merge(a, b):
        return {**a, **{k: merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
                        for k, v in (b or {}).items()}}

    exp = ROOT / "experiments"
    cfg = merge(yaml.safe_load(open(exp / "config.yaml")), yaml.safe_load(open(exp / stage / "config.yaml")))
    for m in (cfg.get("models") or {}).values():           # a model's weights folder may come from the environment
        if isinstance(m, dict) and isinstance(m.get("cache_dir"), str):
            path = os.path.expandvars(m["cache_dir"])
            m["cache_dir"] = None if "$" in path else path     # unset variable: the default Hugging Face cache
    if smoke():
        over = yaml.safe_load(open(exp / "config.smoke.yaml"))
        cfg = merge({**cfg, "models": over["all"]["models"]}, over.get("all"))      # only the smoke models
        cfg = merge(cfg, over.get(stage))
    return cfg


def stage_dir(stage, model=None, run=None):
    """Where a stage keeps its large outputs: outputs/<stage>/<run>/[<model>/] (git-ignored; not created)."""
    return ROOT / "outputs" / stage / (run or config(stage)["run"]) / (model or "")


def out_dir(stage, model=None):
    """stage_dir, created."""
    d = stage_dir(stage, model)
    d.mkdir(parents=True, exist_ok=True)
    return d


def results_dir():
    """Where small final results go: results/ (in git), or outputs/smoke/results/ in a smoke run."""
    d = ROOT / ("outputs/smoke/results" if smoke() else "results")
    d.mkdir(parents=True, exist_ok=True)
    return d


def update_results(name, model, value):
    """Set results/<name>.json[model] = value (one file holds every model's numbers). The read-modify-write holds an
    exclusive lock on results/<name>.json.lock, so jobs of different models finishing at once do not drop each other's
    entries."""
    import fcntl
    path = results_dir() / f"{name}.json"
    with open(path.with_suffix(".json.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            allm = json.loads(path.read_text()) if path.exists() else {}
            allm[model] = value
            write_json(path, allm)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def write_json(path, obj, indent=1):
    """JSON through a temporary file, so a job killed while writing leaves the previous version intact."""
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=indent, ensure_ascii=False))
    os.replace(tmp, path)


def save(path, obj):
    """torch.save through a temporary file (as write_json)."""
    import torch
    tmp = Path(path).with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def neutral(model):
    """The neutral answers' statistics (01_extraction/read.py --neutral): {means [M, L+1, H], moments {l: {n, mean,
    cov, norm}}}."""
    import torch
    return torch.load(stage_dir("01_extraction", model) / "neutral.pt", weights_only=False, mmap=True)


def push_unit(model):
    """{layer: the unit of the steering push}, from the residual stream on the non-moral answers' tokens (config
    `unit`): "spread", the square root of its total variance (how far tokens vary around their mean), or "norm", its
    mean L2 norm. The spread leaves out the constant offset that dominates the norm in some models (in Gemma's middle
    layers the mean is ~98% of the norm), so the same push means the same change relative to natural variation."""
    unit = config("03_steering")["unit"]
    M = neutral(model)["moments"]
    if unit == "norm":
        return {int(l): m["norm"] for l, m in M.items()}
    assert unit == "spread", unit
    return {int(l): float(m["cov"].diagonal().sum().clamp(min=0).sqrt()) for l, m in M.items()}


def adapter_path(key):
    """The folder of a fine-tuned version's LoRA adapter (experiments/10_safety/config.yaml `finetuned`[key]["adapter"]),
    under the environment variable FINETUNE_DIR if set, else under the config's `adapters` (relative to the repository)."""
    cfg = config("10_safety")
    root = Path(os.environ.get("FINETUNE_DIR") or ROOT / cfg["adapters"])
    return root / cfg["finetuned"][key]["adapter"]


def write_figure_data(name, model, obj):
    """Figure data of one model: results/by_model/<model>/<name>.json, and results/<name>.json for the figures model
    (the paper's single-model figures read that one; the per-model figure reads by_model/)."""
    d = results_dir() / "by_model" / model
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / f"{name}.json", obj)
    if model == config("02_features")["figures_model"]:
        write_json(results_dir() / f"{name}.json", obj)
