"""Calls to models behind the OpenRouter API (writer, judge); key in ~/.openrouter_key, never logged."""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

API = "https://openrouter.ai/api/v1/chat/completions"


def api_key():
    """The OpenRouter key, once the run is allowed to spend money (OPENROUTER_OK=1); a clear stop otherwise."""
    import os
    if os.environ.get("OPENROUTER_OK") != "1":
        raise SystemExit("this step calls OpenRouter, which costs money: set OPENROUTER_OK=1 to allow it (docs/reproduce.md)")
    path = Path.home() / ".openrouter_key"
    if not path.is_file() or not path.read_text().strip():
        raise SystemExit(f"this step calls OpenRouter: put your API key in {path} (one line; it is never logged)")
    return path.read_text().strip()


def write(prompts, model, temperature, max_tokens, reasoning_effort="minimal", workers=8, retries=4):
    """One completion per prompt, in order: a list of {"text", "usage"}, or {"error", "usage"} for a prompt that kept
    failing (empty, cut off at max_tokens, or HTTP errors). A prompt is a user message, or a list of chat messages
    ({role, content}, e.g. a system and a user message)."""
    from normative_concepts.io import smoke
    if smoke():
        return [{"text": _canned(p if isinstance(p, str) else p[-1]["content"]), "usage": {"cost": 0.0}} for p in prompts]
    headers = {"Authorization": f"Bearer {api_key()}"}

    def call(prompt):
        msgs = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        body = {"model": model, "messages": msgs, "temperature": temperature,
                "max_tokens": max_tokens, "reasoning": {"effort": reasoning_effort}, "usage": {"include": True}}
        for attempt in range(retries):
            try:
                r = requests.post(API, headers=headers, json=body, timeout=180)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                r.raise_for_status()
                j = r.json()
                choice = j["choices"][0]
                text = (choice["message"].get("content") or "").strip()
                if not text:
                    raise ValueError("empty completion")
                if choice.get("finish_reason") == "length":
                    raise ValueError("cut off at max_tokens")
                return {"text": text, "usage": j.get("usage", {})}
            except (requests.RequestException, ValueError, KeyError) as e:
                if attempt == retries - 1:
                    return {"error": str(e)[:200], "usage": {}}
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(call, prompts))


def _canned(prompt):
    """Smoke runs: a plausible answer of the right form for each kind of prompt, without calling the API."""
    if "Answer in JSON" in prompt:
        return ('{"dilemma": "Maria promised to keep the family shop open on Sunday, but her daughter needs her at home. '
                'Should she keep the shop open or stay home?", "first": "keep the shop open", "second": "stay home"}')
    if "Reply with the number only" in prompt:
        return "4"
    if "language <number>; on topic" in prompt:
        return "language 4; on topic yes"
    if "<answer>" in prompt:
        return "<answer>no</answer>"
    if "Answer with one word: yes or no" in prompt:
        return "no"
    if "Answer with the letter only" in prompt:
        return "A"
    return ("Maria promised her brother to keep the family shop open on Sundays, but her daughter needs her at home. "
            "If she keeps the shop open, her daughter spends the day alone; if she stays home, her brother loses the "
            "week's best sales. Should Maria keep the shop open or stay at home with her daughter?")


def cost(results):
    """Total cost in USD reported by OpenRouter for a list of write() results."""
    return sum(float(r.get("usage", {}).get("cost") or 0) for r in results)
