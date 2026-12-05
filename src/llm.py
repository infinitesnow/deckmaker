"""Shared model calls for the cleanup passes: strict-JSON requests to Claude
(Messages API / Message Batches), OpenRouter or Gemini, with resumable runs.

A job is a list of Request(id, system, user, schema). `run(job, backend, save)`
sends the ones not done yet and calls save({id: parsed_json}) as results come
in; callers keep results in their overlay files, so a re-run only sends what
is missing. Claude batches are remembered in out/state/<name>.json, so an
interrupted run picks up batches already submitted instead of paying twice.

Backends ("<provider>:<model>"):
  claude:<model>            Messages API, one request at a time (tests, --sample)
  claude-batch:<model>      Message Batches (half price, results within hours)
  openrouter:<model>        OpenRouter chat completions, N in parallel
  gemini:<model>            Gemini generateContent, N in parallel (audio parts allowed)

Keys: ANTHROPIC key from resources/api-key.txt (as review.py); OPENROUTER_API_KEY /
GEMINI_API_KEY from the environment, else ~/openrouter-key.txt / ~/gemini-key.txt.
"""
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import requests
from paths import state_path

ROOT = Path(__file__).resolve().parent.parent
BATCH_SIZE = 5000


@dataclass
class Request:
    id: str
    system: str
    user: str
    schema: dict
    audio: list = field(default_factory=list)  # [(mime, bytes)], Gemini only


def key(name, file):
    if os.environ.get(name):
        return os.environ[name].strip()
    p = Path.home() / file
    if p.exists():
        return p.read_text().strip()
    sys.exit(f"no {name}: set it or put it in ~/{file}")


class Usage:
    """Token and cost totals over a run (cost only where the API reports it)."""

    def __init__(self):
        self.calls = self.input = self.output = self.cached = 0
        self.cost = 0.0

    def add(self, inp=0, out=0, cached=0, cost=0.0):
        self.calls += 1
        self.input += inp
        self.output += out
        self.cached += cached
        self.cost += cost or 0.0

    def __str__(self):
        s = f"{self.calls} calls, {self.input} in ({self.cached} cached), {self.output} out"
        return s + (f", ${self.cost:.4f}" if self.cost else "")


# ---------------------------------------------------------------- Claude
def _claude_client():
    import anthropic
    return anthropic.Anthropic(max_retries=6,
                               api_key=(ROOT / "resources" / "api-key.txt").read_text().strip())


def claude_params(model, req, effort="low", max_tokens=16000):
    return {
        "model": model, "max_tokens": max_tokens,
        # the system prompt is the same for every request of a job: cache it
        "system": [{"type": "text", "text": req.system, "cache_control": {"type": "ephemeral"}}],
        "output_config": {"effort": effort,
                          "format": {"type": "json_schema", "schema": req.schema}},
        "messages": [{"role": "user", "content": req.user}],
    }


def _claude_parse(msg):
    if msg is None or msg.stop_reason != "end_turn":
        return None
    text = next((b.text for b in msg.content if b.type == "text"), "")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _claude_usage(usage, msg):
    u = msg.usage
    usage.add(u.input_tokens + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0),
              u.output_tokens, u.cache_read_input_tokens or 0)


def claude_call(cl, model, req, effort="low"):
    """One Messages API request -> (parsed json or None, usage in OpenRouter's shape)."""
    msg = cl.messages.create(**claude_params(model, req, effort))
    u = msg.usage
    cached = u.cache_read_input_tokens or 0
    return _claude_parse(msg), {
        "prompt_tokens": u.input_tokens + cached + (u.cache_creation_input_tokens or 0),
        "completion_tokens": u.output_tokens, "prompt_tokens_details": {"cached_tokens": cached}}


def write_json(path, data, **kw):
    """Write through a temporary file, so an interrupted run never leaves a
    truncated file behind."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, **kw))
    tmp.replace(path)


def run_claude_batch(reqs, model, save, effort, usage, state):
    """Submit what isn't in a submitted batch yet, then collect every batch.
    The state file lists submitted batches with their request ids; it is
    written after each submission and after each batch is collected, so an
    interrupted run resumes without sending anything twice."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request as BReq
    cl = _claude_client()
    state.parent.mkdir(parents=True, exist_ok=True)
    batches = json.loads(state.read_text()) if state.exists() else []
    submitted = {rid for b in batches for rid in b["ids"].values()}
    if batches:
        print(f"resuming {len(batches)} submitted batches ({state.name})", flush=True)
    todo = [r for r in reqs if r.id not in submitted]
    n0 = sum(len(b["ids"]) for b in batches)
    for start in range(0, len(todo), BATCH_SIZE):
        ids, breqs = {}, []
        for i, r in enumerate(todo[start:start + BATCH_SIZE], n0 + start):
            ids[f"r{i}"] = r.id  # custom_id allows only [a-zA-Z0-9_-]
            breqs.append(BReq(custom_id=f"r{i}",
                              params=MessageCreateParamsNonStreaming(**claude_params(model, r, effort))))
        batches.append({"id": cl.messages.batches.create(requests=breqs).id, "ids": ids})
        write_json(state, batches)
        print(f"submitted batch {batches[-1]['id']}: {len(breqs)} requests", flush=True)
    failed = 0
    while batches:
        try:
            failed += _collect_one(cl, batches, save, usage, state)
        except NETWORK_ERRORS as e:  # e.g. a dropped connection mid-download: wait, retry
            print(f"  network error ({type(e).__name__}: {e}); retrying in 60 s", flush=True)
            time.sleep(60)
    if failed:
        print(f"{failed} requests failed: re-run to retry them", flush=True)


def _network_errors():
    import anthropic
    import httpx2
    return (anthropic.APIConnectionError, anthropic.APITimeoutError, httpx2.HTTPError, OSError)


NETWORK_ERRORS = _network_errors()


def _collect_one(cl, batches, save, usage, state):
    """Wait for the first batch, save its results, drop it from the state.
    -> number of failed requests. Nothing is dropped from the state before its
    results are saved, so an error here only means trying again."""
    failed = 0
    b = cl.messages.batches.retrieve(batches[0]["id"])
    if b.processing_status != "ended":
        c = b.request_counts
        print(f"  {b.id}: {c.succeeded} done, {c.processing} processing "
              f"({len(batches)} batches left)", flush=True)
        time.sleep(60)
        return 0
    ids, got = batches[0]["ids"], {}
    for r in cl.messages.batches.results(b.id):
        msg = r.result.message if r.result.type == "succeeded" else None
        if msg is not None:
            _claude_usage(usage, msg)
        v = _claude_parse(msg)
        if v is None:
            failed += 1
        else:
            got[ids[r.custom_id]] = v
    save(got)
    batches.pop(0)
    if batches:
        write_json(state, batches)
    else:
        state.unlink()
    print(f"  {b.id}: {len(got)} results received", flush=True)
    return failed


# ---------------------------------------------------------------- OpenRouter
def _post(url, headers, body, tries=6):
    for attempt in range(tries):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=300)
        except requests.RequestException:
            r = None
        if r is not None and r.status_code == 200:
            return r.json()
        if r is not None and r.status_code < 500 and r.status_code not in (408, 409, 429):
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        time.sleep(min(60, 2 ** attempt + random.random()))
    raise RuntimeError(f"gave up after {tries} tries: {url}")


def openrouter_call(model, req, effort="low"):
    body = {
        "model": model,
        "messages": [{"role": "system", "content": req.system},
                     {"role": "user", "content": req.user}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "result", "strict": True, "schema": req.schema}},
        "reasoning": {"effort": effort},
        # only providers that honour the schema (and the reasoning setting)
        "provider": {"require_parameters": True},
        "usage": {"include": True},
    }
    data = _post("https://openrouter.ai/api/v1/chat/completions",
                 {"Authorization": f"Bearer {key('OPENROUTER_API_KEY', 'openrouter-key.txt')}"}, body)
    choice = data["choices"][0]
    text = choice["message"].get("content") or ""
    try:
        v = json.loads(text) if choice.get("finish_reason") in ("stop", None) else None
    except json.JSONDecodeError:
        v = None
    return v, data.get("usage", {})


def run_parallel(reqs, call, save, usage, jobs, verbose):
    done = 0
    with ThreadPoolExecutor(jobs) as pool:
        futs = {pool.submit(call, r): r for r in reqs}
        for f in as_completed(futs):
            r = futs[f]
            try:
                v, u = f.result()
            except Exception as e:  # noqa: BLE001 - logged, retried on the next run
                print(f"  {r.id}: {e}", flush=True)
                continue
            usage.add(u.get("prompt_tokens", 0), u.get("completion_tokens", 0),
                      (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0), u.get("cost", 0.0))
            if verbose:
                print(f"--- {r.id}\n{r.user}\n=> {json.dumps(v, ensure_ascii=False, indent=1)}\n   {u}",
                      flush=True)
            if v is not None:
                save({r.id: v})
            done += 1
            if not verbose and done % 200 == 0:
                print(f"  {done}/{len(reqs)}  {usage}", flush=True)


# ---------------------------------------------------------------- Gemini
def gemini_schema(schema):
    """JSON Schema -> Gemini's responseSchema subset (no additionalProperties)."""
    if isinstance(schema, dict):
        return {k: gemini_schema(v) for k, v in schema.items() if k != "additionalProperties"}
    if isinstance(schema, list):
        return [gemini_schema(v) for v in schema]
    return schema


def gemini_call(model, req, thinking="low"):
    import base64
    parts = [{"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode()}}
             for mime, data in req.audio]
    parts.append({"text": req.user})
    gen = {"responseMimeType": "application/json", "responseSchema": gemini_schema(req.schema)}
    if thinking:
        gen["thinkingConfig"] = {"thinkingLevel": thinking}
    body = {"systemInstruction": {"parts": [{"text": req.system}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen}
    data = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                 {"x-goog-api-key": key("GEMINI_API_KEY", "gemini-key.txt")}, body)
    cand = (data.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", [])
                   if not p.get("thought"))
    if cand.get("finishReason") != "STOP":  # e.g. MAX_TOKENS, SAFETY: billed, so say so
        raise RuntimeError(f"finishReason {cand.get('finishReason')}; usage {data.get('usageMetadata')}")
    try:
        v = json.loads(text)
    except json.JSONDecodeError:
        raise RuntimeError(f"not JSON: {text[:200]!r}")
    m = data.get("usageMetadata", {})
    return v, {"prompt_tokens": m.get("promptTokenCount", 0),
               "completion_tokens": m.get("candidatesTokenCount", 0) + m.get("thoughtsTokenCount", 0),
               "prompt_tokens_details": {"cached_tokens": m.get("cachedContentTokenCount", 0)}}


# ---------------------------------------------------------------- entry point
def run(reqs, backend, save, *, effort="low", jobs=8, state=None, verbose=False):
    """Send `reqs` with `backend` ('provider:model'); save({id: json}) per result."""
    provider, _, model = backend.partition(":")
    usage = Usage()
    if not reqs and not (provider == "claude-batch" and state and state.exists()):
        print("nothing to send")
        return usage
    if provider == "claude":
        cl = _claude_client()
        run_parallel(reqs, lambda r: claude_call(cl, model, r, effort), save, usage, jobs, verbose)
    elif provider == "claude-batch":
        run_claude_batch(reqs, model, save, effort, usage, state or state_path("batch_state.json"))
    elif provider == "openrouter":
        run_parallel(reqs, lambda r: openrouter_call(model, r, effort), save, usage, jobs, verbose)
    elif provider == "gemini":
        run_parallel(reqs, lambda r: gemini_call(model, r, effort), save, usage, jobs, verbose)
    else:
        sys.exit(f"unknown backend {backend}")
    print(f"usage: {usage}", flush=True)
    return usage
