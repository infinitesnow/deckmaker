"""Shared model calls for the LLM passes: strict-JSON requests to Claude
(Messages API / Message Batches) or Gemini (with optional audio), resumable.

A job is a list of Request(id, system, user, schema, audio). `run(job, backend,
save)` sends pending items and calls `save({id: parsed_json})` as results
arrive; callers persist results to their per-video overlays immediately so a
re-run only sends what is missing. Submitted Claude batches are recorded in
out/state/<name>.json so an interrupted run collects them instead of paying twice.

Backends ("<provider>:<model>"):
  claude:<model>           Messages API, parallel (samples, --keys, tests)
  claude-batch:<model>     Message Batches (half price, cached system prompt)
  gemini:<model>           Gemini generateContent, parallel (supports audio)
  gemini-decision:<model>  Gemini Decisions API (v1beta/decisions, 0 output tokens)

Keys:
  Claude: ANTHROPIC_API_KEY env var, else resources/api-key.txt
  Gemini: GEMINI_API_KEY env var, else ~/gemini-key.txt
"""
import base64
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import requests

from paths import RESOURCES, load_json, state_path, write_json

BATCH_SIZE = 5000
HAIKU_BACKEND = "claude-batch:claude-haiku-5-5"
SONNET_BACKEND = "claude-batch:claude-sonnet-5-5"
GEMINI_AUDIO_BACKEND = "gemini:gemini-3.8-flash"
DECISION_MODEL = "gemini-decision-2"


@dataclass
class Request:
    id: str
    system: str
    user: str
    schema: dict
    audio: list = field(default_factory=list)  # [(mime, bytes)], Gemini only


@dataclass
class DecisionRequest:
    id: str
    input: object  # str or list of multimodal content parts
    questions: dict  # {qid: {"type": "noul"|"choice"|"score", "instructions": ..., "criteria"?: ...}}


def sync_backend(backend):
    """Switch claude-batch:<model> to synchronous claude:<model> for small tests."""
    return "claude:" + backend.split(":", 1)[1] if backend.startswith("claude-batch:") else backend


def resolve_backend(backend, sync=False):
    """Return synchronous backend when `sync` is True, else `backend`."""
    return sync_backend(backend) if sync else backend


def api_key(env_name, fallback_path):
    if os.environ.get(env_name):
        return os.environ[env_name].strip()
    p = Path(fallback_path)
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    sys.exit(f"no {env_name}: set it or put it in {p}")


class Usage:
    """Token totals over a run."""

    def __init__(self):
        self.calls = self.input = self.output = self.cached = 0

    def add(self, inp=0, out=0, cached=0):
        self.calls += 1
        self.input += inp
        self.output += out
        self.cached += cached

    def __str__(self):
        return f"{self.calls} calls, {self.input} in ({self.cached} cached), {self.output} out"


# ---------------------------------------------------------------- Claude
def _claude_client():
    import anthropic
    return anthropic.Anthropic(
        max_retries=6,
        api_key=api_key("ANTHROPIC_API_KEY", RESOURCES / "api-key.txt"),
    )


def claude_params(model, req, effort="low", max_tokens=16000):
    return {
        "model": model,
        "max_tokens": max_tokens,
        # Every request in a job shares the same system prompt: cache it.
        "system": [{"type": "text", "text": req.system, "cache_control": {"type": "ephemeral"}}],
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": req.schema},
        },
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
    cached = u.cache_read_input_tokens or 0
    usage.add(u.input_tokens + cached + (u.cache_creation_input_tokens or 0), u.output_tokens, cached)


def claude_call(cl, model, req, effort="low"):
    import anthropic
    try:
        msg = cl.messages.create(**claude_params(model, req, effort))
    except (anthropic.BadRequestError, anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
        raise FatalAPIError(str(e)) from None
    u = msg.usage
    cached = u.cache_read_input_tokens or 0
    return _claude_parse(msg), {
        "prompt_tokens": u.input_tokens + cached + (u.cache_creation_input_tokens or 0),
        "completion_tokens": u.output_tokens, "cached_tokens": cached,
    }


def _network_errors():
    import anthropic
    try:
        import httpx2 as _httpx
    except ImportError:
        import httpx as _httpx
    return (anthropic.APIConnectionError, anthropic.APITimeoutError, _httpx.HTTPError, OSError)


def run_claude_batch(reqs, model, save, effort, usage, state):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request as BReq

    cl = _claude_client()
    net_errors = _network_errors()
    batches = load_json(state, [])
    # A pending result is reused only if it answers the request as it is now: drop
    # ids whose prompt, schema or model changed since submission, so they are re-sent.
    want = {r.id: _request_hash(model, r, effort) for r in reqs}
    stale = 0
    for b in batches:
        hashes = b.get("hashes", {})
        for cid, rid in list(b["ids"].items()):
            if rid in want and cid in hashes and hashes[cid] != want[rid]:
                del b["ids"][cid]
                del hashes[cid]
                stale += 1
    if stale:
        print(f"{stale} pending results are for an older prompt: sending those again", flush=True)
        batches[:] = [b for b in batches if b["ids"]]
        _write_state(state, batches)
    submitted = {rid for b in batches for rid in b["ids"].values()}
    if batches:
        print(f"resuming {len(batches)} submitted batches ({state.name})", flush=True)
    todo = [r for r in reqs if r.id not in submitted]
    n0 = sum(len(b["ids"]) for b in batches)
    for start in range(0, len(todo), BATCH_SIZE):
        ids, hashes, breqs = {}, {}, []
        for i, r in enumerate(todo[start:start + BATCH_SIZE], n0 + start):
            ids[f"r{i}"] = r.id  # custom_id allows only [a-zA-Z0-9_-]
            hashes[f"r{i}"] = want[r.id]
            breqs.append(BReq(
                custom_id=f"r{i}",
                params=MessageCreateParamsNonStreaming(**claude_params(model, r, effort)),
            ))
        batches.append({"id": cl.messages.batches.create(requests=breqs).id, "ids": ids, "hashes": hashes})
        write_json(state, batches)
        print(f"submitted batch {batches[-1]['id']}: {len(breqs)} requests", flush=True)

    failed = 0
    idx = 0
    while idx < len(batches):
        try:
            f, kept = _collect_one(cl, batches, idx, save, usage, state)
            failed += f
            if kept:
                idx += 1
        except net_errors as e:
            print(f"  network error ({type(e).__name__}: {e}); retrying in 60 s", flush=True)
            time.sleep(60)
    if failed:
        print(f"{failed} requests failed: re-run to retry them", flush=True)


def _request_hash(model, req, effort):
    params = json.dumps(claude_params(model, req, effort), sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(params.encode()).hexdigest()[:12]


def _write_state(state, batches):
    if batches:
        write_json(state, batches)
    else:
        Path(state).unlink(missing_ok=True)


def _collect_one(cl, batches, idx, save, usage, state):
    """Wait for batches[idx], save its results, and drop claimed ids from state.
    If `save(got)` returns unclaimed request ids (e.g. a subset run encountering
    a pending full-deck batch), those ids stay in state for a later run."""
    import anthropic
    failed = 0
    try:
        b = cl.messages.batches.retrieve(batches[idx]["id"])
    except anthropic.NotFoundError:
        b = None
    if b is None or (b.processing_status == "ended" and (b.archived_at or not b.results_url)):
        # Results are only kept for about a month: nothing left to collect.
        gone = batches.pop(idx)
        _write_state(state, batches)
        print(f"  {gone['id']}: results no longer available; dropped {len(gone['ids'])} "
              f"uncollected requests (re-run to send them again)", flush=True)
        return 0, False
    if b.processing_status != "ended":
        c = b.request_counts
        print(f"  {b.id}: {c.succeeded} done, {c.processing} processing "
              f"({len(batches) - idx} batches left)", flush=True)
        time.sleep(60)
        return 0, False
    ids, got = batches[idx]["ids"], {}
    for r in cl.messages.batches.results(b.id):
        if r.custom_id not in ids:
            continue
        msg = r.result.message if r.result.type == "succeeded" else None
        if msg is not None:
            _claude_usage(usage, msg)
        v = _claude_parse(msg)
        if v is None:
            failed += 1
        else:
            got[ids[r.custom_id]] = v
    unclaimed = set(save(got) or ())
    if unclaimed:
        batches[idx]["ids"] = {cid: rid for cid, rid in ids.items() if rid in unclaimed}
        if "hashes" in batches[idx]:
            batches[idx]["hashes"] = {cid: h for cid, h in batches[idx]["hashes"].items()
                                      if cid in batches[idx]["ids"]}
        write_json(state, batches)
        print(f"  {b.id}: {len(got) - len(unclaimed)} saved, {len(unclaimed)} kept in {state.name}", flush=True)
        return failed, True
    batches.pop(idx)
    _write_state(state, batches)
    print(f"  {b.id}: {len(got)} results received", flush=True)
    return failed, False


class FatalAPIError(RuntimeError):
    """Non-retryable API error (e.g. bad request, auth, daily quota exhausted)."""


# ---------------------------------------------------------------- Gemini
def _post(url, headers, body, tries=6):
    last = "no response"
    for attempt in range(tries):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=300)
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
            r = None
        if r is not None and r.status_code == 200:
            return r.json()
        if r is not None:
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code == 429 and any(k in r.text for k in ("per_day", "PerDay", "billing")):
                raise FatalAPIError(last)
            if r.status_code < 500 and r.status_code not in (408, 409, 429):
                raise FatalAPIError(last)
        time.sleep(min(60, 2 ** attempt + random.random()))
    raise RuntimeError(f"gave up after {tries} tries ({last}): {url}")


def gemini_schema(schema):
    """JSON Schema -> Gemini's responseSchema subset (no additionalProperties)."""
    if isinstance(schema, dict):
        return {k: gemini_schema(v) for k, v in schema.items() if k != "additionalProperties"}
    if isinstance(schema, list):
        return [gemini_schema(v) for v in schema]
    return schema


def gemini_call(model, req, thinking="low"):
    parts = [{"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode()}}
             for mime, data in req.audio]
    parts.append({"text": req.user})
    gen = {"responseMimeType": "application/json", "responseSchema": gemini_schema(req.schema)}
    if thinking:
        gen["thinkingConfig"] = {"thinkingLevel": thinking}
    body = {
        "systemInstruction": {"parts": [{"text": req.system}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen,
    }
    data = _post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        {"x-goog-api-key": api_key("GEMINI_API_KEY", Path.home() / "gemini-key.txt")},
        body,
    )
    cand = (data.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", [])
                   if not p.get("thought"))
    if cand.get("finishReason") != "STOP":
        raise RuntimeError(f"finishReason {cand.get('finishReason')}; usage {data.get('usageMetadata')}")
    try:
        v = json.loads(text)
    except json.JSONDecodeError:
        raise RuntimeError(f"not JSON: {text[:200]!r}")
    m = data.get("usageMetadata", {})
    return v, {
        "prompt_tokens": m.get("promptTokenCount", 0),
        "completion_tokens": m.get("candidatesTokenCount", 0) + m.get("thoughtsTokenCount", 0),
        "cached_tokens": m.get("cachedContentTokenCount", 0),
    }


def decision_call(model, req):
    """Call Gemini Decisions API (v1beta/decisions, 0 output tokens, up to 1000 questions/call)."""
    data = _post(
        "https://generativelanguage.googleapis.com/v1beta/decisions",
        {"x-goog-api-key": api_key("GEMINI_API_KEY", Path.home() / "gemini-key.txt")},
        {"model": model, "input": req.input, "questions": req.questions},
    )
    answers = data.get("answers")
    if not isinstance(answers, dict):
        raise RuntimeError(f"missing answers in decision response: {str(data)[:250]}")
    m = data.get("usageMetadata") or data.get("usage") or {}
    return answers, {
        "prompt_tokens": m.get("promptTokenCount") or m.get("inputTokenCount") or m.get("input_tokens") or m.get("prompt_tokens") or 0,
        "completion_tokens": 0,
        "cached_tokens": m.get("cachedContentTokenCount") or m.get("cached_tokens") or 0,
    }


def run_decisions(reqs, save, *, model=DECISION_MODEL, jobs=4, verbose=False):
    """Send DecisionRequest list to Gemini Decisions API; call save({id: answers}) per result."""
    usage = Usage()
    if not reqs:
        print("nothing to send")
        return usage
    run_parallel(reqs, lambda r: decision_call(model, r), save, usage, jobs, verbose)
    print(f"usage: {usage}", flush=True)
    return usage


def run_decision_batches(todo, chunk_size, prefix, build_req, on_batch, *,
                         model=DECISION_MODEL, jobs=4, dry_run=False, label="",
                         verbose=False, stream=sys.stderr):
    """Chunk `todo` into DecisionRequests, optionally dry-run, else call Gemini Decision API."""
    batches = {f"{prefix}{i}": todo[i:i + chunk_size] for i in range(0, len(todo), chunk_size)}
    reqs = [build_req(rid, chunk) for rid, chunk in batches.items()]
    if label:
        print(f"{label} -> {len(reqs)} decision call(s) ({model})", file=stream, flush=True)
    if dry_run:
        if reqs:
            print(f"--- {reqs[0].id} ({len(reqs[0].questions)} questions)\n{reqs[0].input[:2500]}")
        return
    if reqs:
        run_decisions(reqs, lambda res: on_batch(batches, res), model=model, jobs=jobs, verbose=verbose)


def run_with_reask(reqs1, build_reask, save_fn, backend, *, effort="low", jobs=8,
                   state1=None, state2=None, verbose=False, label1="", label2=""):
    """Run an attempt-1 LLM pass, then optionally build and run an attempt-2 re-ask pass."""
    attempt = [1]
    save = lambda results: save_fn(results, attempt[0])
    if label1:
        print(label1, flush=True)
    run(reqs1, backend, save, effort=effort, jobs=jobs, verbose=verbose, state=state1)
    reqs2 = build_reask()
    pending_batch = backend.startswith("claude-batch:") and state2 and Path(state2).exists()
    if reqs2 or pending_batch:
        if label2:
            print(label2.format(len(reqs2)), flush=True)
        attempt[0] = 2
        run(reqs2, backend, save, effort=effort, jobs=jobs, verbose=verbose, state=state2)


# ---------------------------------------------------------------- parallel + entry
def run_parallel(reqs, call, save, usage, jobs, verbose):
    done = 0
    fatal = None
    with ThreadPoolExecutor(jobs) as pool:
        futs = {pool.submit(call, r): r for r in reqs}
        for f in as_completed(futs):
            r = futs[f]
            try:
                v, u = f.result()
            except FatalAPIError as e:
                fatal = e
                print(f"fatal API error ({r.id}): {e}", file=sys.stderr, flush=True)
                for other in futs:
                    other.cancel()
                break
            except Exception as e:  # noqa: BLE001 - logged, retried on next run
                print(f"  {r.id}: {e}", flush=True)
                continue
            usage.add(u.get("prompt_tokens", 0), u.get("completion_tokens", 0),
                      u.get("cached_tokens", 0))
            if verbose:
                prompt_text = getattr(r, "user", getattr(r, "input", ""))
                print(f"--- {r.id}\n{prompt_text}\n=> {json.dumps(v, ensure_ascii=False, indent=1)}\n   {u}",
                      flush=True)
            if v is not None:
                save({r.id: v})
            done += 1
            if not verbose and done % 200 == 0:
                print(f"  {done}/{len(reqs)}  {usage}", flush=True)
    if fatal is not None:
        raise SystemExit(1)


def run(reqs, backend, save, *, effort="low", jobs=8, state=None, verbose=False):
    """Send `reqs` with `backend` ('provider:model'); call save({id: json}) per result."""
    provider, _, model = backend.partition(":")
    usage = Usage()
    if not reqs and not (provider == "claude-batch" and state and Path(state).exists()):
        print("nothing to send")
        return usage
    if provider == "claude":
        cl = _claude_client()
        run_parallel(reqs, lambda r: claude_call(cl, model, r, effort), save, usage, jobs, verbose)
    elif provider == "claude-batch":
        run_claude_batch(reqs, model, save, effort, usage, state or state_path("batch_state.json"))
    elif provider == "gemini":
        run_parallel(reqs, lambda r: gemini_call(model, r, effort), save, usage, jobs, verbose)
    else:
        sys.exit(f"unknown backend {backend}")
    print(f"usage: {usage}", flush=True)
    return usage
