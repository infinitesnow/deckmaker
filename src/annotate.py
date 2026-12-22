"""Shared LLM word/sentence annotation schemas, prompts, validation, folding, and re-ask loops.

Fixed-sentence annotations are stored per sentence ID ({sid: {version, attempt, raw}}) while still
batching windows of ~6 sentences per API call; `index_annotations` transparently reads both this
format and legacy window-keyed files ({wid: {keys, version, attempt, raw: {cards}}}).
"""
import json
import re

import llm
from dictionary import LETTERS, MAX_PICKED_GLOSSES, level_name, sentence_level
from grammar import valid_note
from paths import CJK_RE, cjk, write_json
from pinyin import fullwidth, pinyin_fits, reading_mismatches, word_pinyin

WORD_ITEM_SCHEMA = {
    "type": "object",
    "properties": {"w": {"type": "string"}, "entry": {"type": "string"},
                   "glosses": {"type": "array", "items": {"type": "integer"}}},
    "required": ["w", "entry", "glosses"], "additionalProperties": False,
}

ANNOTATION_SCHEMA = {
    "type": "object",
    "properties": {"cards": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "i": {"type": "integer"}, "fixed_pinyin": {"type": "string"}, "english": {"type": "string"},
            "words": {"type": "array", "items": WORD_ITEM_SCHEMA},
            "needs_grammar": {"type": "boolean"}, "grammar_focus": {"type": "string"},
        },
        "required": ["i", "fixed_pinyin", "english", "words", "needs_grammar", "grammar_focus"],
        "additionalProperties": False,
    }}},
    "required": ["cards"], "additionalProperties": False,
}


def expand_dict_words(words, dic):
    """Append glued dictionary subwords for `words` and deduplicate in order."""
    return list(dict.fromkeys([*words, *(y for x in words for y in dic.glued(x))]))


def prompt_words(items, dic):
    """Collect unique words + glued subwords across a window of cue/sentence dicts."""
    return expand_dict_words([x["word"] for c in items for x in c["words"]], dic)


def format_annotate_window(w, dic, header, before=(), after=()):
    """Format a numbered fixed-sentence annotation window with optional before/after context."""
    lines = [header, ""]
    if before:
        lines += ["Before:"] + [f"  {c['hanzi']}" for c in before] + [""]
    for n, c in enumerate(w, 1):
        lines += [
            f"#{n} {c['hanzi']}", f"   pinyin: {c.get('pinyin', '')}",
            f"   level: {level_name(c['level'])}   words: {' '.join(x['word'] for x in c['words'])}",
        ]
    if after:
        lines += ["", "After:"] + [f"  {c['hanzi']}" for c in after]
    return "\n".join(lines + ["", "Dictionary:"] + [dic.describe(x) for x in prompt_words(w, dic)])


def reask_prompt(first_prompt, items, answer, problems, dic=None,
                 closing="Answer again for the whole window, fixing them."):
    """Build an attempt-2 prompt showing the previous answer, problems, and any new words."""
    extra = []
    if dic is not None:
        shown = set(prompt_words(items, dic))
        ans = [x["w"] for g in answer.get("cards") or [] for x in g.get("words", []) if CJK_RE.search(x["w"])]
        new = [y for x in ans for y in ([x] if dic.candidates(x) else dic.glued(x)) if y not in shown]
        if new:
            extra = ["", "Dictionary, words of your split:"] + [dic.describe(x) for x in dict.fromkeys(new)]
    return "\n".join([
        first_prompt, "", "Your previous answer:", json.dumps(answer, ensure_ascii=False), "",
        "It has these problems:", *[f"- {x}" for x in problems], *extra, "", closing,
    ])


def norm_words(ws):
    """Filter to CJK tokens and accept 'A) wǒ' as 'A' when Haiku copies a dictionary header."""
    out = []
    for x in ws:
        if CJK_RE.search(x["w"]):
            m = re.match(r"^([A-Fa-f])\)", (x.get("entry") or "").strip())
            out.append({**x, "entry": m.group(1).upper()} if m else x)
    return out


def resolve_pinyin(src, g):
    """Apply `fixed_pinyin` (or legacy `pinyin`) override over prefetched `src['pinyin']`."""
    return fullwidth((g.get("fixed_pinyin") or g.get("pinyin") or src.get("pinyin") or "").strip())


def check_words(ws, dic, listed_words=None, allow_blank=False):
    """Validate [{w, entry, glosses}] -> (problems, breakdown_rows)."""
    problems, rows = [], []
    for x in ws:
        w, e, gl = x["w"], (x.get("entry") or "").strip().upper(), x.get("glosses") or []
        if e == "NAME" or w in dic.names:
            rows.append(dic.word(w, "NAME" if e == "NAME" else "", []))
            continue
        cands = dic.candidates(w)
        if not cands:
            if dic.glued(w):
                problems.append(f'{w}: not a dictionary word; split it or use entry "NAME" if it\'s a name.')
            elif e:
                problems.append(f'{w}: not in the dictionary, so entry must be "".')
            rows.append(dic.word(w, "", []))
            continue
        last = LETTERS[len(cands) - 1]
        if not e:
            if not allow_blank:
                hint = "" if (listed_words is None or w in listed_words) else " (entries listed below)"
                problems.append(f'{w}: no entry chosen. Pick A-{last}{hint}, split it, use "NAME", or keep "" if none fits.')
            rows.append(dic.word(w, "", []))
            continue
        idx = LETTERS.index(e) if len(e) == 1 and e in LETTERS else -1
        if not (0 <= idx < len(cands)):
            problems.append(f"{w}: there is no entry {e}; entries are A-{last}.")
            rows.append(dic.word(w))
            continue
        n_gl = len(cands[idx][1])
        if not gl or any(not 1 <= k <= n_gl for k in gl):
            problems.append(f"{w}: entry {e} has glosses 1-{n_gl}; you gave {gl}.")
        elif len(gl) > MAX_PICKED_GLOSSES:
            problems.append(f"{w}: picked {len(gl)} glosses; pick only the 1-2 senses that fit this card.")
        rows.append(dic.word(w, e, gl))
    return problems, rows


def split_glued(w, dic):
    """Split a leftover non-dictionary compound into longest CC-CEDICT subwords."""
    out = []
    for piece in dic.split_compound(w, keep_unmatched=True, include_names=True):
        cands = dic.candidates(piece)
        if cands:
            want = word_pinyin(piece)
            idx = next((k for k, (pron, _) in enumerate(cands) if pron == want), 0)
            out.append({"w": piece, "entry": LETTERS[idx], "glosses": [1]})
        else:
            out.append({"w": piece, "entry": "", "glosses": []})
    return out


def window_problems(w, result, dic):
    """Validate a fixed-sentence Haiku window answer -> list of problem descriptions ([] if clean)."""
    got = result.get("cards") or []
    if len(got) != len(w) or [g.get("i") for g in got] != list(range(1, len(w) + 1)):
        return [f"Return exactly {len(w)} cards numbered i=1..{len(w)} in order."]
    listed, out = {y["word"] for c in w for y in c["words"]}, []
    for n, (src, g) in enumerate(zip(w, got), 1):
        hanzi, english, py = src["hanzi"], g.get("english", "").strip(), resolve_pinyin(src, g)
        if not english:
            out.append(f"Card {n}: english must not be empty.")
        if not py:
            out.append(f"Card {n}: pinyin must not be empty.")
        elif not pinyin_fits(hanzi, py):
            out.append(f"Card {n}: pinyin {py!r} doesn't read the hanzi syllable by syllable (set fixed_pinyin).")
        ws = norm_words(g.get("words", []))
        if "".join(x["w"] for x in ws) != cjk(hanzi):
            out.append(f"Card {n}: the words must spell {hanzi!r} in order.")
            continue
        wprobs, rows = check_words(ws, dic, listed)
        out.extend(wprobs)
        if not wprobs and py and pinyin_fits(hanzi, py):
            out.extend(f"Card {n} ({ch}): pinyin reads {cs}, but chosen entry reads {es} (fix fixed_pinyin or entry)."
                       for ch, cs, es in reading_mismatches(py, rows, hanzi))
    return out


def index_annotations(saved, *, version=None):
    """Flatten per-sentence or legacy window-keyed annotation files -> {sid: (raw_card, attempt, error)}."""
    by_id = {}

    def record(sid, raw, att, err):
        prev = by_id.get(sid)
        if prev is None or att > prev[1] or (att == prev[1] and not err):
            by_id[sid] = (raw, att, err)

    for key, entry in saved.items():
        if not isinstance(entry, dict):
            continue
        if version is not None and entry.get("version") != version:
            continue
        att = entry.get("attempt", 1)
        if isinstance(entry.get("keys"), list):
            keys = entry["keys"]
            cards = (entry.get("raw") or {}).get("cards") or []
            if len(keys) == len(cards):
                for sid, g in zip(keys, cards):
                    record(sid, g, att, None)
            else:
                for sid in keys:
                    record(sid, {}, att, "wrong card count returned")
        elif "raw" in entry:
            record(key, entry.get("raw") or {}, att, entry.get("error"))
    return by_id


def resolve_annotated_card(src, g, dic, *, found=True, allow_blank=False,
                           grammar_entry=None, include_exact_level=False, extra_fails=()):
    """Fold one fixed-sentence annotation into a validated card dict."""
    hanzi, py, english = src["hanzi"], resolve_pinyin(src, g), (g.get("english") or "").strip()
    ws = norm_words(g.get("words") or [])
    if allow_blank and ws and "".join(x["w"] for x in ws) == cjk(hanzi):
        expanded = []
        for x in ws:
            if x.get("entry") != "NAME" and not dic.candidates(x["w"]) and dic.glued(x["w"]):
                expanded.extend(split_glued(x["w"], dic))
            else:
                expanded.append(x)
        ws = expanded

    if ws and "".join(x["w"] for x in ws) == cjk(hanzi):
        wprobs, words = check_words(ws, dic, allow_blank=allow_blank)
    else:
        words = dic.default_words(hanzi)
        if ws:
            wprobs = ["words don't spell the hanzi"]
        elif found and not extra_fails:
            wprobs = ["missing words"]
        else:
            wprobs = []
    if include_exact_level:
        for row in words:
            row["exact_level"] = dic.exact_hsk_level(row["word"])

    fail = list(extra_fails) + (["not annotated yet"] if not found else []) + (["no English"] if not english else [])
    if not py or not pinyin_fits(hanzi, py):
        fail.append("pinyin doesn't fit the hanzi")
    if "".join(x["word"] for x in words) != cjk(hanzi):
        fail.append("words don't spell the hanzi")
    elif wprobs:
        fail.extend(wprobs)
    elif mism := reading_mismatches(py, words, hanzi):
        fail.append("readings differ from pinyin: " + ", ".join(f"{ch} {p}/{e}" for ch, p, e in mism))

    lv, has_name, learnable = sentence_level(words)
    card = {
        "id": src["id"], "hanzi": hanzi, "pinyin": py, "english": english, "words": words,
        "level": lv, "has_name": has_name, "learnable": learnable,
        "needs_grammar": bool(g.get("needs_grammar")),
        "grammar_focus": (g.get("grammar_focus") or "").strip(),
        "fail": "; ".join(fail) or None,
    }
    if note := valid_note(grammar_entry, hanzi, needs_grammar=card["needs_grammar"]):
        card["grammar"] = note
    return card


def run_annotate_windows(wins, build_prompt, system, path, saved, dic, *,
                         version, backend, jobs, state, reask_state,
                         model_tag=None, label="annotate", reask_label="re-ask"):
    """Run Haiku annotation + 1 re-ask over fixed-sentence windows, persisting per sentence ID."""
    win_by_id = {w[0]["id"]: w for w in wins}
    by_id = index_annotations(saved, version=version)
    reqs = [
        llm.Request(w[0]["id"], system, build_prompt(w), ANNOTATION_SCHEMA)
        for w in wins if any(c["id"] not in by_id for c in w)
    ]

    def save(results, attempt):
        unclaimed = []
        extra = {"model": model_tag} if model_tag is not None else {}
        for wid, res in results.items():
            if wid not in win_by_id:
                unclaimed.append(wid)
                continue
            w = win_by_id[wid]
            cards = res.get("cards") or []
            if len(cards) == len(w):
                for c, g in zip(w, cards):
                    saved[c["id"]] = {"version": version, "attempt": attempt, "raw": g, **extra}
            else:
                for c in w:
                    saved[c["id"]] = {"version": version, "attempt": attempt, "raw": {},
                                      "error": "wrong card count returned", **extra}
        write_json(path, saved, ensure_ascii=False, indent=1, sort_keys=True)
        return unclaimed

    def build_reask():
        cur = index_annotations(saved, version=version)
        out = []
        for w in wins:
            if not all(c["id"] in cur for c in w):
                continue
            if not any(cur[c["id"]][1] < 2 for c in w):
                continue
            if any(cur[c["id"]][2] for c in w):
                prev_raw = {"cards": []}
            else:
                prev_raw = {"cards": [{**cur[c["id"]][0], "i": n} for n, c in enumerate(w, 1)]}
            if probs := window_problems(w, prev_raw, dic):
                out.append(llm.Request(w[0]["id"], system,
                                       reask_prompt(build_prompt(w), w, prev_raw, probs, dic), ANNOTATION_SCHEMA))
        return out

    llm.run_with_reask(
        reqs, build_reask, save, backend, effort="low", jobs=jobs, state1=state, state2=reask_state,
        label1=f"== {label}: {len(reqs)} of {len(wins)} windows", label2=f"== {reask_label}: {{}} windows",
    )
