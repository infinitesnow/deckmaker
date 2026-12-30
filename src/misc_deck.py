#!/usr/bin/env python3
"""Cumulative mixed Mandarin Reading deck (misc/cards.json -> out/decks/misc.apkg).

Supports three card kinds mixed into a single Anki deck:
  - vocab:      multi-example word cards (VOCAB_READ_MODEL)
  - sentence:   standalone reading sentences from news, social media, lessons (EBOOK_MODEL)
  - comparison: confusable character/word comparisons (COMPARE_MODEL)

Reuses the project's shared Dictionary, pinyin, annotation validator, grammar rubric,
and .apkg packaging helpers in src/.

usage:
  misc_deck.py lookup WORD [WORD ...] [--cards PATH] [--json]
  misc_deck.py inspect INPUT_JSON [--out PATH]
  misc_deck.py add BATCH_JSON [--source LABEL] [--update KEY ...] [--update-all]
                              [--dry-run] [--cards PATH] [--out PATH]
  misc_deck.py build [--cards PATH] [--out PATH] [--title TITLE] [--slug SLUG]
  misc_deck.py list [--cards PATH]
"""
import argparse
import datetime
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotate import expand_dict_words, resolve_annotated_card  # noqa: E402
from decks import build_mixed_package, format_hsk_badge  # noqa: E402
from dictionary import Dictionary, LETTERS, MAX_PICKED_GLOSSES  # noqa: E402
from grammar import known_grammar_patterns  # noqa: E402
from paths import CJK_RE, DECKS_DIR, ROOT, cjk, load_json, write_json  # noqa: E402
from pinyin import normalize_text, pinyin_fits, prefetch_pinyin, reading_mismatches, word_pinyin  # noqa: E402

MISC_DIR = ROOT / "misc"
MISC_CARDS_PATH = MISC_DIR / "cards.json"
MISC_DECK_PATH = DECKS_DIR / "misc.apkg"
MISC_SLUG = "misc"
MISC_TITLE = "Misc"
VOCAB_GUID_SLUG = "tutoring"  # preserve stable Anki GUIDs for original vocab cards


def _sent_id(hanzi):
    return "s_" + hashlib.sha1(cjk(hanzi).encode("utf-8")).hexdigest()[:12]


def _tag_slug(s):
    return re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", s.strip()).strip("_")


def card_kind(card):
    return (card.get("kind") or "vocab").strip().lower()


def comparison_key(items):
    return "|".join(sorted(it["text"] for it in items))


def card_key(card):
    kind = card_kind(card)
    if kind == "vocab":
        return ("vocab", card["target"])
    if kind == "sentence":
        return ("sentence", cjk(card["hanzi"]))
    if kind == "comparison":
        return ("comparison", comparison_key(card["items"]))
    raise ValueError(f"Unknown card kind: {kind!r}")


def card_label(card):
    kind = card_kind(card)
    if kind == "vocab":
        return card["target"]
    if kind == "sentence":
        return card["hanzi"]
    if kind == "comparison":
        return "·".join(it["text"] for it in card["items"])
    return card.get("id") or "?"


def load_misc_cards(cards_path=MISC_CARDS_PATH):
    data = load_json(cards_path, [])
    if not isinstance(data, list):
        raise ValueError(f"{cards_path} must contain a JSON list of cards")
    return data


def lookup_words(words, dic, existing_cards):
    """Look up candidate words in CC-CEDICT, HSK 3.0, and existing cards."""
    by_target = {c["target"]: c for c in existing_cards if card_kind(c) == "vocab" and c.get("target")}
    in_comparisons = {}
    for c in existing_cards:
        if card_kind(c) == "comparison":
            lbl = card_label(c)
            for it in c.get("items") or ():
                in_comparisons.setdefault(it["text"], []).append(lbl)

    out = []
    for raw in words:
        w = normalize_text(raw)
        if not w:
            continue
        prev = by_target.get(w)
        cands = dic.candidates(w)
        exact_lv = dic.exact_hsk_level(w)
        out.append({
            "word": w,
            "exists": prev is not None,
            "existing_gloss": prev.get("target_gloss", "") if prev else "",
            "existing_source": prev.get("source", "") if prev else "",
            "in_comparisons": in_comparisons.get(w, []),
            "in_dict": bool(cands),
            "hsk_level": exact_lv,
            "hsk_badge": format_hsk_badge(exact_lv, unknown_label="Non-HSK"),
            "pinyin_default": cands[0][0] if cands else word_pinyin(w),
            "describe": dic.describe(w),
            "candidates": [{"entry": LETTERS[i], "pinyin": pron, "glosses": gl}
                           for i, (pron, gl) in enumerate(cands)],
        })
    return out


def _extract_sentences(payload):
    if isinstance(payload, list):
        sents = []
        for item in payload:
            if isinstance(item, str):
                sents.append(item)
            elif isinstance(item, dict):
                if "hanzi" in item:
                    sents.append(item["hanzi"])
                for ex in item.get("examples") or []:
                    sents.append(ex["hanzi"] if isinstance(ex, dict) else ex)
        return sents
    if isinstance(payload, dict):
        if "sentences" in payload:
            return _extract_sentences(payload["sentences"])
        if "entries" in payload:
            return _extract_sentences(payload["entries"])
    raise ValueError("inspect input must be a JSON list of sentences or an entries object")


def inspect_sentences(sentences, dic):
    """Prepare prefetched pinyin, jieba segmentation, and CC-CEDICT entries for annotation."""
    seen = set()
    items = []
    all_words = []
    for raw in sentences:
        hanzi = normalize_text(raw)
        if not hanzi or hanzi in seen:
            continue
        seen.add(hanzi)
        segs = dic.segment(hanzi)
        all_words.extend(segs)
        items.append({
            "id": _sent_id(hanzi),
            "hanzi": hanzi,
            "cjk_len": len(cjk(hanzi)),
            "prefetch_pinyin": prefetch_pinyin(hanzi, dic),
            "words": segs,
        })
    dict_words = expand_dict_words(all_words, dic)
    return {
        "sentences": items,
        "dictionary": {w: dic.describe(w) for w in dict_words},
        "known_grammar": list(known_grammar_patterns()),
    }


def _resolve_word_meta(raw_text, *, entry_letter="", glosses=(), explicit_py="",
                       explicit_gloss="", ai_gloss=False, dic, field_prefix="target"):
    """Validate one word/character's reading and gloss against CC-CEDICT or explicit AI gloss."""
    errors = []
    text = normalize_text(raw_text or "")
    if not text or not CJK_RE.search(text):
        return [f"invalid {field_prefix} word {raw_text!r}"], None

    cands = dic.candidates(text)
    e = (entry_letter or "").strip().upper()
    gl = list(glosses or ())
    explicit_py = (explicit_py or "").strip()
    explicit_gloss = (explicit_gloss or "").strip()
    ai_gloss = bool(ai_gloss)

    if e:
        if not cands:
            errors.append(
                f"{text}: {field_prefix}_entry {e!r} given, but word is not in CC-CEDICT "
                f"(use empty entry and explicit gloss)."
            )
            py, gloss = explicit_py or word_pinyin(text), explicit_gloss
        else:
            last = LETTERS[len(cands) - 1]
            idx = LETTERS.index(e) if len(e) == 1 and e in LETTERS else -1
            if not (0 <= idx < len(cands)):
                errors.append(f"{text}: invalid {field_prefix}_entry {e!r}; valid entries are A-{last}.")
                py, gloss = explicit_py or cands[0][0], explicit_gloss
            else:
                n_gl = len(cands[idx][1])
                if not gl or any(not isinstance(k, int) or not 1 <= k <= n_gl for k in gl):
                    errors.append(f"{text}: entry {e} has glosses 1-{n_gl}; got {gl!r}.")
                elif len(gl) > MAX_PICKED_GLOSSES:
                    errors.append(f"{text}: picked {len(gl)} glosses; pick at most {MAX_PICKED_GLOSSES}.")
                row = dic.word(text, e, gl)
                py = explicit_py or row["pinyin"]
                gloss = explicit_gloss or row["gloss"]
                if explicit_py and pinyin_fits(text, explicit_py):
                    if mism := reading_mismatches(explicit_py, [row], text):
                        errors.append(
                            f"{text}: {field_prefix}_pinyin {explicit_py!r} disagrees with entry {e} ({row['pinyin']}): "
                            + ", ".join(f"{ch} {p}/{ep}" for ch, p, ep in mism)
                        )
    else:
        py = explicit_py or (cands[0][0] if cands else word_pinyin(text))
        gloss = explicit_gloss
        if not gloss:
            errors.append(f"{text}: provide entry + glosses (CC-CEDICT) or explicit gloss.")
        elif not cands and not ai_gloss:
            ai_gloss = True

    if not py or not pinyin_fits(text, py):
        errors.append(f"{text}: {field_prefix}_pinyin {py!r} does not fit {text!r}.")
    if not gloss:
        errors.append(f"{text}: {field_prefix}_gloss must not be empty.")

    return errors, {
        "text": text,
        "pinyin": py,
        "gloss": gloss,
        "level": dic.exact_hsk_level(text),
        "ai_gloss": ai_gloss,
    }


def _validate_sentence_obj(ex, dic, *, label, require_any_of=()):
    """Validate one annotated sentence dict -> (errors, sentence_dict_or_None)."""
    errors = []
    hanzi = normalize_text(ex.get("hanzi") or "")
    if not hanzi or not CJK_RE.search(hanzi):
        return [f"{label}: hanzi must not be empty."], None
    if require_any_of and not any(t in hanzi for t in require_any_of):
        if len(require_any_of) == 1:
            errors.append(f"{label}: hanzi {hanzi!r} must contain target word {require_any_of[0]!r}.")
        else:
            errors.append(f"{label}: hanzi {hanzi!r} must contain one of {list(require_any_of)!r}.")

    sid = _sent_id(hanzi)
    src = {"id": sid, "hanzi": hanzi, "pinyin": prefetch_pinyin(hanzi, dic)}
    raw_g = {
        "fixed_pinyin": (ex.get("pinyin") or "").strip(),
        "english": (ex.get("english") or "").strip(),
        "words": ex.get("words") or [],
        "needs_grammar": bool((ex.get("grammar") or "").strip()),
        "grammar_focus": "",
    }
    resolved = resolve_annotated_card(src, raw_g, dic, found=True, allow_blank=False, include_exact_level=True)
    if resolved["fail"]:
        errors.append(f"{label} ({hanzi}): {resolved['fail']}")
    if errors:
        return errors, None

    out = {
        "id": sid,
        "hanzi": resolved["hanzi"],
        "pinyin": resolved["pinyin"],
        "english": resolved["english"],
        "words": resolved["words"],
        "level": resolved["level"],
        "has_name": resolved["has_name"],
    }
    if gram := (ex.get("grammar") or "").strip():
        out["grammar"] = gram
    return [], out


def _validate_vocab_entry(entry, dic, *, default_source="", added_at=""):
    errors, meta = _resolve_word_meta(
        entry.get("target"),
        entry_letter=entry.get("target_entry") or "",
        glosses=entry.get("target_glosses") or (),
        explicit_py=entry.get("target_pinyin") or "",
        explicit_gloss=entry.get("target_gloss") or "",
        ai_gloss=bool(entry.get("ai_gloss")),
        dic=dic,
        field_prefix="target",
    )
    if meta is None:
        return errors, None

    target = meta["text"]
    raw_exs = entry.get("examples") or []
    if not isinstance(raw_exs, list) or not raw_exs:
        return [*errors, f"{target}: must include at least one example sentence."], None

    examples, seen_cjk = [], set()
    for idx, ex in enumerate(raw_exs, 1):
        hanzi = normalize_text(ex.get("hanzi") or "")
        ck = cjk(hanzi)
        if ck and ck in seen_cjk:
            errors.append(f"{target} example {idx}: duplicate example sentence {hanzi!r}.")
            continue
        if ck:
            seen_cjk.add(ck)
        ex_errs, ex_out = _validate_sentence_obj(ex, dic, label=f"{target} example {idx}", require_any_of=(target,))
        errors.extend(ex_errs)
        if ex_out is not None:
            examples.append(ex_out)

    if errors:
        return errors, None

    source = (entry.get("source") or default_source or added_at).strip()
    note = (entry.get("note") or "").strip()
    tags = list(entry.get("tags") or ())
    if source and (slug := _tag_slug(source)):
        tags.append(f"lesson::{slug}")
    if meta["ai_gloss"]:
        tags.append("gloss::ai")
    tags = list(dict.fromkeys(tags))

    card = {
        "kind": "vocab",
        "target": target,
        "target_pinyin": meta["pinyin"],
        "target_gloss": meta["gloss"],
        "target_level": meta["level"],
        "ai_gloss": meta["ai_gloss"],
        "source": source,
        "added_at": added_at or datetime.date.today().isoformat(),
        "tags": tags,
        "skip": None,
        "fail": None,
        "examples": examples,
    }
    if note:
        card["note"] = note
    return [], card


def _validate_sentence_entry(entry, dic, *, default_source="", added_at=""):
    errs, sent = _validate_sentence_obj(entry, dic, label="sentence")
    if errs or sent is None:
        return errs, None

    source = (entry.get("source") or default_source or added_at).strip()
    note = (entry.get("note") or "").strip()
    tags = list(entry.get("tags") or ())
    if source and (slug := _tag_slug(source)):
        tags.append(f"source::{slug}")
    tags = list(dict.fromkeys(tags))

    card = {
        "kind": "sentence",
        "hanzi": sent["hanzi"],
        "pinyin": sent["pinyin"],
        "english": sent["english"],
        "words": sent["words"],
        "level": sent["level"],
        "has_name": sent["has_name"],
        "source": source,
        "added_at": added_at or datetime.date.today().isoformat(),
        "tags": tags,
        "skip": None,
        "fail": None,
    }
    if "grammar" in sent:
        card["grammar"] = sent["grammar"]
    if note:
        card["note"] = note
    return [], card


def _validate_comparison_entry(entry, dic, *, default_source="", added_at=""):
    raw_items = entry.get("items") or []
    if not isinstance(raw_items, list) or len(raw_items) < 2:
        return ["comparison card must include at least 2 items."], None

    errors, items, seen_texts = [], [], set()
    for idx, raw_it in enumerate(raw_items, 1):
        if not isinstance(raw_it, dict):
            errors.append(f"comparison item {idx}: must be an object.")
            continue
        it_errs, meta = _resolve_word_meta(
            raw_it.get("text"),
            entry_letter=raw_it.get("entry") or "",
            glosses=raw_it.get("glosses") or (),
            explicit_py=raw_it.get("pinyin") or "",
            explicit_gloss=raw_it.get("gloss") or "",
            ai_gloss=bool(raw_it.get("ai_gloss")),
            dic=dic,
            field_prefix=f"item[{idx}]",
        )
        errors.extend(it_errs)
        if meta is None:
            continue
        if meta["text"] in seen_texts:
            errors.append(f"comparison item {idx}: duplicate item {meta['text']!r}.")
            continue
        seen_texts.add(meta["text"])
        item_out = {
            "text": meta["text"],
            "pinyin": meta["pinyin"],
            "gloss": meta["gloss"],
            "level": meta["level"],
        }
        if cue := (raw_it.get("cue") or "").strip():
            item_out["cue"] = cue
        anchors = [normalize_text(a) for a in (raw_it.get("anchors") or ()) if normalize_text(a)]
        if anchors:
            item_out["anchors"] = anchors
        items.append(item_out)

    item_texts = [it["text"] for it in items]
    examples, seen_cjk = [], set()
    for idx, ex in enumerate(entry.get("examples") or (), 1):
        hanzi = normalize_text(ex.get("hanzi") or "")
        ck = cjk(hanzi)
        if ck and ck in seen_cjk:
            errors.append(f"comparison example {idx}: duplicate example sentence {hanzi!r}.")
            continue
        if ck:
            seen_cjk.add(ck)
        ex_target = normalize_text(ex.get("target") or "")
        req = (ex_target,) if ex_target else tuple(item_texts)
        ex_errs, ex_out = _validate_sentence_obj(
            ex, dic, label=f"comparison({'·'.join(item_texts)}) example {idx}", require_any_of=req,
        )
        errors.extend(ex_errs)
        if ex_out is not None:
            if ex_target:
                ex_out["target"] = ex_target
            examples.append(ex_out)

    if errors:
        return errors, None

    source = (entry.get("source") or default_source or added_at).strip()
    note = (entry.get("note") or "").strip()
    tags = list(entry.get("tags") or ())
    if source and (slug := _tag_slug(source)):
        tags.append(f"source::{slug}")
    tags = list(dict.fromkeys(tags))

    card = {
        "kind": "comparison",
        "items": items,
        "source": source,
        "added_at": added_at or datetime.date.today().isoformat(),
        "tags": tags,
        "skip": None,
        "fail": None,
    }
    if note:
        card["note"] = note
    if examples:
        card["examples"] = examples
    return [], card


def validate_entry(entry, dic, *, default_source="", added_at=""):
    """Validate one vocab, sentence, or comparison entry -> (errors, card_dict_or_None)."""
    kind = card_kind(entry)
    if kind == "vocab":
        return _validate_vocab_entry(entry, dic, default_source=default_source, added_at=added_at)
    if kind == "sentence":
        return _validate_sentence_entry(entry, dic, default_source=default_source, added_at=added_at)
    if kind == "comparison":
        return _validate_comparison_entry(entry, dic, default_source=default_source, added_at=added_at)
    return [f"unknown card kind {kind!r}; expected 'vocab', 'sentence', or 'comparison'."], None


def _matches_update(card, prev, update_set):
    if not update_set:
        return False
    kind, key = card_key(card)
    candidates = {card_label(card), key, prev.get("id", "")}
    if kind == "comparison":
        texts = [it["text"] for it in card["items"]]
        candidates.update({"".join(texts), "".join(sorted(texts)), "·".join(sorted(texts))})
    return bool(candidates & update_set)


def _new_card_id(card, seq):
    kind, key = card_key(card)
    if kind == "vocab":
        return f"t_{seq:04d}_{key}"
    if kind == "sentence":
        return f"s_{seq:04d}_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:8]}"
    joined = "".join(it["text"] for it in card["items"])[:12]
    return f"c_{seq:04d}_{joined}"


def merge_cards(existing_cards, new_cards, *, update_words=(), update_all=False):
    """Merge validated new cards into existing_cards -> (merged, added, updated, skipped)."""
    merged = [dict(c) for c in existing_cards]
    index = {card_key(c): i for i, c in enumerate(merged)}
    update_set = set(update_words)
    added, updated, skipped = [], [], []
    seen_in_batch = set()

    for card in new_cards:
        ck = card_key(card)
        lbl = card_label(card)
        if ck in seen_in_batch:
            skipped.append((lbl, "duplicate within batch"))
            continue
        seen_in_batch.add(ck)

        if ck in index:
            prev = merged[index[ck]]
            if update_all or _matches_update(card, prev, update_set):
                merged[index[ck]] = {**card, "id": prev.get("id") or _new_card_id(card, index[ck] + 1)}
                updated.append(lbl)
            else:
                skipped.append((lbl, f"already in deck (source: {prev.get('source', '?')})"))
        else:
            card_id = _new_card_id(card, len(merged) + 1)
            merged.append({"id": card_id, **card})
            index[ck] = len(merged) - 1
            added.append(lbl)

    return merged, added, updated, skipped


def build_misc_deck(cards, *, out_path=MISC_DECK_PATH, slug=MISC_SLUG, title=MISC_TITLE):
    return build_mixed_package(
        cards, slug=slug, title=title, out_path=out_path,
        deck_name=title, vocab_guid_slug=VOCAB_GUID_SLUG,
    )


def _read_json_arg(path_str):
    if path_str == "-":
        return json.loads(sys.stdin.read())
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- CLI
def cmd_lookup(args):
    dic = Dictionary()
    existing = load_misc_cards(args.cards)
    results = lookup_words(args.words, dic, existing)
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0
    for r in results:
        dup = f"  [ALREADY IN DECK: {r['existing_gloss']} ({r['existing_source']})]" if r["exists"] else ""
        cmp_note = f"  [IN COMPARISONS: {', '.join(r['in_comparisons'])}]" if r["in_comparisons"] else ""
        print(f"{r['word']}  [{r['hsk_badge']}]{dup}{cmp_note}")
        print(f"  {r['describe']}")
    return 0


def cmd_inspect(args):
    dic = Dictionary()
    payload = _read_json_arg(args.input)
    result = inspect_sentences(_extract_sentences(payload), dic)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out} ({len(result['sentences'])} sentences, {len(result['dictionary'])} dict words)")
    else:
        print(text)
    return 0


def cmd_add(args):
    dic = Dictionary()
    existing = load_misc_cards(args.cards)
    payload = _read_json_arg(args.batch)
    if isinstance(payload, dict):
        entries = payload.get("entries") or []
        batch_source = payload.get("source") or ""
    elif isinstance(payload, list):
        entries = payload
        batch_source = ""
    else:
        sys.exit("batch JSON must be a list of entries or {\"source\": ..., \"entries\": [...]}")

    today = datetime.date.today().isoformat()
    default_source = args.source or batch_source or today
    all_errors, valid_cards = [], []
    for entry in entries:
        errs, card = validate_entry(entry, dic, default_source=default_source, added_at=today)
        all_errors.extend(errs)
        if card is not None:
            valid_cards.append(card)

    if all_errors:
        print("Validation failed:", file=sys.stderr)
        for e in all_errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    merged, added, updated, skipped = merge_cards(
        existing, valid_cards, update_words=args.update or (), update_all=args.update_all,
    )
    mode = "DRY RUN" if args.dry_run else "SAVED"
    print(f"[{mode}] validated={len(valid_cards)} added={len(added)} updated={len(updated)} skipped={len(skipped)} total={len(merged)}")
    if added:
        print("  added:   " + ", ".join(added))
    if updated:
        print("  updated: " + ", ".join(updated))
    for w, reason in skipped:
        print(f"  skipped: {w} ({reason})")

    if args.dry_run:
        return 0

    write_json(args.cards, merged, ensure_ascii=False, indent=2)
    print(f"wrote {args.cards}")
    build_misc_deck(merged, out_path=args.out, slug=args.slug, title=args.title)
    return 0


def cmd_build(args):
    cards = load_misc_cards(args.cards)
    build_misc_deck(cards, out_path=args.out, slug=args.slug, title=args.title)
    return 0


def cmd_list(args):
    cards = load_misc_cards(args.cards)
    counts = Counter(card_kind(c) for c in cards)
    print(f"{len(cards)} card(s) in {args.cards} "
          f"({counts['vocab']} vocab, {counts['sentence']} sentence, {counts['comparison']} comparison):")
    for c in cards:
        kind = card_kind(c)
        if kind == "vocab":
            lv = format_hsk_badge(c["target_level"], unknown_label="Non-HSK")
            ai = " [AI]" if c.get("ai_gloss") else ""
            print(f"  [vocab] {c['target']} ({c['target_pinyin']}) [{lv}] — {c['target_gloss']}{ai} "
                  f"({len(c.get('examples', []))} ex, {c.get('source', '')})")
        elif kind == "sentence":
            lv = format_hsk_badge(c["level"], unknown_label="Non-HSK")
            print(f"  [sentence] {c['hanzi']} [{lv}] — {c['english']} ({c.get('source', '')})")
        elif kind == "comparison":
            lbl = card_label(c)
            n_ex = len(c.get("examples") or ())
            ex_part = f", {n_ex} ex" if n_ex else ""
            print(f"  [comparison] {lbl} ({len(c['items'])} items{ex_part}, {c.get('source', '')})")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Manage cumulative mixed Mandarin flashcards (vocab, sentences, comparisons)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_lu = sub.add_parser("lookup", help="look up words in CC-CEDICT, HSK 3.0, and misc/cards.json")
    p_lu.add_argument("words", nargs="+")
    p_lu.add_argument("--cards", type=Path, default=MISC_CARDS_PATH)
    p_lu.add_argument("--json", action="store_true")
    p_lu.set_defaults(func=cmd_lookup)

    p_in = sub.add_parser("inspect", help="prefetch pinyin and CC-CEDICT entries for draft sentences")
    p_in.add_argument("input", help="JSON file path or '-' for stdin")
    p_in.add_argument("--out", type=Path)
    p_in.set_defaults(func=cmd_inspect)

    p_add = sub.add_parser("add", help="validate and add vocab/sentence/comparison cards, then rebuild misc.apkg")
    p_add.add_argument("batch", help="JSON file path or '-' for stdin")
    p_add.add_argument("--source", default="", help="source label/date (default: batch.source or today)")
    p_add.add_argument("--update", nargs="*", help="overwrite existing cards matching these words/keys/ids")
    p_add.add_argument("--update-all", action="store_true", help="overwrite any existing cards matching batch entries")
    p_add.add_argument("--dry-run", action="store_true", help="validate and report duplicates without writing")
    p_add.add_argument("--cards", type=Path, default=MISC_CARDS_PATH)
    p_add.add_argument("--out", type=Path, default=MISC_DECK_PATH)
    p_add.add_argument("--slug", default=MISC_SLUG)
    p_add.add_argument("--title", default=MISC_TITLE)
    p_add.set_defaults(func=cmd_add)

    p_b = sub.add_parser("build", help="rebuild misc.apkg from misc/cards.json")
    p_b.add_argument("--cards", type=Path, default=MISC_CARDS_PATH)
    p_b.add_argument("--out", type=Path, default=MISC_DECK_PATH)
    p_b.add_argument("--slug", default=MISC_SLUG)
    p_b.add_argument("--title", default=MISC_TITLE)
    p_b.set_defaults(func=cmd_build)

    p_ls = sub.add_parser("list", help="list existing cards")
    p_ls.add_argument("--cards", type=Path, default=MISC_CARDS_PATH)
    p_ls.set_defaults(func=cmd_list)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
