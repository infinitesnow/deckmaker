"""Card restructuring, windowing, and unified text-pass answer validation.

A final card is built from pieces of source cards, [key, a, b]: the source card
with start key `key`, from its a-th to its b-th significant character (CJK,
ASCII letters, digits; punctuation and spaces don't count). Joining whole cards
merges them; a piece stopping inside a card splits it.

Shared by cleanup.py (prompts + re-ask checks) and finalize.py (turns raw
cleanup.json answers into cards.json without storing duplicate derived specs).
"""
from dictionary import (BLANK_ENTRY, INVALID_ENTRY, LETTERS, MAX_PICKED_GLOSSES,
                        NAME_ENTRY)
from paths import CJK_RE, cue_key
from pinyin import fullwidth, pinyin_fits, reading_mismatches

MIN_SPLIT_CJK = 4  # both parts of a split card need at least this many CJK chars
SENTENCE_END = "。！？!?…"
FLAG_FIELDS = ["hanzi", "pinyin", "english", "words", "boundary"]


def significant(s):
    return [c for c in s if CJK_RE.match(c) or (c.isalnum() and c.isascii())]


def cjk(s):
    return "".join(CJK_RE.findall(s))


def piece_text(hanzi, a, b):
    """Raw text of characters a..b (significant-character offsets) of `hanzi`,
    with punctuation following the b-th char and none before the a-th. When cut
    inside a source card (b < len), a trailing speaker-turn '|' is stripped."""
    pos = [i for i, c in enumerate(hanzi) if CJK_RE.match(c) or (c.isalnum() and c.isascii())]
    if a >= len(pos):
        return ""
    start = pos[a]
    end = pos[b] if b < len(pos) else len(hanzi)
    text = hanzi[start:end].strip()
    if b < len(pos):
        text = text.rstrip("| ").rstrip()
    return text


# ---------------------------------------------------------------- windows
def windows(cards, target=6, hard_max=12, pause=1.0, scene=3.0):
    """Cut a video's source cards into independent windows of ~`target` cards,
    ending after sentence punctuation or a pause, never past `hard_max`; a long
    silence (scene break) always ends a window."""
    out, cur = [], []
    for i, c in enumerate(cards):
        cur.append(c)
        nxt = cards[i + 1] if i + 1 < len(cards) else None
        gap = (nxt["start"] - c["end"]) if nxt else 99
        ends = c["hanzi"].strip()[-1:] in SENTENCE_END
        if (gap >= scene or len(cur) >= hard_max
                or (len(cur) >= target and (ends or gap >= pause))):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


# ---------------------------------------------------------------- piece mapping
def map_pieces(sources, texts):
    """Map final card texts onto source cards.
    sources: [(key, hanzi)]; texts: hanzi of the final cards in order.
    -> [[(key, a, b)] per final card], or None if the texts aren't exactly the
    sources' significant characters in order."""
    stream = []
    for si, (_, h) in enumerate(sources):
        stream += [(si, k) for k in range(len(significant(h)))]
    src_chars = "".join("".join(significant(h)) for _, h in sources)
    if "".join("".join(significant(t)) for t in texts) != src_chars:
        return None
    out, pos = [], 0
    for t in texts:
        n = len(significant(t))
        if n == 0:
            return None
        span = stream[pos:pos + n]
        pos += n
        pieces = []
        for si, k in span:
            if pieces and pieces[-1][0] == si:
                pieces[-1][2] = k + 1
            else:
                pieces.append([si, k, k + 1])
        out.append([(sources[si][0], a, b) for si, a, b in pieces])
    return out


def short_cuts(card_pieces, sources_by_key):
    """Cuts leaving a part with fewer than MIN_SPLIT_CJK characters.
    -> set of final-card indices i whose boundary with card i+1 must be undone."""
    cuts, where = {}, {}
    for i, pieces in enumerate(card_pieces):
        key, _, b = pieces[-1]
        n = len(significant(sources_by_key[key]["hanzi"]))
        if b < n:
            cuts.setdefault(key, []).append(b)
            where[(key, b)] = i
    bad = set()
    for key, offs in cuts.items():
        h = sources_by_key[key]["hanzi"]
        n = len(significant(h))
        bounds = [0, *sorted(offs), n]
        for x, y, z in zip(bounds, bounds[1:], bounds[2:]):
            if (len(cjk(piece_text(h, x, y))) < MIN_SPLIT_CJK
                    or len(cjk(piece_text(h, y, z))) < MIN_SPLIT_CJK):
                bad.add(where[(key, y)])
    return bad


def _coalesce_pieces(pieces):
    merged = []
    for k, a, b in pieces:
        if merged and merged[-1][0] == k and merged[-1][2] == a:
            merged[-1] = (k, merged[-1][1], b)
        else:
            merged.append((k, a, b))
    return merged


# ---------------------------------------------------------------- validation
def _word_pick_issues(words, dic, listed_words=None):
    """Validate raw model word picks [{w, entry, glosses}] -> (problems, parsed_rows).
    `parsed_rows` is a list of Dictionary.word rows for reading-mismatch checks."""
    problems, rows = [], []
    for x in words:
        w = x["w"]
        cands = dic.candidates(w)
        e_raw = x["entry"].strip().upper()
        if e_raw == "NAME":
            rows.append(dic.word(w, NAME_ENTRY, []))
            continue
        if not cands:
            if dic.glued(w) and w not in dic.names:
                problems.append(
                    f"{w}: not a dictionary word; split it into dictionary words "
                    '(their entries are listed below), or give entry "NAME" if it\'s a name '
                    "(a person, brand, place).")
            elif e_raw:
                problems.append(f'{w}: not in the dictionary, so entry must be "".')
            else:
                rows.append(dic.word(w, BLANK_ENTRY, []))
            continue

        last = LETTERS[len(cands) - 1]
        if not e_raw:
            listed = listed_words is None or w in listed_words
            problems.append(
                f"{w}: no entry chosen. Pick the entry (A-{last}) and 1-2 glosses that fit here"
                + ("" if listed else " (its entries are listed below)")
                + '; if none fits, split it, use "NAME" for a brand/name, or keep "" '
                "if it isn't a word here.")
            continue
        idx, glosses = dic.parse_choice(e_raw, x["glosses"])
        if not (0 <= idx < len(cands)):
            problems.append(f"{w}: there is no entry {e_raw}; its entries are A-{last}.")
            continue
        n_gl = len(cands[idx][1])
        raw_gl = x["glosses"]
        if not raw_gl or any(not 1 <= k <= n_gl for k in raw_gl):
            problems.append(f"{w}: entry {e_raw} has glosses 1-{n_gl}; you gave {raw_gl}.")
            continue
        if len(raw_gl) > MAX_PICKED_GLOSSES:
            problems.append(
                f"{w}: picked {len(raw_gl)} glosses; pick only the 1-2 senses that fit this card.")
            continue
        rows.append(dic.word(w, idx, glosses))
    return problems, rows


def pick_problems(w, result, dic, require_pinyin=True):
    """Problems in a raw model answer for window `w`, as human-readable lines
    to send back in a single re-ask. [] if the answer checks out."""
    got = result.get("cards") or []
    sources = [(cue_key(c), c["hanzi"]) for c in w]
    if not got or map_pieces(sources, [c["hanzi"] for c in got]) is None:
        return ["The cards' hanzi must be the window's text, in order and unchanged "
                "(only punctuation may differ)."]
    listed = {y["word"] for c in w for y in c.get("words", [])}
    out = []
    for n, g in enumerate(got, 1):
        hanzi = g["hanzi"]
        english = g.get("english", "").strip()
        py = fullwidth(g.get("pinyin", "").strip())
        if "|" in hanzi or "|" in english:
            out.append(
                f"Card {n}: contains '|', a speaker-turn separator. Split speakers onto "
                "separate cards or remove the stray '|'.")
        if not english:
            out.append(f"Card {n}: english must not be empty.")
        if require_pinyin:
            if not py:
                out.append(f"Card {n}: pinyin must not be empty.")
            elif not pinyin_fits(hanzi, py):
                out.append(f"Card {n}: pinyin {py!r} doesn't read the hanzi syllable by syllable.")
        ws = [x for x in g.get("words", []) if CJK_RE.search(x["w"])]
        if "".join(x["w"] for x in ws) != cjk(hanzi):
            out.append(f"Card {n}: the words must spell the card's hanzi, in order.")
            continue
        wprobs, rows = _word_pick_issues(ws, dic, listed)
        out.extend(wprobs)
        card_py = py or (" ".join(c.get("pinyin", "") for c in w) if len(got) == 1 else "")
        if not wprobs and card_py and pinyin_fits(hanzi, card_py):
            for ch, card_s, entry_s in reading_mismatches(card_py, rows):
                out.append(
                    f"Card {n} ({ch}): the card's pinyin reads {card_s}, but the entry you "
                    f"chose reads {entry_s}. Pick the matching entry or fix the card's pinyin.")
    return out


def build_window_specs(w, result, dic, by_key, allow_blank_entry=False):
    """Turn a raw cleanup.py model answer for window `w` into ([spec], [note]).
    Deterministic: called by finalize.py from raw answers stored in cleanup.json."""
    sources = [(cue_key(c), c["hanzi"]) for c in w]
    got = result.get("cards") or []
    pieces = map_pieces(sources, [c["hanzi"] for c in got]) if got else None
    notes, failed = [], ""
    if pieces is None:
        notes.append("text mismatch: window kept as is")
        failed = "the text model kept changing the text"
        got = [{"hanzi": c["hanzi"], "pinyin": c.get("pinyin", ""), "english": c.get("english", ""),
                "words": [], "needs_grammar": False, "grammar_focus": "", "flag": "",
                "flag_fields": []} for c in w]
        pieces = [[(cue_key(c), 0, len(significant(c["hanzi"])))] for c in w]

    # Undo splits that leave fewer than MIN_SPLIT_CJK characters on either side.
    while True:
        bad = short_cuts(pieces, by_key)
        if not bad:
            break
        i = min(bad)
        a, b = got[i], got[i + 1]
        got[i:i + 2] = [{
            "hanzi": a["hanzi"] + b["hanzi"],
            "pinyin": f"{a.get('pinyin', '')} {b.get('pinyin', '')}".strip(),
            "english": f"{a['english']} {b['english']}".strip(),
            "words": a.get("words", []) + b.get("words", []),
            "needs_grammar": a["needs_grammar"] or b["needs_grammar"],
            "grammar_focus": "; ".join(filter(None, (a["grammar_focus"], b["grammar_focus"]))),
            "flag": " ".join(filter(None, (a["flag"], b["flag"]))),
            "flag_fields": sorted(set(a["flag_fields"]) | set(b["flag_fields"])),
        }]
        pieces[i:i + 2] = [_coalesce_pieces(pieces[i] + pieces[i + 1])]
        notes.append("short cut undone")

    specs = []
    for g, p in zip(got, pieces):
        text = "".join(piece_text(by_key[k]["hanzi"], a, b) for k, a, b in p)
        cnotes, bad_picks = [], []
        ws = [[x["w"], *dic.parse_choice(x["entry"], x["glosses"])]
              for x in g.get("words", []) if CJK_RE.search(x["w"])]
        if "".join(x[0] for x in ws) != cjk(text):
            if g.get("words"):
                cnotes.append("words don't spell the card: default split")
                bad_picks.append("words don't spell the card")
            ws = [[t, *dic.default(t)] for t in dic.segment(text)]
        else:
            for word, e, gl in ws:
                if e == NAME_ENTRY or word in dic.names:
                    continue
                cands = dic.candidates(word)
                if cands:
                    if e == BLANK_ENTRY and allow_blank_entry:
                        continue
                    valid = (0 <= e < len(cands) and bool(gl)
                             and len(gl) <= MAX_PICKED_GLOSSES
                             and all(0 <= k < len(cands[e][1]) for k in gl))
                    if not valid:
                        bad_picks.append(f"no valid dictionary pick for {word}")
                elif e == INVALID_ENTRY or e >= 0:
                    bad_picks.append(f"invalid entry for unlisted word {word}")
                elif dic.glued(word):
                    bad_picks.append(f"{word} isn't a dictionary word")

        english = g.get("english", "").strip()
        if not english:
            english = " ".join(by_key[k].get("english", "") for k, _, _ in p).strip()
            cnotes.append("no English returned")
        py = fullwidth(g.get("pinyin", "").strip())
        specs.append({
            "pieces": [list(x) for x in p],
            "pinyin": py,
            "english": english,
            "words": ws,
            "needs_grammar": bool(g.get("needs_grammar")),
            "grammar_focus": g.get("grammar_focus", "").strip(),
            "flag": "; ".join(filter(None, [g.get("flag", "").strip(), *bad_picks])),
            "flag_fields": sorted({f for f in g.get("flag_fields", []) if f in FLAG_FIELDS}
                                  | ({"words"} if bad_picks else set())),
            "notes": cnotes,
            **({"failed": failed} if failed else {}),
        })
    return specs, notes
