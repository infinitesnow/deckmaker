---
name: misc-flashcards
description: >-
  Turn tutoring notes/screenshots, social media sentences, or confusable
  character/word sets into Reading flashcards (vocab, sentence, and comparison
  cards) mixed in the cumulative Misc Anki deck (misc/cards.json ->
  out/decks/misc.apkg). Use when given tutoring notes/images, Chinese social
  media posts/sentences, or lists of confusable Chinese characters/words.
---

# Misc Mandarin Flashcards (Vocab, Sentences & Comparisons)

Turn tutoring notes/screenshots, random social media/news sentences, and confusable character/word sets into mixed Reading Anki cards, stored cumulatively in `misc/cards.json` and exported to `out/decks/misc.apkg` (single flat deck `Misc` mixing `VOCAB_READ_MODEL`, `EBOOK_MODEL`, and `COMPARE_MODEL` in [src/decks.py](../../../src/decks.py)).

All dictionary lookups, HSK 3.0 badges, pinyin/breakdown validation, duplicate checks, and `.apkg` packaging go through [src/misc_deck.py](../../../src/misc_deck.py) and the shared modules in `src/`. Never write a parallel `genanki` or dictionary implementation.

## Card Types

Every entry in `misc/cards.json` (and batch JSON) has a `kind`:

1. **`vocab`** (`VOCAB_READ_MODEL`, default if omitted): multi-example word card for a specific word/phrase (`target` + 3 example sentences, pinyin, definition, HSK badge, optional `note`, collapsible breakdowns).
2. **`sentence`** (`EBOOK_MODEL`): standalone Reading card for a punchy/natural sentence from social media, news, or a lesson where the whole phrasing is worth reading as a unit (front: Chinese sentence; back: pinyin, English, optional slang/context `note`, word-by-word HSK breakdown, optional `grammar`, source).
3. **`comparison`** (`COMPARE_MODEL`): side-by-side discrimination card for confusable characters or words (front: bare items as chips, e.g. `孤 · 抓 · 瓜 · 爬` or `赚 · 撞` so recognition is tested without spoilers; back: distinction rule `note`, table with Hanzi / Pinyin / Radical or Cue / Meaning + anchor words, and optional contrasting examples).

## Workflow

### 1. Read and classify the input

Input may be:
- **A tutoring screenshot**: open with `read_file` using `ImageOptions: {"MediaResolution": "high"}`. Extract the full Chinese text verbatim and every highlighted span paired with its sentence. Flag ambiguous highlight boundaries in Step 4; treat `/`-separated highlights as separate words; merge repeated highlights.
- **Pasted tutoring notes or raw word+quote notes**: separate vocab items, standalone quoted sentences, and character/word comparison groups (e.g. shared radicals/phonetics, near-synonyms, semantic contrasts).
- **Social media screenshots or pasted posts** (Xiaohongshu, Weibo, Douyin, X, news, etc.): strip UI chrome, usernames, hashtags, and timestamps unless part of the sentence. Decide whether each item should be a `sentence` card (learn the whole post/quote), a `vocab` card (drill a specific word/slang term with 3 examples using the post as Example 1), or both.
- **Confusable character/word lists** (e.g. `孤抓瓜爬`, `米来夫未无先失生`, `社区/社会`): group into `comparison` cards (split very large unrelated lists only if the user asks; otherwise keep the user's confusable set together since the card grid wraps cleanly).

### 2. Clean the sentences

Context for tutoring screenshots/notes: the base text is often a learner-tutor draft, and a parenthesized/bracketed version `(...)` / `（...）` following a phrase is usually the **tutor's more natural rewrite**.

Clean each sentence using these rules:
- **Parenthesized tutor rewrites**: Prefer the tutor's more natural parenthesized rewrite and drop the less natural original draft — **unless** the highlighted word only appears in the original draft. In that case, keep the original draft for Example 1 (with clear typo/grammar fixes only) and mention the tutor's more natural phrasing in `note` (and flag it in Step 4).
- **Inline English glosses / meta-commentary** (e.g. `警方（police）今天在追捕（chase）...` or `*...*`): strip inline English glosses and markup cleanly.
- **Corrupted/ASR-garbled quotes**: if a quote has a clear OCR/ASR error or ungrammatical truncation (e.g. trailing `...` or wrong homophone), flag it explicitly in Step 4 and either fix it transparently or use a clean natural sentence for Example 1.
- **Light fixes only** for social media & natural quotes: preserve colloquial/spoken/Taiwanese Mandarin phrasing and internet slang — do not over-standardize authentic voice; explain regional usage or slang in `note`.
- **Record every change** (`original → cleaned`) for Step 4.
- **Hard requirement**: For `vocab` cards, `target` must appear verbatim in every example.

### 3. Look up, draft cards, and annotate

#### 3a. Look up candidate words and check duplicates

Run:

```bash
.venv/bin/python src/misc_deck.py lookup <word1> <word2> ... --json
```

This checks every word against `misc/cards.json` (both existing `vocab` cards and `comparison` membership) and `Dictionary` ([src/dictionary.py](../../../src/dictionary.py)) for CC-CEDICT entries and official HSK 3.0 levels.

**HSK level routing (vocab vs. sentence cards)**:
- **HSK 1–6 words**: create dedicated multi-example `vocab` cards.
- **HSK 7–9 & Non-HSK words**: by default, do **not** create standalone `vocab` cards — make sure the sentence containing them is kept as a `sentence` card instead, **unless** the user explicitly states they care about that word as a vocab card.
- Always list any HSK 7–9 / Non-HSK words deferred to sentence cards in Step 4 so the user can double-check and opt specific ones back into `vocab` cards.

**Handling non-CEDICT composites & usage examples** (for `vocab` cards):
- If a highlighted span is **not** a standalone CC-CEDICT headword and is a transparent composite of dictionary words (e.g., `社区教堂` = `社区` + `教堂`), decompose it into its learnable CC-CEDICT component words rather than creating a composite card — skip basic glue/already-known words, deduplicate, and list the split in Step 4.
- Integrate collocations and measure-word examples into the core word's `note` / examples rather than creating extra cards.
- Keep a non-CEDICT span as its own card (with `"ai_gloss": true`) when it is genuinely idiomatic, regional, or internet slang (e.g. `金光党`, `连拖带拉`).

#### 3b. Draft each card kind

- **`vocab`**:
  - `target`, `target_entry` & `target_glosses` (or `target_entry: ""`, `target_gloss`, `"ai_gloss": true`), optional `target_pinyin`.
  - `examples`: 3 sentences containing `target` verbatim — Example 1 from the notes/post (shortened to a complete self-contained clause if > ~25–30 CJK chars), Examples 2–3 new natural everyday Mandarin sentences (~10–25 CJK chars).
  - `note` (optional): register, collocation, Taiwanese vs Mainland usage, or tutor's alternative phrasing.
- **`sentence`**:
  - `hanzi`, `pinyin`, `english`, `words`, optional `grammar`, optional `note` (great for internet slang, regional expressions, cultural context, or idioms not captured by literal word glosses), `source` (e.g. `2026-12-30`, `xiaohongshu`, `weibo`, `news`).
- **`comparison`**:
  - `items`: 2+ objects, each with:
    - `text`: bare character or word shown on the front (keep bare so recognition isn't spoiled by compound context).
    - `entry` & `glosses` (CC-CEDICT, for pinyin validation) and concise `gloss` (optional override when CC-CEDICT is verbose).
    - `cue`: short distinguishing hook — radical/component (e.g. `扌 hand`, `贝 money`, `子+瓜`) or semantic contrast (e.g. `w/ shops` vs `w/ cars`).
    - `anchors`: 1–2 common compound words (e.g. `["抢手", "抢先"]`, `["孤独", "孤单"]`) — especially helpful for single-character visual comparisons.
  - `note`: concise top-level distinction rule / mnemonic shown at the top of the back.
  - `examples` (optional): 0–4 short contrasting sentences. Great for 2–4 item meaning/usage comparisons (`赚/撞`, `街/路`, `社区/社会`); usually omit for pure visual-recognition 6–8 char drills (`米来夫未无先失生`) so the back stays crisp and scannable.

#### 3c. Inspect all draft sentences

Write all draft sentences (across `vocab` examples, `sentence` cards, and `comparison` examples) to a temporary scratch file under `<appDataDir>/brain/<conversation-id>/scratch/` and run:

```bash
.venv/bin/python src/misc_deck.py inspect <draft_sentences.json>
```

This returns `prefetch_pinyin`, jieba splits, `Dictionary.describe` for every word and glued subword, and `known_grammar`.

#### 3d. Annotate every sentence

Using the `inspect` output, fill in:
- `hanzi`: normalized simplified Chinese with full-width punctuation (`，。？！`).
- `pinyin`: start from `prefetch_pinyin`; fix polyphones, spoken numbers, neutral tones, and proper-name capitalization so it matches every character and chosen dictionary entry.
- `english`: natural English translation.
- `words`: `[{"w": "...", "entry": "A".."F"|"NAME"|"", "glosses": [1, ...]}]` spelling every CJK character in exact order. Split glued non-dictionary compounds (including internet slang or regional terms not in CC-CEDICT) into dictionary subwords and explain the idiomatic/slang meaning in `note`.
- `grammar`: terse 0–3 line plain-text grammar note **only** when an intermediate learner (~3000 words, knowing `known_grammar`) would struggle with the structure. Leave `""` otherwise.

#### 3e. Dry-run validation

Write the complete batch JSON (`{"source": "<YYYY-MM-DD or source label>", "entries": [...]}`) to a scratch file and validate before asking the user:

```bash
.venv/bin/python src/misc_deck.py add <batch.json> --dry-run
```

Fix all reported validation errors until `--dry-run` succeeds cleanly.

### 4. Confirm with the user

Before writing anything to `misc/cards.json` or `out/decks/misc.apkg`, show:
1. Summary tables grouped by card type:
   - **Comparison cards:** Items | Distinction Rule | Anchors / Examples | Status
   - **Sentence cards:** Hanzi | English | Note | Status
   - **Vocab cards:** Word | Pinyin | HSK | Definition | Example 1 | Status
2. Below the tables:
   - **Deferred HSK 7–9 / Non-HSK words**: list all higher-level or Non-HSK words kept only in `sentence` cards (not made into `vocab` cards), so the user can double-check and opt any of them in.
   - **Text cleanups / flags**: every `original → cleaned` change, plus any garbled/truncated quotes needing confirmation.
   - **Uncertain highlights / Composite splits / AI-written definitions** (if any).
   - **Existing duplicates**: cards already in `misc/cards.json` (skipped by default unless the user asks to update them).
   - **Examples 2–3 and Notes** preview for new vocab cards.

Wait for explicit user approval before continuing to Step 5.

### 5. Save cards and rebuild the deck

Apply any edits requested by the user (re-running `--dry-run` if the batch changed), then run:

```bash
.venv/bin/python src/misc_deck.py add <batch.json> --source "<YYYY-MM-DD or source label>"
```

- By default, duplicate cards already in `misc/cards.json` are skipped.
- Pass `--update <key1> <key2>` (or `--update-all`) only when the user asks to overwrite existing cards.

This atomically updates `misc/cards.json` and rebuilds `out/decks/misc.apkg` (`Misc` deck mixing `VOCAB_READ_MODEL`, `EBOOK_MODEL`, and `COMPARE_MODEL` with stable GUIDs).

Finish by reporting:
- Cards added, updated, and skipped (broken down by vocab / sentence / comparison)
- Total cards now in `misc/cards.json`
- Output deck path: `out/decks/misc.apkg` (clickable link)

## Batch JSON schema reference

```json
{
  "source": "2026-12-30",
  "entries": [
    {
      "kind": "vocab",
      "target": "顺便",
      "target_pinyin": "shùnbiàn",
      "target_entry": "A",
      "target_glosses": [1, 2],
      "note": "Usually placed before a verb to mean doing something along the way.",
      "examples": [
        {
          "hanzi": "你去超市的时候，顺便帮我买瓶牛奶吧。",
          "pinyin": "Nǐ qù chāoshì de shíhou，shùnbiàn bāng wǒ mǎi píng niúnǎi ba。",
          "english": "When you go to the supermarket, grab me a bottle of milk while you're at it.",
          "words": [{"w": "你", "entry": "A", "glosses": [1]}],
          "grammar": ""
        }
      ]
    },
    {
      "kind": "sentence",
      "hanzi": "警方今天侦破了一个麻将的诈赌集团。",
      "pinyin": "Jǐngfāng jīntiān zhēnpò le yí ge májiàng de zhàdǔ jítuán。",
      "english": "Police busted a mahjong cheating ring today.",
      "note": "诈赌 (zhàdǔ) = gambling fraud / rigged gambling (common in Taiwanese news).",
      "words": [{"w": "警方", "entry": "A", "glosses": [1]}],
      "grammar": "",
      "source": "2026-12-30"
    },
    {
      "kind": "comparison",
      "note": "贝 (money) vs 提手旁 扌 (hand/impact)",
      "items": [
        {"text": "赚", "entry": "A", "glosses": [1], "gloss": "earn; make money", "cue": "贝 money", "anchors": ["赚钱"]},
        {"text": "撞", "entry": "A", "glosses": [1], "gloss": "crash into; bump", "cue": "扌 hand", "anchors": ["撞车", "撞伤"]}
      ],
      "examples": []
    }
  ]
}
```
