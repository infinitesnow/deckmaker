# Proposal: six fixes before the full v2 run

Date: 2026-12-05. Status: **proposed, not applied.**

These fixes come from the blind comparison in [2026-12-05-v2-vs-v1-report.md](2026-12-05-v2-vs-v1-report.md). That comparison found v2 much better than v1: 194 of 215 pairs, with 119 errors against 733. Most of v2's remaining errors fall into the groups below.

Each fix keeps the pipeline's rules:
- models decide;
- code only checks the results and re-asks, in batches;
- every card checks out or is dropped.

After applying the fixes, re-run the same 395-card sample through the whole pipeline (under $1). Then re-run the blind judges and the review, and compare with the first round. A full-deck run happens only after you've signed off on that.

## 1. Merged cards: length and speaker turns

**Problem:**
- About 25 errors were merged cards too long to study: whole anecdotes, or 4 run-on clauses with little punctuation.
- 5 of the 15 longest cards were judged too long.
- 8 errors were another speaker's reply joined onto a card (a question plus 是的 or 对).

**Change:** the text prompt (cleanup.py SYSTEM) gets a sentence-boundary guideline:
- end a card where a sentence ends, and split at clause openers like 所以 and 但是 when both parts stand alone;
- use about 40 characters as a guide, going longer only when the sentence truly can't be split;
- never join two speakers' turns, and keep a short reply (对, 是的, 可以啊) on its own card or with its own speaker.

PROMPT_VERSION goes up, so every window is re-sent on the next full run.

**Open question:** keep this a guideline, as decided earlier ("no hard cap, long cards that make sense beat short ones that don't"), or add a hard cap that code enforces with a re-ask?

## 2. Check for joined speakers in code

**Problem:** some cards carry the source's speaker-turn marker, for example "对|我！" and "…|对".

**Change:**
- `pick_problems` treats "|" in a card's hanzi or English as a problem, so it's re-asked.
- Finalize `problems()` fails any card still containing it.

## 3. Audio check: punctuation and reasons

**Problem:** Gemini added a full stop in "就是也会帮忙啊", which turned the statement "I do help" into a question. Its stated reason was only "ok", and the English and grammar note followed the wrong reading. An earlier edit also cut a card off at 只是因为.

**Change:** the audio_check SYSTEM prompt:
- leaves punctuation alone unless the audio clearly calls for a different break, such as a clear pause or a question intonation;
- asks for a concrete reason for every change (what was heard against what was written);
- moves no words across a card's edges.

Code side: a change with an empty or one-word reason is not applied. The card fails as "audio change without a reason".

## 4. Grammar notes: target and style

**Problem:** 51 notes were good, 18 ok, 2 bad. One note called the 是 in 是为了 emphatic; it's the ordinary "to be". Other notes:
- miss the key construction (才知道, 既然, 说起…来);
- mention "the breakdown", which the learner never sees;
- repeat across neighbouring cards (烫到 three times);
- use loose terms (a degree complement called a "result complement").

**Change:** the grammar.py SYSTEM prompt:
- explains the construction a learner couldn't work out from the word glosses, and nothing else;
- never mentions the breakdown, the glosses or the card;
- doesn't repeat what the previous card's note already explains (the prompt gets the previous card's note);
- names a grammar term only when sure of it, otherwise just explains.

## 5. Pinyin line written by the model

**Problem:** about 15 errors are in the card's pinyin line. Syllables run together (huìliáo, dōuhuì), neutral syllables carry full tones (shíhòu, dōngxī, bà bà), names lack capitals, and 40 is read as sìlíng. This line comes straight from the original subtitles or pypinyin, so no model ever writes it.

**Change:** Haiku returns the card's pinyin line too, spaced by word, with neutral tones and capitalised names, and numbers read as spoken.

Code checks it:
- it fits the hanzi (`pinyin_fits`);
- it agrees with the chosen entries' readings.

It is re-asked otherwise. Gemini's pinyin corrections still override it.

## 6. Glosses: only what fits this card

**Problem:** 的 and a few other words show a long list of dictionary senses (7 errors), and some pick the wrong sense in context: 油管 "oil pipe" (it's YouTube), 有用一些精华 as "useful".

**Change:**
- the prompt says to pick the one or two senses that fit this card;
- `pick_problems` re-asks when more than 3 glosses are picked;
- the words instruction says to split a word whose dictionary sense doesn't fit the sentence (有用 → 有 + 用 when it means "do use"), and to use entry "NAME" for a brand or slang name the dictionary doesn't have (油管 → YouTube).

## Cost of the re-test

The same sample through the whole pipeline costs under $1, and four judge agents run again. Nothing touches the full deck.
