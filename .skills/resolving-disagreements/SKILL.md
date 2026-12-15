---
name: resolving-disagreements
description: Decides what to do where two transcripts of the same audio differ, or where a word looks misheard. Covers when to listen, how to ask the question, when to prefer which wording, and when to write [inaudible] or flag. Use whenever transcribe_span reports differences or you doubt a specific word, name or number.
metadata:
  kind: review
  version: "1.0.0"
---
# Resolving disagreements

A difference between two transcripts means at least one model misheard. You do
not know which until you check.

## Decide whether the difference matters

Leave these alone; they are not worth a listen:
- punctuation, capitalization, spelling variants of the same word;
- filler words (`uh`, `um`, `you know`) present in one and not the other;
- contractions (`it is` / `it's`) and numbers written differently (`15` / `fifteen`).

Check these:
- different words with different meaning (`affect` / `effect`, `can` / `can't`);
- names of people, places, products and organizations;
- numbers, amounts, dates and units;
- a phrase one transcript has and the other lacks entirely;
- different speakers for the same words.

## Listen well

- Cut the clip tightly: about 5 seconds before the doubtful words to 5 seconds
  after. A short clip gets a more precise answer than a long one.
- Ask one specific question and offer the options, for example:
  `At about 12:31, does the speaker say "fifteen milligrams" or "fifty milligrams"?`
- Several doubts close together can share one clip and one question.

## Act on the answer

- **The answer matches one transcript:** use that wording with `edit_lines`,
  or `adopt_candidate` if the other transcript is better across the section.
- **The answer gives a third wording:** use what was heard.
- **The answer says it is unclear:** keep the more cautious wording, or write
  `[inaudible]` for just the unclear words, and call `flag_for_review`.
- **Out of listens:** where both transcripts make sense, keep the current
  text and flag the line. Do not pick the one that merely sounds better.

Missing speech is different from wrong speech: if a second opinion contains a
sentence the current text lacks, confirm it by listening and then add it with
`insert_line`.
