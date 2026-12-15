---
name: reviewing-transcripts
description: A step-by-step procedure for reviewing a whole transcript within a limited budget, from first read to finish. Use at the start of a review when the recording is longer than a few minutes or you are unsure where to begin.
metadata:
  kind: review
  version: "2.0.0"
---
# Reviewing a transcript

Work in this order. Each step tells you where the next one should look, so the
budget goes to the places most likely to be wrong.

1. **Read first.** Read the whole transcript if it fits, otherwise the first
   and last sections and a few from the middle. Note who is speaking, what the
   recording is about, and every name, term and number that matters.
2. **Read the automatic checks.** Sections with no transcript, timestamp
   problems, repeated lines, long gaps, low-confidence lines and unverified
   speaker seams are the cheapest leads you will get.
3. **Fix speaker labels before wording.** If there are unverified speaker
   seams, load `labeling-speakers` and settle them. A wrong label affects
   every line after it; a wrong word affects one line.
4. **Get second opinions where it pays.** Ask for another transcript of the
   sections that carry the most names, terms and numbers, and of any section
   that reads badly. Ask for several sections in one call.
5. **Settle the differences.** For each place the transcripts differ, decide
   whether it matters. If it does, load `resolving-disagreements`.
6. **Flag what is left.** Anything you doubt but could not check goes to
   `flag_for_review` with what you tried.
7. **Finish** while you still have a turn left.

## What not to do

- Do not re-transcribe every section. Agreement between two models on easy
  speech tells you nothing new.
- Do not rewrite a section to make it read better. Faithful and awkward beats
  fluent and wrong.
- Do not spend several listens on one unclear word. One listen, then
  `[inaudible]` or a flag.
