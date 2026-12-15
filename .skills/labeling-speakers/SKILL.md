---
name: labeling-speakers
description: Makes each person keep one speaker label for the whole recording and maps labels to real names. Use when the checks report unverified speaker seams, when the number of speakers changes between sections, or when the user supplied speaker names that the transcript does not use.
metadata:
  kind: review
  version: "1.0.0"
---
# Labeling speakers

Long recordings are transcribed in sections. Sections transcribed without
shared context number their speakers independently, so "Speaker 1" before a
seam may be "Speaker 2" after it. The automatic checks list these seams.

## Settle each seam

1. Read the lines on both sides of the seam with `read_transcript`.
2. Often the text settles it: the person asking questions stays the person
   asking questions; someone addressed by name answers next. If the text makes
   the mapping obvious, you still need to confirm it once by ear.
3. `listen` to a clip that spans the seam, about 30 to 40 seconds on each
   side, and ask a direct question:
   `Before 34:10 the interviewer is labeled Speaker 1. After 34:10, which label is the same voice: Speaker 1 or Speaker 2?`
   Listening across a seam is what marks it as checked.
4. If the labels are swapped, fix every section after the seam in one call:
   `rename_speaker` with `from_span_id` set to the first section after the
   seam. To swap two labels, rename the first to a temporary label, the second
   to the first, then the temporary label to the second.
5. Work through seams from the start of the recording to the end, so each fix
   builds on labels that are already right.

## Names

- Use a real name only when the user supplied it or the person is clearly
  named in the recording ("Thanks, Maria" followed by her answer).
- Apply a name with `rename_speaker` over the whole recording, not line by line.
- Never guess a name from the topic or the voice.

## Other speaker problems

- **A section has more speakers than the rest:** one person was probably split
  in two. Listen to a line from each label and merge them with `rename_speaker`.
- **One line contains two people's words:** split it by editing the line and
  adding the second part with `insert_line`.
- **Still unsure who is who:** leave the labels and call `flag_for_review`.
  Swapped speakers are worse than labels a person has to check.
