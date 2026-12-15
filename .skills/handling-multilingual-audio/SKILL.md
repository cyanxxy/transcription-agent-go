---
name: handling-multilingual-audio
description: Guidance for recordings where more than one language is spoken, or where speakers switch language mid-sentence, including names and loanwords. Use when the transcript mixes languages, when a passage looks translated or garbled, or when the user's language hints name more than one language.
metadata:
  kind: review
  version: "1.0.0"
---
# Multilingual audio

The transcript must show each sentence in the language it was spoken in.
Models make three typical mistakes here.

## Translation instead of transcription

A model set to one language sometimes translates speech in another. Signs:
a passage reads unusually smoothly, loses its fillers, or is in a different
language from the lines around it while the conversation suggests otherwise.

- Ask for a second opinion on that section, then `listen` and ask:
  `Which language is spoken between 08:10 and 08:30, and what exactly is said in that language?`
- Replace translated text with the words as spoken. Never translate, in
  either direction.

## Words forced into the wrong language

A word from language B inside a sentence in language A is often written as a
similar-sounding word in A, producing a sentence that makes no sense.

- Suspect this when one odd word sits in an otherwise clear sentence,
  especially near names, job titles, institutions and technical terms.
- Listen with a question that names both options:
  `At 14:02, is the word the Dutch "verzet" or the English "resent"?`
- Write the word in its own language and spelling. Do not add a translation
  in brackets.

## Names and places

Names keep their original spelling whatever language surrounds them. If the
user supplied names or terms, prefer those spellings. A name you could not
confirm by ear or from the user's context goes to `flag_for_review`.

## Formatting

- Do not label lines with a language tag unless the user asked for it.
- Keep one speaker label per person across language switches; a change of
  language is not a change of speaker.
- Punctuate each sentence by the rules of the language it is in.
