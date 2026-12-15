---
name: single-gemini
description: Transcribes with the primary Gemini model only; second opinions come from the review model itself. Use as the lowest-cost strategy when one strong model pass is usually sufficient.
metadata:
  kind: strategy
  strategies: single_gemini
  candidate_plan: "gemini|@auto|@model"
  version: "1.0.0"
---
# Single Gemini Strategy

The configured primary Gemini model writes the transcript. No other
transcription model is added; when the review agent wants a second opinion on
a section, it uses the review model.
