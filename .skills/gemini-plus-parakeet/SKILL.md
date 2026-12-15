---
name: gemini-plus-parakeet
description: Makes a Parakeet ASR transcript available to the review agent as a second opinion beside the primary Gemini model. Use when word-level timestamp precision matters or Gemini timestamps alone are unreliable.
compatibility: Requires an external Parakeet sidecar (TRANSCRIBER_PARAKEET_CMD); without one, Parakeet second opinions report that they are unavailable.
metadata:
  kind: strategy
  strategies: gemini_plus_parakeet
  candidate_plan: "gemini|@auto|@model; parakeet|parakeet_audio|@parakeet"
  version: "1.0.0"
---
# Gemini + Parakeet Strategy

The primary Gemini model writes the first transcript. The review agent can ask
Parakeet to transcribe a section again as an independent second opinion, and
Parakeet aligns timestamps after the review where Gemini's drift. If no
Parakeet sidecar is configured, a Parakeet second opinion reports that it is
unavailable and the review continues without it.
