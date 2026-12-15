---
name: dual-gemini
description: Makes a second Gemini model available to the review agent for second opinions, alongside the primary model. Use when accuracy matters more than latency or cost.
metadata:
  kind: strategy
  strategies: dual_gemini
  candidate_plan: "gemini|@auto|@model; gemini|@auto|@secondary-auto"
  version: "1.0.0"
---
# Dual Gemini Strategy

The primary model writes the first transcript. A complementary second model
(chosen automatically) is available to the review agent, which asks it to
transcribe a section again where it wants an independent opinion.
