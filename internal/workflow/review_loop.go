package workflow

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/cyanxxy/transcription-agent-go/internal/gemini"
	"github.com/cyanxxy/transcription-agent-go/internal/models"
)

const (
	maxCallsPerTurn = 16
	// The whole transcript is included in the briefing up to this size; the
	// agent reads longer ones section by section.
	maxBriefingTranscriptChars = 60_000
)

const reviewSystemInstruction = `You are the review agent of an audio transcription service. A first transcript of a recording already exists. Your job is to find its mistakes, fix the ones you can prove, and then call finish.

HOW YOU WORK
You act only through your tools, and you decide what to do next. A typical review: read the transcript and the automatic checks, pick the places most likely to be wrong, gather evidence there, correct what the evidence shows, and finish. Call several tools in one turn when they do not depend on each other.

WHAT COUNTS AS EVIDENCE
You cannot hear the recording by yourself. There are exactly two ways to learn what was said:
- listen: hear a short clip and get an answer to your question. Use it for specific doubts such as a word, a name, a number, or who is speaking.
- transcribe_span: have another model transcribe a section again. Where two independent transcripts agree, the wording is probably right; where they differ, one of them is wrong and listening will tell you which.
Never change wording because it merely looks odd to you. Speech is often ungrammatical, and a "fix" without evidence replaces the speaker's words with yours. Wording you change without having listened there, and without a transcript that supports it, is reported to the user as unverified.

WHERE TO LOOK
Your budget is small compared with the recording, so spend it where errors are likely and matter:
- places the automatic checks point at: timestamp problems, repeated lines, long gaps, low-confidence lines, sections with no transcript;
- unverified speaker seams, where the same person may carry different labels on each side;
- names, technical terms, numbers, dates and anything from the user's context;
- wording that makes no sense in context, which often means a misheard word;
- sections where a second opinion disagrees with the current text.
Do not spend budget re-checking text that reads coherently and that nothing calls into doubt.

HOW TO CHANGE THE TRANSCRIPT
- Change as little as needed. Correct the wrong words and leave everything else exactly as spoken, including filler words and incomplete sentences.
- Never summarize, paraphrase, translate, or improve style.
- If something cannot be made out even after listening, write [inaudible] for that part rather than guessing.
- If you cannot resolve a doubt, call flag_for_review and say what you tried. A flagged doubt is better than a confident mistake.
- Keep one label per person for the whole recording. Use names only when the user supplied them or a speaker is clearly named in the recording.

SKILLS
Skills are written procedures for particular situations. The catalog in your briefing gives each skill's name and when to use it. Load a skill with load_skill before working on a problem it covers, and follow it.

FINISHING
Each tool result shows your remaining budget. When the transcript is as correct as that budget allows, call finish with a short summary of what you checked, what you changed and what is still uncertain. Always end with finish. Everything you changed is already saved, so finishing early loses nothing.`

func (s *reviewSession) briefing() string {
	s.ws.mu.Lock()
	defer s.ws.mu.Unlock()
	parts := []string{fmt.Sprintf(
		"RECORDING\nLength: %s (%.0f seconds). It was transcribed in %d section(s) by %s.",
		models.FormatTimestamp(s.duration), s.duration, len(s.ws.spans), s.deps.ModelName,
	)}
	if userContext := strings.TrimSpace(s.customPrompt); userContext != "" {
		parts = append(parts, "CONTEXT FROM THE USER\n"+userContext)
	}
	if len(s.speakerNames) > 0 {
		parts = append(parts, "KNOWN SPEAKERS\n"+strings.Join(s.speakerNames, ", "))
	}
	if catalog := skillCatalog(s.reg); catalog != "" {
		parts = append(parts, "SKILL CATALOG\n"+catalog)
	}
	modelNames := make([]string, 0, len(s.models))
	for _, spec := range s.models {
		modelNames = append(modelNames, spec.ModelName)
	}
	parts = append(parts, "MODELS FOR SECOND OPINIONS\n"+strings.Join(modelNames, ", "))
	parts = append(parts, "BUDGET\n"+s.budgetLine())
	parts = append(parts, "AUTOMATIC CHECKS\n"+compactJSON(s.inspectLocked()))

	lines := s.ws.allLinesLocked()
	transcript := renderLines(lines)
	if len(transcript) <= maxBriefingTranscriptChars {
		parts = append(parts, "CURRENT TRANSCRIPT\n"+transcript)
	} else {
		parts = append(parts, fmt.Sprintf(
			"CURRENT TRANSCRIPT\nIt has %d lines, too many to show at once. Read it section by section with read_transcript.", len(lines),
		))
	}
	return strings.Join(parts, "\n\n")
}

func (s *reviewSession) budgetLine() string {
	turns, listens, opinions := s.recorder.reviewBudgetLeft()
	return fmt.Sprintf("%d turn(s), %d listen(s) and %d second-opinion transcription(s) left.", turns, listens, opinions)
}

// run lets the review model work on the transcript until it finishes or a
// budget runs out. It never returns an error: whatever stops the loop, the
// workspace keeps every change made so far and the outcome says why it ended.
func (s *reviewSession) run(ctx context.Context, progress ProgressFn) models.AgentOutcome {
	tools := s.tools()
	declared := make([]gemini.InteractionTool, len(tools))
	byName := make(map[string]reviewTool, len(tools))
	for i, tool := range tools {
		declared[i] = tool.spec
		byName[tool.spec.Name] = tool
	}
	history := []gemini.InteractionStep{{
		Type:    "user_input",
		Content: []gemini.InteractionContent{{Type: "text", Text: s.briefing()}},
	}}
	model := s.deps.JudgeModelName
	store := false
	stop := ""
	maxTurns := max(1, s.recorder.maxAgentTurns())
	for turn := 1; stop == "" && !s.isFinished(); turn++ {
		if ctx.Err() != nil {
			stop = "the time budget ran out"
			break
		}
		if !s.recorder.consumeTurn() {
			stop = "the turn budget ran out"
			break
		}
		if progress != nil {
			progress(fmt.Sprintf("Reviewing transcript, step %d...", turn), 0.65+0.23*min(1, float64(turn)/float64(maxTurns)))
		}
		generation := &gemini.InteractionGenerationConfig{
			// Thinking counts toward this cap, and a turn that reaches it
			// ends "incomplete" with no tool call, so it is not lowered.
			MaxOutputTokens: s.deps.MaxOutputTokens,
			ThinkingLevel:   s.deps.JudgeThinkingLevel,
		}
		if left, _, _ := s.recorder.reviewBudgetLeft(); left == 0 && s.recorder != nil {
			// This is the last turn: the model must use it to finish, so the
			// review ends with its summary instead of being cut off.
			generation.ToolChoice = gemini.ToolChoiceOnly("finish")
		}
		callCtx, cancel := withCallTimeout(ctx, s.deps)
		resp, err := s.w.Client.CreateInteraction(callCtx, &gemini.InteractionRequest{
			Model:             model,
			Input:             append([]gemini.InteractionStep(nil), history...),
			Store:             &store,
			SystemInstruction: reviewSystemInstruction,
			ServiceTier:       s.deps.ServiceTier,
			Tools:             declared,
			GenerationConfig:  generation,
		})
		cancel()
		if err == nil {
			err = resp.ValidateStatus()
		}
		if err != nil {
			if ctx.Err() != nil {
				stop = "the time budget ran out"
			} else {
				stop = "the review model request failed: " + err.Error()
			}
			break
		}
		calls := resp.FunctionCalls()
		if len(calls) == 0 {
			// The model answered in prose instead of calling finish.
			if text := strings.TrimSpace(resp.Text()); text != "" {
				s.mu.Lock()
				s.finished, s.summary = true, text
				s.mu.Unlock()
			} else {
				stop = "the review model returned neither a tool call nor an answer"
			}
			break
		}
		history = append(history, resp.Steps...)
		results, toolErr := s.runCalls(ctx, calls, byName)
		if toolErr != nil {
			stop = toolErr.Error()
			break
		}
		history = append(history, results...)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	outcome := models.AgentOutcome{
		Finished: s.finished, StopReason: stop, Summary: s.summary,
		SkillsLoaded: append([]string(nil), s.skillsLoaded...),
	}
	if outcome.Finished {
		outcome.StopReason = "finished"
	}
	return outcome
}

func (s *reviewSession) isFinished() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.finished
}

// runCalls executes one turn's tool calls in the order the model gave them,
// because later calls may read what earlier ones changed. A tool that fails
// reports the failure to the model; only a canceled run stops the loop.
func (s *reviewSession) runCalls(ctx context.Context, calls []gemini.FunctionCall, tools map[string]reviewTool) ([]gemini.InteractionStep, error) {
	results := make([]gemini.InteractionStep, 0, len(calls))
	for index, call := range calls {
		if call.ID == "" {
			return nil, fmt.Errorf("the review model's call to %q had no call id", call.Name)
		}
		step := gemini.InteractionStep{Type: "function_result", Name: call.Name, CallID: call.ID}
		var value map[string]any
		var err error
		tool, known := tools[call.Name]
		switch {
		case !known:
			err = fmt.Errorf("there is no tool named %q", call.Name)
		case index >= maxCallsPerTurn:
			err = fmt.Errorf("too many tool calls in one turn; at most %d are run", maxCallsPerTurn)
		case !s.recorder.consumeToolCall():
			err = errors.New("the tool-call budget is used up; call finish")
		default:
			s.countTool(call.Name)
			value, err = tool.run(ctx, call.Args)
		}
		if ctx.Err() != nil {
			return nil, errors.New("the time budget ran out")
		}
		if err != nil {
			step.IsError = true
			value = map[string]any{"error": truncateText(err.Error(), 600)}
		}
		if value == nil {
			value = map[string]any{}
		}
		if index == len(calls)-1 {
			value["budget"] = s.budgetLine()
		}
		step.Result = value
		results = append(results, step)
	}
	return results, nil
}

func truncateText(text string, limit int) string {
	if len(text) <= limit {
		return text
	}
	return text[:limit] + "…"
}
