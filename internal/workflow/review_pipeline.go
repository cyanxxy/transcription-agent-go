package workflow

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/cyanxxy/transcription-agent-go/internal/agents"
	"github.com/cyanxxy/transcription-agent-go/internal/audio"
	"github.com/cyanxxy/transcription-agent-go/internal/config"
	"github.com/cyanxxy/transcription-agent-go/internal/models"
	"github.com/cyanxxy/transcription-agent-go/internal/skills"
)

// reviewOutput is what a reviewed run hands back to Transcribe.
type reviewOutput struct {
	segments            []models.TranscriptSegment
	quality             models.TranscriptQuality
	timestampsCorrected bool
	chunkMetadata       []models.AudioChunkMetadata
	candidates          []models.TranscriptCandidate
	selectedIDs         []string
	notes               []string
	toolUsage           []models.JudgeToolUsage
	cleanupApplied      bool
}

func compactJSON(value any) string {
	data, err := json.Marshal(value)
	if err != nil {
		return "{}"
	}
	return string(data)
}

// softDeadline leaves a margin before the run's hard deadline. Work that can
// be cut short uses it, so the run still has time to return what it has.
func softDeadline(ctx context.Context) (context.Context, context.CancelFunc) {
	deadline, ok := ctx.Deadline()
	if !ok {
		return context.WithCancel(ctx)
	}
	margin := min(max(time.Until(deadline)/20, 15*time.Second), 2*time.Minute)
	return context.WithDeadline(ctx, deadline.Add(-margin))
}

// callTimeout bounds one model request in a reviewed run, so a connection
// that never answers costs minutes instead of the whole run. Flex requests
// may legitimately wait in a queue, so they are bounded only by the run.
func callTimeout(deps *config.TranscriptionDeps) time.Duration {
	if deps.ServiceTier == "flex" {
		return 0
	}
	return 8 * time.Minute
}

func withCallTimeout(ctx context.Context, deps *config.TranscriptionDeps) (context.Context, context.CancelFunc) {
	if limit := callTimeout(deps); limit > 0 {
		return context.WithTimeout(ctx, limit)
	}
	return context.WithCancel(ctx)
}

// reviewModels lists the models the agent may ask for a second opinion: the
// run's candidate plan, then the review model itself.
func reviewModels(deps *config.TranscriptionDeps, specs []config.CandidateSpec) []config.CandidateSpec {
	out := append([]config.CandidateSpec(nil), specs...)
	for _, spec := range out {
		if spec.ModelName == deps.JudgeModelName {
			return out
		}
	}
	return append(out, config.CandidateSpec{
		CandidateID: strings.ReplaceAll(deps.JudgeModelName, "-", "_"),
		Label:       config.FormatGeminiModelLabel(deps.JudgeModelName),
		Kind:        "gemini",
		ModelName:   deps.JudgeModelName,
	})
}

// runReviewPipeline transcribes the recording once, then lets the review
// agent check and correct that transcript. Work that is finished is kept: a
// section that fails becomes a marked gap, and an agent that stops early
// leaves its changes in place and flags the run for human review.
func (w *Workflow) runReviewPipeline(
	ctx context.Context,
	deps *config.TranscriptionDeps,
	audioPath string,
	metadata models.AudioMetadata,
	chunkPlan []audio.Chunk,
	specs []config.CandidateSpec,
	reg *skills.Registry,
	customPrompt string,
	speakerNames []string,
	progress ProgressFn,
) (*reviewOutput, error) {
	if len(specs) == 0 {
		return nil, errors.New("no transcription model is configured for this run")
	}
	out := &reviewOutput{}
	var units []audio.Chunk
	if metadata.NeedsChunking {
		if progress != nil {
			progress("Splitting audio into sections...", 0.25)
		}
		var err error
		units, err = audio.ExtractChunks(ctx, audioPath, deps.TempDir, chunkPlan)
		if err != nil {
			return nil, err
		}
		out.chunkMetadata = chunkMetadataFromChunks(units)
	} else {
		units = []audio.Chunk{{
			Path: audioPath, StartMS: 0,
			EndMS: int(metadata.Duration * 1000), DurationMS: int(metadata.Duration * 1000),
		}}
	}
	recorder := recorderFromContext(ctx)
	recorder.setUnitCount(deps, len(units))
	soft, cancelSoft := softDeadline(ctx)
	defer cancelSoft()

	ws := newWorkspace(units)
	if err := w.transcribePrimary(ctx, soft, deps, specs[0], ws, metadata.NeedsChunking, customPrompt, speakerNames, progress); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(ws.segments()) == 0 || (!metadata.NeedsChunking && ws.spans[0].degraded) {
		notes := []string{}
		for _, span := range ws.spans {
			notes = append(notes, span.notes...)
		}
		if len(notes) == 0 {
			notes = []string{"No transcript was produced for the recording."}
		}
		return nil, errors.New(strings.Join(dedupePreservingOrder(notes), " "))
	}

	session := &reviewSession{
		w: w, deps: deps, ws: ws, recorder: recorder, reg: reg,
		audioPath: audioPath, duration: metadata.Duration, chunked: metadata.NeedsChunking,
		models: reviewModels(deps, specs), customPrompt: customPrompt, speakerNames: speakerNames,
		usage: make(map[string]int),
	}
	defer session.close(ctx)
	outcome := session.run(soft, progress)
	if err := ctx.Err(); err != nil {
		// The run itself was canceled or hit its hard limit.
		return nil, err
	}
	recorder.recordAgentStep(stepStatusFor(outcome), "finish", outcome.Summary, map[string]any{"stop_reason": outcome.StopReason})

	final := ws.segments()
	spans, evidence, disputes, review := ws.provenance(outcome)
	recorder.setReviewResult(final, spans, evidence, disputes, review, outcome)

	out.toolUsage = session.toolUsage()
	out.notes = reviewNotes(ws, outcome)
	out.candidates, out.selectedIDs = w.reviewCandidates(ws, speakerNames, metadata.Duration)

	final, corrected, timestampNotes, err := w.reviewTimestamps(ctx, audioPath, metadata, final)
	if err != nil {
		return nil, err
	}
	out.timestampsCorrected = corrected
	out.notes = append(out.notes, timestampNotes...)
	out.segments, out.cleanupApplied = w.applyOutputCleanup(deps, final)
	out.quality = agents.BuildQuality(w.Deps.Quality, out.segments, metadata.Duration, out.notes)
	return out, nil
}

func stepStatusFor(outcome models.AgentOutcome) models.AgentStepStatus {
	if outcome.Finished {
		return models.AgentStepCompleted
	}
	return models.AgentStepFailed
}

// lanesFor groups sections into runs that are transcribed one after another,
// each section given the end of the one before so speaker labels carry on.
// The lanes run side by side. Without context every section is its own lane.
func lanesFor(count, concurrency int, preserveContext bool) [][]int {
	laneCount := 1
	switch {
	case !preserveContext:
		laneCount = count
	case concurrency > 1:
		// A lane needs a few sections for its context to be worth keeping.
		laneCount = min(concurrency, max(1, count/3))
	}
	lanes := make([][]int, laneCount)
	for index := 0; index < count; index++ {
		lane := index * laneCount / count
		lanes[lane] = append(lanes[lane], index)
	}
	return lanes
}

// transcribePrimary writes the first transcript of every section into the
// workspace. soft bounds the work: a section not reached in time, or one the
// model fails on, becomes a marked gap instead of failing the run.
func (w *Workflow) transcribePrimary(
	ctx, soft context.Context,
	deps *config.TranscriptionDeps,
	spec config.CandidateSpec,
	ws *workspace,
	chunked bool,
	customPrompt string,
	speakerNames []string,
	progress ProgressFn,
) error {
	recorder := recorderFromContext(ctx)
	total := len(ws.spans)
	if progress != nil {
		progress("Transcribing audio...", 0.3)
	}
	if chunked && config.IsDirectSpeechModel(deps.ModelName) {
		return w.transcribePrimarySpeech(ctx, deps, spec, ws, speakerNames, progress)
	}
	lanes := lanesFor(total, deps.ChunkConcurrency, deps.PreserveContext || !chunked)
	candidates := make([]models.TranscriptCandidate, total)
	var progressMu sync.Mutex
	done := 0
	_, err := parallelMapOrdered(ctx, lanes, deps.ChunkConcurrency,
		func(ctx context.Context, _ int, lane []int) (struct{}, error) {
			previous := ""
			for _, index := range lane {
				span := ws.spans[index]
				candidate := models.TranscriptCandidate{
					CandidateID: spec.CandidateID, Label: spec.Label, Kind: models.CandidateKind(spec.Kind), ModelName: spec.ModelName,
				}
				switch {
				case soft.Err() != nil:
					candidate.Notes = []string{"The time budget ran out before this section was transcribed."}
				case !recorder.consumeCandidate():
					candidate.Notes = []string{"The transcription budget ran out before this section was transcribed."}
				default:
					var info *agents.ChunkInfo
					if chunked {
						info = &agents.ChunkInfo{Index: span.unit.Index, StartMS: span.unit.StartMS, EndMS: span.unit.EndMS, DurationMS: span.unit.DurationMS}
					}
					// A section that fails is tried once more before it becomes a gap.
					for attempt := 0; attempt < 2 && len(candidate.Segments) == 0 && soft.Err() == nil; attempt++ {
						callCtx, cancel := withCallTimeout(soft, deps)
						candidate = w.runCandidateSpec(callCtx, deps, spec, span.unit.Path, nil, info, customPrompt, previous, speakerNames, float64(span.unit.DurationMS)/1000)
						cancel()
					}
					if len(candidate.Segments) > 0 {
						if err := validateSegmentsForChunk(candidate.Segments, span.unit); err != nil {
							candidate.Notes = append(candidate.Notes, "Rejected: "+err.Error())
							candidate.Segments = nil
							candidate.QualityScore = nil
						}
					}
				}
				if err := ctx.Err(); err != nil {
					return struct{}{}, err
				}
				status := models.AgentStepCompleted
				if len(candidate.Segments) == 0 {
					status = models.AgentStepFailed
				} else if deps.PreserveContext {
					previous = buildFollowupContext(candidate.Segments)
				}
				recorder.recordSpanStep("transcribe", status, "primary", strings.Join(candidate.Notes, " "), span.id, []string{spec.CandidateID},
					map[string]any{"model": spec.ModelName, "segment_count": len(candidate.Segments)})
				candidates[index] = candidate
				// Lanes report from their own goroutines.
				progressMu.Lock()
				done++
				if progress != nil && total > 1 {
					progress(fmt.Sprintf("Transcribed %d/%d sections...", done, total), 0.3+0.35*float64(done)/float64(total))
				}
				progressMu.Unlock()
			}
			return struct{}{}, nil
		}, nil)
	if err != nil {
		return err
	}

	ws.mu.Lock()
	defer ws.mu.Unlock()
	for index, span := range ws.spans {
		candidate := candidates[index]
		span.attempts = []models.TranscriptCandidate{candidate}
		if len(candidate.Segments) == 0 {
			ws.degradeSpanLocked(span, candidate.Notes, total)
			continue
		}
		segs := candidate.Segments
		if len(speakerNames) > 0 {
			segs = agents.MapSpeakersToContext(segs, speakerNames)
		}
		ws.setSpanLocked(span, segs, candidate.CandidateID)
	}
	// Lanes do not share context, so labels may not match where they meet.
	if chunked && deps.PreserveContext && len(speakerNames) == 0 {
		for _, lane := range lanes[1:] {
			if len(lane) == 0 {
				continue
			}
			first := lane[0]
			ws.seams = append(ws.seams, speakerSeam{afterSpan: first - 1, seconds: float64(ws.spans[first].unit.StartMS) / 1000})
		}
	}
	return nil
}

// transcribePrimarySpeech transcribes a chunked recording with a speech
// model. Its chunks are stitched by word timing, which also matches speakers
// across chunks, and the stitched lines are then shared out to the sections.
func (w *Workflow) transcribePrimarySpeech(
	ctx context.Context,
	deps *config.TranscriptionDeps,
	spec config.CandidateSpec,
	ws *workspace,
	speakerNames []string,
	progress ProgressFn,
) error {
	units := make([]audio.Chunk, len(ws.spans))
	for index, span := range ws.spans {
		units[index] = span.unit
	}
	segs, err := w.transcribeSpeechChunks(ctx, deps, units, progress)
	if err != nil {
		return err
	}
	if len(speakerNames) > 0 {
		segs = agents.MapSpeakersToContext(segs, speakerNames)
	}
	keep := directChunkSpans(units)
	perSpan := make([][]models.TranscriptSegment, len(units))
	for _, seg := range segs {
		at := int64(seg.StartSeconds() * 1000)
		index := len(units) - 1
		for i, span := range keep {
			if i == len(keep)-1 || at < span.KeepUntilMS {
				index = i
				break
			}
		}
		perSpan[index] = append(perSpan[index], seg)
	}
	recorder := recorderFromContext(ctx)
	ws.mu.Lock()
	defer ws.mu.Unlock()
	for index, span := range ws.spans {
		candidate := models.TranscriptCandidate{
			CandidateID: spec.CandidateID, Label: spec.Label, Kind: models.CandidateKind(spec.Kind), ModelName: spec.ModelName,
			Segments: perSpan[index], Notes: []string{"Generated by " + spec.ModelName},
		}
		span.attempts = []models.TranscriptCandidate{candidate}
		recorder.consumeCandidate()
		recorder.recordSpanStep("transcribe", models.AgentStepCompleted, "primary", "", span.id, []string{spec.CandidateID},
			map[string]any{"model": spec.ModelName, "segment_count": len(perSpan[index])})
		// Stitching already removed the overlap, so lines are taken as they are.
		for _, seg := range perSpan[index] {
			span.lines = append(span.lines, ws.newLineLocked(span.index, seg, candidate.CandidateID))
		}
	}
	return nil
}

// degradeSpanLocked records that a section has no transcript and puts a
// visible marker in its place.
func (ws *workspace) degradeSpanLocked(span *workSpan, notes []string, total int) {
	span.degraded = true
	span.method = "degraded_no_valid_candidate"
	span.notes = append(span.notes, notes...)
	if len(span.notes) == 0 {
		span.notes = []string{"No transcript was produced for this section."}
	}
	label := "the full audio file"
	if total > 1 {
		label = fmt.Sprintf("section %d of %d", span.index+1, total)
	}
	info := &agents.ChunkInfo{StartMS: span.unit.StartMS}
	span.lines = []*workLine{ws.newLineLocked(span.index, buildGapMarker(info, label), "")}
}

// provenance describes, for the run record, where every final line came from
// and what a person still needs to check.
func (ws *workspace) provenance(outcome models.AgentOutcome) ([]models.SpanRun, []models.SegmentEvidence, []models.DisputedSpan, models.HumanReview) {
	ws.mu.Lock()
	defer ws.mu.Unlock()
	spans := make([]models.SpanRun, 0, len(ws.spans))
	evidence := make([]models.SegmentEvidence, 0, len(ws.byID))
	disputes := make([]models.DisputedSpan, 0)
	reasons := make([]string, 0)
	unverified, firstUnverified := 0, ""
	genericSpeakers := make(map[string]struct{})

	for _, span := range ws.spans {
		run := models.SpanRun{
			SpanID: span.id, Index: span.index,
			StartSeconds: float64(span.unit.StartMS) / 1000, EndSeconds: float64(span.unit.EndMS) / 1000,
			Evaluation: models.SpanEvaluation{TimestampScore: 100},
			Judge:      models.JudgeExecution{Method: span.method, Notes: append([]string(nil), span.notes...)},
		}
		state := "planned"
		move := func(to, reason string) {
			next, err := reduceSpanState(state, spanStateEvent{To: to, Reason: reason})
			if err != nil {
				return
			}
			run.Transitions = append(run.Transitions, models.StateTransition{From: state, To: to, Reason: reason, CreatedAt: time.Now().UTC()})
			state = next
		}
		primaryText := ""
		for index, attempt := range span.attempts {
			status := "completed"
			if len(attempt.Segments) == 0 {
				status = "failed"
			}
			run.Attempts = append(run.Attempts, models.CandidateAttempt{
				AttemptID:   span.id + ":" + attempt.CandidateID + ":1",
				CandidateID: attempt.CandidateID, Attempt: 1, Kind: attempt.Kind, ModelName: attempt.ModelName,
				Status: status, Segments: append([]models.TranscriptSegment(nil), attempt.Segments...),
				Notes: append([]string(nil), attempt.Notes...),
			})
			text := candidateFullText(attempt)
			if index == 0 {
				primaryText = text
				if attempt.QualityScore != nil {
					run.Evaluation.QualityScore = *attempt.QualityScore
				}
				continue
			}
			if primaryText != "" && text != "" {
				run.Evaluation.Disagreement = max(run.Evaluation.Disagreement, 1-wordSimilarity(primaryText, text))
			}
		}
		move("transcribed", "first transcript finished")
		if len(span.attempts) > 1 {
			move("second_opinion", "the review agent requested another transcript")
		}
		if run.Evaluation.Disagreement > 0.18 {
			run.Evaluation.Reasons = append(run.Evaluation.Reasons, "Independent transcripts of this section materially disagree.")
		}
		selected := make([]string, 0)
		for _, line := range span.lines {
			run.Segments = append(run.Segments, line.seg)
			if line.source != "" && !containsString(selected, line.source) {
				selected = append(selected, line.source)
			}
			if agents.IsGenericSpeaker(line.seg.Speaker) {
				genericSpeakers[line.seg.Speaker] = struct{}{}
			}
			attemptIDs := make([]string, 0, 1)
			if line.source != "" && line.source != agentSourceID {
				attemptIDs = append(attemptIDs, span.id+":"+line.source+":1")
			}
			disputed := line.flagged || line.unverified || span.degraded
			notes := append([]string(nil), line.notes...)
			if line.unverified {
				notes = append(notes, "Wording changed without audio or second-opinion evidence.")
				unverified++
				if firstUnverified == "" {
					firstUnverified = line.seg.Timestamp
				}
			}
			index := len(evidence)
			sources := []string{}
			if line.source != "" {
				sources = []string{line.source}
			}
			evidence = append(evidence, models.SegmentEvidence{
				SegmentIndex: index, SpanID: span.id, SourceCandidateIDs: sources, SourceAttemptIDs: attemptIDs,
				Confidence: line.seg.Confidence, Disputed: disputed, Notes: notes,
			})
			if disputed {
				reason := "No transcript could be produced for this section."
				switch {
				case line.flagged:
					reason = "The review agent could not resolve this line."
				case line.unverified:
					reason = "The review agent changed this wording without evidence."
				}
				disputes = append(disputes, models.DisputedSpan{
					StartTimestamp: line.seg.Timestamp, EndTimestamp: line.seg.Timestamp,
					SegmentIndexes: []int{index}, CandidateIDs: sources, Reason: reason, Status: "unresolved",
				})
			}
		}
		run.Judge.SelectedCandidateIDs = selected
		if span.degraded {
			move("degraded", strings.Join(span.notes, " "))
			reasons = append(reasons, fmt.Sprintf("%s (%s to %s) has no transcript: %s", span.id,
				models.FormatTimestamp(run.StartSeconds), models.FormatTimestamp(run.EndSeconds), strings.Join(span.notes, " ")))
		} else {
			move("reviewed", span.method)
		}
		run.State = state
		spans = append(spans, run)
	}
	for _, flag := range ws.flags {
		reasons = append(reasons, "Review agent: "+flag.reason)
	}
	if unverified > 0 {
		reasons = append(reasons, fmt.Sprintf("The review agent changed the wording of %d line(s) without audio or second-opinion evidence, first at %s.", unverified, firstUnverified))
	}
	// A seam only matters when placeholder labels could have been swapped.
	if len(genericSpeakers) > 1 {
		for _, seam := range ws.seams {
			if !seam.verified {
				reasons = append(reasons, "Speaker labels were not checked across the section boundary at "+models.FormatTimestamp(seam.seconds)+".")
			}
		}
	}
	if !outcome.Finished {
		reasons = append(reasons, "The review agent stopped before finishing: "+outcome.StopReason+".")
	}
	review := models.HumanReview{Status: "not_required"}
	if len(reasons) > 0 {
		review.Status = "required"
		review.Reasons = dedupePreservingOrder(reasons)
	}
	return spans, evidence, mergeAdjacentDisputes(disputes), review
}

// reviewNotes summarizes the review for the result's notes.
func reviewNotes(ws *workspace, outcome models.AgentOutcome) []string {
	ws.mu.Lock()
	defer ws.mu.Unlock()
	notes := make([]string, 0, len(ws.changes)+3)
	if outcome.Finished {
		if outcome.Summary != "" {
			notes = append(notes, "Review agent: "+outcome.Summary)
		}
	} else {
		notes = append(notes, "The review agent stopped before finishing: "+outcome.StopReason+".")
	}
	if len(outcome.SkillsLoaded) > 0 {
		notes = append(notes, "Skills used: "+strings.Join(outcome.SkillsLoaded, ", ")+".")
	}
	if len(ws.changes) == 0 {
		return append(notes, "The review agent made no changes to the first transcript.")
	}
	return append(notes, ws.changes...)
}

// reviewCandidates merges each model's per-section transcripts into one
// candidate for the result, and lists the candidates the final text uses.
func (w *Workflow) reviewCandidates(ws *workspace, speakerNames []string, duration float64) ([]models.TranscriptCandidate, []string) {
	ws.mu.Lock()
	buckets := make(map[string]*candidateBucket)
	order := make([]string, 0)
	selected := make([]string, 0)
	for _, span := range ws.spans {
		for _, attempt := range span.attempts {
			bucket, ok := buckets[attempt.CandidateID]
			if !ok {
				clone := attempt
				clone.Segments, clone.QualityScore, clone.Notes = nil, nil, nil
				bucket = &candidateBucket{candidate: clone}
				buckets[attempt.CandidateID] = bucket
				order = append(order, attempt.CandidateID)
			}
			bucket.chunks = append(bucket.chunks, attempt.Segments)
			bucket.notes = append(bucket.notes, attempt.Notes...)
		}
		for _, line := range span.lines {
			if line.source != "" && !containsString(selected, line.source) {
				selected = append(selected, line.source)
			}
		}
	}
	ws.mu.Unlock()
	merged := w.mergeCandidateBuckets(buckets, speakerNames, duration)
	// Map iteration is random; keep the order candidates were first made in.
	byID := make(map[string]models.TranscriptCandidate, len(merged))
	for _, candidate := range merged {
		byID[candidate.CandidateID] = candidate
	}
	out := make([]models.TranscriptCandidate, 0, len(order))
	for _, id := range order {
		out = append(out, byID[id])
	}
	return out, selected
}
