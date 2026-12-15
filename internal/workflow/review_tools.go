package workflow

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/cyanxxy/transcription-agent-go/internal/agents"
	"github.com/cyanxxy/transcription-agent-go/internal/audio"
	"github.com/cyanxxy/transcription-agent-go/internal/config"
	"github.com/cyanxxy/transcription-agent-go/internal/gemini"
	"github.com/cyanxxy/transcription-agent-go/internal/models"
	"github.com/cyanxxy/transcription-agent-go/internal/obs"
	"github.com/cyanxxy/transcription-agent-go/internal/skills"
)

const (
	maxListenSeconds   = 120.0
	maxReadLines       = 400
	maxSkillFileChars  = 20_000
	maxSpansPerRequest = 8
)

// reviewSession is one run of the review agent: the transcript it works on,
// what it may spend, and what it has done.
type reviewSession struct {
	w            *Workflow
	deps         *config.TranscriptionDeps
	ws           *workspace
	recorder     *runRecorder
	reg          *skills.Registry
	audioPath    string
	duration     float64
	chunked      bool
	models       []config.CandidateSpec
	customPrompt string
	speakerNames []string

	mu           sync.Mutex
	usage        map[string]int
	skillsLoaded []string
	finished     bool
	summary      string
	clips        int
	// recording is the whole file, uploaded on the first listen so later
	// listens only name a time range. rangesOff is set when that is not
	// possible and listens fall back to cutting and uploading clips.
	recording *gemini.FileInfo
	rangesOff bool
}

type reviewTool struct {
	spec gemini.InteractionTool
	run  func(ctx context.Context, args map[string]any) (map[string]any, error)
}

func object(required []string, properties map[string]any) map[string]any {
	schema := map[string]any{"type": "object", "properties": properties}
	if len(required) > 0 {
		schema["required"] = required
	}
	return schema
}

func prop(kind, description string) map[string]any {
	return map[string]any{"type": kind, "description": description}
}

func listOf(item map[string]any, description string) map[string]any {
	return map[string]any{"type": "array", "items": item, "description": description}
}

// tools returns the review agent's tools in the order they are declared.
func (s *reviewSession) tools() []reviewTool {
	function := func(name, description string, parameters map[string]any, run func(context.Context, map[string]any) (map[string]any, error)) reviewTool {
		return reviewTool{
			spec: gemini.InteractionTool{Type: "function", Name: name, Description: description, Parameters: parameters},
			run:  run,
		}
	}
	modelNames := make([]any, 0, len(s.models))
	for _, spec := range s.models {
		modelNames = append(modelNames, spec.ModelName)
	}
	tools := []reviewTool{
		function("read_transcript",
			"Read the current transcript lines with their line IDs. Give a span_id, or a time range in seconds, or neither for the start of the transcript.",
			object(nil, map[string]any{
				"span_id":       prop("string", "Read one section, e.g. span_0003."),
				"start_seconds": prop("number", "Read lines starting at or after this time."),
				"end_seconds":   prop("number", "Read lines starting at or before this time."),
			}), s.readTranscript),
		function("inspect_transcript",
			"Run automatic checks on the current transcript: per-section line counts, speakers, timestamp problems, repeated lines, long gaps, low-confidence lines, and unverified speaker seams. These checks read text and timestamps only.",
			object(nil, map[string]any{}), s.inspectTranscript),
		function("transcribe_span",
			"Get a second opinion: transcribe one or more sections again with a chosen model, and see where it differs from the current text. Nothing in the transcript changes until you adopt or edit.",
			object([]string{"span_ids"}, map[string]any{
				"span_ids": listOf(prop("string", "A section ID such as span_0003."), fmt.Sprintf("Sections to transcribe again, at most %d per call.", maxSpansPerRequest)),
				"model":    map[string]any{"type": "string", "enum": modelNames, "description": "Model to transcribe with. Choose one different from the model that wrote the current text."},
			}), s.transcribeSpan),
		function("read_candidate",
			"Read the full text of one transcript made of a section, for example a second opinion.",
			object([]string{"span_id", "candidate_id"}, map[string]any{
				"span_id":      prop("string", "The section."),
				"candidate_id": prop("string", "The candidate ID returned by transcribe_span or listed by inspect_transcript."),
			}), s.readCandidate),
		function("adopt_candidate",
			"Replace all current lines of a section with another transcript of it. Use when that transcript is clearly better across the section.",
			object([]string{"span_id", "candidate_id", "reason"}, map[string]any{
				"span_id":      prop("string", "The section to replace."),
				"candidate_id": prop("string", "The transcript to use."),
				"reason":       prop("string", "Why it is better."),
			}), s.adoptCandidate),
		function("listen",
			fmt.Sprintf("Hear a short part of the recording and get an answer to a question about it. This is the only way to check what was really said or who is speaking. At most %.0f seconds per call.", maxListenSeconds),
			object([]string{"start_seconds", "end_seconds", "question"}, map[string]any{
				"start_seconds": prop("number", "Where the clip starts in the recording."),
				"end_seconds":   prop("number", "Where the clip ends."),
				"question":      prop("string", "A specific question, e.g. \"At about 12:31, is the word 'affect' or 'effect'?\" or \"Is the person speaking after 34:10 the same voice as Speaker 1 before it?\""),
			}), s.listen),
		function("edit_lines",
			"Correct the wording or the speaker of existing lines. Change only what is wrong; do not paraphrase or tidy style.",
			object([]string{"edits", "reason"}, map[string]any{
				"edits": listOf(object([]string{"line_id"}, map[string]any{
					"line_id": prop("string", "The line to change."),
					"text":    prop("string", "The corrected full text of the line. Omit to keep the text."),
					"speaker": prop("string", "The corrected speaker label. Omit to keep the speaker."),
				}), "The corrections to make."),
				"reason": prop("string", "What evidence supports these corrections."),
			}), s.editLines),
		function("insert_line",
			"Add a line of speech that the transcript is missing, directly after an existing line.",
			object([]string{"after_line_id", "speaker", "text", "reason"}, map[string]any{
				"after_line_id": prop("string", "The new line goes right after this one."),
				"speaker":       prop("string", "Who says it."),
				"text":          prop("string", "What is said."),
				"reason":        prop("string", "What evidence shows this speech is missing."),
			}), s.insertLine),
		function("delete_lines",
			"Remove lines that should not be there, such as a repeated line or words nobody said.",
			object([]string{"line_ids", "reason"}, map[string]any{
				"line_ids": listOf(prop("string", "A line ID."), "The lines to remove."),
				"reason":   prop("string", "Why they do not belong."),
			}), s.deleteLines),
		function("rename_speaker",
			"Change a speaker label everywhere, or only within a range of sections. Use it to make one person keep one label across the whole recording.",
			object([]string{"from", "to"}, map[string]any{
				"from":         prop("string", "The label to replace, exactly as written."),
				"to":           prop("string", "The label to use instead."),
				"from_span_id": prop("string", "First section to change. Omit to start at the beginning."),
				"to_span_id":   prop("string", "Last section to change. Omit to go to the end."),
			}), s.renameSpeaker),
		function("flag_for_review",
			"Mark something you could not resolve so a person checks it. Use it instead of guessing.",
			object([]string{"reason"}, map[string]any{
				"line_ids": listOf(prop("string", "A line ID."), "The lines concerned, if any."),
				"reason":   prop("string", "What is uncertain and what you already tried."),
			}), s.flagForReview),
	}
	if s.reg != nil && len(agentSkills(s.reg)) > 0 {
		tools = append(tools,
			function("load_skill",
				"Load the full instructions of a skill from the catalog. Do this before working on a problem the skill covers.",
				object([]string{"name"}, map[string]any{"name": prop("string", "The skill name from the catalog.")}), s.loadSkill),
			function("read_skill_file",
				"Read a reference file that a loaded skill lists, such as a term list.",
				object([]string{"name", "path"}, map[string]any{
					"name": prop("string", "The skill name."),
					"path": prop("string", "The file path exactly as the skill lists it."),
				}), s.readSkillFile),
		)
	}
	return append(tools, function("finish",
		"End the review. Call this when the transcript is as correct as your budget allows.",
		object([]string{"summary"}, map[string]any{
			"summary": prop("string", "Two or three sentences: what you checked, what you changed, and what remains uncertain."),
		}), s.finish))
}

// --- argument helpers ---

func argString(args map[string]any, key string) string {
	switch value := args[key].(type) {
	case string:
		return strings.TrimSpace(value)
	case nil:
		return ""
	default:
		return strings.TrimSpace(fmt.Sprint(value))
	}
}

func argNumber(args map[string]any, key string) (float64, bool) {
	switch value := args[key].(type) {
	case float64:
		return value, !math.IsNaN(value) && !math.IsInf(value, 0)
	case int:
		return float64(value), true
	case string:
		parsed, err := strconv.ParseFloat(strings.TrimSpace(value), 64)
		return parsed, err == nil
	}
	return 0, false
}

func argStrings(args map[string]any, key string) []string {
	raw, _ := args[key].([]any)
	out := make([]string, 0, len(raw))
	for _, item := range raw {
		if text := strings.TrimSpace(fmt.Sprint(item)); text != "" {
			out = append(out, text)
		}
	}
	return out
}

// --- reading ---

func (s *reviewSession) readTranscript(_ context.Context, args map[string]any) (map[string]any, error) {
	s.ws.mu.Lock()
	defer s.ws.mu.Unlock()
	var lines []*workLine
	if id := argString(args, "span_id"); id != "" {
		span := s.ws.spanByID(id)
		if span == nil {
			return nil, fmt.Errorf("unknown span_id %q", id)
		}
		lines = span.lines
	} else {
		start, hasStart := argNumber(args, "start_seconds")
		end, hasEnd := argNumber(args, "end_seconds")
		if !hasStart {
			start = 0
		}
		if !hasEnd {
			end = math.MaxFloat64
		}
		lines = s.ws.linesBetweenLocked(start, end)
	}
	result := map[string]any{"line_count": len(lines)}
	if len(lines) > maxReadLines {
		result["truncated"] = true
		result["continue_from_seconds"] = lines[maxReadLines].seg.StartSeconds()
		lines = lines[:maxReadLines]
	}
	result["lines"] = renderLines(lines)
	return result, nil
}

func (s *reviewSession) inspectTranscript(_ context.Context, _ map[string]any) (map[string]any, error) {
	s.ws.mu.Lock()
	defer s.ws.mu.Unlock()
	return s.inspectLocked(), nil
}

// inspectLocked builds the automatic checks shown to the agent.
func (s *reviewSession) inspectLocked() map[string]any {
	all := s.ws.allLinesLocked()
	segs := make([]models.TranscriptSegment, len(all))
	for i, line := range all {
		segs[i] = line.seg
	}
	spans := make([]map[string]any, 0, len(s.ws.spans))
	for _, span := range s.ws.spans {
		spanSegs := make([]models.TranscriptSegment, len(span.lines))
		lowConfidence := 0
		for i, line := range span.lines {
			spanSegs[i] = line.seg
			if line.seg.Confidence != nil && *line.seg.Confidence < 0.75 {
				lowConfidence++
			}
		}
		entry := map[string]any{
			"span_id": span.id,
			"start":   models.FormatTimestamp(float64(span.unit.StartMS) / 1000),
			"end":     models.FormatTimestamp(float64(span.unit.EndMS) / 1000),
			"lines":   len(span.lines),
		}
		if len(span.lines) > 0 {
			entry["speakers"] = speakerCounts(span.lines)
			duration := float64(span.unit.DurationMS) / 1000
			timing := agents.AnalyzeTimestampQuality(relativeSegments(spanSegs, float64(span.unit.StartMS)/1000), duration)
			if timing.Recommendation != "skip" {
				entry["timestamp_problem"] = timing.Reason
			}
		}
		if lowConfidence > 0 {
			entry["low_confidence_lines"] = lowConfidence
		}
		if span.degraded {
			entry["problem"] = "no usable transcript: " + strings.Join(span.notes, " ")
		}
		candidates := make([]string, 0, len(span.attempts))
		for _, attempt := range span.attempts {
			candidates = append(candidates, attempt.CandidateID)
		}
		entry["candidates"] = candidates
		spans = append(spans, entry)
	}
	boundaries := agents.AnalyzeBoundaries(segs)
	seams := make([]map[string]any, 0)
	for _, seam := range s.ws.seams {
		if !seam.verified {
			seams = append(seams, map[string]any{
				"at":      models.FormatTimestamp(seam.seconds),
				"seconds": seam.seconds,
				"before":  spanIDFor(seam.afterSpan),
				"after":   spanIDFor(seam.afterSpan + 1),
				"problem": "The sections before and after this point were labeled independently, so the same person may have different speaker labels on each side.",
			})
		}
	}
	return map[string]any{
		"total_lines":               len(all),
		"speakers":                  speakerCounts(all),
		"sections":                  spans,
		"repeated_adjacent_lines":   boundaries.DuplicateAdjacent,
		"timestamps_going_backward": boundaries.NonMonotonic,
		"gaps_over_30_seconds":      boundaries.LargeTimestampGaps,
		"unverified_speaker_seams":  seams,
	}
}

// --- second opinions ---

func (s *reviewSession) modelSpec(name string) (config.CandidateSpec, bool) {
	name = strings.TrimSpace(name)
	for _, spec := range s.models {
		if spec.ModelName == name || spec.CandidateID == name {
			return spec, true
		}
	}
	return config.CandidateSpec{}, false
}

func (s *reviewSession) transcribeSpan(ctx context.Context, args map[string]any) (map[string]any, error) {
	ids := argStrings(args, "span_ids")
	if len(ids) == 0 {
		return nil, errors.New("span_ids is required")
	}
	if len(ids) > maxSpansPerRequest {
		return nil, fmt.Errorf("at most %d sections per call; ask again for the rest", maxSpansPerRequest)
	}
	spec, ok := s.modelSpec(argString(args, "model"))
	if !ok {
		if argString(args, "model") != "" || len(s.models) == 0 {
			return nil, fmt.Errorf("unknown model %q", argString(args, "model"))
		}
		// Default to the first model other than the primary.
		spec = s.models[min(1, len(s.models)-1)]
	}
	type job struct {
		span        *workSpan
		candidateID string
		previous    string
	}
	jobs := make([]job, 0, len(ids))
	results := make([]map[string]any, len(ids))
	s.ws.mu.Lock()
	for index, id := range ids {
		span := s.ws.spanByID(id)
		switch {
		case span == nil:
			results[index] = map[string]any{"span_id": id, "error": "unknown span_id"}
		case len(span.attempts) >= s.deps.AgentMaxCandidateRuns:
			results[index] = map[string]any{"span_id": id, "error": fmt.Sprintf("this section already has %d transcripts, the most allowed", len(span.attempts))}
		case !s.recorder.consumeCandidate():
			results[index] = map[string]any{"span_id": id, "error": "the budget for second opinions is used up"}
		default:
			candidateID := spec.CandidateID
			for attempt := 2; candidateExists(span.attempts, candidateID); attempt++ {
				candidateID = fmt.Sprintf("%s_r%d", spec.CandidateID, attempt)
			}
			// Reserve the ID so two requests for the same section in one call differ.
			span.attempts = append(span.attempts, models.TranscriptCandidate{CandidateID: candidateID})
			jobs = append(jobs, job{span: span, candidateID: candidateID, previous: buildFollowupContext(s.ws.linesBeforeLocked(span.index))})
			results[index] = map[string]any{"span_id": id, "candidate_id": candidateID}
		}
	}
	s.ws.mu.Unlock()

	candidates, err := parallelMapOrdered(ctx, jobs, s.deps.ChunkConcurrency,
		func(ctx context.Context, _ int, j job) (models.TranscriptCandidate, error) {
			named := spec
			named.CandidateID = j.candidateID
			ctx, cancel := withCallTimeout(ctx, s.deps)
			defer cancel()
			candidate := s.w.runCandidateSpec(ctx, s.deps, named, j.span.unit.Path, nil, s.chunkInfo(j.span), s.customPrompt, j.previous, s.speakerNames, float64(j.span.unit.DurationMS)/1000)
			if len(candidate.Segments) > 0 {
				if err := validateSegmentsForChunk(candidate.Segments, j.span.unit); err != nil {
					candidate.Notes = append(candidate.Notes, "Rejected: "+err.Error())
					candidate.Segments = nil
					candidate.QualityScore = nil
				} else if len(s.speakerNames) > 0 {
					candidate.Segments = agents.MapSpeakersToContext(candidate.Segments, s.speakerNames)
				}
			}
			// A request that timed out is this section's failure, not the run's.
			return candidate, nil
		}, nil)
	if err != nil {
		return nil, err
	}

	s.ws.mu.Lock()
	defer s.ws.mu.Unlock()
	for index, j := range jobs {
		candidate := candidates[index]
		for i := range j.span.attempts {
			if j.span.attempts[i].CandidateID == j.candidateID {
				j.span.attempts[i] = candidate
			}
		}
		status := models.AgentStepCompleted
		if len(candidate.Segments) == 0 {
			status = models.AgentStepFailed
		}
		s.recorder.recordSpanStep("second_opinion", status, "transcribe_span", strings.Join(candidate.Notes, " "), j.span.id, []string{j.candidateID},
			map[string]any{"model": spec.ModelName, "segment_count": len(candidate.Segments)})
		for _, result := range results {
			if result["candidate_id"] != j.candidateID || result["span_id"] != j.span.id {
				continue
			}
			result["model"] = spec.ModelName
			if len(candidate.Segments) == 0 {
				result["error"] = "no usable transcript: " + strings.Join(candidate.Notes, " ")
				continue
			}
			similarity, hunks, more := diffTranscripts(j.span.lines, candidate.Segments)
			result["similarity_to_current"] = math.Round(similarity*100) / 100
			result["speakers"] = agents.SortedSpeakers(candidate.Segments)
			differences := make([]map[string]any, len(hunks))
			for i, hunk := range hunks {
				differences[i] = map[string]any{"line_id": hunk.lineID, "at": hunk.timestamp, "current": hunk.current, "second_opinion": hunk.candidate}
			}
			result["differences"] = differences
			if more > 0 {
				result["more_differences"] = more
			}
			if len(hunks) == 0 && similarity < 1 {
				result["note"] = "Too long to compare word by word; use read_candidate."
			}
		}
	}
	return map[string]any{"results": results}, nil
}

func candidateExists(attempts []models.TranscriptCandidate, id string) bool {
	for _, attempt := range attempts {
		if attempt.CandidateID == id {
			return true
		}
	}
	return false
}

func (s *reviewSession) chunkInfo(span *workSpan) *agents.ChunkInfo {
	if !s.chunked {
		return nil
	}
	return &agents.ChunkInfo{Index: span.unit.Index, StartMS: span.unit.StartMS, EndMS: span.unit.EndMS, DurationMS: span.unit.DurationMS}
}

func (s *reviewSession) candidateLocked(args map[string]any) (*workSpan, *models.TranscriptCandidate, error) {
	span := s.ws.spanByID(argString(args, "span_id"))
	if span == nil {
		return nil, nil, fmt.Errorf("unknown span_id %q", argString(args, "span_id"))
	}
	id := argString(args, "candidate_id")
	for index := range span.attempts {
		if span.attempts[index].CandidateID == id {
			if len(span.attempts[index].Segments) == 0 {
				return nil, nil, fmt.Errorf("candidate %q has no transcript", id)
			}
			return span, &span.attempts[index], nil
		}
	}
	return nil, nil, fmt.Errorf("section %s has no candidate %q", span.id, id)
}

func (s *reviewSession) readCandidate(_ context.Context, args map[string]any) (map[string]any, error) {
	s.ws.mu.Lock()
	defer s.ws.mu.Unlock()
	_, candidate, err := s.candidateLocked(args)
	if err != nil {
		return nil, err
	}
	lines := make([]string, len(candidate.Segments))
	for i, seg := range candidate.Segments {
		lines[i] = fmt.Sprintf("%s %s: %s", seg.Timestamp, seg.Speaker, seg.Text)
	}
	return map[string]any{"candidate_id": candidate.CandidateID, "model": candidate.ModelName, "lines": strings.Join(lines, "\n")}, nil
}

func (s *reviewSession) adoptCandidate(_ context.Context, args map[string]any) (map[string]any, error) {
	s.ws.mu.Lock()
	defer s.ws.mu.Unlock()
	span, candidate, err := s.candidateLocked(args)
	if err != nil {
		return nil, err
	}
	reason := argString(args, "reason")
	s.ws.setSpanLocked(span, candidate.Segments, candidate.CandidateID)
	span.method = "agent_adopted"
	span.degraded = false
	span.notes = append(span.notes, "Review agent adopted "+candidate.CandidateID+": "+reason)
	s.ws.changes = append(s.ws.changes, fmt.Sprintf("%s: replaced with %s (%s)", span.id, candidate.CandidateID, reason))
	s.recorder.recordSpanStep("review_agent", models.AgentStepCompleted, "adopt_candidate", reason, span.id, []string{candidate.CandidateID}, nil)
	return map[string]any{"span_id": span.id, "lines": renderLines(span.lines)}, nil
}

// --- listening ---

func (s *reviewSession) listen(ctx context.Context, args map[string]any) (map[string]any, error) {
	start, okStart := argNumber(args, "start_seconds")
	end, okEnd := argNumber(args, "end_seconds")
	question := argString(args, "question")
	if !okStart || !okEnd || question == "" {
		return nil, errors.New("start_seconds, end_seconds and question are required")
	}
	start = max(0, start)
	end = min(end, s.duration)
	if end-start < 1 {
		return nil, fmt.Errorf("the clip must be at least 1 second long and inside the recording (0 to %.0f seconds)", s.duration)
	}
	if end-start > maxListenSeconds {
		return nil, fmt.Errorf("the clip is %.0f seconds long; the most allowed is %.0f", end-start, maxListenSeconds)
	}
	if !s.recorder.consumeListen() {
		return nil, errors.New("the budget for listening is used up")
	}
	s.ws.mu.Lock()
	excerpt := renderLines(s.ws.linesBetweenLocked(start-5, end))
	s.ws.mu.Unlock()
	answer, err := s.hear(ctx, agents.ListenInput{StartSeconds: start, EndSeconds: end, Question: question, Transcript: excerpt})
	if err != nil {
		return nil, err
	}
	s.ws.mu.Lock()
	s.ws.heard = append(s.ws.heard, heardRange{start: start, end: end})
	for index := range s.ws.seams {
		if seam := &s.ws.seams[index]; seam.seconds >= start && seam.seconds <= end {
			seam.verified = true
		}
	}
	s.ws.mu.Unlock()
	s.recorder.recordAgentStep(models.AgentStepCompleted, "listen", question,
		map[string]any{"start_seconds": start, "end_seconds": end})
	return map[string]any{"heard": fmt.Sprintf("%s to %s", models.FormatTimestamp(start), models.FormatTimestamp(end)), "answer": answer}, nil
}

// hear answers a question about a range of the recording. It first names the
// range of the uploaded recording, which needs no cutting and one upload for
// the whole run. If the recording cannot be uploaded or the API rejects the
// range, this and every later listen cut a clip and upload that instead.
func (s *reviewSession) hear(ctx context.Context, in agents.ListenInput) (string, error) {
	listener := agents.NewListener(s.deps, s.w.Client)
	if file := s.uploadedRecording(ctx); file != nil {
		ranged := in
		ranged.Recording, ranged.RecordingPath = file, s.audioPath
		callCtx, cancel := withCallTimeout(ctx, s.deps)
		answer, err := listener.Run(callCtx, ranged)
		cancel()
		var apiErr *gemini.APIError
		if err == nil || ctx.Err() != nil || !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusBadRequest {
			return answer, err
		}
		obs.LoggerFrom(ctx).Warn("audio range rejected; listening to cut clips instead", "error", err.Error())
		s.mu.Lock()
		s.rangesOff = true
		s.mu.Unlock()
	}
	s.mu.Lock()
	s.clips++
	in.ClipPath = filepath.Join(s.deps.TempDir, fmt.Sprintf("listen_%03d.wav", s.clips))
	s.mu.Unlock()
	if err := audio.ExtractClip(ctx, s.audioPath, in.ClipPath, int(in.StartSeconds*1000), int((in.EndSeconds-in.StartSeconds)*1000)); err != nil {
		return "", fmt.Errorf("cut clip: %w", err)
	}
	callCtx, cancel := withCallTimeout(ctx, s.deps)
	defer cancel()
	return listener.Run(callCtx, in)
}

// uploadedRecording returns the uploaded recording, uploading it on first
// use, or nil when listens should use clips.
func (s *reviewSession) uploadedRecording(ctx context.Context) *gemini.FileInfo {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.rangesOff {
		return nil
	}
	if s.recording != nil {
		return s.recording
	}
	file, err := s.w.Client.UploadFile(ctx, s.audioPath)
	if err != nil {
		obs.LoggerFrom(ctx).Warn("could not upload the recording for listening; using clips", "error", err.Error())
		s.rangesOff = true
		return nil
	}
	s.recording = file
	return file
}

// close removes the recording uploaded for listening.
func (s *reviewSession) close(ctx context.Context) {
	s.mu.Lock()
	file := s.recording
	s.recording, s.rangesOff = nil, true
	s.mu.Unlock()
	if file == nil {
		return
	}
	cleanupCtx, cancel := obs.DetachWithTimeout(ctx, 10*time.Second)
	defer cancel()
	if err := s.w.Client.DeleteFile(cleanupCtx, file.Name); err != nil {
		obs.LoggerFrom(ctx).Warn("failed to delete the recording uploaded for listening", "file", file.Name, "error", err.Error())
	}
}

// --- changing the transcript ---

func (s *reviewSession) editLines(_ context.Context, args map[string]any) (map[string]any, error) {
	raw, _ := args["edits"].([]any)
	if len(raw) == 0 {
		return nil, errors.New("edits is required")
	}
	reason := argString(args, "reason")
	s.ws.mu.Lock()
	defer s.ws.mu.Unlock()
	changed := make([]string, 0, len(raw))
	problems := make([]string, 0)
	for _, item := range raw {
		edit, _ := item.(map[string]any)
		id := argString(edit, "line_id")
		line := s.ws.byID[id]
		if line == nil {
			problems = append(problems, fmt.Sprintf("unknown line_id %q", id))
			continue
		}
		text, speaker := argString(edit, "text"), argString(edit, "speaker")
		if text == "" && speaker == "" {
			problems = append(problems, id+": give text or speaker")
			continue
		}
		seg := line.seg
		if speaker != "" && speaker != seg.Speaker {
			seg.Speaker = speaker
			line.notes = append(line.notes, "Speaker changed by the review agent: "+reason)
		}
		wording := text != "" && !sameWords(text, seg.Text)
		if text != "" {
			seg.Text = text
		}
		if err := seg.Validate(); err != nil {
			problems = append(problems, fmt.Sprintf("%s: %v", id, err))
			continue
		}
		line.seg = seg
		if wording {
			s.ws.markWordingLocked(line, reason)
		}
		changed = append(changed, renderLine(line))
		s.ws.changes = append(s.ws.changes, fmt.Sprintf("%s %s: edited (%s)", line.id, line.seg.Timestamp, reason))
	}
	if len(changed) > 0 {
		s.recorder.recordAgentStep(models.AgentStepCompleted, "edit_lines", reason, map[string]any{"lines_changed": len(changed)})
	}
	result := map[string]any{"changed": strings.Join(changed, "\n")}
	if len(problems) > 0 {
		result["not_changed"] = problems
	}
	return result, nil
}

func (s *reviewSession) insertLine(_ context.Context, args map[string]any) (map[string]any, error) {
	s.ws.mu.Lock()
	defer s.ws.mu.Unlock()
	after := s.ws.byID[argString(args, "after_line_id")]
	if after == nil {
		return nil, fmt.Errorf("unknown after_line_id %q", argString(args, "after_line_id"))
	}
	// Copy the neighbor so the new line sits at the same point in time.
	seg := after.seg
	seg.Speaker, seg.Text = argString(args, "speaker"), argString(args, "text")
	seg.Confidence, seg.Start, seg.End = nil, nil, nil
	if after.seg.End != nil {
		at := *after.seg.End
		seg.Start = &at
		seg.Timestamp = models.FormatTimestamp(at)
	}
	if err := seg.Validate(); err != nil {
		return nil, err
	}
	span := s.ws.spans[after.span]
	line := s.ws.newLineLocked(after.span, seg, agentSourceID)
	for index, existing := range span.lines {
		if existing == after {
			span.lines = append(span.lines[:index+1], append([]*workLine{line}, span.lines[index+1:]...)...)
			break
		}
	}
	reason := argString(args, "reason")
	s.ws.markWordingLocked(line, "added missing speech: "+reason)
	s.ws.changes = append(s.ws.changes, fmt.Sprintf("%s %s: inserted (%s)", line.id, seg.Timestamp, reason))
	s.recorder.recordSpanStep("review_agent", models.AgentStepCompleted, "insert_line", reason, span.id, nil, nil)
	return map[string]any{"inserted": renderLine(line)}, nil
}

func (s *reviewSession) deleteLines(_ context.Context, args map[string]any) (map[string]any, error) {
	ids := argStrings(args, "line_ids")
	if len(ids) == 0 {
		return nil, errors.New("line_ids is required")
	}
	reason := argString(args, "reason")
	s.ws.mu.Lock()
	defer s.ws.mu.Unlock()
	deleted, unknown := make([]string, 0, len(ids)), make([]string, 0)
	for _, id := range ids {
		line := s.ws.byID[id]
		if line == nil {
			unknown = append(unknown, id)
			continue
		}
		span := s.ws.spans[line.span]
		for index, existing := range span.lines {
			if existing == line {
				span.lines = append(span.lines[:index], span.lines[index+1:]...)
				break
			}
		}
		delete(s.ws.byID, id)
		if span.method == "primary" || span.method == "agent_adopted" {
			span.method = "agent_edited"
		}
		span.notes = append(span.notes, fmt.Sprintf("Review agent removed a line at %s: %s", line.seg.Timestamp, reason))
		deleted = append(deleted, id)
		s.ws.changes = append(s.ws.changes, fmt.Sprintf("%s %s: deleted (%s)", id, line.seg.Timestamp, reason))
	}
	if len(deleted) > 0 {
		s.recorder.recordAgentStep(models.AgentStepCompleted, "delete_lines", reason, map[string]any{"lines_deleted": len(deleted)})
	}
	result := map[string]any{"deleted": deleted}
	if len(unknown) > 0 {
		result["unknown_line_ids"] = unknown
	}
	return result, nil
}

func (s *reviewSession) renameSpeaker(_ context.Context, args map[string]any) (map[string]any, error) {
	from, to := argString(args, "from"), argString(args, "to")
	if from == "" || to == "" || from == to {
		return nil, errors.New("from and to are required and must differ")
	}
	s.ws.mu.Lock()
	defer s.ws.mu.Unlock()
	first, last := 0, len(s.ws.spans)-1
	if id := argString(args, "from_span_id"); id != "" {
		span := s.ws.spanByID(id)
		if span == nil {
			return nil, fmt.Errorf("unknown from_span_id %q", id)
		}
		first = span.index
	}
	if id := argString(args, "to_span_id"); id != "" {
		span := s.ws.spanByID(id)
		if span == nil {
			return nil, fmt.Errorf("unknown to_span_id %q", id)
		}
		last = span.index
	}
	changed := 0
	for index := first; index <= last; index++ {
		for _, line := range s.ws.spans[index].lines {
			if line.seg.Speaker != from {
				continue
			}
			seg := line.seg
			seg.Speaker = to
			line.seg = seg
			changed++
		}
	}
	if changed == 0 {
		return nil, fmt.Errorf("no line in that range has the speaker label %q", from)
	}
	where := fmt.Sprintf("%s to %s", spanIDFor(first), spanIDFor(last))
	s.ws.changes = append(s.ws.changes, fmt.Sprintf("renamed speaker %q to %q in %s (%d lines)", from, to, where, changed))
	s.recorder.recordAgentStep(models.AgentStepCompleted, "rename_speaker", fmt.Sprintf("%s -> %s in %s", from, to, where), map[string]any{"lines_changed": changed})
	return map[string]any{"lines_changed": changed, "speakers_now": speakerCounts(s.ws.allLinesLocked())}, nil
}

func (s *reviewSession) flagForReview(_ context.Context, args map[string]any) (map[string]any, error) {
	reason := argString(args, "reason")
	if reason == "" {
		return nil, errors.New("reason is required")
	}
	s.ws.mu.Lock()
	defer s.ws.mu.Unlock()
	flag := reviewFlag{reason: reason}
	for _, id := range argStrings(args, "line_ids") {
		if line := s.ws.byID[id]; line != nil {
			line.flagged = true
			line.notes = append(line.notes, "Flagged by the review agent: "+reason)
			flag.lineIDs = append(flag.lineIDs, id)
		}
	}
	s.ws.flags = append(s.ws.flags, flag)
	s.recorder.recordAgentStep(models.AgentStepCompleted, "flag_for_review", reason, map[string]any{"lines": len(flag.lineIDs)})
	return map[string]any{"flagged": true, "lines": flag.lineIDs}, nil
}

// --- skills ---

// agentSkills lists the skills the review agent may load: everything except
// strategy skills, which only choose models before the run starts.
func agentSkills(reg *skills.Registry) []*skills.Skill {
	out := make([]*skills.Skill, 0)
	for _, skill := range reg.List() {
		if skill.Meta.Kind() != skills.KindStrategy {
			out = append(out, skill)
		}
	}
	return out
}

func skillCatalog(reg *skills.Registry) string {
	if reg == nil {
		return ""
	}
	lines := make([]string, 0)
	for _, skill := range agentSkills(reg) {
		lines = append(lines, fmt.Sprintf("- %s: %s", skill.Meta.Name, skill.Meta.Description))
	}
	return strings.Join(lines, "\n")
}

func (s *reviewSession) agentSkill(name string) (*skills.Skill, error) {
	skill, ok := s.reg.Get(strings.TrimSpace(name))
	if !ok || skill.Meta.Kind() == skills.KindStrategy {
		return nil, fmt.Errorf("unknown skill %q", name)
	}
	return skill, nil
}

func (s *reviewSession) loadSkill(_ context.Context, args map[string]any) (map[string]any, error) {
	skill, err := s.agentSkill(argString(args, "name"))
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	if !containsString(s.skillsLoaded, skill.Meta.Name) {
		s.skillsLoaded = append(s.skillsLoaded, skill.Meta.Name)
	}
	s.mu.Unlock()
	s.recorder.recordAgentStep(models.AgentStepCompleted, "load_skill", skill.Meta.Name, nil)
	result := map[string]any{"name": skill.Meta.Name, "instructions": skill.Body}
	if files := skill.Meta.References(); len(files) > 0 {
		result["files"] = files
	}
	return result, nil
}

func (s *reviewSession) readSkillFile(_ context.Context, args map[string]any) (map[string]any, error) {
	skill, err := s.agentSkill(argString(args, "name"))
	if err != nil {
		return nil, err
	}
	path := argString(args, "path")
	if !containsString(skill.Meta.References(), path) {
		return nil, fmt.Errorf("skill %q lists no file %q", skill.Meta.Name, path)
	}
	content, err := s.reg.Resource(skill.Meta.Name, path)
	if err != nil {
		return nil, err
	}
	result := map[string]any{"name": skill.Meta.Name, "path": path}
	if len(content) > maxSkillFileChars {
		content = content[:maxSkillFileChars]
		result["truncated"] = true
	}
	result["content"] = content
	return result, nil
}

// --- finishing ---

func (s *reviewSession) finish(_ context.Context, args map[string]any) (map[string]any, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.finished = true
	s.summary = argString(args, "summary")
	return map[string]any{"finished": true}, nil
}

func (s *reviewSession) countTool(name string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.usage[name]++
}

func (s *reviewSession) toolUsage() []models.JudgeToolUsage {
	s.mu.Lock()
	defer s.mu.Unlock()
	names := make([]string, 0, len(s.usage))
	for name := range s.usage {
		names = append(names, name)
	}
	sort.Strings(names)
	out := make([]models.JudgeToolUsage, len(names))
	for i, name := range names {
		out[i] = models.JudgeToolUsage{Name: name, Count: s.usage[name]}
	}
	return out
}
