package workflow

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/cyanxxy/transcription-agent-go/internal/config"
	"github.com/cyanxxy/transcription-agent-go/internal/gemini"
	"github.com/cyanxxy/transcription-agent-go/internal/models"
)

type agentRunContextKey struct{}

type runRecorder struct {
	mu                 sync.Mutex
	run                models.AgentRun
	nextStep           int
	provenanceReady    bool
	provenanceSegments []models.TranscriptSegment
	tokensReserved     int
	tokenReservations  map[string]int
}

type spanStateEvent struct {
	To     string
	Reason string
}

// reduceSpanState is the single legal transition table for a section of the
// recording: it is transcribed, may get a second opinion, and ends reviewed
// or, when no transcript could be made, degraded.
func reduceSpanState(current string, event spanStateEvent) (string, error) {
	allowed := map[string]map[string]bool{
		"planned":        {"transcribed": true},
		"transcribed":    {"second_opinion": true, "reviewed": true, "degraded": true},
		"second_opinion": {"reviewed": true, "degraded": true},
	}
	if !allowed[current][event.To] {
		return current, fmt.Errorf("illegal span transition %s -> %s", current, event.To)
	}
	return event.To, nil
}

// reviewBudget sizes the review agent's limits for a recording split into
// unitCount sections. Second opinions and listens grow with the recording so
// a long one is not starved; the first transcription of every section is
// always included.
func reviewBudget(deps *config.TranscriptionDeps, unitCount int) models.AgentBudget {
	secondOpinions := min(unitCount*(deps.AgentMaxCandidateRuns-1), max(3, (unitCount+1)/2))
	listens := 0
	if deps.AgentMaxListens > 0 {
		listens = deps.AgentMaxListens + unitCount/3
	}
	budget := models.AgentBudget{
		MaxCandidateRuns: unitCount + secondOpinions,
		MaxAgentTurns:    deps.AgentMaxTurns,
		MaxListens:       listens,
	}
	// One request per transcription, agent turn and listen, plus the router.
	budget.MaxInteractionRequests = budget.MaxCandidateRuns + budget.MaxAgentTurns + budget.MaxListens + 1
	budget.MaxToolCalls = budget.MaxAgentTurns * maxCallsPerTurn
	return budget
}

func newRunRecorder(deps *config.TranscriptionDeps, specs []config.CandidateSpec, unitCount int) *runRecorder {
	if unitCount < 1 {
		unitCount = 1
	}
	ids := make([]string, 0, len(specs)+1)
	for _, spec := range specs {
		ids = append(ids, spec.CandidateID)
	}
	primary := ""
	if len(specs) > 0 {
		primary = specs[0].CandidateID
	}
	recorder := &runRecorder{run: models.AgentRun{
		RunID:  newAgentRunID(),
		Status: models.AgentRunPlanning,
		Plan: models.AgentPlan{
			Mode:                "direct",
			CandidateStrategy:   deps.CandidateStrategy,
			PrimaryCandidateID:  primary,
			AllowedCandidateIDs: ids,
		},
		Budget: models.AgentBudget{
			MaxCandidateRuns:       unitCount,
			MaxInteractionRequests: unitCount,
		},
		HumanReview: models.HumanReview{Status: "not_required"},
		StartedAt:   time.Now().UTC(),
	}}
	if deps.UseSkillRouter {
		recorder.run.Budget.MaxInteractionRequests++
	}
	if deps.UseJudgePipeline {
		recorder.run.Plan.Mode = "agent"
		recorder.run.Plan.AgentModel = deps.JudgeModelName
		recorder.run.Plan.AllowedCandidateIDs = nil
		for _, spec := range reviewModels(deps, specs) {
			recorder.run.Plan.AllowedCandidateIDs = append(recorder.run.Plan.AllowedCandidateIDs, spec.CandidateID)
		}
		recorder.run.Budget = reviewBudget(deps, unitCount)
	}
	recorder.run.Budget.MaxWallTimeSeconds = deps.AgentMaxWallTimeSeconds
	recorder.run.Budget.MaxTotalTokens = deps.AgentMaxTokens
	return recorder
}

// setUnitCount resizes a reviewed run's budgets once the real number of
// sections is known; silence-aware splitting can differ from the estimate.
func (r *runRecorder) setUnitCount(deps *config.TranscriptionDeps, unitCount int) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	sized := reviewBudget(deps, max(1, unitCount))
	r.run.Budget.MaxCandidateRuns = sized.MaxCandidateRuns
	r.run.Budget.MaxAgentTurns = sized.MaxAgentTurns
	r.run.Budget.MaxListens = sized.MaxListens
	r.run.Budget.MaxInteractionRequests = sized.MaxInteractionRequests
	r.run.Budget.MaxToolCalls = sized.MaxToolCalls
}

func (r *runRecorder) observeInteraction(observation gemini.InteractionObservation) error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	switch observation.Phase {
	case "before_request":
		if r.run.Budget.TotalTokensUsed+r.tokensReserved+observation.ReservedTokens > r.run.Budget.MaxTotalTokens {
			return errors.New("agent token budget exhausted")
		}
		if r.run.Budget.InteractionRequestsUsed >= r.run.Budget.MaxInteractionRequests {
			return errors.New("agent interaction-request budget exhausted")
		}
		if observation.ReservedTokens > 0 {
			if observation.RequestID == "" {
				return errors.New("token reservation is missing a request id")
			}
			if r.tokenReservations == nil {
				r.tokenReservations = make(map[string]int)
			}
			if _, exists := r.tokenReservations[observation.RequestID]; exists {
				return fmt.Errorf("duplicate token reservation %q", observation.RequestID)
			}
		}
		r.run.Budget.InteractionRequestsUsed++
		if observation.ReservedTokens > 0 {
			r.tokenReservations[observation.RequestID] = observation.ReservedTokens
			r.tokensReserved += observation.ReservedTokens
		}
	case "before_attempt":
		r.run.Budget.InteractionAttemptsUsed++
	case "attempt_failed":
		if observation.FailureMayHaveConsumedTokens && observation.ReservedTokens > 0 {
			r.run.Budget.TotalTokensUsed += observation.ReservedTokens
			if r.run.Budget.TotalTokensUsed+r.tokensReserved > r.run.Budget.MaxTotalTokens {
				return errors.New("agent token budget exhausted by an ambiguous failed interaction attempt")
			}
		}
	case "before_tools":
		if observation.ToolCallCount < 0 || r.run.Budget.ToolCallsUsed+observation.ToolCallCount > r.run.Budget.MaxToolCalls {
			return errors.New("agent tool-call budget exhausted")
		}
		r.run.Budget.ToolCallsUsed += observation.ToolCallCount
	case "after_response":
		reserved := r.releaseTokenReservationLocked(observation.RequestID)
		charged := reserved
		if observation.Usage != nil && observation.Usage.TotalTokens > 0 {
			r.run.Budget.InputTokensUsed += observation.Usage.TotalInputTokens
			r.run.Budget.OutputTokensUsed += observation.Usage.TotalOutputTokens
			r.run.Budget.ThoughtTokensUsed += observation.Usage.TotalThoughtTokens
			charged = observation.Usage.TotalTokens
		}
		r.run.Budget.TotalTokensUsed += charged
		if r.run.Budget.TotalTokensUsed > r.run.Budget.MaxTotalTokens {
			return errors.New("agent token budget exhausted by actual interaction usage")
		}
	case "request_failed":
		reserved := r.releaseTokenReservationLocked(observation.RequestID)
		if observation.FailureMayHaveConsumedTokens {
			r.run.Budget.TotalTokensUsed += reserved
		}
	}
	return nil
}

func (r *runRecorder) releaseTokenReservationLocked(requestID string) int {
	if requestID == "" || r.tokenReservations == nil {
		return 0
	}
	reserved := r.tokenReservations[requestID]
	delete(r.tokenReservations, requestID)
	r.tokensReserved -= reserved
	return reserved
}

func newAgentRunID() string {
	var b [12]byte
	if _, err := rand.Read(b[:]); err == nil {
		return "run_" + hex.EncodeToString(b[:])
	}
	return fmt.Sprintf("run_%d", time.Now().UTC().UnixNano())
}

func withRunRecorder(ctx context.Context, recorder *runRecorder) context.Context {
	return context.WithValue(ctx, agentRunContextKey{}, recorder)
}

func recorderFromContext(ctx context.Context) *runRecorder {
	recorder, _ := ctx.Value(agentRunContextKey{}).(*runRecorder)
	return recorder
}

func (r *runRecorder) start() {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.run.Status = models.AgentRunRunning
}

func (r *runRecorder) consumeCandidate() bool {
	if r == nil {
		return true
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.run.Budget.CandidateRunsUsed >= r.run.Budget.MaxCandidateRuns {
		return false
	}
	r.run.Budget.CandidateRunsUsed++
	return true
}

func (r *runRecorder) consumeTurn() bool {
	if r == nil {
		return true
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.run.Budget.AgentTurnsUsed >= r.run.Budget.MaxAgentTurns {
		return false
	}
	r.run.Budget.AgentTurnsUsed++
	return true
}

func (r *runRecorder) consumeListen() bool {
	if r == nil {
		return true
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.run.Budget.ListensUsed >= r.run.Budget.MaxListens {
		return false
	}
	r.run.Budget.ListensUsed++
	return true
}

func (r *runRecorder) consumeToolCall() bool {
	if r == nil {
		return true
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.run.Budget.ToolCallsUsed >= r.run.Budget.MaxToolCalls {
		return false
	}
	r.run.Budget.ToolCallsUsed++
	return true
}

func (r *runRecorder) maxAgentTurns() int {
	if r == nil {
		return 0
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.run.Budget.MaxAgentTurns
}

// reviewBudgetLeft reports the agent's remaining turns, listens and
// second-opinion transcriptions.
func (r *runRecorder) reviewBudgetLeft() (turns, listens, secondOpinions int) {
	if r == nil {
		return 0, 0, 0
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	budget := r.run.Budget
	return max(0, budget.MaxAgentTurns-budget.AgentTurnsUsed), max(0, budget.MaxListens-budget.ListensUsed),
		max(0, budget.MaxCandidateRuns-budget.CandidateRunsUsed)
}

// setReviewResult stores a reviewed run's provenance. It is recorded before
// timestamp alignment and output cleanup, which finish then annotates.
func (r *runRecorder) setReviewResult(final []models.TranscriptSegment, spans []models.SpanRun, evidence []models.SegmentEvidence, disputes []models.DisputedSpan, review models.HumanReview, outcome models.AgentOutcome) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.run.Spans = append([]models.SpanRun(nil), spans...)
	r.run.Evidence = evidence
	r.run.DisputedSpans = disputes
	r.run.HumanReview = review
	r.run.Agent = &outcome
	r.provenanceSegments = append([]models.TranscriptSegment(nil), final...)
	r.provenanceReady = true
}

// recordAgentStep records something the review agent did.
func (r *runRecorder) recordAgentStep(status models.AgentStepStatus, decision, reason string, metadata map[string]any) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.appendStepLocked("review_agent", status, decision, reason, nil, metadata)
}

// recordSpanStep records a step that concerns one section of the recording.
func (r *runRecorder) recordSpanStep(kind string, status models.AgentStepStatus, decision, reason, spanID string, candidateIDs []string, metadata map[string]any) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.appendStepLocked(kind, status, decision, reason, candidateIDs, metadata)
	r.run.Steps[len(r.run.Steps)-1].SpanID = spanID
}

func (r *runRecorder) appendStepLocked(kind string, status models.AgentStepStatus, decision, reason string, candidateIDs []string, metadata map[string]any) {
	r.nextStep++
	now := time.Now().UTC()
	r.run.Budget.ElapsedMilliseconds = now.Sub(r.run.StartedAt).Milliseconds()
	r.run.Steps = append(r.run.Steps, models.AgentStep{
		StepID:       fmt.Sprintf("step_%04d", r.nextStep),
		Kind:         kind,
		Status:       status,
		Decision:     decision,
		Reason:       reason,
		CandidateIDs: append([]string(nil), candidateIDs...),
		Metadata:     metadata,
		StartedAt:    now,
		CompletedAt:  &now,
	})
}

func (r *runRecorder) finish(final []models.TranscriptSegment, candidates []models.TranscriptCandidate, selected []string, terminal models.AgentRunStatus) *models.AgentRun {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	primaryID := r.run.Plan.PrimaryCandidateID
	r.mu.Unlock()
	if len(candidates) == 0 && len(final) > 0 && primaryID != "" {
		candidates = []models.TranscriptCandidate{{
			CandidateID: primaryID,
			Kind:        models.CandidateGemini,
			Segments:    final,
			Notes:       []string{"Legacy direct pipeline output."},
		}}
		selected = []string{primaryID}
	}
	r.mu.Lock()
	provenanceReady := r.provenanceReady
	storedEvidence := append([]models.SegmentEvidence(nil), r.run.Evidence...)
	storedDisputes := append([]models.DisputedSpan(nil), r.run.DisputedSpans...)
	storedReview := r.run.HumanReview
	provenanceSegments := append([]models.TranscriptSegment(nil), r.provenanceSegments...)
	r.mu.Unlock()
	var evidence []models.SegmentEvidence
	var disputes []models.DisputedSpan
	var review models.HumanReview
	if provenanceReady {
		evidence, disputes, review = storedEvidence, storedDisputes, storedReview
		annotateFinalTransformations(evidence, provenanceSegments, final, &review)
	} else {
		evidence, disputes, review = buildRunEvidence(final, candidates, selected)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	now := time.Now().UTC()
	r.run.Evidence = evidence
	r.run.DisputedSpans = disputes
	r.run.HumanReview = review
	switch {
	case terminal == models.AgentRunCanceled:
		r.run.Status = models.AgentRunCanceled
	case terminal == models.AgentRunFailed:
		r.run.Status = models.AgentRunFailed
	case review.Status == "required":
		r.run.Status = models.AgentRunReviewRequired
	default:
		r.run.Status = models.AgentRunCompleted
	}
	r.run.CompletedAt = &now
	clone := r.run
	clone.Plan.AllowedCandidateIDs = append([]string(nil), r.run.Plan.AllowedCandidateIDs...)
	clone.Steps = append([]models.AgentStep(nil), r.run.Steps...)
	clone.Evidence = append([]models.SegmentEvidence(nil), evidence...)
	clone.DisputedSpans = append([]models.DisputedSpan(nil), disputes...)
	clone.Spans = append([]models.SpanRun(nil), r.run.Spans...)
	clone.HumanReview.Reasons = append([]string(nil), review.Reasons...)
	return &clone
}

func annotateFinalTransformations(evidence []models.SegmentEvidence, source, final []models.TranscriptSegment, review *models.HumanReview) {
	for index := range evidence {
		evidence[index].Notes = append([]string(nil), evidence[index].Notes...)
	}
	if len(source) != len(final) {
		review.Status = "required"
		review.Reasons = dedupePreservingOrder(append(review.Reasons, "Processing after the review changed the number of lines."))
		return
	}
	for index := range final {
		if index >= len(evidence) {
			break
		}
		if source[index].Timestamp != final[index].Timestamp {
			evidence[index].Notes = append(evidence[index].Notes, "Timestamp changed by validated alignment after the review.")
		}
		if source[index].Speaker != final[index].Speaker {
			evidence[index].Notes = append(evidence[index].Notes, "Speaker label changed during final deterministic mapping.")
		}
		if source[index].Text != final[index].Text {
			evidence[index].Notes = append(evidence[index].Notes, "Text changed during configured deterministic output cleanup.")
		}
	}
}

func buildRunEvidence(final []models.TranscriptSegment, candidates []models.TranscriptCandidate, selected []string) ([]models.SegmentEvidence, []models.DisputedSpan, models.HumanReview) {
	selectedSet := make(map[string]struct{}, len(selected))
	for _, id := range selected {
		selectedSet[id] = struct{}{}
	}
	evidence := make([]models.SegmentEvidence, 0, len(final))
	disputes := make([]models.DisputedSpan, 0)
	reviewReasons := make([]string, 0)
	for index, segment := range final {
		targetSeconds, _ := segment.TimestampSeconds()
		sources := make([]string, 0)
		candidateTexts := make([]string, 0)
		for _, candidate := range candidates {
			match, similarity, ok := bestCandidateSegment(candidate.Segments, targetSeconds, segment.Text)
			if !ok {
				continue
			}
			if similarity >= 0.55 {
				sources = append(sources, candidate.CandidateID)
			}
			candidateTexts = append(candidateTexts, match.Text)
		}
		disputed := textsDisagree(candidateTexts)
		notes := make([]string, 0, 2)
		if len(sources) == 0 {
			notes = append(notes, "No candidate strongly supports the final wording.")
			reviewReasons = append(reviewReasons, reviewLocation(segment)+": no candidate transcript supports this wording.")
		}
		status := "adjudicated"
		if disputed {
			notes = append(notes, "Candidate wording differs around this timestamp.")
			if !intersectsSelected(sources, selectedSet) {
				status = "review_required"
				reviewReasons = append(reviewReasons, reviewLocation(segment)+": candidate transcripts disagree here.")
			}
			disputes = append(disputes, models.DisputedSpan{
				StartTimestamp: segment.Timestamp,
				EndTimestamp:   segment.Timestamp,
				SegmentIndexes: []int{index},
				CandidateIDs:   append([]string(nil), sources...),
				Reason:         "Candidate transcripts disagree near the final segment.",
				Status:         status,
			})
		}
		evidence = append(evidence, models.SegmentEvidence{
			SegmentIndex:       index,
			SourceCandidateIDs: dedupePreservingOrder(sources),
			Confidence:         segment.Confidence,
			Disputed:           disputed,
			Notes:              notes,
		})
	}
	reviewReasons = dedupePreservingOrder(reviewReasons)
	review := models.HumanReview{Status: "not_required"}
	if len(reviewReasons) > 0 {
		review.Status = "required"
		review.Reasons = reviewReasons
	}
	return evidence, mergeAdjacentDisputes(disputes), review
}

// bestCandidateSegment returns the candidate segment within 8 seconds of
// target whose wording best matches text, preferring the nearest on ties.
// Timestamps have whole-second resolution, so several short turns can share
// one; matching on time alone would compare a segment with its neighbor.
func bestCandidateSegment(segs []models.TranscriptSegment, target float64, text string) (models.TranscriptSegment, float64, bool) {
	var best models.TranscriptSegment
	bestSimilarity, bestDistance := -1.0, 0.0
	for _, seg := range segs {
		seconds, err := seg.TimestampSeconds()
		if err != nil {
			continue
		}
		distance := math.Abs(seconds - target)
		if distance > 8 {
			continue
		}
		similarity := wordSimilarity(text, seg.Text)
		if similarity > bestSimilarity || (similarity == bestSimilarity && distance < bestDistance) {
			best, bestSimilarity, bestDistance = seg, similarity, distance
		}
	}
	return best, bestSimilarity, bestSimilarity >= 0
}

// reviewLocation identifies a segment for a reviewer by time, speaker, and
// the start of its text, rather than by an internal index.
func reviewLocation(segment models.TranscriptSegment) string {
	text := strings.Join(strings.Fields(segment.Text), " ")
	if words := strings.Fields(text); len(words) > 10 {
		text = strings.Join(words[:10], " ") + "…"
	}
	return fmt.Sprintf("%s %s: \u201c%s\u201d", segment.Timestamp, segment.Speaker, text)
}

func wordSimilarity(a, b string) float64 {
	aWords := strings.Fields(normalizeEvidenceText(a))
	bWords := strings.Fields(normalizeEvidenceText(b))
	if len(aWords) == 0 && len(bWords) == 0 {
		return 1
	}
	counts := make(map[string]int, len(aWords))
	for _, word := range aWords {
		counts[word]++
	}
	shared := 0
	for _, word := range bWords {
		if counts[word] > 0 {
			shared++
			counts[word]--
		}
	}
	denominator := len(aWords) + len(bWords) - shared
	if denominator == 0 {
		return 1
	}
	return float64(shared) / float64(denominator)
}

func normalizeEvidenceText(text string) string {
	return strings.Map(func(r rune) rune {
		switch {
		case r >= 'A' && r <= 'Z':
			return r + ('a' - 'A')
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9', r == ' ':
			return r
		default:
			return ' '
		}
	}, text)
}

func textsDisagree(texts []string) bool {
	if len(texts) < 2 {
		return false
	}
	for i := 0; i < len(texts); i++ {
		for j := i + 1; j < len(texts); j++ {
			if wordSimilarity(texts[i], texts[j]) < 0.72 {
				return true
			}
		}
	}
	return false
}

func intersectsSelected(ids []string, selected map[string]struct{}) bool {
	if len(selected) == 0 {
		return len(ids) > 0
	}
	for _, id := range ids {
		if _, ok := selected[id]; ok {
			return true
		}
	}
	return false
}

func mergeAdjacentDisputes(in []models.DisputedSpan) []models.DisputedSpan {
	if len(in) < 2 {
		return in
	}
	sort.SliceStable(in, func(i, j int) bool { return in[i].SegmentIndexes[0] < in[j].SegmentIndexes[0] })
	out := []models.DisputedSpan{in[0]}
	for _, current := range in[1:] {
		last := &out[len(out)-1]
		lastIndex := last.SegmentIndexes[len(last.SegmentIndexes)-1]
		if current.SegmentIndexes[0] == lastIndex+1 && current.Status == last.Status {
			last.EndTimestamp = current.EndTimestamp
			last.SegmentIndexes = append(last.SegmentIndexes, current.SegmentIndexes...)
			last.CandidateIDs = dedupePreservingOrder(append(last.CandidateIDs, current.CandidateIDs...))
			continue
		}
		out = append(out, current)
	}
	return out
}

func containsString(values []string, target string) bool {
	for _, value := range values {
		if value == target {
			return true
		}
	}
	return false
}

func candidateFullText(candidate models.TranscriptCandidate) string {
	parts := make([]string, 0, len(candidate.Segments))
	for _, segment := range candidate.Segments {
		parts = append(parts, segment.Text)
	}
	return strings.Join(parts, " ")
}
