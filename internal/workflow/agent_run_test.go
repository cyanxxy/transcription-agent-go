package workflow

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/cyanxxy/transcription-agent-go/internal/config"
	"github.com/cyanxxy/transcription-agent-go/internal/gemini"
	"github.com/cyanxxy/transcription-agent-go/internal/models"
)

func TestValidateCandidateSpecsRejectsDuplicateAndUnknownKinds(t *testing.T) {
	if err := validateCandidateSpecs([]config.CandidateSpec{
		{CandidateID: "same", Kind: "gemini", ModelName: "a"},
		{CandidateID: "same", Kind: "gemini", ModelName: "b"},
	}); err == nil {
		t.Fatal("duplicate candidate IDs were accepted")
	}
	if err := validateCandidateSpecs([]config.CandidateSpec{{CandidateID: "x", Kind: "mystery"}}); err == nil {
		t.Fatal("unknown candidate kind was accepted")
	}
	if err := validateCandidateSpecs([]config.CandidateSpec{{
		CandidateID: "typo", Kind: "gemini", ModelName: "gemini-does-not-exist",
	}}); err == nil {
		t.Fatal("unsupported Gemini model was accepted")
	}
}

// Short turns often share a whole-second timestamp; each must be matched to
// its own wording, not to a neighbor that happens to be nearer in time.
func TestRunEvidenceMatchesSameSecondTurnsByWording(t *testing.T) {
	final := []models.TranscriptSegment{
		{Timestamp: "[00:11:32]", Speaker: "Speaker 5", Text: "Or is"},
		{Timestamp: "[00:11:32]", Speaker: "Speaker 1", Text: "You"},
		{Timestamp: "[00:11:32]", Speaker: "Speaker 5", Text: "the"},
		{Timestamp: "[00:11:33]", Speaker: "Speaker 1", Text: "mean the pricing tier?"},
	}
	candidates := []models.TranscriptCandidate{{CandidateID: "primary", Segments: final}}
	evidence, disputes, review := buildRunEvidence(final, candidates, []string{"primary"})
	if review.Status != "not_required" || len(disputes) != 0 {
		t.Fatalf("direct output flagged against itself: review=%#v disputes=%#v", review, disputes)
	}
	for _, item := range evidence {
		if len(item.SourceCandidateIDs) != 1 {
			t.Fatalf("segment %d lost its source: %#v", item.SegmentIndex, item)
		}
	}

	other := []models.TranscriptCandidate{{CandidateID: "other", Segments: []models.TranscriptSegment{
		{Timestamp: "[00:11:32]", Speaker: "A", Text: "Something else entirely"},
	}}}
	_, _, review = buildRunEvidence(final[:1], other, []string{"other"})
	want := "[00:11:32] Speaker 5: “Or is”: no candidate transcript supports this wording."
	if review.Status != "required" || len(review.Reasons) != 1 || review.Reasons[0] != want {
		t.Fatalf("reasons = %#v, want %q", review.Reasons, want)
	}
}

func TestInteractionBudgetReservesBeforeWork(t *testing.T) {
	recorder := &runRecorder{run: models.AgentRun{Budget: models.AgentBudget{MaxInteractionRequests: 1, MaxToolCalls: 2, MaxTotalTokens: 100}}}
	if err := recorder.observeInteraction(gemini.InteractionObservation{Phase: "before_request"}); err != nil {
		t.Fatal(err)
	}
	if err := recorder.observeInteraction(gemini.InteractionObservation{Phase: "before_request"}); err == nil {
		t.Fatal("expected second request to be rejected before I/O")
	}
	if err := recorder.observeInteraction(gemini.InteractionObservation{Phase: "before_tools", ToolCallCount: 3}); err == nil {
		t.Fatal("expected oversized tool batch to be rejected")
	}
	if recorder.run.Budget.InteractionRequestsUsed != 1 || recorder.run.Budget.ToolCallsUsed != 0 {
		t.Fatalf("rejected reservations mutated usage: %#v", recorder.run.Budget)
	}
}

func TestRunRecorderUsesConfiguredWallTime(t *testing.T) {
	deps, err := config.NewTranscriptionDeps(
		"key",
		config.WithTempDir(t.TempDir()),
		config.WithAgentMaxWallTimeSeconds(7200),
	)
	if err != nil {
		t.Fatal(err)
	}
	recorder := newRunRecorder(deps, deps.ResolveCandidateSpecs(), 1)
	if got := recorder.run.Budget.MaxWallTimeSeconds; got != 7200 {
		t.Fatalf("max wall time = %d, want 7200", got)
	}
}

func TestInteractionTokenReservationsAreAtomicAndReconciled(t *testing.T) {
	recorder := &runRecorder{run: models.AgentRun{Budget: models.AgentBudget{
		MaxInteractionRequests: 3, MaxToolCalls: 1, MaxTotalTokens: 100,
	}}}
	if err := recorder.observeInteraction(gemini.InteractionObservation{
		Phase: "before_request", RequestID: "one", ReservedTokens: 60,
	}); err != nil {
		t.Fatal(err)
	}
	if err := recorder.observeInteraction(gemini.InteractionObservation{
		Phase: "before_request", RequestID: "two", ReservedTokens: 50,
	}); err == nil {
		t.Fatal("concurrent reservation exceeded the hard token envelope")
	}
	if err := recorder.observeInteraction(gemini.InteractionObservation{
		Phase: "after_response", RequestID: "one", Usage: &gemini.InteractionUsage{TotalTokens: 20},
	}); err != nil {
		t.Fatal(err)
	}
	if recorder.tokensReserved != 0 || recorder.run.Budget.TotalTokensUsed != 20 {
		t.Fatalf("reservation was not reconciled: reserved=%d budget=%#v", recorder.tokensReserved, recorder.run.Budget)
	}
	if err := recorder.observeInteraction(gemini.InteractionObservation{
		Phase: "before_request", RequestID: "three", ReservedTokens: 50,
	}); err != nil {
		t.Fatal(err)
	}
	if err := recorder.observeInteraction(gemini.InteractionObservation{
		Phase: "request_failed", RequestID: "three", ReservedTokens: 50,
		FailureMayHaveConsumedTokens: true,
	}); err != nil {
		t.Fatal(err)
	}
	if recorder.run.Budget.TotalTokensUsed != 70 {
		t.Fatalf("failed request did not charge its reservation: %#v", recorder.run.Budget)
	}
}

func TestKnownUnconsumedInteractionFailureReleasesReservation(t *testing.T) {
	recorder := &runRecorder{run: models.AgentRun{Budget: models.AgentBudget{
		MaxInteractionRequests: 1, MaxTotalTokens: 100,
	}}}
	if err := recorder.observeInteraction(gemini.InteractionObservation{
		Phase: "before_request", RequestID: "one", ReservedTokens: 60,
	}); err != nil {
		t.Fatal(err)
	}
	if err := recorder.observeInteraction(gemini.InteractionObservation{
		Phase: "request_failed", RequestID: "one", ReservedTokens: 60,
	}); err != nil {
		t.Fatal(err)
	}
	if recorder.tokensReserved != 0 || recorder.run.Budget.TotalTokensUsed != 0 {
		t.Fatalf("known unconsumed failure was charged: reserved=%d budget=%#v", recorder.tokensReserved, recorder.run.Budget)
	}
}

func TestAmbiguousFailedAttemptIsChargedWithoutConsumingLogicalRequest(t *testing.T) {
	recorder := &runRecorder{run: models.AgentRun{Budget: models.AgentBudget{
		MaxInteractionRequests: 1, MaxTotalTokens: 150,
	}}}
	if err := recorder.observeInteraction(gemini.InteractionObservation{
		Phase: "before_request", RequestID: "one", ReservedTokens: 60,
	}); err != nil {
		t.Fatal(err)
	}
	if err := recorder.observeInteraction(gemini.InteractionObservation{Phase: "before_attempt", RequestID: "one"}); err != nil {
		t.Fatal(err)
	}
	if err := recorder.observeInteraction(gemini.InteractionObservation{
		Phase: "attempt_failed", RequestID: "one", ReservedTokens: 60,
		FailureMayHaveConsumedTokens: true,
	}); err != nil {
		t.Fatal(err)
	}
	if err := recorder.observeInteraction(gemini.InteractionObservation{Phase: "before_attempt", RequestID: "one"}); err != nil {
		t.Fatal(err)
	}
	if err := recorder.observeInteraction(gemini.InteractionObservation{
		Phase: "after_response", RequestID: "one", Usage: &gemini.InteractionUsage{TotalTokens: 20},
	}); err != nil {
		t.Fatal(err)
	}
	budget := recorder.run.Budget
	if budget.InteractionRequestsUsed != 1 || budget.InteractionAttemptsUsed != 2 || budget.TotalTokensUsed != 80 {
		t.Fatalf("unexpected retry accounting: %#v", budget)
	}
}

func TestCapacityRetryFitsOneLogicalInteractionBudget(t *testing.T) {
	var attempts atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if attempts.Add(1) == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "retried", "status": "completed",
			"usage": map[string]any{"total_input_tokens": 6, "total_output_tokens": 4, "total_tokens": 10},
		})
	}))
	defer srv.Close()

	recorder := &runRecorder{run: models.AgentRun{Budget: models.AgentBudget{
		MaxInteractionRequests: 1, MaxTotalTokens: 10_000,
	}}}
	ctx := gemini.WithInteractionObserver(context.Background(), recorder.observeInteraction)
	client := gemini.NewClient("key").WithEndpoint(srv.URL).WithRetry(gemini.RetryConfig{
		MaxAttempts: 2, BaseDelay: time.Nanosecond, MaxDelay: time.Nanosecond,
	})
	if _, err := client.CreateInteraction(ctx, &gemini.InteractionRequest{
		Model: "gemini-3.5-flash", Input: "hello", ServiceTier: "flex",
	}); err != nil {
		t.Fatal(err)
	}
	budget := recorder.run.Budget
	if attempts.Load() != 2 || budget.InteractionRequestsUsed != 1 || budget.InteractionAttemptsUsed != 2 || budget.TotalTokensUsed != 10 {
		t.Fatalf("capacity retry accounting attempts=%d budget=%#v", attempts.Load(), budget)
	}
}

func TestInteractionMissingUsageChargesReservation(t *testing.T) {
	recorder := &runRecorder{run: models.AgentRun{Budget: models.AgentBudget{
		MaxInteractionRequests: 1, MaxTotalTokens: 100,
	}}}
	if err := recorder.observeInteraction(gemini.InteractionObservation{
		Phase: "before_request", RequestID: "one", ReservedTokens: 60,
	}); err != nil {
		t.Fatal(err)
	}
	if err := recorder.observeInteraction(gemini.InteractionObservation{
		Phase: "after_response", RequestID: "one", ReservedTokens: 60,
	}); err != nil {
		t.Fatal(err)
	}
	if recorder.tokensReserved != 0 || recorder.run.Budget.TotalTokensUsed != 60 {
		t.Fatalf("missing usage did not charge reservation: reserved=%d budget=%#v", recorder.tokensReserved, recorder.run.Budget)
	}
}

func TestInteractionActualUsageCannotSilentlyExceedBudget(t *testing.T) {
	recorder := &runRecorder{run: models.AgentRun{Budget: models.AgentBudget{
		MaxInteractionRequests: 1, MaxTotalTokens: 100,
	}}}
	if err := recorder.observeInteraction(gemini.InteractionObservation{
		Phase: "before_request", RequestID: "one", ReservedTokens: 80,
	}); err != nil {
		t.Fatal(err)
	}
	err := recorder.observeInteraction(gemini.InteractionObservation{
		Phase: "after_response", RequestID: "one", Usage: &gemini.InteractionUsage{TotalTokens: 110},
	})
	if err == nil {
		t.Fatal("actual usage above the hard envelope was accepted")
	}
	if recorder.tokensReserved != 0 || recorder.run.Budget.TotalTokensUsed != 110 {
		t.Fatalf("actual usage was not recorded before rejection: reserved=%d budget=%#v", recorder.tokensReserved, recorder.run.Budget)
	}
}

func TestFinishAnnotatesChangesMadeAfterReview(t *testing.T) {
	recorder := &runRecorder{run: models.AgentRun{Plan: models.AgentPlan{PrimaryCandidateID: "a"}, HumanReview: models.HumanReview{Status: "not_required"}}}
	source := []models.TranscriptSegment{{Timestamp: "[00:00:01]", Speaker: "S", Text: "hello  world"}}
	evidence := []models.SegmentEvidence{{SegmentIndex: 0, SpanID: "span_0000", SourceCandidateIDs: []string{"a"}}}
	recorder.setReviewResult(source, nil, evidence, nil, models.HumanReview{Status: "not_required"}, models.AgentOutcome{Finished: true})
	final := []models.TranscriptSegment{{Timestamp: "[00:00:02]", Speaker: "S", Text: "hello world"}}
	run := recorder.finish(final, nil, []string{"a"}, models.AgentRunCompleted)
	if len(run.Evidence) != 1 || len(run.Evidence[0].Notes) != 2 {
		t.Fatalf("changes after the review were not annotated: %#v", run.Evidence)
	}
	if run.Agent == nil || !run.Agent.Finished || run.Status != models.AgentRunCompleted {
		t.Fatalf("agent outcome or status lost: %#v", run)
	}
}

func TestReduceSpanStateAllowsOnlyLegalTransitions(t *testing.T) {
	state := "planned"
	for _, next := range []string{"transcribed", "second_opinion", "reviewed"} {
		var err error
		state, err = reduceSpanState(state, spanStateEvent{To: next})
		if err != nil {
			t.Fatalf("legal transition to %s failed: %v", next, err)
		}
	}
	if _, err := reduceSpanState("planned", spanStateEvent{To: "reviewed"}); err == nil {
		t.Fatal("illegal planned -> reviewed transition was accepted")
	}
	if _, err := reduceSpanState("reviewed", spanStateEvent{To: "second_opinion"}); err == nil {
		t.Fatal("a finished span accepted more work")
	}
	for _, finalState := range []string{"reviewed", "degraded"} {
		state, err := reduceSpanState("planned", spanStateEvent{To: "transcribed"})
		if err != nil {
			t.Fatal(err)
		}
		if state, err = reduceSpanState(state, spanStateEvent{To: finalState}); err != nil || state != finalState {
			t.Fatalf("transcribed -> %s failed: state=%q err=%v", finalState, state, err)
		}
	}
}

func TestReviewBudgetGrowsWithRecordingLength(t *testing.T) {
	deps, err := config.NewTranscriptionDeps("key", config.WithModelName("gemini-4-neon"), config.WithTempDir(t.TempDir()))
	if err != nil {
		t.Fatal(err)
	}
	short := newRunRecorder(deps, deps.ResolveCandidateSpecs(), 1).run
	long := newRunRecorder(deps, deps.ResolveCandidateSpecs(), 35).run
	if short.Plan.Mode != "agent" || short.Plan.AgentModel != deps.JudgeModelName {
		t.Fatalf("plan = %#v", short.Plan)
	}
	// Every section gets its first transcript, plus room for second opinions.
	if short.Budget.MaxCandidateRuns != 3 || long.Budget.MaxCandidateRuns != 35+18 {
		t.Fatalf("candidate runs: short=%d long=%d", short.Budget.MaxCandidateRuns, long.Budget.MaxCandidateRuns)
	}
	if long.Budget.MaxListens <= short.Budget.MaxListens {
		t.Fatalf("listens did not grow: short=%d long=%d", short.Budget.MaxListens, long.Budget.MaxListens)
	}
	want := long.Budget.MaxCandidateRuns + long.Budget.MaxAgentTurns + long.Budget.MaxListens + 1
	if long.Budget.MaxInteractionRequests != want {
		t.Fatalf("interaction requests = %d, want %d", long.Budget.MaxInteractionRequests, want)
	}
}
