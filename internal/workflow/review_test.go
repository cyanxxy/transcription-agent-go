package workflow

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/cyanxxy/transcription-agent-go/internal/audio"
	"github.com/cyanxxy/transcription-agent-go/internal/config"
	"github.com/cyanxxy/transcription-agent-go/internal/gemini"
	"github.com/cyanxxy/transcription-agent-go/internal/models"
	"github.com/cyanxxy/transcription-agent-go/internal/skills"
)

// fakeReviewGemini is a scripted stand-in for the Gemini API. It tells the
// three kinds of request apart: the review agent's turns (they declare
// tools), listens (audio plus the listen instruction), and transcriptions.
type fakeReviewGemini struct {
	t   *testing.T
	srv *httptest.Server

	mu         sync.Mutex
	turns      int
	agentTurns []map[string]any // decoded request body of each agent turn
	listens    int
	uploads    int
	// listenAudio is the audio block of each listen request.
	listenAudio []map[string]any
	// rejectRanges makes a listen that names a time range fail with 400.
	rejectRanges bool
	// agent returns the tool calls for a turn; nil ends the review in prose.
	agent func(turn int) []gemini.InteractionStep
	// agentStatus, when set, makes every agent turn fail with this HTTP status.
	agentStatus int
	// transcript returns the JSON a model answers a transcription with.
	transcript   func(model string) string
	listenAnswer string
}

func call(id, name string, args map[string]any) gemini.InteractionStep {
	return gemini.InteractionStep{Type: "function_call", ID: id, Name: name, Arguments: args}
}

func segmentsJSON(lines ...string) string {
	segs := make([]map[string]any, len(lines))
	for i, line := range lines {
		segs[i] = map[string]any{"timestamp": fmt.Sprintf("[00:00:%02d]", i), "speaker": "Speaker 1", "text": line}
	}
	data, _ := json.Marshal(map[string]any{"segments": segs})
	return string(data)
}

func newFakeReviewGemini(t *testing.T) *fakeReviewGemini {
	t.Helper()
	f := &fakeReviewGemini{t: t, listenAnswer: "unclear"}
	mux := http.NewServeMux()
	f.srv = httptest.NewServer(mux)
	t.Cleanup(f.srv.Close)
	file := map[string]any{"name": "files/x", "uri": "https://api.example/files/x", "state": "ACTIVE", "mimeType": "audio/wav"}
	mux.HandleFunc("/upload/v1beta/files", func(w http.ResponseWriter, _ *http.Request) {
		f.mu.Lock()
		f.uploads++
		f.mu.Unlock()
		w.Header().Set("X-Goog-Upload-URL", f.srv.URL+"/upload-finish")
	})
	mux.HandleFunc("/upload-finish", func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{"file": file})
	})
	mux.HandleFunc("/v1beta/files/x", func(w http.ResponseWriter, _ *http.Request) { _ = json.NewEncoder(w).Encode(file) })
	// Some models use the stable API version.
	mux.HandleFunc("/v1beta/interactions", f.interactions)
	mux.HandleFunc("/v1/interactions", f.interactions)
	return f
}

func (f *fakeReviewGemini) interactions(w http.ResponseWriter, r *http.Request) {
	raw, _ := io.ReadAll(r.Body)
	var body map[string]any
	if err := json.Unmarshal(raw, &body); err != nil {
		f.t.Errorf("decode request: %v", err)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	text := func(value string) {
		_ = json.NewEncoder(w).Encode(gemini.Interaction{ID: "i", Status: "completed", Steps: []gemini.InteractionStep{{
			Type: "model_output", Content: []gemini.InteractionContent{{Type: "text", Text: value}},
		}}})
	}
	system, _ := body["system_instruction"].(string)
	switch {
	case body["tools"] != nil:
		f.mu.Lock()
		f.turns++
		turn := f.turns
		f.agentTurns = append(f.agentTurns, body)
		status := f.agentStatus
		f.mu.Unlock()
		if status != 0 {
			http.Error(w, `{"error":{"message":"bad request"}}`, status)
			return
		}
		var calls []gemini.InteractionStep
		if f.agent != nil {
			calls = f.agent(turn)
		}
		if calls == nil {
			text("Reviewed; nothing to change.")
			return
		}
		_ = json.NewEncoder(w).Encode(gemini.Interaction{ID: "i", Status: "requires_action", Steps: calls})
	case strings.Contains(system, "short audio clip"):
		var block map[string]any
		input, _ := body["input"].([]any)
		for _, item := range input {
			if content, _ := item.(map[string]any); content["type"] == "audio" {
				block = content
			}
		}
		f.mu.Lock()
		f.listens++
		f.listenAudio = append(f.listenAudio, block)
		reject := f.rejectRanges && block["processing"] != nil
		f.mu.Unlock()
		if reject {
			http.Error(w, `{"error":{"message":"processing is not supported"}}`, http.StatusBadRequest)
			return
		}
		text(f.listenAnswer)
	default:
		model, _ := body["model"].(string)
		text(f.transcript(model))
	}
}

// lastToolResults returns the tool results the agent was sent before the
// given turn (1-based), keyed by tool name.
func (f *fakeReviewGemini) toolResultsBefore(turn int) map[string]map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make(map[string]map[string]any)
	if turn-1 >= len(f.agentTurns) {
		return out
	}
	input, _ := f.agentTurns[turn-1]["input"].([]any)
	for _, item := range input {
		step, _ := item.(map[string]any)
		if step["type"] == "function_result" {
			result, _ := step["result"].(map[string]any)
			out[fmt.Sprint(step["name"])] = result
		}
	}
	return out
}

func sineWAV(t *testing.T, seconds int) string {
	t.Helper()
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not installed")
	}
	if _, err := exec.LookPath("ffprobe"); err != nil {
		t.Skip("ffprobe not installed")
	}
	path := filepath.Join(t.TempDir(), "sine.wav")
	if err := exec.Command("ffmpeg", "-f", "lavfi", "-i", fmt.Sprintf("sine=frequency=440:duration=%d", seconds),
		"-ar", "16000", "-ac", "1", "-y", path).Run(); err != nil {
		t.Fatalf("ffmpeg: %v", err)
	}
	return path
}

func (f *fakeReviewGemini) transcribe(t *testing.T, wav string, reg *skills.Registry, opts ...config.TranscriptionOption) (*models.TranscriptResult, error) {
	t.Helper()
	opts = append([]config.TranscriptionOption{
		config.WithModelName("gemini-4-neon"), config.WithJudgeModelName("gemini-4-hydrogen"),
		config.WithAutoFormat(false), config.WithTempDir(t.TempDir()),
	}, opts...)
	wfl, err := New("k", opts...)
	if err != nil {
		t.Fatal(err)
	}
	wfl.WithClient(gemini.NewClient("k").WithEndpoint(f.srv.URL)).WithSkills(reg)
	return wfl.Transcribe(context.Background(), TranscribeInput{FilePath: wav, Filename: "talk.wav"})
}

func TestReviewAgentCorrectsALineAfterListening(t *testing.T) {
	f := newFakeReviewGemini(t)
	f.transcript = func(string) string { return segmentsJSON("Hello word") }
	f.listenAnswer = `The speaker says "Hello world".`
	f.agent = func(turn int) []gemini.InteractionStep {
		switch turn {
		case 1:
			return []gemini.InteractionStep{call("c1", "listen", map[string]any{"start_seconds": 0, "end_seconds": 2, "question": "Is it word or world?"})}
		case 2:
			return []gemini.InteractionStep{
				call("c2", "edit_lines", map[string]any{"edits": []any{map[string]any{"line_id": "L0001", "text": "Hello world"}}, "reason": "heard in the clip"}),
				call("c3", "finish", map[string]any{"summary": "Fixed one misheard word."}),
			}
		}
		return nil
	}
	res, err := f.transcribe(t, sineWAV(t, 2), nil)
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	if len(res.Segments) != 1 || res.Segments[0].Text != "Hello world" {
		t.Fatalf("segments = %#v", res.Segments)
	}
	run := res.AgentRun
	if run.Plan.Mode != "agent" || run.Agent == nil || !run.Agent.Finished || run.Agent.Summary != "Fixed one misheard word." {
		t.Fatalf("agent outcome = %#v plan=%#v", run.Agent, run.Plan)
	}
	if run.HumanReview.Status != "not_required" {
		t.Fatalf("an edit backed by listening asked for human review: %#v", run.HumanReview)
	}
	if run.Budget.ListensUsed != 1 || run.Budget.AgentTurnsUsed != 2 || run.Budget.CandidateRunsUsed != 1 {
		t.Fatalf("budget = %#v", run.Budget)
	}
	if f.listens != 1 || f.turns != 2 {
		t.Fatalf("listens=%d turns=%d", f.listens, f.turns)
	}
	if answer := f.toolResultsBefore(2)["listen"]["answer"]; answer != f.listenAnswer {
		t.Fatalf("the agent was not given the listen answer: %v", answer)
	}
	if !res.JudgeUsed || len(res.JudgeToolUsage) != 3 {
		t.Fatalf("judge_used=%v tool usage=%#v", res.JudgeUsed, res.JudgeToolUsage)
	}
	if len(run.Evidence) != 1 || run.Evidence[0].Disputed || run.Evidence[0].SourceCandidateIDs[0] != agentSourceID {
		t.Fatalf("evidence = %#v", run.Evidence)
	}
}

func TestReviewAgentEditWithoutEvidenceNeedsHumanReview(t *testing.T) {
	f := newFakeReviewGemini(t)
	f.transcript = func(string) string { return segmentsJSON("We met in Berlin") }
	f.agent = func(turn int) []gemini.InteractionStep {
		if turn > 1 {
			return nil
		}
		return []gemini.InteractionStep{
			call("c1", "edit_lines", map[string]any{"edits": []any{map[string]any{"line_id": "L0001", "text": "We met in Bern"}}, "reason": "sounds more likely"}),
			call("c2", "finish", map[string]any{"summary": "Changed a city."}),
		}
	}
	res, err := f.transcribe(t, sineWAV(t, 2), nil)
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	if res.Segments[0].Text != "We met in Bern" {
		t.Fatalf("the edit was not kept: %#v", res.Segments)
	}
	review := res.AgentRun.HumanReview
	if review.Status != "required" || !strings.Contains(strings.Join(review.Reasons, " "), "without audio or second-opinion evidence") {
		t.Fatalf("an unbacked wording change was not flagged: %#v", review)
	}
	if res.AgentRun.Status != models.AgentRunReviewRequired || !res.AgentRun.Evidence[0].Disputed {
		t.Fatalf("run = %#v", res.AgentRun)
	}
}

func TestReviewAgentAdoptsASecondOpinion(t *testing.T) {
	f := newFakeReviewGemini(t)
	f.transcript = func(model string) string {
		if model == "gemini-3.5-flash-lite" {
			return segmentsJSON("The dose is fifteen milligrams")
		}
		return segmentsJSON("The dose is fifty milligrams")
	}
	f.agent = func(turn int) []gemini.InteractionStep {
		switch turn {
		case 1:
			return []gemini.InteractionStep{call("c1", "transcribe_span", map[string]any{"span_ids": []any{"span_0000"}, "model": "gemini-3.5-flash-lite"})}
		case 2:
			return []gemini.InteractionStep{
				call("c2", "adopt_candidate", map[string]any{"span_id": "span_0000", "candidate_id": "gemini_3.5_flash_lite", "reason": "matches the clip"}),
				call("c3", "finish", map[string]any{"summary": "Used the second transcript."}),
			}
		}
		return nil
	}
	res, err := f.transcribe(t, sineWAV(t, 2), nil)
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	if res.Segments[0].Text != "The dose is fifteen milligrams" {
		t.Fatalf("segments = %#v", res.Segments)
	}
	opinion := f.toolResultsBefore(2)["transcribe_span"]
	results, _ := opinion["results"].([]any)
	if len(results) != 1 {
		t.Fatalf("transcribe_span result = %#v", opinion)
	}
	first, _ := results[0].(map[string]any)
	differences, _ := first["differences"].([]any)
	if len(differences) != 1 || !strings.Contains(fmt.Sprint(differences[0]), "fifteen") || !strings.Contains(fmt.Sprint(differences[0]), "fifty") {
		t.Fatalf("the differing word was not shown to the agent: %#v", first)
	}
	if len(res.Candidates) != 2 || len(res.JudgeSelectedCandidateIDs) != 1 || res.JudgeSelectedCandidateIDs[0] != "gemini_3.5_flash_lite" {
		t.Fatalf("candidates=%d selected=%v", len(res.Candidates), res.JudgeSelectedCandidateIDs)
	}
	span := res.AgentRun.Spans[0]
	if span.State != "reviewed" || span.Judge.Method != "agent_adopted" || len(span.Attempts) != 2 || res.AgentRun.Budget.CandidateRunsUsed != 2 {
		t.Fatalf("span = %#v budget=%#v", span, res.AgentRun.Budget)
	}
}

func TestReviewAgentFailureKeepsTheTranscript(t *testing.T) {
	f := newFakeReviewGemini(t)
	f.transcript = func(string) string { return segmentsJSON("First line", "Second line") }
	f.agentStatus = http.StatusBadRequest
	res, err := f.transcribe(t, sineWAV(t, 2), nil)
	if err != nil {
		t.Fatalf("a failing review model lost the transcript: %v", err)
	}
	if len(res.Segments) != 2 {
		t.Fatalf("segments = %#v", res.Segments)
	}
	run := res.AgentRun
	if run.Agent == nil || run.Agent.Finished || !strings.Contains(run.Agent.StopReason, "review model request failed") {
		t.Fatalf("agent outcome = %#v", run.Agent)
	}
	if run.HumanReview.Status != "required" || !strings.Contains(strings.Join(run.HumanReview.Reasons, " "), "stopped before finishing") {
		t.Fatalf("human review = %#v", run.HumanReview)
	}
}

func TestReviewAgentStopsWhenTurnsRunOut(t *testing.T) {
	f := newFakeReviewGemini(t)
	f.transcript = func(string) string { return segmentsJSON("Only line") }
	f.agent = func(turn int) []gemini.InteractionStep {
		return []gemini.InteractionStep{call(fmt.Sprintf("c%d", turn), "inspect_transcript", map[string]any{})}
	}
	res, err := f.transcribe(t, sineWAV(t, 2), nil, config.WithAgentBudgets(3, 2, 0))
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	if f.turns != 2 || res.AgentRun.Agent.Finished || res.AgentRun.Agent.StopReason != "the turn budget ran out" {
		t.Fatalf("turns=%d outcome=%#v", f.turns, res.AgentRun.Agent)
	}
	if len(res.Segments) != 1 || res.AgentRun.HumanReview.Status != "required" {
		t.Fatalf("segments=%#v review=%#v", res.Segments, res.AgentRun.HumanReview)
	}
	// With no listen budget the tool reports that instead of failing the run.
	if budget := fmt.Sprint(f.toolResultsBefore(2)["inspect_transcript"]["budget"]); !strings.Contains(budget, "0 listen(s)") {
		t.Fatalf("budget shown to the agent = %q", budget)
	}
}

func TestReviewAgentLoadsSkillsOnDemand(t *testing.T) {
	reg, err := skills.Load(filepath.Join("..", "..", ".skills"))
	if err != nil {
		t.Fatalf("load skills: %v", err)
	}
	f := newFakeReviewGemini(t)
	f.transcript = func(string) string { return segmentsJSON("Take metformin twice a day") }
	f.agent = func(turn int) []gemini.InteractionStep {
		switch turn {
		case 1:
			return []gemini.InteractionStep{
				call("c1", "load_skill", map[string]any{"name": "transcribing-medical"}),
				call("c2", "read_skill_file", map[string]any{"name": "transcribing-medical", "path": "references/drug-names.md"}),
				call("c3", "load_skill", map[string]any{"name": "dual-gemini"}),
				call("c4", "read_skill_file", map[string]any{"name": "transcribing-medical", "path": "../../AGENTS.md"}),
			}
		case 2:
			return []gemini.InteractionStep{call("c5", "finish", map[string]any{"summary": "Checked drug names."})}
		}
		return nil
	}
	res, err := f.transcribe(t, sineWAV(t, 2), reg)
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	briefing := fmt.Sprint(f.agentTurns[0]["input"])
	if !strings.Contains(briefing, "SKILL CATALOG") || !strings.Contains(briefing, "transcribing-medical") || strings.Contains(briefing, "- dual-gemini:") {
		t.Fatalf("catalog missing or lists a strategy skill")
	}
	if strings.Contains(briefing, "Medical Transcription Guidance") {
		t.Fatal("a skill body was sent before the agent loaded it")
	}
	// Later turns replay earlier results; collect them all by call id.
	results := make(map[string]map[string]any)
	input, _ := f.agentTurns[1]["input"].([]any)
	for _, item := range input {
		if step, _ := item.(map[string]any); step["type"] == "function_result" {
			result, _ := step["result"].(map[string]any)
			results[fmt.Sprint(step["call_id"])] = result
		}
	}
	if !strings.Contains(fmt.Sprint(results["c1"]["instructions"]), "Medical Transcription Guidance") {
		t.Fatalf("load_skill result = %#v", results["c1"])
	}
	if content := fmt.Sprint(results["c2"]["content"]); len(content) < 20 {
		t.Fatalf("read_skill_file result = %#v", results["c2"])
	}
	if results["c3"]["error"] == nil || results["c4"]["error"] == nil {
		t.Fatalf("a strategy skill or an unlisted file was readable: %#v %#v", results["c3"], results["c4"])
	}
	if got := res.AgentRun.Agent.SkillsLoaded; len(got) != 1 || got[0] != "transcribing-medical" {
		t.Fatalf("skills loaded = %v", got)
	}
}

func TestDiffTranscriptsShowsOnlyTheDifferingWords(t *testing.T) {
	lines := []*workLine{
		{id: "L0001", seg: models.TranscriptSegment{Timestamp: "[00:00:01]", Text: "We shipped the release on Tuesday."}},
		{id: "L0002", seg: models.TranscriptSegment{Timestamp: "[00:00:05]", Text: "It affects every customer"}},
	}
	other := []models.TranscriptSegment{
		{Text: "we shipped the release on Tuesday"},
		{Text: "It effects every customer today"},
	}
	similarity, hunks, more := diffTranscripts(lines, other)
	if more != 0 || len(hunks) != 2 {
		t.Fatalf("hunks = %#v more=%d", hunks, more)
	}
	if hunks[0].lineID != "L0002" || !strings.Contains(hunks[0].current, "affects") || !strings.Contains(hunks[0].candidate, "effects") {
		t.Fatalf("first hunk = %#v", hunks[0])
	}
	if !strings.Contains(hunks[1].candidate, "today") {
		t.Fatalf("missing-word hunk = %#v", hunks[1])
	}
	if similarity < 0.8 || similarity >= 1 {
		t.Fatalf("similarity = %v", similarity)
	}
	if same, none, _ := diffTranscripts(lines[:1], other[:1]); same != 1 || len(none) != 0 {
		t.Fatalf("case and punctuation counted as differences: %v %#v", same, none)
	}
}

func TestLanesKeepContextAndRunSideBySide(t *testing.T) {
	lanes := lanesFor(35, 3, true)
	if len(lanes) != 3 || lanes[0][0] != 0 || lanes[2][len(lanes[2])-1] != 34 {
		t.Fatalf("lanes = %v", lanes)
	}
	seen := 0
	for _, lane := range lanes {
		for i := 1; i < len(lane); i++ {
			if lane[i] != lane[i-1]+1 {
				t.Fatalf("lane is not contiguous: %v", lane)
			}
		}
		seen += len(lane)
	}
	if seen != 35 {
		t.Fatalf("sections covered = %d", seen)
	}
	if got := lanesFor(4, 3, true); len(got) != 1 {
		t.Fatalf("a short recording was split into %d lanes", len(got))
	}
	if got := lanesFor(4, 3, false); len(got) != 4 {
		t.Fatalf("without context each section should stand alone: %v", got)
	}
}

func TestWorkspaceChangesKeepPreciseTiming(t *testing.T) {
	start, end := 1.25, 3.5
	ws := newWorkspace([]audio.Chunk{{StartMS: 0, EndMS: 10000, DurationMS: 10000}, {Index: 1, StartMS: 10000, EndMS: 20000, DurationMS: 10000}})
	ws.mu.Lock()
	ws.setSpanLocked(ws.spans[0], []models.TranscriptSegment{{Timestamp: "[00:00:01]", Speaker: "Speaker 1", Text: "good morning", Start: &start, End: &end}}, "a")
	// The second section starts by repeating the first one's last line.
	ws.setSpanLocked(ws.spans[1], []models.TranscriptSegment{
		{Timestamp: "[00:00:01]", Speaker: "Speaker 1", Text: "Good morning."},
		{Timestamp: "[00:00:12]", Speaker: "Speaker 2", Text: "hi"},
	}, "a")
	ws.mu.Unlock()
	if got := ws.segments(); len(got) != 2 {
		t.Fatalf("overlap was not dropped: %#v", got)
	}
	session := &reviewSession{ws: ws, usage: map[string]int{}}
	if _, err := session.editLines(context.Background(), map[string]any{
		"edits": []any{map[string]any{"line_id": "L0001", "speaker": "Ana"}}, "reason": "named in the clip",
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := session.renameSpeaker(context.Background(), map[string]any{"from": "Speaker 2", "to": "Ben"}); err != nil {
		t.Fatal(err)
	}
	got := ws.segments()
	if got[0].Speaker != "Ana" || got[1].Speaker != "Ben" {
		t.Fatalf("speakers = %q, %q", got[0].Speaker, got[1].Speaker)
	}
	if got[0].Start == nil || *got[0].Start != start || got[0].End == nil || *got[0].End != end {
		t.Fatalf("precise timing was lost: %#v", got[0])
	}
	if ws.byID["L0001"].unverified {
		t.Fatal("a speaker change was treated as unverified wording")
	}
}

func TestUncheckedSpeakerSeamNeedsHumanReview(t *testing.T) {
	ws := newWorkspace([]audio.Chunk{{StartMS: 0, EndMS: 60000, DurationMS: 60000}, {Index: 1, StartMS: 60000, EndMS: 120000, DurationMS: 60000}})
	ws.mu.Lock()
	ws.setSpanLocked(ws.spans[0], []models.TranscriptSegment{{Timestamp: "[00:00:01]", Speaker: "Speaker 1", Text: "one"}}, "a")
	ws.setSpanLocked(ws.spans[1], []models.TranscriptSegment{{Timestamp: "[00:01:01]", Speaker: "Speaker 2", Text: "two"}}, "a")
	ws.seams = []speakerSeam{{afterSpan: 0, seconds: 60}}
	ws.mu.Unlock()
	_, _, _, review := ws.provenance(models.AgentOutcome{Finished: true})
	if review.Status != "required" || !strings.Contains(review.Reasons[0], "[00:01:00]") {
		t.Fatalf("review = %#v", review)
	}
	ws.seams[0].verified = true
	if _, _, _, review = ws.provenance(models.AgentOutcome{Finished: true}); review.Status != "not_required" {
		t.Fatalf("a checked seam still asked for review: %#v", review)
	}
}

func TestLongRecordingKeepsFinishedSectionsWhenOneFails(t *testing.T) {
	f := newFakeReviewGemini(t)
	const twoSpeakers = `{"segments":[{"timestamp":"[00:00:01]","speaker":"Speaker 1","text":"question"},{"timestamp":"[00:00:04]","speaker":"Speaker 2","text":"answer"}]}`
	var mu sync.Mutex
	failedAttempts := 0
	// Transcriptions are told apart by the chunk number in their prompt.
	f.transcript = func(string) string { return twoSpeakers }
	mux := http.NewServeMux()
	inner := f.srv.Config.Handler
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/interactions") {
			raw, _ := io.ReadAll(r.Body)
			if !strings.Contains(string(raw), `"tools"`) && strings.Contains(string(raw), "This is chunk 3 starting") {
				mu.Lock()
				failedAttempts++
				mu.Unlock()
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"id":"i","status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"{\"segments\":[]}"}]}]}`))
				return
			}
			r.Body = io.NopCloser(strings.NewReader(string(raw)))
		}
		inner.ServeHTTP(w, r)
	})
	f.srv.Config.Handler = mux

	var seamSeconds float64
	f.agent = func(turn int) []gemini.InteractionStep {
		switch turn {
		case 1:
			return []gemini.InteractionStep{call("c1", "inspect_transcript", map[string]any{})}
		case 2:
			seams, _ := f.toolResultsBefore(2)["inspect_transcript"]["unverified_speaker_seams"].([]any)
			if len(seams) != 1 {
				t.Errorf("unverified seams = %#v", seams)
				return nil
			}
			seam, _ := seams[0].(map[string]any)
			seamSeconds, _ = seam["seconds"].(float64)
			return []gemini.InteractionStep{call("c2", "listen", map[string]any{
				"start_seconds": seamSeconds - 5, "end_seconds": seamSeconds + 5, "question": "Is the voice after the seam the same as Speaker 1 before it?",
			})}
		case 3:
			return []gemini.InteractionStep{call("c3", "finish", map[string]any{"summary": "Checked the speaker seam."})}
		}
		return nil
	}
	res, err := f.transcribe(t, sineWAV(t, 65), nil,
		config.WithChunkDurationMS(10000), config.WithChunkOverlapMS(0), config.WithChunkStrategy("fixed"), config.WithChunkConcurrency(3))
	if err != nil {
		t.Fatalf("one failed section failed the whole run: %v", err)
	}
	run := res.AgentRun
	if len(run.Spans) != 7 || seamSeconds == 0 {
		t.Fatalf("spans=%d seam=%v", len(run.Spans), seamSeconds)
	}
	if failedAttempts != 2 {
		t.Fatalf("the failing section was tried %d times, want 2", failedAttempts)
	}
	if run.Spans[2].State != "degraded" || run.Spans[1].State != "reviewed" || len(run.Spans[1].Segments) != 2 {
		t.Fatalf("span states: %q %q", run.Spans[1].State, run.Spans[2].State)
	}
	gap := false
	for _, seg := range res.Segments {
		if seg.Speaker == "Untranscribed" && seg.Timestamp == "[00:00:20]" {
			gap = true
		}
	}
	if !gap || len(res.Segments) != 6*2+1 {
		t.Fatalf("expected 12 lines and one gap marker at 00:00:20, got %d: %#v", len(res.Segments), res.Segments)
	}
	reasons := strings.Join(run.HumanReview.Reasons, " | ")
	if run.HumanReview.Status != "required" || !strings.Contains(reasons, "span_0002") || !strings.Contains(reasons, "has no transcript") {
		t.Fatalf("the gap was not reported: %s", reasons)
	}
	if strings.Contains(reasons, "Speaker labels were not checked") {
		t.Fatalf("a seam the agent listened across was still reported: %s", reasons)
	}
	if !run.Agent.Finished || run.Budget.CandidateRunsUsed != 7 {
		t.Fatalf("agent=%#v candidate runs=%d", run.Agent, run.Budget.CandidateRunsUsed)
	}
}

func twoListensThenFinish(turn int) []gemini.InteractionStep {
	switch turn {
	case 1:
		return []gemini.InteractionStep{
			call("c1", "listen", map[string]any{"start_seconds": 0, "end_seconds": 1.5, "question": "What is said first?"}),
			call("c2", "listen", map[string]any{"start_seconds": 1, "end_seconds": 2, "question": "What is said last?"}),
		}
	case 2:
		return []gemini.InteractionStep{call("c3", "finish", map[string]any{"summary": "Listened twice."})}
	}
	return nil
}

func TestListeningNamesARangeOfOneUpload(t *testing.T) {
	f := newFakeReviewGemini(t)
	f.transcript = func(string) string { return segmentsJSON("Hello world") }
	f.agent = twoListensThenFinish
	res, err := f.transcribe(t, sineWAV(t, 2), nil)
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	// One upload for the transcription and one of the recording for both listens.
	if f.uploads != 2 || f.listens != 2 || res.AgentRun.Budget.ListensUsed != 2 {
		t.Fatalf("uploads=%d listens=%d budget=%#v", f.uploads, f.listens, res.AgentRun.Budget)
	}
	first, _ := f.listenAudio[0]["processing"].(map[string]any)
	second, _ := f.listenAudio[1]["processing"].(map[string]any)
	if first["type"] != "static" || first["start_offset"] != "0s" || first["end_offset"] != "1.5s" || second["start_offset"] != "1s" || second["end_offset"] != "2s" {
		t.Fatalf("ranges = %#v, %#v", first, second)
	}
	if f.listenAudio[0]["uri"] == "" || f.listenAudio[0]["mime_type"] != "audio/wav" {
		t.Fatalf("audio block = %#v", f.listenAudio[0])
	}
}

func TestListeningFallsBackToClipsWhenRangesAreRejected(t *testing.T) {
	f := newFakeReviewGemini(t)
	f.transcript = func(string) string { return segmentsJSON("Hello world") }
	f.listenAnswer = "Hello world."
	f.rejectRanges = true
	f.agent = twoListensThenFinish
	res, err := f.transcribe(t, sineWAV(t, 2), nil)
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	// Range, then a clip for the same listen, then a clip straight away.
	if len(f.listenAudio) != 3 || f.listenAudio[0]["processing"] == nil || f.listenAudio[1]["processing"] != nil || f.listenAudio[2]["processing"] != nil {
		t.Fatalf("listen requests = %#v", f.listenAudio)
	}
	if answer := f.toolResultsBefore(2)["listen"]["answer"]; answer != "Hello world." {
		t.Fatalf("the agent did not get an answer after the fallback: %v", answer)
	}
	if res.AgentRun.Budget.ListensUsed != 2 || !res.AgentRun.Agent.Finished {
		t.Fatalf("budget=%#v agent=%#v", res.AgentRun.Budget, res.AgentRun.Agent)
	}
}

func TestLastTurnMustFinish(t *testing.T) {
	f := newFakeReviewGemini(t)
	f.transcript = func(string) string { return segmentsJSON("Only line") }
	f.agent = func(turn int) []gemini.InteractionStep {
		if turn == 1 {
			return []gemini.InteractionStep{call("c1", "inspect_transcript", map[string]any{})}
		}
		return []gemini.InteractionStep{call("c2", "finish", map[string]any{"summary": "Out of turns."})}
	}
	res, err := f.transcribe(t, sineWAV(t, 2), nil, config.WithAgentBudgets(3, 2, 0))
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	choice := func(turn int) any {
		generation, _ := f.agentTurns[turn-1]["generation_config"].(map[string]any)
		return generation["tool_choice"]
	}
	if choice(1) != nil {
		t.Fatalf("an early turn was restricted: %#v", choice(1))
	}
	if got := fmt.Sprint(choice(2)); !strings.Contains(got, "mode:any") || !strings.Contains(got, "tools:[finish]") {
		t.Fatalf("the last turn was not made to finish: %s", got)
	}
	if !res.AgentRun.Agent.Finished || res.AgentRun.HumanReview.Status != "not_required" {
		t.Fatalf("agent=%#v review=%#v", res.AgentRun.Agent, res.AgentRun.HumanReview)
	}
}

func TestCarbonCanTranscribeAndReview(t *testing.T) {
	f := newFakeReviewGemini(t)
	var models []string
	var mu sync.Mutex
	f.transcript = func(model string) string {
		mu.Lock()
		models = append(models, model)
		mu.Unlock()
		return segmentsJSON("Hello world")
	}
	res, err := f.transcribe(t, sineWAV(t, 2), nil,
		config.WithModelName("gemini-4-carbon"), config.WithJudgeModelName("gemini-4-carbon"), config.WithThinkingLevels("high", "medium"))
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	if len(models) != 1 || models[0] != "gemini-4-carbon" || res.ModelUsed != "gemini-4-carbon" || f.agentTurns[0]["model"] != "gemini-4-carbon" {
		t.Fatalf("models=%v used=%s reviewer=%v", models, res.ModelUsed, f.agentTurns[0]["model"])
	}
	if _, err := config.NewTranscriptionDeps("k", config.WithModelName("gemini-4-carbon"), config.WithThinkingLevels("xhigh", "high")); err == nil {
		t.Fatal("Carbon accepted the xhigh thinking level it does not support")
	}
}
